"""Customer intelligence, wallet-gap, and batch-scoring service for V2 backend."""

from __future__ import annotations

import gzip
import logging
import sqlite3
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from v2.backend.config import (
    ADVISOR_DAILY_CAPACITY,
    DB_PATH,
    DEFAULT_ATTEND_RATE,
    DEFAULT_SERVICE_MARGIN,
    FEATURES_PATH,
)
from v2.backend.services.model_service import (
    ACTION_DISPLAY_NAMES,
    classify_risk,
    classify_uplift_segment,
    classify_uplift_segment_with_uncertainty,
    compute_customer_shap_factors,
    evaluate_customer_actions,
    extract_top_risk_factors,
    get_expected_feature_names,
    load_model_bundle,
)
from v2.config import ACTIONS, SERVICE_CATEGORIES

logger = logging.getLogger(__name__)

CATEGORY_LABELS: Dict[str, str] = {
    "oil_filters": "Oil & Filters",
    "brakes": "Brakes",
    "tyres": "Tyres",
    "battery": "Battery",
    "ac_service": "Air Conditioning",
    "belts_hoses": "Belts & Hoses",
}

# Category-specific due thresholds: (mileage_km_or_None, time_months)
CATEGORY_DUE_INTERVALS: Dict[str, tuple[Optional[int], int]] = {
    "oil_filters": (8_000, 6),
    "brakes": (40_000, 24),
    "tyres": (50_000, 36),
    "battery": (60_000, 36),
    "ac_service": (None, 12),
    "belts_hoses": (80_000, 48),
}


class CustomerIndexStore:
    """In-memory read-only scored customer index built once at startup from V2 DB & features."""

    def __init__(self) -> None:
        self.df: pd.DataFrame = pd.DataFrame()
        self.by_cid: Dict[int, int] = {}
        self.feature_means: Dict[str, float] = {}
        self.feature_stds: Dict[str, float] = {}
        self.mature_windows_total: int = 0
        self.is_loaded: bool = False

    def build(self) -> None:
        if self.is_loaded:
            return
        logger.info("Building V2 customer intelligence index...")
        bundle = load_model_bundle()
        predictors = bundle["feature_names"]
        cb_wrapper = bundle["churn_bundle"]["catboost"]["wrapper"]
        t_learner = bundle["t_learner"]

        with gzip.open(FEATURES_PATH, "rt", encoding="utf-8") as gz:
            feat_df = pd.read_csv(gz)
        feat_df = feat_df[feat_df["is_mature"] == 1].copy()
        self.mature_windows_total = int(len(feat_df))

        # Keep latest mature target window per customer for customer-level intelligence
        feat_df["due_date_dt"] = pd.to_datetime(feat_df["due_date"])
        latest_df = (
            feat_df.sort_values(["customer_id", "due_date_dt", "tw_id"])
            .groupby("customer_id", as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )

        # Feature stats for customer-level explanation z-scores
        for col in predictors:
            s = latest_df[col].dropna()
            self.feature_means[col] = float(s.mean()) if len(s) > 0 else 0.0
            sd = float(s.std(ddof=0)) if len(s) > 1 else 1.0
            self.feature_stds[col] = sd if sd > 1e-9 else 1.0

        X_mat = latest_df[predictors]
        p_raw = cb_wrapper.predict_raw_proba(X_mat)
        p_cal = cb_wrapper.predict_calibrated_proba(X_mat)
        p_book = t_learner.predict_arm_book_probs(X_mat)

        latest_df["churn_raw_prob"] = np.round(p_raw, 4)
        latest_df["churn_prob"] = np.round(p_cal, 4)
        latest_df["risk_category"] = [classify_risk(float(p)) for p in p_cal]

        for a in ACTIONS:
            latest_df[f"p_book_{a}"] = np.round(p_book[a], 4)

        # Uplift segmentation (strictly from T-learner, never churn alone)
        p_rem = p_book["reminder"]
        uplift_arms = np.vstack([p_book[a] - p_rem for a in ("proof_flex_slot", "discount", "advisor_call")])
        max_up = np.max(uplift_arms, axis=0)
        min_up = np.min(uplift_arms, axis=0)
        seg_res = [
            classify_uplift_segment_with_uncertainty(float(p_rem[i]), float(max_up[i]), float(min_up[i]))
            for i in range(len(latest_df))
        ]
        latest_df["segment"] = [x[0] for x in seg_res]
        latest_df["segment_threshold_margin"] = [x[1] for x in seg_res]
        latest_df["segment_borderline"] = [x[2] for x in seg_res]
        latest_df["segment_confidence"] = [x[3] for x in seg_res]

        # Join customer, vehicle, dealership, and latest completed RO from cleaned DB (read-only)
        conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
        try:
            cust_db = pd.read_sql_query(
                "SELECT customer_id, name, email, phone, home_dealership_id, tenure_start_date FROM customers",
                conn,
            )
            dealer_db = pd.read_sql_query(
                "SELECT dealership_id, name AS dealership_name, region AS dealership_region FROM dealerships",
                conn,
            )
            veh_db = pd.read_sql_query(
                "SELECT vehicle_id, make AS vehicle_make, model AS vehicle_model, year AS vehicle_year, "
                "vin AS vehicle_vin, warranty_end_date FROM vehicles",
                conn,
            )
            last_ro_db = pd.read_sql_query(
                "SELECT v.customer_id, MAX(r.event_ts) AS last_service_date "
                "FROM repair_orders r JOIN vehicles v ON v.vehicle_id = r.vehicle_id "
                "WHERE r.status = 'completed' GROUP BY v.customer_id",
                conn,
            )
            opt_db = pd.read_sql_query(
                "SELECT customer_id, MAX(opted_out) AS opted_out "
                "FROM contact_preference_events GROUP BY customer_id",
                conn,
            )
        finally:
            conn.close()

        merged = (
            latest_df.merge(cust_db, on="customer_id", how="left")
            .merge(dealer_db, on="dealership_id", how="left")
            .merge(veh_db, on="vehicle_id", how="left")
            .merge(last_ro_db, on="customer_id", how="left")
            .merge(opt_db, on="customer_id", how="left")
        )
        merged["opted_out"] = merged["opted_out"].fillna(0).astype(int)

        # Compute policy recommendation & Override-3 Net Value with consent & daily advisor capacity
        rec_actions: List[str] = []
        rec_nvs: List[float] = []
        advisor_used: Dict[tuple, int] = {}

        # Sort indices by potential advisor_call NV descending for fair capacity allocation
        n_rows = len(merged)
        sms_arr = merged["sms_consent"].fillna(0).to_numpy() == 1
        email_arr = merged["email_consent"].fillna(0).to_numpy() == 1
        call_arr = merged["call_consent"].fillna(0).to_numpy() == 1
        opt_arr = merged["opted_out"].to_numpy() == 1

        # Precompute actions cleanly
        tmp_actions = [""] * n_rows
        tmp_nvs = [0.0] * n_rows
        order_idx = np.argsort(-(merged["p_book_advisor_call"].to_numpy() - merged["p_book_reminder"].to_numpy()))

        for idx in order_idx:
            row_d = merged.iloc[idx]
            d_key = (int(row_d["dealership_id"]), str(row_d["observation_date"]))
            rem_slots = max(0, ADVISOR_DAILY_CAPACITY - advisor_used.get(d_key, 0))
            p_b_map = {a: float(row_d[f"p_book_{a}"]) for a in ACTIONS}
            chosen, comps = evaluate_customer_actions(
                p_b_map,
                bool(sms_arr[idx]),
                bool(email_arr[idx]),
                bool(call_arr[idx]),
                bool(opt_arr[idx]),
                is_sleeping_dog=(str(row_d["segment"]) == "Sleeping Dogs"),
                attend_rate=DEFAULT_ATTEND_RATE,
                service_margin=DEFAULT_SERVICE_MARGIN,
                advisor_slots_remaining=rem_slots,
            )
            if chosen == "advisor_call":
                advisor_used[d_key] = advisor_used.get(d_key, 0) + 1
            nv_val = 0.0
            for c in comps:
                if c["action"] == chosen:
                    nv_val = c["expected_net_incremental_value"]
                    break
            tmp_actions[idx] = chosen
            tmp_nvs[idx] = nv_val

        merged["recommended_action"] = tmp_actions
        merged["estimated_incremental_net_value"] = np.round(tmp_nvs, 2)

        self.df = merged
        self.by_cid = {int(cid): idx for idx, cid in enumerate(merged["customer_id"].to_numpy())}
        self.is_loaded = True
        logger.info("V2 customer intelligence index ready: %d customers scored.", len(self.df))


@lru_cache(maxsize=1)
def get_customer_store() -> CustomerIndexStore:
    store = CustomerIndexStore()
    store.build()
    return store


def list_customers(
    *,
    search: Optional[str] = None,
    risk_category: Optional[str] = None,
    dealership_id: Optional[int] = None,
    segment: Optional[str] = None,
    service_category: Optional[str] = None,
    recommended_action: Optional[str] = None,
    sort_by: str = "churn_prob",
    sort_dir: str = "desc",
    page: int = 1,
    page_size: int = 20,
) -> Dict[str, Any]:
    store = get_customer_store()
    df = store.df

    mask = np.ones(len(df), dtype=bool)
    if search:
        q = search.strip().lower()
        if q.isdigit():
            mask &= (df["customer_id"].astype(str).str.contains(q, regex=False)) | (
                df["name"].fillna("").str.lower().str.contains(q, regex=False)
            )
        else:
            mask &= (
                df["name"].fillna("").str.lower().str.contains(q, regex=False)
                | df["vehicle_make"].fillna("").str.lower().str.contains(q, regex=False)
                | df["vehicle_model"].fillna("").str.lower().str.contains(q, regex=False)
            )
    if risk_category and risk_category.lower() != "all":
        mask &= df["risk_category"].str.lower() == risk_category.strip().lower()
    if dealership_id is not None:
        mask &= df["dealership_id"] == dealership_id
    if segment and segment.lower() != "all":
        mask &= df["segment"].str.lower() == segment.strip().lower()
    if recommended_action and recommended_action.lower() != "all":
        mask &= df["recommended_action"].str.lower() == recommended_action.strip().lower()
    if service_category and service_category.lower() != "all":
        gap_col = f"cat_gap_{service_category.strip().lower()}"
        if gap_col in df.columns:
            mask &= df[gap_col] == 1

    sub = df.loc[mask]
    sort_col_map = {
        "churn_prob": "churn_prob",
        "customer_id": "customer_id",
        "name": "name",
        "net_value": "estimated_incremental_net_value",
        "due_date": "due_date",
        "wallet_gap_count": "due_categories_count",
    }
    col = sort_col_map.get(sort_by, "churn_prob")
    ascending = sort_dir.lower() == "asc"
    sub = sub.sort_values(col, ascending=ascending, kind="mergesort")

    total = int(len(sub))
    start = (page - 1) * page_size
    page_df = sub.iloc[start : start + page_size]

    items: List[Dict[str, Any]] = []
    for _, r in page_df.iterrows():
        items.append({
            "customer_id": int(r["customer_id"]),
            "name": str(r["name"] or f"Customer #{int(r['customer_id'])}"),
            "dealership_id": int(r["dealership_id"]),
            "dealership_name": str(r["dealership_name"] or f"Dealership {int(r['dealership_id'])}"),
            "vehicle_make": None if pd.isna(r["vehicle_make"]) else str(r["vehicle_make"]),
            "vehicle_model": None if pd.isna(r["vehicle_model"]) else str(r["vehicle_model"]),
            "vehicle_year": None if pd.isna(r["vehicle_year"]) else int(r["vehicle_year"]),
            "last_service_date": None if pd.isna(r["last_service_date"]) else str(r["last_service_date"])[:10],
            "next_due_date": None if pd.isna(r["due_date"]) else str(r["due_date"])[:10],
            "churn_probability": float(r["churn_prob"]),
            "risk_category": str(r["risk_category"]),
            "segment": str(r["segment"]),
            "recommended_action": str(r["recommended_action"]),
            "estimated_incremental_net_value": float(r["estimated_incremental_net_value"]),
            "wallet_gap_count": int(r["due_categories_count"]),
        })

    return {"total": total, "page": page, "page_size": page_size, "items": items}


def get_customer_detail(customer_id: int, db: Session) -> Optional[Dict[str, Any]]:
    store = get_customer_store()
    idx = store.by_cid.get(int(customer_id))
    if idx is None:
        return None
    r = store.df.iloc[idx]
    bundle = load_model_bundle()
    cb_info = bundle["churn_bundle"]["catboost"]

    top_factors = compute_customer_shap_factors(
        cb_info["wrapper"],
        store.df.iloc[[idx]],
        cb_info["feature_importance"],
        store.feature_means,
        store.feature_stds,
        top_k=6,
    )

    sms_c = bool((r.get("sms_consent") or 0) == 1)
    email_c = bool((r.get("email_consent") or 0) == 1)
    call_c = bool((r.get("call_consent") or 0) == 1)
    opted_out = bool((r.get("opted_out") or 0) == 1)
    pref_map = {0: "none", 1: "sms", 2: "email", 3: "call"}
    pref_ch = pref_map.get(int(r.get("preferred_channel_encoded", 0) or 0), "none")

    p_b_map = {a: float(r[f"p_book_{a}"]) for a in ACTIONS}
    _, comps = evaluate_customer_actions(
        p_b_map, sms_c, email_c, call_c, opted_out,
        is_sleeping_dog=(str(r["segment"]) == "Sleeping Dogs"),
        attend_rate=DEFAULT_ATTEND_RATE,
        service_margin=DEFAULT_SERVICE_MARGIN,
    )
    chosen_act = str(r["recommended_action"])
    chosen_comp = next((c for c in comps if c["action"] == chosen_act), comps[0])
    exp_contrib = round(
        chosen_comp["p_book_action"] * DEFAULT_ATTEND_RATE * (DEFAULT_SERVICE_MARGIN - chosen_comp["discount_cost"]),
        2,
    )

    # Fetch real DB service history, declined jobs, and service_category_state_view
    vid = int(r["vehicle_id"])
    ro_rows = db.execute(
        text(
            "SELECT r.ro_id, r.event_ts, r.status, r.odometer, p.total_paid, r.is_repeat_repair, a.name AS advisor_name "
            "FROM repair_orders r "
            "LEFT JOIN payments_invoices p ON p.ro_id = r.ro_id "
            "LEFT JOIN service_advisors a ON a.advisor_id = r.advisor_id "
            "WHERE r.vehicle_id = :vid ORDER BY r.event_ts DESC LIMIT 20"
        ),
        {"vid": vid},
    ).mappings().all()

    service_history = [
        {
            "ro_id": int(row["ro_id"]),
            "event_ts": str(row["event_ts"])[:10],
            "status": str(row["status"]),
            "odometer": None if row["odometer"] is None else float(row["odometer"]),
            "final_total": None if row["total_paid"] is None else round(float(row["total_paid"]), 2),
            "is_repeat_repair": bool(row["is_repeat_repair"]),
            "advisor_name": row["advisor_name"],
        }
        for row in ro_rows
    ]

    declined_rows = db.execute(
        text(
            "SELECT sl.ro_id, sl.category, sl.description, sl.quoted_price "
            "FROM service_lines sl JOIN repair_orders r ON r.ro_id = sl.ro_id "
            "WHERE r.vehicle_id = :vid AND sl.status = 'declined' "
            "ORDER BY r.event_ts DESC LIMIT 20"
        ),
        {"vid": vid},
    ).mappings().all()
    declined_jobs = [
        {
            "ro_id": int(row["ro_id"]),
            "category": str(row["category"]),
            "description": str(row["description"] or CATEGORY_LABELS.get(str(row["category"]), str(row["category"]))),
            "quoted_price": round(float(row["quoted_price"] or 0.0), 2),
        }
        for row in declined_rows
    ]

    cat_rows = db.execute(
        text(
            "SELECT category, last_completed_ts, completed_count, declined_count "
            "FROM service_category_state_view WHERE vehicle_id = :vid"
        ),
        {"vid": vid},
    ).mappings().all()
    cat_map = {str(row["category"]): dict(row) for row in cat_rows}

    veh_age = None if pd.isna(r.get("vehicle_age")) else float(r["vehicle_age"])
    odo = None if pd.isna(r.get("odometer_imputed")) else float(r["odometer_imputed"])
    obs_dt = pd.to_datetime(r.get("observation_date"))

    wallet_gaps: List[Dict[str, Any]] = []
    for cat in SERVICE_CATEGORIES:
        info = cat_map.get(cat, {})
        comp_cnt = int(info.get("completed_count") or 0)
        decl_cnt = int(info.get("declined_count") or 0)
        last_ts = info.get("last_completed_ts")
        mile_thresh, month_thresh = CATEGORY_DUE_INTERVALS[cat]

        within_interval = False
        if comp_cnt > 0 and last_ts is not None:
            days_since_cat = (obs_dt - pd.to_datetime(last_ts)).days
            within_interval = days_since_cat <= int(round(month_thresh * 30.4375))

        is_due = False
        if veh_age is not None and (veh_age * 12.0) >= month_thresh:
            is_due = True
        if mile_thresh is not None and odo is not None and odo >= mile_thresh:
            is_due = True

        if within_interval:
            state = "Completed with dealership"
            conf_label = "Observed"
        elif decl_cnt > 0:
            state = "Declined"
            conf_label = "Observed"
        elif veh_age is None and odo is None:
            state = "Unknown"
            conf_label = "N/A"
        elif is_due:
            state = "Potentially serviced elsewhere"
            conf_label = "Low"
        else:
            state = "Never offered"
            conf_label = "N/A"

        wallet_gaps.append({
            "category": cat,
            "label": CATEGORY_LABELS.get(cat, cat),
            "state": state,
            "confidence_label": conf_label,
            "last_completed_ts": None if last_ts is None else str(last_ts)[:10],
            "completed_count": comp_cnt,
            "declined_count": decl_cnt,
        })

    return {
        "customer_id": int(r["customer_id"]),
        "name": str(r["name"] or f"Customer #{int(r['customer_id'])}"),
        "email": None if pd.isna(r["email"]) else str(r["email"]),
        "phone": None if pd.isna(r["phone"]) else str(r["phone"]),
        "dealership_id": int(r["dealership_id"]),
        "dealership_name": str(r["dealership_name"] or f"Dealership {int(r['dealership_id'])}"),
        "dealership_region": str(r["dealership_region"] or "Unknown"),
        "tenure_start_date": None if pd.isna(r["tenure_start_date"]) else str(r["tenure_start_date"])[:10],
        "vehicle": {
            "vehicle_id": vid,
            "make": None if pd.isna(r["vehicle_make"]) else str(r["vehicle_make"]),
            "model": None if pd.isna(r["vehicle_model"]) else str(r["vehicle_model"]),
            "year": None if pd.isna(r["vehicle_year"]) else int(r["vehicle_year"]),
            "vin": None if pd.isna(r["vehicle_vin"]) else str(r["vehicle_vin"]),
            "warranty_end_date": None if pd.isna(r["warranty_end_date"]) else str(r["warranty_end_date"])[:10],
            "warranty_active": bool(int(r.get("warranty_active_flag", 0) or 0) == 1),
            "odometer_imputed": None if odo is None else round(odo, 0),
        },
        "last_service_date": None if pd.isna(r["last_service_date"]) else str(r["last_service_date"])[:10],
        "next_due_date": None if pd.isna(r["due_date"]) else str(r["due_date"])[:10],
        "observation_date": None if pd.isna(r["observation_date"]) else str(r["observation_date"])[:10],
        "churn_probability": float(r["churn_prob"]),
        "churn_raw_probability": float(r["churn_raw_prob"]),
        "churn_calibrator": str(cb_info["best_calibrator"]),
        "risk_category": str(r["risk_category"]),
        "segment": str(r["segment"]),
        "segment_note": "Simulation-based T-learner uplift segmentation (not churn alone).",
        "segment_borderline": bool(r.get("segment_borderline", False)),
        "segment_confidence": str(r.get("segment_confidence", "Clear margin from threshold")),
        "segment_threshold_margin": float(r.get("segment_threshold_margin", 0.0)),
        "top_risk_factors": top_factors,
        "consent": {
            "sms_consent": sms_c,
            "email_consent": email_c,
            "call_consent": call_c,
            "preferred_channel": pref_ch,
            "opted_out": opted_out,
        },
        "recommendation": {
            "recommended_action": chosen_act,
            "display_action": ACTION_DISPLAY_NAMES.get(chosen_act, chosen_act),
            "eligible": bool(chosen_comp["eligible"]) if chosen_act != "none" else False,
            "eligibility_reason": (
                ("Blocked: customer opted out of all outreach" if opted_out else "Suppressed: predicted Sleeping Dog (all contact suppressed)")
                if chosen_act == "none"
                else str(chosen_comp["eligibility_reason"])
            ),
            "p_book_action": float(chosen_comp["p_book_action"]),
            "p_book_reminder": float(chosen_comp["p_book_reminder"]),
            "expected_attendance_rate": DEFAULT_ATTEND_RATE,
            "estimated_incremental_completions": float(chosen_comp["incremental_completions"]),
            "expected_contribution": exp_contrib,
            "contact_cost": float(chosen_comp["contact_cost"]),
            "discount_cost": float(chosen_comp["discount_cost"]),
            "estimated_incremental_net_value": float(r["estimated_incremental_net_value"]),
            "simulated_label": "Simulated estimate (synthetic V2 policy model)",
        },
        "action_comparisons": comps,
        "service_history": service_history,
        "declined_jobs": declined_jobs,
        "wallet_gaps": wallet_gaps,
    }
