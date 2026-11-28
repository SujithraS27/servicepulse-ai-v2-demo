"""Dashboard aggregation, simulator, wallet-gap, segment, and evaluation-artifact services for V2."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from v2.backend.config import ARTIFACTS_DIR, DEFAULT_ATTEND_RATE, DEFAULT_SERVICE_MARGIN
from v2.backend.schemas import SimulatorRequest
from v2.backend.services.customer_service import CATEGORY_LABELS, get_customer_store
from v2.backend.services.model_service import (
    ACTION_DISPLAY_NAMES,
    FEATURE_LABELS,
    evaluate_customer_actions,
    load_model_bundle,
)
from v2.config import ACTIONS, SERVICE_CATEGORIES


@lru_cache(maxsize=1)
def _load_eval_json(rel_path: str) -> Dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / rel_path).read_text(encoding="utf-8"))


def get_executive_overview() -> Dict[str, Any]:
    store = get_customer_store()
    df = store.df
    n_cust = int(len(df))
    high_risk = int((df["risk_category"] == "High").sum())
    avg_inv = df["avg_invoice_value"].fillna(DEFAULT_SERVICE_MARGIN).to_numpy(dtype=float)
    rev_at_risk = float(np.sum(df["churn_prob"].to_numpy(dtype=float) * avg_inv))

    pos_nv = df["estimated_incremental_net_value"].clip(lower=0.0).to_numpy(dtype=float)
    potential_rec_rev = float(np.sum(pos_nv))

    # Simulated won-back customers across positive-uplift recommendations
    p_rem = df["p_book_reminder"].to_numpy(dtype=float)
    won_back = 0.0
    for act in ["proof_flex_slot", "discount", "advisor_call"]:
        m = (df["recommended_action"] == act).to_numpy()
        if np.any(m):
            p_act = df.loc[m, f"p_book_{act}"].to_numpy(dtype=float)
            won_back += float(np.sum(np.maximum(0.0, p_act - p_rem[m]) * DEFAULT_ATTEND_RATE))

    comp_rate = float(df["attended"].mean()) if "attended" in df.columns else 0.0

    # Churn risk histogram (10 bins)
    probs = df["churn_prob"].to_numpy(dtype=float)
    hist_counts, edges = np.histogram(probs, bins=np.linspace(0.0, 1.0, 11))
    risk_hist = [
        {"bin": f"{int(edges[i]*100)}–{int(edges[i+1]*100)}%", "count": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]

    # Monthly churn trends by due_date month
    tmp = df[["due_date", "skip", "churn_prob"]].copy()
    tmp["month"] = pd.to_datetime(tmp["due_date"]).dt.to_period("M").astype(str)
    m_grp = (
        tmp.groupby("month", as_index=False)
        .agg(windows=("skip", "count"), observed_skip_rate=("skip", "mean"), predicted_risk=("churn_prob", "mean"))
        .sort_values("month")
        .tail(15)
    )
    monthly_trends = [
        {
            "month": str(r["month"]),
            "windows": int(r["windows"]),
            "observed_skip_rate": round(float(r["observed_skip_rate"]), 4),
            "predicted_risk": round(float(r["predicted_risk"]), 4),
        }
        for _, r in m_grp.iterrows()
    ]

    # Service-category leakage
    cat_leakage = []
    for cat in SERVICE_CATEGORIES:
        cnt = int((df[f"cat_gap_{cat}"] == 1).sum())
        cat_leakage.append({
            "category": cat,
            "label": CATEGORY_LABELS[cat],
            "gap_customers": cnt,
            "gap_share": round(cnt / max(1, n_cust), 4),
        })

    # Retention funnel
    has_consent = int(((df["sms_consent"] == 1) | (df["email_consent"] == 1) | (df["call_consent"] == 1)).sum())
    targeted = int((df["recommended_action"].isin(["proof_flex_slot", "discount", "advisor_call"])).sum())
    funnel = [
        {"stage": "Scored Customers", "count": n_cust},
        {"stage": "Reachable (Consent Active)", "count": has_consent},
        {"stage": "Positive-NV Targeted", "count": targeted},
        {"stage": "Sim. Incremental Won-Back", "count": int(round(won_back))},
    ]

    # Illustrative 1,000-customer funnel derived strictly from actual 25,000-customer proportions
    has_hist = int((df["days_since_last_service"].notna() & (df["service_frequency_12m"].fillna(0) > 0)).sum())
    eligible_int = int(((df["opted_out"].fillna(0) == 0) & (df["segment"] != "Sleeping Dogs") & ((df["sms_consent"] == 1) | (df["email_consent"] == 1) | (df["call_consent"] == 1))).sum())
    pos_nv_cnt = int((df["estimated_incremental_net_value"] > 0).sum())
    scaled_1000_funnel = [
        {"stage": "1,000 customers considered", "actual_count": n_cust, "scaled_per_1000": 1000},
        {"stage": "Sufficient service history", "actual_count": has_hist, "scaled_per_1000": int(round(1000 * has_hist / max(1, n_cust)))},
        {"stage": "Elevated churn risk (High)", "actual_count": high_risk, "scaled_per_1000": int(round(1000 * high_risk / max(1, n_cust)))},
        {"stage": "Eligible for intervention", "actual_count": eligible_int, "scaled_per_1000": int(round(1000 * eligible_int / max(1, n_cust)))},
        {"stage": "Positive est. net value", "actual_count": pos_nv_cnt, "scaled_per_1000": int(round(1000 * pos_nv_cnt / max(1, n_cust)))},
        {"stage": "Selected for win-back", "actual_count": targeted, "scaled_per_1000": int(round(1000 * targeted / max(1, n_cust)))},
    ]

    # Recovery by recommended action
    rec_perf = []
    for act in ACTIONS:
        sub = df[df["recommended_action"] == act]
        rec_perf.append({
            "action": act,
            "label": ACTION_DISPLAY_NAMES[act],
            "customers": int(len(sub)),
            "total_sim_net_value": round(float(sub["estimated_incremental_net_value"].sum()), 2),
            "mean_sim_net_value": round(float(sub["estimated_incremental_net_value"].mean()), 2) if len(sub) > 0 else 0.0,
        })

    # Segment distribution
    seg_counts = df["segment"].value_counts().to_dict()
    segments = [
        {"segment": s, "count": int(seg_counts.get(s, 0)), "share": round(int(seg_counts.get(s, 0)) / max(1, n_cust), 4)}
        for s in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]
    ]

    return {
        "kpis": {
            "total_customers": n_cust,
            "high_risk_customers": high_risk,
            "predicted_revenue_at_risk": round(rev_at_risk, 2),
            "potential_recoverable_revenue": round(potential_rec_rev, 2),
            "simulated_won_back_customers": round(won_back, 1),
            "service_completion_rate": round(comp_rate, 4),
        },
        "churn_risk_distribution": risk_hist,
        "monthly_churn_trends": monthly_trends,
        "service_category_leakage": cat_leakage,
        "retention_funnel": funnel,
        "scaled_1000_funnel": scaled_1000_funnel,
        "scaled_1000_label": "Illustrative Population Breakdown (Scaled from 25,000 Customers)",
        "recovery_by_action": rec_perf,
        "segment_distribution": segments,
        "simulated_disclaimer": "All recovery, won-back, and uplift figures are simulated estimates on synthetic V2 data.",
    }


def get_churn_intelligence() -> Dict[str, Any]:
    store = get_customer_store()
    df = store.df
    bundle = load_model_bundle()
    cb_info = bundle["churn_bundle"]["catboost"]
    p83 = _load_eval_json("phase8_3/phase8_3_summary.json")

    tier_counts = df["risk_category"].value_counts().to_dict()
    fi = cb_info["feature_importance"]
    tot = sum(abs(v) for _, v in fi) or 1.0
    drivers = [
        {
            "feature": f,
            "label": FEATURE_LABELS.get(f, f.replace("_", " ").title()),
            "importance": round(float(abs(v) / tot), 4),
        }
        for f, v in sorted(fi, key=lambda x: abs(x[1]), reverse=True)[:12]
    ]

    cohorts = []
    for (did, war), grp in df.groupby(["dealership_id", "warranty_active_flag"]):
        cohorts.append({
            "dealership_id": int(did),
            "dealership_name": str(grp["dealership_name"].iloc[0]),
            "warranty_status": "Active Warranty" if int(war) == 1 else "Out of Warranty",
            "customers": int(len(grp)),
            "high_risk_count": int((grp["risk_category"] == "High").sum()),
            "mean_churn_prob": round(float(grp["churn_prob"].mean()), 4),
        })

    overview = get_executive_overview()
    return {
        "note": "Churn probability measures baseline skip risk under reminder-only; it is distinct from treatment uplift.",
        "risk_tiers": [
            {"tier": t, "count": int(tier_counts.get(t, 0))}
            for t in ["High", "Medium", "Low"]
        ],
        "risk_histogram": overview["churn_risk_distribution"],
        "monthly_trends": overview["monthly_churn_trends"],
        "top_risk_drivers": drivers,
        "calibration_context": {
            "primary_model": "catboost",
            "calibrator_selected": cb_info["best_calibrator"],
            "threshold_val_f1": cb_info["threshold_val_f1"],
            "test_5seed_metrics": p83.get("controlled_22_vs_59_5seed_summary", {}).get("catboost", {}),
        },
        "high_risk_cohorts": cohorts,
    }


def get_wallet_gap_summary() -> Dict[str, Any]:
    import sqlite3
    from v2.backend.config import DB_PATH
    from v2.backend.services.customer_service import CATEGORY_DUE_INTERVALS

    store = get_customer_store()
    df = store.df
    n_cust = len(df)
    veh_ids = df["vehicle_id"].to_numpy(dtype=int)
    obs_dt = pd.to_datetime(df["observation_date"])
    veh_age = df["vehicle_age"].to_numpy(dtype=float)
    odo = df["odometer_imputed"].to_numpy(dtype=float)
    unknown_mask = np.isnan(veh_age) & np.isnan(odo)

    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        cat_view = pd.read_sql_query(
            "SELECT vehicle_id, category, last_completed_ts, completed_count, declined_count FROM service_category_state_view",
            conn,
        )
    finally:
        conn.close()

    categories: List[Dict[str, Any]] = []
    for cat in SERVICE_CATEGORIES:
        mile_thresh, month_thresh = CATEGORY_DUE_INTERVALS[cat]
        sub_v = cat_view[cat_view["category"] == cat].set_index("vehicle_id")
        last_ts = sub_v["last_completed_ts"].reindex(veh_ids).to_numpy()
        comp_cnt = sub_v["completed_count"].reindex(veh_ids).fillna(0).to_numpy(dtype=int)
        decl_cnt = sub_v["declined_count"].reindex(veh_ids).fillna(0).to_numpy(dtype=int)

        last_dt = pd.to_datetime(last_ts, errors="coerce")
        days_since = (obs_dt - last_dt).dt.days.to_numpy()
        within_interval = (comp_cnt > 0) & (~np.isnan(days_since)) & (days_since <= int(round(month_thresh * 30.4375)))

        is_due = np.zeros(n_cust, dtype=bool)
        is_due |= (~np.isnan(veh_age)) & ((veh_age * 12.0) >= month_thresh)
        if mile_thresh is not None:
            is_due |= (~np.isnan(odo)) & (odo >= mile_thresh)

        # Strictly mutually exclusive assignment summing to n_cust
        completed = within_interval
        declined = (~completed) & (decl_cnt > 0)
        unknown = (~completed) & (~declined) & unknown_mask
        pot_else = (~completed) & (~declined) & (~unknown) & is_due
        never_off = (~completed) & (~declined) & (~unknown) & (~pot_else)

        n_comp = int(completed.sum())
        n_decl = int(declined.sum())
        n_unk = int(unknown.sum())
        n_pot = int(pot_else.sum())
        n_nev = int(never_off.sum())
        assert n_comp + n_decl + n_unk + n_pot + n_nev == n_cust

        categories.append({
            "category": cat,
            "label": CATEGORY_LABELS[cat],
            "due_interval_months": month_thresh,
            "due_interval_km": mile_thresh,
            "completed_with_dealership": n_comp,
            "declined": n_decl,
            "potentially_serviced_elsewhere": n_pot,
            "never_offered": n_nev,
            "unknown": n_unk,
            "gap_rate": round((n_decl + n_pot) / max(1, n_cust), 4),
            "confidence_label": "Low" if n_pot > 0 else "N/A",
        })

    return {
        "total_customers": int(n_cust),
        "categories": categories,
        "inference_note": (
            "States are mutually exclusive and sum to total_customers using category-specific mileage/time intervals "
            "and per-category declined service lines. 'Potentially serviced elsewhere' carries Low confidence and "
            "never claims definitive proof of a competitor visit."
        ),
    }


def get_segments_summary() -> Dict[str, Any]:
    store = get_customer_store()
    df = store.df
    n_cust = max(1, len(df))

    segments = []
    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        sub = df[df["segment"] == seg]
        n_s = int(len(sub))
        if n_s == 0:
            segments.append({
                "segment": seg,
                "count": 0,
                "share": 0.0,
                "mean_churn_prob": 0.0,
                "mean_p_book_reminder": 0.0,
                "mean_best_uplift": 0.0,
                "mean_sim_net_value": 0.0,
                "top_action": "none",
            })
            continue
        p_rem = sub["p_book_reminder"].to_numpy(dtype=float)
        best_up = np.maximum.reduce([
            sub["p_book_proof_flex_slot"].to_numpy(dtype=float) - p_rem,
            sub["p_book_discount"].to_numpy(dtype=float) - p_rem,
            sub["p_book_advisor_call"].to_numpy(dtype=float) - p_rem,
        ])
        top_act = str(sub["recommended_action"].mode().iloc[0])
        b_cnt = int(sub["segment_borderline"].sum()) if "segment_borderline" in sub.columns else 0
        segments.append({
            "segment": seg,
            "count": n_s,
            "share": round(n_s / n_cust, 4),
            "borderline_count": b_cnt,
            "borderline_share": round(b_cnt / max(1, n_s), 4),
            "confidence_summary": "Borderline — low assignment certainty (within ±1.5 pp of threshold)" if b_cnt > 0 else "Clear margin",
            "mean_churn_prob": round(float(sub["churn_prob"].mean()), 4),
            "mean_p_book_reminder": round(float(sub["p_book_reminder"].mean()), 4),
            "mean_best_uplift": round(float(best_up.mean()), 4),
            "mean_sim_net_value": round(float(sub["estimated_incremental_net_value"].mean()), 2),
            "top_action": top_act,
        })

    sens_path = ARTIFACTS_DIR.parent / "backend" / "segment_sensitivity.json"
    sens = json.loads(sens_path.read_text(encoding="utf-8")) if sens_path.exists() else []

    return {
        "segments": segments,
        "threshold_sensitivity": sens,
        "methodology_note": (
            "Segments are derived from 5-arm T-learner uplift estimates (not churn probability alone). "
            "Segment membership and response estimates are simulation-based."
        ),
    }


def get_recommendations_queue(
    *,
    action: Optional[str] = None,
    page: int = 1,
    page_size: int = 15,
) -> Dict[str, Any]:
    store = get_customer_store()
    df = store.df

    action_summary = []
    for act in ACTIONS:
        sub = df[df["recommended_action"] == act]
        action_summary.append({
            "action": act,
            "display_action": ACTION_DISPLAY_NAMES[act],
            "count": int(len(sub)),
            "total_sim_net_value": round(float(sub["estimated_incremental_net_value"].sum()), 2),
        })

    sub_df = df if (not action or action == "all") else df[df["recommended_action"] == action]
    sub_df = sub_df.sort_values("estimated_incremental_net_value", ascending=False, kind="mergesort")
    total = int(len(sub_df))
    start = (page - 1) * page_size
    page_df = sub_df.iloc[start : start + page_size]

    items = []
    for _, r in page_df.iterrows():
        act = str(r["recommended_action"])
        sms_c = bool((r.get("sms_consent") or 0) == 1)
        email_c = bool((r.get("email_consent") or 0) == 1)
        call_c = bool((r.get("call_consent") or 0) == 1)
        opt_o = bool((r.get("opted_out") or 0) == 1)
        p_b_map = {a: float(r[f"p_book_{a}"]) for a in ACTIONS}
        is_sd = str(r["segment"]) == "Sleeping Dogs"
        _, comps = evaluate_customer_actions(p_b_map, sms_c, email_c, call_c, opt_o, is_sleeping_dog=is_sd)
        comp = next((c for c in comps if c["action"] == act), comps[0])
        exp_contrib = round(comp["p_book_action"] * DEFAULT_ATTEND_RATE * (DEFAULT_SERVICE_MARGIN - comp["discount_cost"]), 2) if act != "none" else round(float(r["p_book_none"]) * DEFAULT_ATTEND_RATE * DEFAULT_SERVICE_MARGIN, 2)
        items.append({
            "customer_id": int(r["customer_id"]),
            "name": str(r["name"] or f"Customer #{int(r['customer_id'])}"),
            "dealership_name": str(r["dealership_name"] or f"Dealership {int(r['dealership_id'])}"),
            "churn_probability": float(r["churn_prob"]),
            "segment": str(r["segment"]),
            "recommended_action": act,
            "display_action": ACTION_DISPLAY_NAMES[act],
            "eligible": bool(comp["eligible"]) if act != "none" else False,
            "consent_summary": ", ".join([k for k, v in [("SMS", sms_c), ("Email", email_c), ("Call", call_c)] if v]) or "None",
            "p_book_action": float(comp["p_book_action"]),
            "p_book_reminder": float(comp["p_book_reminder"]),
            "expected_attendance_rate": DEFAULT_ATTEND_RATE,
            "incremental_completions": float(comp["incremental_completions"]),
            "expected_contribution": exp_contrib,
            "contact_cost": float(comp["contact_cost"]),
            "discount_cost": float(comp["discount_cost"]),
            "estimated_incremental_net_value": float(r["estimated_incremental_net_value"]),
        })

    return {
        "action_summary": action_summary,
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": items,
        "simulated_note": "Simulated intervention effects based on V2 T-learner & Override-3 policy rules (not randomized live validation).",
    }


def run_what_if_simulation(req: SimulatorRequest) -> Optional[Dict[str, Any]]:
    store = get_customer_store()
    idx = store.by_cid.get(int(req.customer_id))
    if idx is None:
        return None
    r = store.df.iloc[idx]
    p_b_map = {a: float(r[f"p_book_{a}"]) for a in ACTIONS}
    _, comps = evaluate_customer_actions(
        p_b_map,
        bool((r.get("sms_consent") or 0) == 1),
        bool((r.get("email_consent") or 0) == 1),
        bool((r.get("call_consent") or 0) == 1),
        bool((r.get("opted_out") or 0) == 1),
        is_sleeping_dog=(str(r["segment"]) == "Sleeping Dogs"),
        attend_rate=req.attend_rate,
        service_margin=req.service_margin,
        discount_override=req.discount_cost,
    )
    selected = next(c for c in comps if c["action"] == req.action)
    return {
        "customer_id": int(r["customer_id"]),
        "customer_name": str(r["name"] or f"Customer #{int(r['customer_id'])}"),
        "selected_action": req.action,
        "selected_result": selected,
        "all_actions": comps,
        "formula": "P(book|a) * attend * (margin - discount_cost) - P(book|reminder) * attend * margin - extra_contact_cost",
        "simulated_label": "Simulated what-if estimate (booking probability is not causal uplift)",
    }


def get_experiment_analytics() -> Dict[str, Any]:
    p7 = _load_eval_json("phase7/phase7_summary.json")
    pol_df = pd.read_csv(ARTIFACTS_DIR / "phase7/policy_replay_per_seed.csv")
    qini_df = pd.read_csv(ARTIFACTS_DIR / "phase7/qini_per_seed.csv")
    pvt_df = pd.read_csv(ARTIFACTS_DIR / "phase7/pred_vs_true_per_seed.csv")

    policies = []
    v1_tiered_path = ARTIFACTS_DIR.parent / "backend" / "v1_tiered_risk_replay.json"
    v1_tiered = json.loads(v1_tiered_path.read_text(encoding="utf-8")) if v1_tiered_path.exists() else None

    for pol in ["blanket_reminder", "blanket_discount", "risk_targeted", "uplift_targeted"]:
        sub = pol_df[pol_df["policy"] == pol]
        inc_comp = float(sub["gt_inc_completed_services"].mean())
        gross_rev = float(sub["gt_gross_inc_revenue"].mean())
        disc_cost = float(sub["gt_discount_cost"].mean())
        cont_cost = float(sub["contact_cost"].mean())
        net_val = float(sub["gt_inc_net_contribution"].mean())
        tot_cost = disc_cost + cont_cost
        roi = (net_val / tot_cost) if tot_cost > 0 else 0.0
        policies.append({
            "policy": pol,
            "eligible_windows": int(sub["eligible_windows"].mean()),
            "targeted_non_reminder": round(float(sub["targeted_non_reminder"].mean()), 1),
            "incremental_completions": round(inc_comp, 2),
            "gross_incremental_revenue": round(gross_rev, 2),
            "discount_cost": round(disc_cost, 2),
            "contact_cost": round(cont_cost, 2),
            "net_contribution": round(net_val, 2),
            "roi": round(roi, 3),
        })
        if pol == "risk_targeted" and v1_tiered is not None:
            policies.append(v1_tiered)

    xl_path = ARTIFACTS_DIR.parent / "backend" / "xlearner_comparison.json"
    xl_comp = json.loads(xl_path.read_text(encoding="utf-8")) if xl_path.exists() else {}

    return {
        "simulated_label": "Simulated policy-replay results on synthetic V2 test windows (not randomized real-world validation).",
        "policies": policies,
        "qini_summary": p7.get("qini_5seed_summary", {}),
        "pred_vs_true_summary": p7.get("pred_vs_true_5seed_summary", {}),
        "qini_per_seed": qini_df.to_dict(orient="records"),
        "pred_vs_true_per_seed": pvt_df.to_dict(orient="records"),
        "seed42_qini_curves": p7.get("seed42_qini_curves", {}),
        "xlearner_comparison": xl_comp,
    }


def get_model_performance() -> Dict[str, Any]:
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

    p6 = _load_eval_json("phase6/phase6_summary.json")
    p8 = _load_eval_json("phase8/phase8_summary.json")
    p82 = _load_eval_json("phase8_2/phase8_2_summary.json")
    p83 = _load_eval_json("phase8_3/phase8_3_summary.json")
    fi_df = pd.read_csv(ARTIFACTS_DIR / "phase8_3/feature_importance_comparison.csv")
    top_fi = fi_df[(fi_df["condition"] == "59_expanded") & (fi_df["model"] == "catboost")].head(15)

    # Load precomputed seed-42 curves (or compute from Phase 8.3 NPZ if present)
    curves_json_path = ARTIFACTS_DIR.parent / "backend" / "serving_curves_seed42.json"
    npz_path = ARTIFACTS_DIR / "phase8_3/predictions/predictions_22_vs_59.npz"
    if curves_json_path.exists():
        curves = json.loads(curves_json_path.read_text(encoding="utf-8"))
    elif npz_path.exists():
        preds = np.load(npz_path)
        y_te = preds["y_test"]
        p_cal = preds["s42_catboost_59_cal"]
        p_raw = preds["s42_catboost_59_raw"]
        bundle = load_model_bundle()
        thr_cb = float(bundle["churn_bundle"]["catboost"]["threshold_val_f1"])
        tn, fp, fn, tp = confusion_matrix(y_te, (p_cal >= thr_cb).astype(int), labels=[0, 1]).ravel()
        fpr, tpr, _ = roc_curve(y_te, p_cal)
        roc_idx = np.linspace(0, len(fpr) - 1, min(40, len(fpr)), dtype=int)
        prec, rec, _ = precision_recall_curve(y_te, p_cal)
        pr_idx = np.linspace(0, len(prec) - 1, min(40, len(prec)), dtype=int)
        pt_cal, pp_cal = calibration_curve(y_te, p_cal, n_bins=10)
        pt_raw, pp_raw = calibration_curve(y_te, p_raw, n_bins=10)
        curves = {
            "seed42_confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": thr_cb},
            "seed42_roc_curve": [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in roc_idx],
            "seed42_pr_curve": [{"recall": round(float(rec[i]), 4), "precision": round(float(prec[i]), 4)} for i in pr_idx],
            "seed42_calibration_curve": [
                {
                    "bin": i + 1,
                    "pred_cal": round(float(pp_cal[i]), 4),
                    "obs_cal": round(float(pt_cal[i]), 4),
                    "pred_raw": round(float(pp_raw[i]), 4) if i < len(pp_raw) else None,
                    "obs_raw": round(float(pt_raw[i]), 4) if i < len(pt_raw) else None,
                }
                for i in range(len(pp_cal))
            ],
        }
    else:
        curves = {
            "seed42_confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0, "threshold": 0.5},
            "seed42_roc_curve": [],
            "seed42_pr_curve": [],
            "seed42_calibration_curve": [],
        }

    wb_path = ARTIFACTS_DIR.parent / "backend" / "warranty_baseline.json"
    warranty_baseline = json.loads(wb_path.read_text(encoding="utf-8")) if wb_path.exists() else {}
    rk_path = ARTIFACTS_DIR.parent / "backend" / "recall_at_k_5seed.json"
    recall_at_k = json.loads(rk_path.read_text(encoding="utf-8")) if rk_path.exists() else {}
    rank_eval_path = ARTIFACTS_DIR.parent / "backend" / "ranking_evaluation.json"
    ranking_eval = json.loads(rank_eval_path.read_text(encoding="utf-8")) if rank_eval_path.exists() else {}
    bc_path = ARTIFACTS_DIR.parent / "backend" / "business_cost_threshold.json"
    business_cost = json.loads(bc_path.read_text(encoding="utf-8")) if bc_path.exists() else {}
    five_seed = json.loads(json.dumps(p83.get("controlled_22_vs_59_5seed_summary", {})))
    for m_name, rk_vals in recall_at_k.items():
        if m_name in five_seed:
            five_seed[m_name]["recall_at_10"] = rk_vals["recall_at_10"]
            five_seed[m_name]["recall_at_20"] = rk_vals["recall_at_20"]
    maj = p6.get("baselines_test", {}).get("majority_always_skip", {})
    majority_baseline = {
        "pr_auc": maj.get("pr_auc", 0.6979),
        "roc_auc": maj.get("roc_auc", 0.5),
        "accuracy": maj.get("accuracy", 0.6979),
        "precision": maj.get("accuracy", 0.6979),
        "recall": 1.0,
        "specificity": 0.0,
        "f1": maj.get("f1", 0.8221),
    }

    return {
        "evaluation_note": (
            "All metrics shown are 5-seed Test split evaluations (never training metrics); "
            "calibration uses dedicated calibration split and thresholding uses validation split. "
            "Corrected Common-22 and Controlled 22-vs-59 comparisons show CatBoost V2 ties V1 in ranking."
        ),
        "five_seed_models_59": five_seed,
        "baselines_test": p6.get("baselines_test", {}),
        "majority_baseline": majority_baseline,
        "warranty_baseline": warranty_baseline,
        **curves,
        "v1_vs_v2_expanded59_ci": p8.get("paired_ci95_expanded_5seed", {}),
        "v1_vs_v2_common22_corrected_ci": p82.get("reconstructed_lateness_paired_ci95_5seed", {}),
        "controlled_22_vs_59_ci": p83.get("controlled_22_vs_59_paired_ci95_5seed", {}),
        "family_ablation_5seed": p83.get("family_ablation_5seed_summary", {}),
        "top_feature_importance": top_fi.to_dict(orient="records"),
        "ranking_evaluation": ranking_eval,
        "business_cost_threshold": business_cost,
    }


SAMPLE_MESSY_CSV = """ro_id,customer_id,event_ts,recorded_ts,category,odometer,quoted_price,final_price
101,1001,2025-05-10 09:30:00,2025-05-10 09:35:00,Oil Change,42500,85.00,85.00
101,1001,2025-05-10 09:30:00,2025-05-10 09:35:00,Oil Change,42500,85.00,85.00
102,1002,05/12/2025 14:15,2025-05-12 10:00:00,brake pad svc,,310.00,325.00
103,1003,2025-05-14 11:00:00,2025-05-14 11:10:00,A/C,-500,190.00,245.00
104,1004,not-a-date,2025-05-15 08:00:00,tyres,61200,420.00,420.00
105,,2025-05-16 10:00:00,2025-05-16 10:05:00,12v battery,55100,210.00,210.00
106,1005,18-May-25 16:45,2025-05-18 17:00:00,cooling_belts,78300,165.00,165.00
107,1006,2025-05-19 08:20:00,2025-05-19 08:25:00,unknown_cat,33000,999999.00,999999.00
"""


def get_sample_messy_csv() -> str:
    return SAMPLE_MESSY_CSV


def replay_messy_csv(csv_text: str) -> Dict[str, Any]:
    """Run deterministic V2 data-quality validation & cleaning on a small uploaded CSV (demo-only; never touches prod DB)."""
    import io
    from v2.data_quality.cleaner import _SYNONYM_TO_CANONICAL, _parse_timestamps_multi

    required_cols = ["ro_id", "customer_id", "event_ts", "recorded_ts", "category", "odometer", "quoted_price", "final_price"]
    try:
        df_raw = pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    missing_cols = [c for c in required_cols if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Missing required CSV columns: {missing_cols}")

    original_records = df_raw.fillna("NULL").to_dict(orient="records")
    ev_dt, ev_bad = _parse_timestamps_multi(df_raw["event_ts"])
    rec_dt, rec_bad = _parse_timestamps_multi(df_raw["recorded_ts"])

    seen_ro = set()
    cleaned_records: List[Dict[str, Any]] = []
    quarantined_records: List[Dict[str, Any]] = []
    warnings: List[str] = []
    missing_handled = 0
    duplicates_dropped = 0
    timestamps_clamped = 0
    categories_normalized = 0

    for idx, row in df_raw.iterrows():
        ro_val = row.get("ro_id")
        cid_val = row.get("customer_id")
        if pd.isna(ro_val) or pd.isna(cid_val):
            reason = "Missing required identifier (ro_id or customer_id)"
            quarantined_records.append({"row": int(idx) + 1, "ro_id": None if pd.isna(ro_val) else str(ro_val), "reason": reason})
            warnings.append(f"Row {int(idx)+1}: quarantined — {reason}")
            continue

        ro_key = str(ro_val).strip()
        if ro_key in seen_ro:
            duplicates_dropped += 1
            reason = f"Duplicate ro_id={ro_key}"
            quarantined_records.append({"row": int(idx) + 1, "ro_id": ro_key, "reason": reason})
            warnings.append(f"Row {int(idx)+1}: quarantined — {reason}")
            continue
        seen_ro.add(ro_key)

        if bool(ev_bad.iloc[idx]) or bool(rec_bad.iloc[idx]) or pd.isna(ev_dt.iloc[idx]) or pd.isna(rec_dt.iloc[idx]):
            reason = "Unparseable event_ts or recorded_ts"
            quarantined_records.append({"row": int(idx) + 1, "ro_id": ro_key, "reason": reason})
            warnings.append(f"Row {int(idx)+1}: quarantined — {reason}")
            continue

        ev_ts = ev_dt.iloc[idx]
        rec_ts = rec_dt.iloc[idx]
        ts_note = "OK"
        if rec_ts < ev_ts:
            rec_ts = ev_ts
            timestamps_clamped += 1
            ts_note = "Clamped recorded_ts < event_ts"
            warnings.append(f"Row {int(idx)+1} (ro_id={ro_key}): recorded_ts preceded event_ts; clamped to event_ts.")

        raw_cat = str(row.get("category", "")).strip().lower()
        norm_cat = _SYNONYM_TO_CANONICAL.get(raw_cat)
        if norm_cat is None:
            norm_cat = "unmapped"
            warnings.append(f"Row {int(idx)+1} (ro_id={ro_key}): unrecognized category '{row.get('category')}' flagged as 'unmapped'.")
        elif norm_cat != raw_cat:
            categories_normalized += 1

        odo_raw = pd.to_numeric(row.get("odometer"), errors="coerce")
        if pd.isna(odo_raw) or float(odo_raw) < 0 or float(odo_raw) > 500_000:
            odo_clean = None
            missing_handled += 1
            odo_note = "Missing/erroneous odometer set to NULL (no future leakage)"
            warnings.append(f"Row {int(idx)+1} (ro_id={ro_key}): {odo_note}.")
        else:
            odo_clean = round(float(odo_raw), 1)
            odo_note = "Valid"

        fp = float(pd.to_numeric(row.get("final_price"), errors="coerce") or 0.0)
        if fp > 25_000:
            warnings.append(f"Row {int(idx)+1} (ro_id={ro_key}): high invoice outlier (${fp:,.2f}) flagged for review.")

        cleaned_records.append({
            "ro_id": ro_key,
            "customer_id": int(float(cid_val)),
            "event_ts": ev_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "recorded_ts": rec_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "category": norm_cat,
            "odometer": odo_clean,
            "quoted_price": round(float(pd.to_numeric(row.get("quoted_price"), errors="coerce") or 0.0), 2),
            "final_price": round(fp, 2),
            "cleaning_notes": f"ts={ts_note}; odo={odo_note}",
        })

    return {
        "demo_disclaimer": "Sandbox data-quality demonstration only — never writes to production DB or retrains production models.",
        "summary": {
            "rows_submitted": int(len(df_raw)),
            "rows_cleaned": int(len(cleaned_records)),
            "rows_quarantined": int(len(quarantined_records)),
            "duplicates_dropped": duplicates_dropped,
            "timestamps_clamped": timestamps_clamped,
            "categories_normalized": categories_normalized,
            "missing_or_erroneous_odometer_handled": missing_handled,
        },
        "original_records": original_records,
        "cleaned_records": cleaned_records,
        "quarantined_records": quarantined_records,
        "warnings": warnings,
    }
