"""Model-serving and policy-inference service for ServicePulse AI V2.

Loads the approved Phase 5 churn bundle (`churn_bundle_seed42.joblib`) and
Phase 7 5-arm T-Learner (`t_learner_seed42.joblib`) once per process.
Never fits models during API requests and never accesses ground-truth files.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from v2.backend.config import (
    CHURN_BUNDLE_PATH,
    DEFAULT_ATTEND_RATE,
    DEFAULT_SERVICE_MARGIN,
    FEATURE_DICT_PATH,
    TLEARNER_PATH,
)
from v2.config import ACTIONS, FIXED_DISCOUNT_AMOUNT
from v2.evaluation.uplift_metrics import ACTION_COSTS, compute_net_value

logger = logging.getLogger(__name__)

ACTION_DISPLAY_NAMES: Dict[str, str] = {
    "none": "No Action",
    "reminder": "Reminder Only",
    "proof_flex_slot": "Proof + Flexible Slot",
    "discount": "Discount ($25)",
    "advisor_call": "Advisor Call",
}

FEATURE_LABELS: Dict[str, str] = {
    "warranty_active_flag": "Active Warranty Status",
    "days_to_warranty_expiry": "Days to Warranty Expiry",
    "vehicle_age": "Vehicle Age (Years)",
    "days_since_last_service": "Days Since Last Service",
    "mean_service_interval": "Mean Service Interval (Days)",
    "service_frequency_12m": "Services in Past 12 Months",
    "tenure_days_at_obs": "Customer Tenure (Days)",
    "due_month_sin": "Seasonal Due Month (Sin)",
    "due_month_cos": "Seasonal Due Month (Cos)",
    "reminders_sent_count": "Prior Reminders Sent",
    "reminder_open_rate": "Reminder Open Rate",
    "reminder_booking_conversion": "Reminder Booking Conversion",
    "mean_response_delay_days": "Mean Response Delay (Days)",
    "preferred_channel_encoded": "Preferred Contact Channel",
    "dealership_avg_delay_14d": "Dealership 14d Avg Bay Delay",
    "ro_delay_rate": "Customer RO Delay Rate",
    "advisor_workload_14d": "Advisor 14d Workload",
    "odometer_imputed": "Odometer Reading (km)",
    "km_per_day_rate": "Estimated km/Day",
    "avg_invoice_value": "Average Invoice Value ($)",
    "total_historical_spend": "Total Historical Spend ($)",
    "price_sensitivity_proxy": "Line-Item Decline Rate",
    "declined_job_value_total": "Declined Job Value ($)",
    "completed_line_price_surprise_rate": "Price Surprise Rate",
    "discount_dependency_rate": "Discount Dependency Rate",
    "cancellation_rate": "Appointment Cancellation Rate",
    "historical_no_show_rate": "Historical No-Show Rate",
    "mean_csat_score": "Mean CSAT Score",
    "complaint_rate": "Complaint Rate",
    "due_categories_count": "Due Service Categories",
    "dealership_utilization_14d": "Dealership 14d Utilization",
    "advisor_continuity_rate": "Advisor Continuity Rate",
    "repeat_repair_rate": "Repeat Repair Rate",
}

# Direction heuristic: +1 means higher feature value increases skip risk; -1 means reduces risk
RISK_DIRECTION_SIGN: Dict[str, int] = {
    "days_since_last_service": 1,
    "warranty_active_flag": -1,
    "days_to_warranty_expiry": -1,
    "vehicle_age": 1,
    "reminder_open_rate": -1,
    "reminder_booking_conversion": -1,
    "mean_response_delay_days": 1,
    "ro_delay_rate": 1,
    "dealership_avg_delay_14d": 1,
    "price_sensitivity_proxy": 1,
    "completed_line_price_surprise_rate": 1,
    "cancellation_rate": 1,
    "historical_no_show_rate": 1,
    "complaint_rate": 1,
    "mean_csat_score": -1,
    "service_frequency_12m": -1,
    "advisor_continuity_rate": -1,
    "repeat_repair_rate": 1,
    "due_categories_count": 1,
    "discount_dependency_rate": 1,
    "declined_job_value_total": 1,
}


@lru_cache(maxsize=1)
def load_feature_spec() -> List[Dict[str, str]]:
    return json.loads(FEATURE_DICT_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_expected_feature_names() -> List[str]:
    return [f["name"] for f in load_feature_spec()]


@lru_cache(maxsize=1)
def load_model_bundle() -> Dict[str, Any]:
    """Load approved V2 churn bundle and 5-arm T-learner once per process."""
    logger.info("Loading V2 churn bundle and T-learner artifacts...")
    churn_bundle = joblib.load(CHURN_BUNDLE_PATH)
    t_learner = joblib.load(TLEARNER_PATH)
    expected = get_expected_feature_names()
    cb_feats = list(churn_bundle["catboost"]["wrapper"].feature_names)
    if cb_feats != expected:
        raise RuntimeError(f"Churn bundle feature mismatch: expected {len(expected)}, got {len(cb_feats)}")
    if list(t_learner.feature_names) != expected:
        raise RuntimeError("T-learner feature mismatch against feature_dictionary.json")
    return {
        "churn_bundle": churn_bundle,
        "t_learner": t_learner,
        "feature_names": expected,
    }


def validate_feature_dataframe(X_df: pd.DataFrame) -> pd.DataFrame:
    """Validate required 59-feature schema and ordering."""
    expected = get_expected_feature_names()
    missing = [c for c in expected if c not in X_df.columns]
    if missing:
        raise ValueError(f"Missing required features ({len(missing)}): {missing[:5]}")
    X_out = X_df[expected].copy()
    if "dealership_id" in X_out.columns:
        if X_out["dealership_id"].isna().any():
            raise ValueError("dealership_id cannot be null")
    return X_out


def validate_feature_dict(feat_dict: Dict[str, Optional[float]]) -> pd.DataFrame:
    """Validate and convert a single-row JSON feature payload into an ordered DataFrame."""
    expected = get_expected_feature_names()
    unknown = sorted(set(feat_dict.keys()) - set(expected))
    if unknown:
        raise ValueError(f"Unknown feature keys provided: {unknown[:5]}")
    missing = [c for c in expected if c not in feat_dict]
    if missing:
        raise ValueError(f"Missing required feature keys ({len(missing)}): {missing[:5]}")
    row = {c: (np.nan if feat_dict[c] is None else float(feat_dict[c])) for c in expected}
    df = pd.DataFrame([row])[expected]
    return validate_feature_dataframe(df)


def classify_risk(prob: float) -> str:
    if prob >= 0.65:
        return "High"
    if prob >= 0.45:
        return "Medium"
    return "Low"


def classify_uplift_segment(
    p_book_reminder: float,
    max_book_uplift: float,
    min_book_uplift: float,
) -> str:
    """Classify customer into 4 canonical uplift segments using T-learner estimates (NOT churn alone)."""
    if min_book_uplift <= -0.02 and max_book_uplift <= 0.01:
        return "Sleeping Dogs"
    if max_book_uplift >= 0.04:
        return "Persuadables"
    if p_book_reminder >= 0.42:
        return "Sure Things"
    return "Lost Causes"


def classify_uplift_segment_with_uncertainty(
    p_book_reminder: float,
    max_book_uplift: float,
    min_book_uplift: float,
    borderline_tol: float = 0.015,
) -> Tuple[str, float, bool, str]:
    """Return (segment, margin_to_nearest_threshold, is_borderline, confidence_label)."""
    seg = classify_uplift_segment(p_book_reminder, max_book_uplift, min_book_uplift)
    if seg == "Sleeping Dogs":
        margin = min(abs(min_book_uplift - (-0.02)), abs(max_book_uplift - 0.01))
    elif seg == "Persuadables":
        sd_dist = max(abs(min_book_uplift - (-0.02)), abs(max_book_uplift - 0.01)) if max_book_uplift <= 0.01 else 1.0
        margin = min(abs(max_book_uplift - 0.04), sd_dist)
    elif seg == "Sure Things":
        margin = min(abs(0.04 - max_book_uplift), abs(p_book_reminder - 0.42))
    else:
        margin = min(abs(0.04 - max_book_uplift), abs(0.42 - p_book_reminder))
    is_borderline = bool(margin <= borderline_tol)
    label = "Borderline — low assignment certainty" if is_borderline else "Clear margin from threshold"
    return seg, round(float(margin), 4), is_borderline, label


def compute_customer_shap_factors(
    wrapper: Any,
    X_row_df: pd.DataFrame,
    feature_importance: Optional[List[Tuple[str, float]]] = None,
    feature_means: Optional[Dict[str, float]] = None,
    feature_stds: Optional[Dict[str, float]] = None,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Compute real per-customer SHAP values (exact CatBoost TreeSHAP / sklearn linear SHAP)."""
    expected = list(wrapper.feature_names)
    X_use = X_row_df[expected].copy()
    shap_vals: Optional[np.ndarray] = None

    if wrapper.model_name == "catboost":
        from catboost import Pool

        if "dealership_id" in expected:
            X_use["dealership_id"] = X_use["dealership_id"].astype(int)
            pool = Pool(X_use, cat_features=["dealership_id"])
        else:
            pool = Pool(X_use)
        raw_sv = wrapper.base_estimator.get_feature_importance(pool, type="ShapValues")
        shap_vals = np.asarray(raw_sv[0, :-1], dtype=float)
    elif wrapper.model_name == "logistic_regression" and wrapper.preprocessor is not None:
        X_mat = wrapper.preprocessor.transform(X_use)
        trans_names = list(wrapper.preprocessor.get_feature_names_out())
        coefs = np.asarray(wrapper.base_estimator.coef_[0], dtype=float)
        raw_contrib = coefs * np.asarray(X_mat[0], dtype=float)
        agg: Dict[str, float] = {f: 0.0 for f in expected}
        for tname, val_c in zip(trans_names, raw_contrib):
            clean = tname.replace("num__", "").replace("cat__", "")
            if clean.startswith("dealership_id_"):
                clean = "dealership_id"
            if clean in agg:
                agg[clean] += float(val_c)
        shap_vals = np.array([agg[f] for f in expected], dtype=float)
    else:
        try:
            import shap

            X_in = wrapper.preprocessor.transform(X_use) if wrapper.preprocessor is not None else X_use
            if "dealership_id" in expected and wrapper.preprocessor is None:
                X_in = X_in.copy()
                X_in["dealership_id"] = X_in["dealership_id"].astype("category")
            explainer = shap.TreeExplainer(wrapper.base_estimator)
            sv = explainer.shap_values(X_in)
            if isinstance(sv, list):
                sv = sv[1]
            arr = np.asarray(sv, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
            if wrapper.preprocessor is not None:
                trans_names = list(wrapper.preprocessor.get_feature_names_out())
                agg = {f: 0.0 for f in expected}
                for tname, val_c in zip(trans_names, arr[0]):
                    clean = tname.replace("num__", "").replace("cat__", "")
                    if clean.startswith("dealership_id_"):
                        clean = "dealership_id"
                    if clean in agg:
                        agg[clean] += float(val_c)
                shap_vals = np.array([agg[f] for f in expected], dtype=float)
            else:
                shap_vals = np.asarray(arr[0], dtype=float)
        except Exception:
            shap_vals = None

    if shap_vals is None:
        return extract_top_risk_factors(
            X_use.iloc[0],
            feature_importance or [],
            feature_means,
            feature_stds,
            top_k=top_k,
        )

    row0 = X_use.iloc[0]
    scored: List[Tuple[float, float, str, Optional[float]]] = []
    for fname, sv in zip(expected, shap_vals):
        if fname in ("due_month_sin", "due_month_cos"):
            continue
        raw_val = row0.get(fname, np.nan)
        val = None if pd.isna(raw_val) else float(raw_val)
        scored.append((abs(float(sv)), float(sv), fname, val))

    scored.sort(key=lambda x: x[0], reverse=True)
    out: List[Dict[str, Any]] = []
    for abs_sv, sv, fname, val in scored[:top_k]:
        if sv > 1e-4:
            direction = "increases_risk"
        elif sv < -1e-4:
            direction = "reduces_risk"
        else:
            direction = "neutral"
        out.append({
            "feature": fname,
            "label": FEATURE_LABELS.get(fname, fname.replace("_", " ").title()),
            "value": None if val is None else round(val, 4),
            "importance": round(float(abs_sv), 4),
            "shap_value": round(float(sv), 4),
            "direction": direction,
        })
    return out


def extract_top_risk_factors(
    row: pd.Series,
    feature_importance: List[Tuple[str, float]],
    feature_means: Optional[Dict[str, float]] = None,
    feature_stds: Optional[Dict[str, float]] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Produce customer-level risk explanations from model feature importances & standardized values."""
    # Aggregate OHE categorical prefixes back to base feature names when needed
    agg_imp: Dict[str, float] = {}
    for fname, imp in feature_importance:
        clean = fname.replace("num__", "").replace("cat__", "")
        if clean.startswith("dealership_id_"):
            clean = "dealership_id"
        agg_imp[clean] = agg_imp.get(clean, 0.0) + float(abs(imp))

    tot = sum(agg_imp.values()) or 1.0
    scored: List[Tuple[float, str, Optional[float], str]] = []
    for fname, imp in agg_imp.items():
        if fname in ("dealership_id", "due_month_sin", "due_month_cos"):
            continue
        raw_val = row.get(fname, np.nan)
        val = None if pd.isna(raw_val) else float(raw_val)
        z = 0.0
        if val is not None and feature_means and feature_stds:
            sd = feature_stds.get(fname, 1.0) or 1.0
            z = (val - feature_means.get(fname, 0.0)) / sd

        sign = RISK_DIRECTION_SIGN.get(fname, 1)
        signed_impact = sign * z
        if val is None:
            direction = "neutral"
        elif signed_impact > 0.15:
            direction = "increases_risk"
        elif signed_impact < -0.15:
            direction = "reduces_risk"
        else:
            direction = "increases_risk" if (sign > 0 and val > 0) else "neutral"

        weight = (imp / tot) * (1.0 + min(2.0, abs(z)))
        scored.append((weight, fname, val, direction))

    scored.sort(key=lambda x: x[0], reverse=True)
    out: List[Dict[str, Any]] = []
    for w, fname, val, direction in scored[:top_k]:
        out.append({
            "feature": fname,
            "label": FEATURE_LABELS.get(fname, fname.replace("_", " ").title()),
            "value": None if val is None else round(val, 4),
            "importance": round(float(w), 4),
            "direction": direction,
        })
    return out


def evaluate_customer_actions(
    p_book_by_arm: Dict[str, float],
    sms_consent: bool,
    email_consent: bool,
    call_consent: bool,
    opted_out: bool,
    *,
    is_sleeping_dog: bool = False,
    attend_rate: float = DEFAULT_ATTEND_RATE,
    service_margin: float = DEFAULT_SERVICE_MARGIN,
    discount_override: Optional[float] = None,
    advisor_slots_remaining: Optional[int] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Evaluate all interventions under V2 consent, Sleeping-Dog suppression, capacity, and Net Value rules."""
    suppress_all = opted_out or is_sleeping_dog
    has_digital = (sms_consent or email_consent) and (not suppress_all)
    has_call = call_consent and (not suppress_all)
    p_rem = float(p_book_by_arm["reminder"])

    comparisons: List[Dict[str, Any]] = []
    for action in ["reminder", "proof_flex_slot", "discount", "advisor_call"]:
        d_cost_default, c_cost = ACTION_COSTS[action]
        d_cost = float(discount_override) if (action == "discount" and discount_override is not None) else d_cost_default

        if opted_out:
            eligible = False
            reason = "Blocked: customer opted out of all outreach"
        elif is_sleeping_dog:
            eligible = False
            reason = "Suppressed: predicted Sleeping Dog (all contact suppressed)"
        elif action == "reminder":
            eligible = True
            reason = "Eligible (baseline reminder channel)"
        elif action in ("proof_flex_slot", "discount"):
            eligible = has_digital
            reason = "Eligible (SMS/Email consent active)" if eligible else "Blocked: missing digital (SMS/Email) consent"
        else:  # advisor_call
            cap_ok = advisor_slots_remaining is None or advisor_slots_remaining > 0
            eligible = has_call and cap_ok
            if not has_call:
                reason = "Blocked: missing phone call consent"
            elif not cap_ok:
                reason = "Blocked: dealership daily advisor capacity reached (20/day)"
            else:
                reason = "Eligible (Call consent active & advisor capacity available)"

        p_act = float(p_book_by_arm[action])
        inc_comp = (p_act - p_rem) * attend_rate
        nv = compute_net_value(
            p_book_action=p_act,
            p_book_reminder=p_rem,
            attend_rate=attend_rate,
            margin=service_margin,
            discount_cost=d_cost,
            extra_contact_cost=c_cost,
        )
        comparisons.append({
            "action": action,
            "display_action": ACTION_DISPLAY_NAMES[action],
            "eligible": eligible,
            "eligibility_reason": reason,
            "p_book_action": round(p_act, 4),
            "p_book_reminder": round(p_rem, 4),
            "attend_rate": round(float(attend_rate), 4),
            "incremental_completions": round(float(inc_comp), 4),
            "discount_cost": round(float(d_cost), 2),
            "contact_cost": round(float(c_cost), 2),
            "expected_net_incremental_value": round(float(nv), 2),
        })

    eligible_items = [c for c in comparisons if c["eligible"]]
    if not eligible_items:
        return "none", comparisons
    best = max(eligible_items, key=lambda c: c["expected_net_incremental_value"])
    if best["expected_net_incremental_value"] <= 0.0 and any(c["action"] == "reminder" and c["eligible"] for c in comparisons):
        return "reminder", comparisons
    return best["action"], comparisons
