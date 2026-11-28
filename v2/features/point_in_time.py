"""Six-family point-in-time feature pipeline for ServicePulse AI V2.

Reads exclusively from the Phase 3.1 cleaned database (`servicepulse_v2_clean.db`)
in read-only mode, enforces `event_ts < observation_date AND recorded_ts < observation_date`
across all historical tables, excludes direct identifiers and future/ground-truth fields
from the predictor matrix `X`, and writes reproducible feature & metadata artifacts.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sqlite3
import time as time_mod
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from v2.config import (
    DEFAULT_SEED,
    MATURE_DUE_CUTOFF,
    PROCESSED_DB_DIR,
    SERVICE_CATEGORIES,
    SPLIT_RANGES,
    V2_ROOT,
)

DEFAULT_CLEAN_DB_PATH = PROCESSED_DB_DIR / "servicepulse_v2_clean.db"
FEATURES_ARTIFACT_DIR = V2_ROOT / "artifacts" / "features"
DEFAULT_FEATURES_PATH = FEATURES_ARTIFACT_DIR / "features_v2.csv.gz"
DEFAULT_FEATURE_DICT_PATH = FEATURES_ARTIFACT_DIR / "feature_dictionary.json"
DEFAULT_FEATURE_META_PATH = FEATURES_ARTIFACT_DIR / "feature_meta.json"

# Direct identifiers & evaluation-only columns strictly banned from predictor matrix X
BANNED_FEATURE_COLS = {
    "tw_id",
    "customer_id",
    "vehicle_id",
    "ro_id",
    "appt_id",
    "advisor_id",
    "invoice_id",
    "reminder_id",
    "due_date",
    "observation_date",
    "split",
    "cold_start_split",
    "assigned_action",
    "assignment_prob",
    "action_exposure_ts",
    "booked",
    "booking_ts",
    "attended",
    "completion_ts",
    "skip",
    "is_mature",
}

FEATURE_SPEC: List[Dict[str, str]] = [
    # Family 1: Customer Behaviour (9)
    {"name": "days_since_last_service", "family": "customer_behaviour", "dtype": "float64", "sources": "repair_orders", "definition": "Days from most recent completed RO event_ts (< obs & recorded_ts < obs) to observation_date."},
    {"name": "service_frequency_12m", "family": "customer_behaviour", "dtype": "int64", "sources": "repair_orders", "definition": "Count of completed ROs in [observation_date - 365d, observation_date) with recorded_ts < obs."},
    {"name": "mean_service_interval", "family": "customer_behaviour", "dtype": "float64", "sources": "repair_orders", "definition": "Mean days between consecutive completed ROs < observation_date."},
    {"name": "std_service_interval", "family": "customer_behaviour", "dtype": "float64", "sources": "repair_orders", "definition": "Std dev of days between consecutive completed ROs < observation_date."},
    {"name": "tenure_days_at_obs", "family": "customer_behaviour", "dtype": "float64", "sources": "customers", "definition": "Days from tenure_start_date to observation_date (if recorded_ts < obs)."},
    {"name": "repeat_visit_rate", "family": "customer_behaviour", "dtype": "float64", "sources": "repair_orders", "definition": "Fraction of completed ROs occurring within 210 days of a prior completed RO < obs."},
    {"name": "historical_no_show_rate", "family": "customer_behaviour", "dtype": "float64", "sources": "appointments", "definition": "Fraction of prior appointments (< obs) with status == 'no_show'."},
    {"name": "cancellation_rate", "family": "customer_behaviour", "dtype": "float64", "sources": "appointments", "definition": "Fraction of prior appointments (< obs) with status == 'cancelled'."},
    {"name": "missed_then_returned_count", "family": "customer_behaviour", "dtype": "int64", "sources": "cancellations_no_shows, repair_orders", "definition": "Count of prior cancellations/no-shows followed by a completed RO before observation_date."},
    # Family 2: Financial Behaviour (12)
    {"name": "avg_invoice_value", "family": "financial_behaviour", "dtype": "float64", "sources": "payments_invoices", "definition": "Mean total_paid across valid non-erroneous invoices < observation_date."},
    {"name": "total_historical_spend", "family": "financial_behaviour", "dtype": "float64", "sources": "payments_invoices", "definition": "Total total_paid across valid non-erroneous invoices < observation_date."},
    {"name": "discount_dependency_rate", "family": "financial_behaviour", "dtype": "float64", "sources": "payments_invoices", "definition": "Fraction of valid invoices < observation_date with discount_amount > 0."},
    {"name": "price_sensitivity_proxy", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Fraction of prior service lines (< obs) that were declined."},
    {"name": "declined_job_value_total", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Sum of quoted_price for declined service lines < observation_date."},
    {"name": "invoice_cv", "family": "financial_behaviour", "dtype": "float64", "sources": "payments_invoices", "definition": "Coefficient of variation (std/mean) of valid invoice total_paid < observation_date."},
    {"name": "spend_share_oil_filters", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Share of completed service-line spend in oil_filters < observation_date."},
    {"name": "spend_share_brakes", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Share of completed service-line spend in brakes < observation_date."},
    {"name": "spend_share_tyres", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Share of completed service-line spend in tyres < observation_date."},
    {"name": "spend_share_battery", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Share of completed service-line spend in battery < observation_date."},
    {"name": "spend_share_ac_service", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Share of completed service-line spend in ac_service < observation_date."},
    {"name": "spend_share_belts_hoses", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Share of completed service-line spend in belts_hoses < observation_date."},
    {"name": "completed_line_price_surprise_rate", "family": "financial_behaviour", "dtype": "float64", "sources": "service_lines, repair_orders", "definition": "Fraction of completed service lines (< obs) where final_price > 1.15 * quoted_price."},
    # Family 3: Vehicle Behaviour (12)
    {"name": "vehicle_age", "family": "vehicle_behaviour", "dtype": "float64", "sources": "vehicles", "definition": "Vehicle age in years at observation_date (if created_ts < obs)."},
    {"name": "odometer_imputed", "family": "vehicle_behaviour", "dtype": "float64", "sources": "repair_orders", "definition": "Most recent valid/causally-imputed odometer from ROs < observation_date."},
    {"name": "km_per_day_rate", "family": "vehicle_behaviour", "dtype": "float64", "sources": "repair_orders", "definition": "Estimated km/day from earliest to latest valid odometer RO < observation_date."},
    {"name": "warranty_active_flag", "family": "vehicle_behaviour", "dtype": "int64", "sources": "vehicles", "definition": "1 if observation_date <= warranty_end_date else 0."},
    {"name": "days_to_warranty_expiry", "family": "vehicle_behaviour", "dtype": "float64", "sources": "vehicles", "definition": "Signed days from observation_date to warranty_end_date."},
    {"name": "due_categories_count", "family": "vehicle_behaviour", "dtype": "int64", "sources": "service_lines, repair_orders", "definition": "Count of the 6 categories never serviced or >180d since last completed RO < obs."},
    {"name": "cat_gap_oil_filters", "family": "vehicle_behaviour", "dtype": "int64", "sources": "service_lines, repair_orders", "definition": "1 if oil_filters has no completed line in [obs - 180d, obs) else 0."},
    {"name": "cat_gap_brakes", "family": "vehicle_behaviour", "dtype": "int64", "sources": "service_lines, repair_orders", "definition": "1 if brakes has no completed line in [obs - 180d, obs) else 0."},
    {"name": "cat_gap_tyres", "family": "vehicle_behaviour", "dtype": "int64", "sources": "service_lines, repair_orders", "definition": "1 if tyres has no completed line in [obs - 180d, obs) else 0."},
    {"name": "cat_gap_battery", "family": "vehicle_behaviour", "dtype": "int64", "sources": "service_lines, repair_orders", "definition": "1 if battery has no completed line in [obs - 180d, obs) else 0."},
    {"name": "cat_gap_ac_service", "family": "vehicle_behaviour", "dtype": "int64", "sources": "service_lines, repair_orders", "definition": "1 if ac_service has no completed line in [obs - 180d, obs) else 0."},
    {"name": "cat_gap_belts_hoses", "family": "vehicle_behaviour", "dtype": "int64", "sources": "service_lines, repair_orders", "definition": "1 if belts_hoses has no completed line in [obs - 180d, obs) else 0."},
    # Family 4: Engagement (9)
    {"name": "reminders_sent_count", "family": "engagement", "dtype": "int64", "sources": "reminders", "definition": "Count of reminders sent with event_ts < obs AND recorded_ts < obs."},
    {"name": "reminder_open_rate", "family": "engagement", "dtype": "float64", "sources": "reminders, reminder_responses", "definition": "Fraction of sent reminders (< obs) with opened/clicked/replied response < obs."},
    {"name": "reminder_booking_conversion", "family": "engagement", "dtype": "float64", "sources": "reminders, appointments", "definition": "Fraction of sent reminders (< obs) followed by a booking within 14d and < obs."},
    {"name": "mean_response_delay_days", "family": "engagement", "dtype": "float64", "sources": "reminders, reminder_responses", "definition": "Mean days from reminder event_ts to response event_ts for responses < obs."},
    {"name": "preferred_channel_encoded", "family": "engagement", "dtype": "int64", "sources": "contact_preference_events", "definition": "Latest preferred_channel < obs encoded {none:0, sms:1, email:2, call:3}."},
    {"name": "reschedule_rate", "family": "engagement", "dtype": "float64", "sources": "appointments", "definition": "Fraction of prior appointments (< obs) with rescheduled_count > 0."},
    {"name": "sms_consent", "family": "engagement", "dtype": "float64", "sources": "contact_preference_events", "definition": "Latest sms_consent (0/1) as of observation_date (event_ts < obs & recorded_ts < obs)."},
    {"name": "email_consent", "family": "engagement", "dtype": "float64", "sources": "contact_preference_events", "definition": "Latest email_consent (0/1) as of observation_date."},
    {"name": "call_consent", "family": "engagement", "dtype": "float64", "sources": "contact_preference_events", "definition": "Latest call_consent (0/1) as of observation_date."},
    # Family 5: Service Experience (6)
    {"name": "mean_csat_score", "family": "service_experience", "dtype": "float64", "sources": "feedback_complaints", "definition": "Mean non-null csat_score from feedback < observation_date."},
    {"name": "has_feedback_rate", "family": "service_experience", "dtype": "float64", "sources": "feedback_complaints, repair_orders", "definition": "Fraction of completed ROs (< obs) with submitted feedback < observation_date."},
    {"name": "complaint_rate", "family": "service_experience", "dtype": "float64", "sources": "feedback_complaints", "definition": "Fraction of feedback records (< obs) with complaint_flag == 1."},
    {"name": "advisor_continuity_rate", "family": "service_experience", "dtype": "float64", "sources": "repair_orders", "definition": "Fraction of consecutive completed ROs (< obs) with the same advisor_id."},
    {"name": "ro_delay_rate", "family": "service_experience", "dtype": "float64", "sources": "repair_orders", "definition": "Fraction of completed ROs (< obs) where actual_hours > 1.25 * promised_hours."},
    {"name": "repeat_repair_rate", "family": "service_experience", "dtype": "float64", "sources": "repair_orders", "definition": "Fraction of completed ROs (< obs) with is_repeat_repair == 1."},
    # Family 6: Dealership & Temporal Context (10)
    {"name": "dealership_id", "family": "dealership_temporal_context", "dtype": "int64", "sources": "target_windows", "definition": "Home/target dealership categorical ID (1-5)."},
    {"name": "dealership_utilization_14d", "family": "dealership_temporal_context", "dtype": "float64", "sources": "repair_orders, dealerships", "definition": "ROs at dealership in [obs - 14d, obs) with recorded_ts < obs divided by (14 * daily_bay_capacity)."},
    {"name": "dealership_avg_delay_14d", "family": "dealership_temporal_context", "dtype": "float64", "sources": "repair_orders", "definition": "Mean max(0, actual_hours - promised_hours) at dealership in [obs - 14d, obs) with recorded_ts < obs."},
    {"name": "advisor_workload_14d", "family": "dealership_temporal_context", "dtype": "float64", "sources": "repair_orders", "definition": "ROs in [obs - 14d, obs) (< obs) for customer's most recent prior advisor divided by 14."},
    {"name": "due_month_sin", "family": "dealership_temporal_context", "dtype": "float64", "sources": "target_windows", "definition": "sin(2 * pi * (due_date.month - 1) / 12)."},
    {"name": "due_month_cos", "family": "dealership_temporal_context", "dtype": "float64", "sources": "target_windows", "definition": "cos(2 * pi * (due_date.month - 1) / 12)."},
    {"name": "is_odometer_missing", "family": "dealership_temporal_context", "dtype": "int64", "sources": "repair_orders", "definition": "1 if any prior completed RO (< obs) had missing odometer else 0."},
    {"name": "has_conflicting_record", "family": "dealership_temporal_context", "dtype": "int64", "sources": "contact_preference_events", "definition": "1 if any prior preference event (< obs) had conflicting consent else 0."},
    {"name": "has_invalid_ts", "family": "dealership_temporal_context", "dtype": "int64", "sources": "repair_orders", "definition": "1 if any prior RO (< obs) had clamped reversed timestamp else 0."},
    {"name": "is_odo_erroneous", "family": "dealership_temporal_context", "dtype": "int64", "sources": "repair_orders", "definition": "1 if any prior RO (< obs) had erroneous odometer else 0."},
]

FEATURE_NAMES: List[str] = [f["name"] for f in FEATURE_SPEC]

_CHANNEL_MAP = {"none": 0, "sms": 1, "email": 2, "call": 3}
_NS_PER_DAY = 86_400_000_000_000


def _to_ns(series: pd.Series) -> np.ndarray:
    return pd.to_datetime(series, format="mixed").to_numpy(dtype="datetime64[ns]").astype(np.int64)


def _assign_cold_start_splits(customer_ids: np.ndarray, seed: int = DEFAULT_SEED) -> Dict[int, str]:
    """Deterministic customer-grouped cold-start split (55% train, 15% val, 10% cal, 20% test)."""
    uniq = np.sort(np.unique(customer_ids))
    rng = np.random.default_rng(seed * 31 + 99)
    perm = rng.permutation(uniq)
    n = len(perm)
    n_tr = int(0.55 * n)
    n_va = int(0.15 * n)
    n_ca = int(0.10 * n)
    mapping: Dict[int, str] = {}
    for cid in perm[:n_tr]:
        mapping[int(cid)] = "train"
    for cid in perm[n_tr : n_tr + n_va]:
        mapping[int(cid)] = "validation"
    for cid in perm[n_tr + n_va : n_tr + n_va + n_ca]:
        mapping[int(cid)] = "calibration"
    for cid in perm[n_tr + n_va + n_ca :]:
        mapping[int(cid)] = "test"
    return mapping


def build_point_in_time_features(
    clean_db_path: Path | str = DEFAULT_CLEAN_DB_PATH,
    output_path: Path | str = DEFAULT_FEATURES_PATH,
    dict_path: Path | str = DEFAULT_FEATURE_DICT_PATH,
    meta_path: Path | str = DEFAULT_FEATURE_META_PATH,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Build 6-family point-in-time feature matrix from the cleaned V2 database."""
    t0 = time_mod.perf_counter()
    clean_db_path = Path(clean_db_path)
    output_path = Path(output_path)
    dict_path = Path(dict_path)
    meta_path = Path(meta_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(f"file:{clean_db_path.as_posix()}?mode=ro", uri=True)

    # Load mature target windows only (due_date <= 2025-07-01)
    tw_df = pd.read_sql_query(
        "SELECT tw_id, customer_id, vehicle_id, dealership_id, due_date, observation_date, "
        "assigned_action, assignment_prob, booked, attended, skip, is_mature, split "
        "FROM target_windows WHERE is_mature = 1 ORDER BY tw_id",
        conn,
    )
    tw_df = tw_df[pd.to_datetime(tw_df["due_date"]).dt.date <= MATURE_DUE_CUTOFF].copy()
    tw_df.reset_index(drop=True, inplace=True)

    dealers_df = pd.read_sql_query("SELECT dealership_id, daily_bay_capacity FROM dealerships", conn)
    cust_df = pd.read_sql_query("SELECT customer_id, tenure_start_date, recorded_ts FROM customers", conn)
    veh_df = pd.read_sql_query("SELECT vehicle_id, customer_id, year, warranty_end_date, created_ts FROM vehicles", conn)
    pref_df = pd.read_sql_query(
        "SELECT customer_id, sms_consent, email_consent, call_consent, preferred_channel, "
        "has_conflicting_record, event_ts, recorded_ts FROM contact_preference_events",
        conn,
    )
    appt_df = pd.read_sql_query(
        "SELECT appt_id, customer_id, vehicle_id, rescheduled_count, status, event_ts, recorded_ts FROM appointments",
        conn,
    )
    cancel_df = pd.read_sql_query(
        "SELECT c.appt_id, a.customer_id, c.event_ts, c.recorded_ts "
        "FROM cancellations_no_shows c JOIN appointments a ON a.appt_id = c.appt_id",
        conn,
    )
    ro_df = pd.read_sql_query(
        "SELECT r.ro_id, r.vehicle_id, v.customer_id, r.dealership_id, r.advisor_id, r.odometer, "
        "r.promised_hours, r.actual_hours, r.status, r.is_repeat_repair, r.event_ts, r.recorded_ts, "
        "r.has_invalid_ts, r.is_odometer_missing, r.is_odo_erroneous "
        "FROM repair_orders r JOIN vehicles v ON v.vehicle_id = r.vehicle_id",
        conn,
    )
    sl_df = pd.read_sql_query(
        "SELECT sl.ro_id, r.vehicle_id, v.customer_id, sl.category, sl.quoted_price, sl.final_price, sl.status, "
        "r.event_ts, r.recorded_ts "
        "FROM service_lines sl JOIN repair_orders r ON r.ro_id = sl.ro_id JOIN vehicles v ON v.vehicle_id = r.vehicle_id",
        conn,
    )
    pay_df = pd.read_sql_query(
        "SELECT p.ro_id, v.customer_id, p.subtotal, p.discount_amount, p.total_paid, p.is_invoice_erroneous, "
        "p.event_ts, p.recorded_ts "
        "FROM payments_invoices p JOIN repair_orders r ON r.ro_id = p.ro_id JOIN vehicles v ON v.vehicle_id = r.vehicle_id",
        conn,
    )
    rem_df = pd.read_sql_query(
        "SELECT reminder_id, customer_id, event_ts, recorded_ts FROM reminders",
        conn,
    )
    resp_df = pd.read_sql_query(
        "SELECT rr.reminder_id, r.customer_id, rr.response_type, r.event_ts AS rem_event_ts, "
        "rr.event_ts, rr.recorded_ts "
        "FROM reminder_responses rr JOIN reminders r ON r.reminder_id = rr.reminder_id",
        conn,
    )
    resp_df["_rem_ev_ns"] = _to_ns(resp_df["rem_event_ts"])
    fb_df = pd.read_sql_query(
        "SELECT ro_id, customer_id, csat_score, complaint_flag, event_ts, recorded_ts FROM feedback_complaints",
        conn,
    )
    conn.close()

    # Pre-index static customer/vehicle/dealership lookups
    dealer_cap = dict(zip(dealers_df["dealership_id"], dealers_df["daily_bay_capacity"]))
    cust_tenure_ns = dict(zip(cust_df["customer_id"], _to_ns(cust_df["tenure_start_date"])))
    cust_rec_ns = dict(zip(cust_df["customer_id"], _to_ns(cust_df["recorded_ts"])))
    veh_year = dict(zip(veh_df["vehicle_id"], veh_df["year"]))
    veh_war_ns = dict(zip(veh_df["vehicle_id"], _to_ns(veh_df["warranty_end_date"])))
    veh_created_ns = dict(zip(veh_df["vehicle_id"], _to_ns(veh_df["created_ts"])))

    # Helper to build sorted numpy-array lookup keyed by group_id using max(event_ts, recorded_ts)
    def _build_index(df: pd.DataFrame, key_col: str, ev_col: str = "event_ts", rec_col: str = "recorded_ts") -> Dict[int, Dict[str, np.ndarray]]:
        if df.empty:
            return {}
        ev = _to_ns(df[ev_col])
        rec = _to_ns(df[rec_col])
        avail = np.maximum(ev, rec)
        work = df.copy()
        work["_ev_ns"] = ev
        work["_rec_ns"] = rec
        work["_avail_ns"] = avail
        work.sort_values([key_col, "_avail_ns", "_ev_ns"], inplace=True)
        out: Dict[int, Dict[str, np.ndarray]] = {}
        for k, grp in work.groupby(key_col, sort=False):
            out[int(k)] = {col: grp[col].to_numpy() for col in grp.columns if col != key_col}
        return out

    ro_comp_df = ro_df[ro_df["status"] == "completed"].copy()
    ro_by_cust = _build_index(ro_comp_df, "customer_id")
    ro_by_veh = _build_index(ro_comp_df, "vehicle_id")
    ro_by_dealer = _build_index(ro_comp_df, "dealership_id")
    ro_by_advisor = _build_index(ro_comp_df, "advisor_id")
    ro_all_by_cust = _build_index(ro_df, "customer_id")

    appt_by_cust = _build_index(appt_df, "customer_id")
    cancel_by_cust = _build_index(cancel_df, "customer_id")
    pay_by_cust = _build_index(pay_df, "customer_id")
    sl_by_cust = _build_index(sl_df, "customer_id")
    sl_by_veh = _build_index(sl_df, "vehicle_id")
    pref_by_cust = _build_index(pref_df, "customer_id")
    rem_by_cust = _build_index(rem_df, "customer_id")
    resp_by_cust = _build_index(resp_df, "customer_id")
    fb_by_cust = _build_index(fb_df, "customer_id")

    # Observation timestamp: midnight at observation_date (so strict `< obs_ns` excludes any event on observation_date)
    obs_ns_arr = _to_ns(tw_df["observation_date"])
    due_months = pd.to_datetime(tw_df["due_date"]).dt.month.to_numpy()

    n_rows = len(tw_df)
    feat_cols: Dict[str, np.ndarray] = {
        f["name"]: np.full(n_rows, np.nan if f["dtype"] == "float64" else 0, dtype=f["dtype"])
        for f in FEATURE_SPEC
    }

    cids = tw_df["customer_id"].to_numpy()
    vids = tw_df["vehicle_id"].to_numpy()
    dids = tw_df["dealership_id"].to_numpy()

    for i in range(n_rows):
        cid = int(cids[i])
        vid = int(vids[i])
        did = int(dids[i])
        obs_ns = int(obs_ns_arr[i])
        obs_14d_ns = obs_ns - 14 * _NS_PER_DAY
        obs_180d_ns = obs_ns - 180 * _NS_PER_DAY
        obs_365d_ns = obs_ns - 365 * _NS_PER_DAY

        # --- Family 1: Customer Behaviour ---
        c_ro = ro_by_cust.get(cid)
        c_ro_n = 0
        last_advisor_id: Optional[int] = None
        if c_ro is not None:
            k = int(np.searchsorted(c_ro["_avail_ns"], obs_ns, side="left"))
            if k > 0:
                c_ro_n = k
                ev_slice = np.sort(c_ro["_ev_ns"][:k])
                feat_cols["days_since_last_service"][i] = (obs_ns - int(ev_slice[-1])) / _NS_PER_DAY
                feat_cols["service_frequency_12m"][i] = int(np.sum(ev_slice >= obs_365d_ns))
                if k >= 2:
                    diffs = np.diff(ev_slice) / _NS_PER_DAY
                    feat_cols["mean_service_interval"][i] = float(np.mean(diffs))
                    feat_cols["repeat_visit_rate"][i] = float(np.mean(diffs <= 210.0))
                    if k >= 3:
                        feat_cols["std_service_interval"][i] = float(np.std(diffs, ddof=0))
                else:
                    feat_cols["repeat_visit_rate"][i] = 0.0

                # Most recent advisor (< obs)
                latest_idx = int(np.argmax(c_ro["_ev_ns"][:k]))
                last_advisor_id = int(c_ro["advisor_id"][latest_idx])

                # Family 5 advisor continuity, delay, repeat repair
                adv_slice = c_ro["advisor_id"][:k][np.argsort(c_ro["_ev_ns"][:k])]
                if k >= 2:
                    feat_cols["advisor_continuity_rate"][i] = float(np.mean(adv_slice[1:] == adv_slice[:-1]))
                prom = c_ro["promised_hours"][:k]
                act = c_ro["actual_hours"][:k]
                feat_cols["ro_delay_rate"][i] = float(np.mean(act > 1.25 * prom))
                feat_cols["repeat_repair_rate"][i] = float(np.mean(c_ro["is_repeat_repair"][:k]))

        # Quality indicators from all ROs (< obs)
        c_ro_all = ro_all_by_cust.get(cid)
        if c_ro_all is not None:
            ka = int(np.searchsorted(c_ro_all["_avail_ns"], obs_ns, side="left"))
            if ka > 0:
                feat_cols["is_odometer_missing"][i] = int(np.any(c_ro_all["is_odometer_missing"][:ka] == 1))
                feat_cols["has_invalid_ts"][i] = int(np.any(c_ro_all["has_invalid_ts"][:ka] == 1))
                feat_cols["is_odo_erroneous"][i] = int(np.any(c_ro_all["is_odo_erroneous"][:ka] == 1))

        if cust_rec_ns.get(cid, obs_ns + 1) < obs_ns:
            feat_cols["tenure_days_at_obs"][i] = max(0.0, (obs_ns - cust_tenure_ns[cid]) / _NS_PER_DAY)

        c_appt = appt_by_cust.get(cid)
        appt_ev_slice = None
        if c_appt is not None:
            ka = int(np.searchsorted(c_appt["_avail_ns"], obs_ns, side="left"))
            if ka > 0:
                st = c_appt["status"][:ka]
                feat_cols["historical_no_show_rate"][i] = float(np.mean(st == "no_show"))
                feat_cols["cancellation_rate"][i] = float(np.mean(st == "cancelled"))
                feat_cols["reschedule_rate"][i] = float(np.mean(c_appt["rescheduled_count"][:ka] > 0))
                appt_ev_slice = np.sort(c_appt["_ev_ns"][:ka])

        c_can = cancel_by_cust.get(cid)
        if c_can is not None and c_ro is not None and c_ro_n > 0:
            kc = int(np.searchsorted(c_can["_avail_ns"], obs_ns, side="left"))
            if kc > 0:
                max_ro_ev = int(np.max(c_ro["_ev_ns"][:c_ro_n]))
                feat_cols["missed_then_returned_count"][i] = int(np.sum(c_can["_ev_ns"][:kc] < max_ro_ev))

        # --- Family 2: Financial Behaviour ---
        c_pay = pay_by_cust.get(cid)
        if c_pay is not None:
            kp = int(np.searchsorted(c_pay["_avail_ns"], obs_ns, side="left"))
            if kp > 0:
                valid_m = c_pay["is_invoice_erroneous"][:kp] == 0
                if np.any(valid_m):
                    tp = c_pay["total_paid"][:kp][valid_m].astype(float)
                    disc = c_pay["discount_amount"][:kp][valid_m].astype(float)
                    mean_tp = float(np.mean(tp))
                    feat_cols["avg_invoice_value"][i] = mean_tp
                    feat_cols["total_historical_spend"][i] = float(np.sum(tp))
                    feat_cols["discount_dependency_rate"][i] = float(np.mean(disc > 0.0))
                    if len(tp) >= 2 and mean_tp > 0:
                        feat_cols["invoice_cv"][i] = float(np.std(tp, ddof=0) / mean_tp)

        c_sl = sl_by_cust.get(cid)
        if c_sl is not None:
            ks = int(np.searchsorted(c_sl["_avail_ns"], obs_ns, side="left"))
            if ks > 0:
                sl_st = c_sl["status"][:ks]
                sl_qp = c_sl["quoted_price"][:ks].astype(float)
                sl_fp = c_sl["final_price"][:ks].astype(float)
                sl_cat = c_sl["category"][:ks]
                decl_m = sl_st == "declined"
                comp_m = sl_st == "completed"
                feat_cols["price_sensitivity_proxy"][i] = float(np.mean(decl_m))
                feat_cols["declined_job_value_total"][i] = float(np.sum(sl_qp[decl_m]))
                if np.any(comp_m):
                    comp_fp = sl_fp[comp_m]
                    comp_qp = sl_qp[comp_m]
                    feat_cols["completed_line_price_surprise_rate"][i] = float(np.mean(comp_fp > 1.15 * comp_qp))
                    tot_spend = float(np.sum(comp_fp))
                    if tot_spend > 0:
                        comp_cat = sl_cat[comp_m]
                        for cat in SERVICE_CATEGORIES:
                            feat_cols[f"spend_share_{cat}"][i] = float(np.sum(comp_fp[comp_cat == cat]) / tot_spend)

        # --- Family 3: Vehicle Behaviour ---
        if veh_created_ns.get(vid, obs_ns + 1) < obs_ns:
            obs_yr = datetime.utcfromtimestamp(obs_ns / 1e9).year
            feat_cols["vehicle_age"][i] = max(0.0, float(obs_yr - veh_year[vid]))
        war_ns = veh_war_ns[vid]
        feat_cols["warranty_active_flag"][i] = 1 if obs_ns <= war_ns else 0
        feat_cols["days_to_warranty_expiry"][i] = (war_ns - obs_ns) / _NS_PER_DAY

        v_ro = ro_by_veh.get(vid)
        if v_ro is not None:
            kv = int(np.searchsorted(v_ro["_avail_ns"], obs_ns, side="left"))
            if kv > 0:
                odo_sl = v_ro["odometer"][:kv].astype(float)
                ev_sl = v_ro["_ev_ns"][:kv]
                valid_odo = ~np.isnan(odo_sl)
                if np.any(valid_odo):
                    v_odos = odo_sl[valid_odo]
                    v_evs = ev_sl[valid_odo]
                    order = np.argsort(v_evs)
                    v_odos = v_odos[order]
                    v_evs = v_evs[order]
                    feat_cols["odometer_imputed"][i] = float(v_odos[-1])
                    if len(v_odos) >= 2:
                        span_d = (int(v_evs[-1]) - int(v_evs[0])) / _NS_PER_DAY
                        if span_d >= 7.0:
                            feat_cols["km_per_day_rate"][i] = float(max(0.0, (v_odos[-1] - v_odos[0]) / span_d))

        v_sl = sl_by_veh.get(vid)
        due_cats = 0
        if v_sl is not None:
            kvs = int(np.searchsorted(v_sl["_avail_ns"], obs_ns, side="left"))
            if kvs > 0:
                v_cat = v_sl["category"][:kvs]
                v_st = v_sl["status"][:kvs]
                v_ev = v_sl["_ev_ns"][:kvs]
                recent_comp = (v_st == "completed") & (v_ev >= obs_180d_ns)
                recent_cats = set(v_cat[recent_comp].tolist())
            else:
                recent_cats = set()
        else:
            recent_cats = set()
        for cat in SERVICE_CATEGORIES:
            gap = 0 if cat in recent_cats else 1
            feat_cols[f"cat_gap_{cat}"][i] = gap
            due_cats += gap
        feat_cols["due_categories_count"][i] = due_cats

        # --- Family 4: Engagement ---
        c_rem = rem_by_cust.get(cid)
        if c_rem is not None:
            kr = int(np.searchsorted(c_rem["_avail_ns"], obs_ns, side="left"))
            feat_cols["reminders_sent_count"][i] = kr
            if kr > 0:
                rem_evs = np.sort(c_rem["_ev_ns"][:kr])
                if appt_ev_slice is not None and len(appt_ev_slice) > 0:
                    conv = 0
                    for r_ev in rem_evs:
                        pos = int(np.searchsorted(appt_ev_slice, r_ev, side="left"))
                        if pos < len(appt_ev_slice) and (appt_ev_slice[pos] - r_ev) <= 14 * _NS_PER_DAY:
                            conv += 1
                    feat_cols["reminder_booking_conversion"][i] = conv / kr
                else:
                    feat_cols["reminder_booking_conversion"][i] = 0.0

                c_resp = resp_by_cust.get(cid)
                if c_resp is not None:
                    krr = int(np.searchsorted(c_resp["_avail_ns"], obs_ns, side="left"))
                    if krr > 0:
                        r_types = c_resp["response_type"][:krr]
                        opened_cnt = int(np.sum(np.isin(r_types, ["opened", "clicked", "replied"])))
                        feat_cols["reminder_open_rate"][i] = min(1.0, opened_cnt / kr)
                        delays = (c_resp["_ev_ns"][:krr] - c_resp["_rem_ev_ns"][:krr]) / _NS_PER_DAY
                        feat_cols["mean_response_delay_days"][i] = float(np.mean(np.maximum(0.0, delays)))
                    else:
                        feat_cols["reminder_open_rate"][i] = 0.0
                else:
                    feat_cols["reminder_open_rate"][i] = 0.0

        c_pref = pref_by_cust.get(cid)
        if c_pref is not None:
            kpr = int(np.searchsorted(c_pref["_avail_ns"], obs_ns, side="left"))
            if kpr > 0:
                feat_cols["preferred_channel_encoded"][i] = _CHANNEL_MAP.get(str(c_pref["preferred_channel"][kpr - 1]), 0)
                feat_cols["sms_consent"][i] = float(c_pref["sms_consent"][kpr - 1])
                feat_cols["email_consent"][i] = float(c_pref["email_consent"][kpr - 1])
                feat_cols["call_consent"][i] = float(c_pref["call_consent"][kpr - 1])
                feat_cols["has_conflicting_record"][i] = int(np.any(c_pref["has_conflicting_record"][:kpr] == 1))

        # --- Family 5: Service Experience (feedback part) ---
        c_fb = fb_by_cust.get(cid)
        if c_fb is not None:
            kf = int(np.searchsorted(c_fb["_avail_ns"], obs_ns, side="left"))
            if kf > 0:
                if c_ro_n > 0:
                    feat_cols["has_feedback_rate"][i] = min(1.0, kf / c_ro_n)
                feat_cols["complaint_rate"][i] = float(np.mean(c_fb["complaint_flag"][:kf]))
                cs = c_fb["csat_score"][:kf].astype(float)
                valid_cs = ~np.isnan(cs)
                if np.any(valid_cs):
                    feat_cols["mean_csat_score"][i] = float(np.mean(cs[valid_cs]))
            elif c_ro_n > 0:
                feat_cols["has_feedback_rate"][i] = 0.0
        elif c_ro_n > 0:
            feat_cols["has_feedback_rate"][i] = 0.0

        # --- Family 6: Dealership & Temporal Context ---
        feat_cols["dealership_id"][i] = did
        d_ro = ro_by_dealer.get(did)
        if d_ro is not None:
            kd_hi = int(np.searchsorted(d_ro["_avail_ns"], obs_ns, side="left"))
            if kd_hi > 0:
                ev_d = d_ro["_ev_ns"][:kd_hi]
                in_14d = ev_d >= obs_14d_ns
                cnt_14d = int(np.sum(in_14d))
                feat_cols["dealership_utilization_14d"][i] = cnt_14d / (14.0 * dealer_cap[did])
                if cnt_14d > 0:
                    delays_14d = np.maximum(0.0, d_ro["actual_hours"][:kd_hi][in_14d] - d_ro["promised_hours"][:kd_hi][in_14d])
                    feat_cols["dealership_avg_delay_14d"][i] = float(np.mean(delays_14d))
            else:
                feat_cols["dealership_utilization_14d"][i] = 0.0

        if last_advisor_id is not None:
            a_ro = ro_by_advisor.get(last_advisor_id)
            if a_ro is not None:
                ka_hi = int(np.searchsorted(a_ro["_avail_ns"], obs_ns, side="left"))
                if ka_hi > 0:
                    cnt_a_14d = int(np.sum(a_ro["_ev_ns"][:ka_hi] >= obs_14d_ns))
                    feat_cols["advisor_workload_14d"][i] = cnt_a_14d / 14.0
                else:
                    feat_cols["advisor_workload_14d"][i] = 0.0

        m_angle = 2.0 * math.pi * (int(due_months[i]) - 1) / 12.0
        feat_cols["due_month_sin"][i] = math.sin(m_angle)
        feat_cols["due_month_cos"][i] = math.cos(m_angle)

    # Assemble output DataFrame (metadata + features, strictly no ground truth)
    cold_map = _assign_cold_start_splits(tw_df["customer_id"].to_numpy(), seed=seed)
    tw_df["cold_start_split"] = tw_df["customer_id"].map(cold_map)

    out_df = pd.concat([tw_df.drop(columns=["dealership_id"]), pd.DataFrame(feat_cols)], axis=1)
    with gzip.open(output_path, "wt", encoding="utf-8", newline="") as gz:
        out_df.to_csv(gz, index=False)

    # Save Feature Dictionary
    dict_path.write_text(json.dumps(FEATURE_SPEC, indent=2), encoding="utf-8")

    # Compute Split, Overlap, Family, and Missingness Metadata
    split_counts: Dict[str, Any] = {}
    for s in ["train", "validation", "calibration", "test"]:
        sub = out_df[out_df["split"] == s]
        split_counts[s] = {
            "target_windows": int(len(sub)),
            "unique_customers": int(sub["customer_id"].nunique()),
            "date_range": [SPLIT_RANGES[s][0].isoformat(), SPLIT_RANGES[s][1].isoformat()],
            "skip_rate": round(float(sub["skip"].mean()), 4) if len(sub) else 0.0,
        }

    tr_custs = set(out_df.loc[out_df["split"] == "train", "customer_id"].tolist())
    te_custs = set(out_df.loc[out_df["split"] == "test", "customer_id"].tolist())
    overlap_cnt = len(tr_custs & te_custs)

    cold_counts: Dict[str, Any] = {}
    for s in ["train", "validation", "calibration", "test"]:
        sub = out_df[out_df["cold_start_split"] == s]
        cold_counts[s] = {
            "target_windows": int(len(sub)),
            "unique_customers": int(sub["customer_id"].nunique()),
        }

    family_counts = defaultdict(int)
    for f in FEATURE_SPEC:
        family_counts[f["family"]] += 1

    missingness = {
        name: {
            "missing_count": int(out_df[name].isna().sum()),
            "missing_pct": round(100.0 * float(out_df[name].isna().mean()), 2),
        }
        for name in FEATURE_NAMES
        if out_df[name].isna().any()
    }

    elapsed = round(time_mod.perf_counter() - t0, 2)
    meta = {
        "clean_db": str(clean_db_path),
        "features_path": str(output_path),
        "elapsed_seconds": elapsed,
        "mature_windows": int(len(out_df)),
        "unique_customers": int(out_df["customer_id"].nunique()),
        "total_predictors": len(FEATURE_NAMES),
        "features_per_family": dict(family_counts),
        "chronological_splits": split_counts,
        "train_test_customer_overlap": {
            "overlap_customers": overlap_cnt,
            "pct_of_test_customers": round(100.0 * overlap_cnt / max(1, len(te_custs)), 2),
        },
        "cold_start_splits": cold_counts,
        "missingness_summary": missingness,
        "point_in_time_rule": "event_ts < observation_date AND recorded_ts < observation_date",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V2 6-family point-in-time feature dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    meta = build_point_in_time_features(seed=args.seed)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
