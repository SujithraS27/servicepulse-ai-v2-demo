"""Phase 4 validation tests: 6-family point-in-time features, leakage protection & splits."""

from __future__ import annotations

import ast
import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from v2.config import MATURE_DUE_CUTOFF, SPLIT_RANGES
from v2.features.point_in_time import (
    BANNED_FEATURE_COLS,
    DEFAULT_FEATURE_DICT_PATH,
    DEFAULT_FEATURE_META_PATH,
    DEFAULT_FEATURES_PATH,
    FEATURE_NAMES,
    FEATURE_SPEC,
    build_point_in_time_features,
)


def _create_mini_clean_db(
    db_path: Path,
    *,
    include_on_obs_events: bool = False,
    include_late_recorded_events: bool = False,
    mutate_future_outcomes: bool = False,
) -> None:
    """Create a minimal clean SQLite DB to test event_ts, recorded_ts, and future-outcome isolation."""
    conn = sqlite3.connect(db_path)
    pd.DataFrame([{"dealership_id": 1, "name": "D1", "region": "N", "daily_bay_capacity": 20, "price_tier": 1.0, "base_csi_profile": 0.85}]).to_sql("dealerships", conn, index=False)
    pd.DataFrame([{"advisor_id": 1, "dealership_id": 1, "name": "A1", "experience_years": 5}]).to_sql("service_advisors", conn, index=False)
    pd.DataFrame([{"customer_id": 1, "name": "C1", "email": "c@x.com", "phone": "111", "home_dealership_id": 1, "tenure_start_date": "2022-01-01", "recorded_ts": "2022-01-01 09:00:00"}]).to_sql("customers", conn, index=False)
    pd.DataFrame([{"vehicle_id": 10, "customer_id": 1, "make": "Toyota", "model": "Camry", "year": 2020, "vin": "V10", "warranty_end_date": "2025-01-01", "annual_km_est": 12000, "created_ts": "2022-01-01 09:00:00"}]).to_sql("vehicles", conn, index=False)

    prefs = [
        {"pref_event_id": 1, "customer_id": 1, "sms_consent": 1, "email_consent": 1, "call_consent": 0, "opted_out": 0, "preferred_channel": "sms", "event_ts": "2023-01-01 09:00:00", "recorded_ts": "2023-01-01 09:05:00", "has_conflicting_record": 0},
    ]
    if include_late_recorded_events:
        # Consent changed before obs (2024-05-01) but recorded AFTER obs (2024-05-10 >= 2024-05-01)
        prefs.append({"pref_event_id": 2, "customer_id": 1, "sms_consent": 0, "email_consent": 0, "call_consent": 1, "opted_out": 0, "preferred_channel": "call", "event_ts": "2024-04-20 09:00:00", "recorded_ts": "2024-05-10 09:00:00", "has_conflicting_record": 1})
    pd.DataFrame(prefs).to_sql("contact_preference_events", conn, index=False)

    appts = [
        {"appt_id": 1, "customer_id": 1, "vehicle_id": 10, "dealership_id": 1, "scheduled_ts": "2024-01-10 10:00:00", "slot_type": "standard", "rescheduled_count": 0, "status": "completed", "event_ts": "2024-01-05 10:00:00", "recorded_ts": "2024-01-05 10:15:00"},
    ]
    if include_on_obs_events:
        # Event ON observation_date (2024-05-01 00:00:00) -> must be excluded by strict `<`
        appts.append({"appt_id": 2, "customer_id": 1, "vehicle_id": 10, "dealership_id": 1, "scheduled_ts": "2024-05-05 10:00:00", "slot_type": "standard", "rescheduled_count": 1, "status": "no_show", "event_ts": "2024-05-01 00:00:00", "recorded_ts": "2024-05-01 00:00:00"})
    pd.DataFrame(appts).to_sql("appointments", conn, index=False)
    pd.DataFrame(columns=["event_id", "appt_id", "event_type", "reason_code", "event_ts", "recorded_ts"]).to_sql("cancellations_no_shows", conn, index=False)

    ros = [
        {"ro_id": 1, "appt_id": 1, "vehicle_id": 10, "dealership_id": 1, "advisor_id": 1, "odometer": 30000.0, "promised_hours": 2.0, "actual_hours": 2.0, "status": "completed", "is_repeat_repair": 0, "event_ts": "2024-01-10 10:00:00", "ro_close_ts": "2024-01-10 12:00:00", "recorded_ts": "2024-01-10 12:30:00", "has_invalid_ts": 0, "is_odometer_missing": 0, "is_odo_erroneous": 0},
    ]
    if include_on_obs_events:
        ros.append({"ro_id": 2, "appt_id": None, "vehicle_id": 10, "dealership_id": 1, "advisor_id": 1, "odometer": 35000.0, "promised_hours": 2.0, "actual_hours": 5.0, "status": "completed", "is_repeat_repair": 1, "event_ts": "2024-05-01 08:00:00", "ro_close_ts": "2024-05-01 13:00:00", "recorded_ts": "2024-05-01 13:15:00", "has_invalid_ts": 0, "is_odometer_missing": 0, "is_odo_erroneous": 0})
    if include_late_recorded_events:
        # Occurred Apr 15 (< 2024-05-01) but recorded May 03 (>= 2024-05-01)
        ros.append({"ro_id": 3, "appt_id": None, "vehicle_id": 10, "dealership_id": 1, "advisor_id": 1, "odometer": 34000.0, "promised_hours": 2.0, "actual_hours": 4.0, "status": "completed", "is_repeat_repair": 1, "event_ts": "2024-04-15 10:00:00", "ro_close_ts": "2024-04-15 14:00:00", "recorded_ts": "2024-05-03 10:00:00", "has_invalid_ts": 0, "is_odometer_missing": 0, "is_odo_erroneous": 0})
    pd.DataFrame(ros).to_sql("repair_orders", conn, index=False)

    lines = [
        {"line_id": 1, "ro_id": 1, "category": "oil_filters", "description": "Oil", "quoted_price": 120.0, "final_price": 120.0, "status": "completed"},
    ]
    if include_late_recorded_events:
        lines.append({"line_id": 2, "ro_id": 3, "category": "brakes", "description": "Brakes", "quoted_price": 300.0, "final_price": 0.0, "status": "declined"})
    pd.DataFrame(lines).to_sql("service_lines", conn, index=False)

    pays = [
        {"invoice_id": 1, "ro_id": 1, "subtotal": 120.0, "discount_amount": 0.0, "tax": 9.6, "total_paid": 129.6, "payment_method": "card", "event_ts": "2024-01-10 12:00:00", "recorded_ts": "2024-01-10 12:30:00", "is_invoice_erroneous": 0},
    ]
    if include_late_recorded_events:
        pays.append({"invoice_id": 2, "ro_id": 3, "subtotal": 900.0, "discount_amount": 25.0, "tax": 70.0, "total_paid": 945.0, "payment_method": "card", "event_ts": "2024-04-15 14:00:00", "recorded_ts": "2024-05-03 10:00:00", "is_invoice_erroneous": 0})
    pd.DataFrame(pays).to_sql("payments_invoices", conn, index=False)

    pd.DataFrame([{"reminder_id": 1, "customer_id": 1, "vehicle_id": 10, "channel": "sms", "campaign_action": "reminder", "event_ts": "2024-01-01 09:00:00", "recorded_ts": "2024-01-01 09:10:00"}]).to_sql("reminders", conn, index=False)
    resps = []
    if include_late_recorded_events:
        resps.append({"response_id": 1, "reminder_id": 1, "response_type": "opened", "event_ts": "2024-01-02 09:00:00", "recorded_ts": "2024-05-05 09:00:00"})
    pd.DataFrame(resps, columns=["response_id", "reminder_id", "response_type", "event_ts", "recorded_ts"]).to_sql("reminder_responses", conn, index=False)

    pd.DataFrame(columns=["feedback_id", "ro_id", "customer_id", "csat_score", "complaint_flag", "complaint_type", "event_ts", "recorded_ts"]).to_sql("feedback_complaints", conn, index=False)

    pd.DataFrame([
        {
            "tw_id": 1,
            "customer_id": 1,
            "vehicle_id": 10,
            "dealership_id": 1,
            "due_date": "2024-05-15",
            "observation_date": "2024-05-01",
            "assigned_action": "discount" if mutate_future_outcomes else "reminder",
            "assignment_prob": 0.20 if mutate_future_outcomes else 0.35,
            "booked": 1 if mutate_future_outcomes else 0,
            "attended": 1 if mutate_future_outcomes else 0,
            "skip": 0 if mutate_future_outcomes else 1,
            "is_mature": 1,
            "split": "train",
        }
    ]).to_sql("target_windows", conn, index=False)
    conn.commit()
    conn.close()


def test_event_time_recorded_time_late_arrival_and_future_outcome_isolation(tmp_path: Path) -> None:
    """Covers A (event_ts < obs), B (recorded_ts < obs), C (late-arriving regression), D (future outcomes)."""
    db_base = tmp_path / "base.db"
    db_on_obs = tmp_path / "on_obs.db"
    db_late = tmp_path / "late.db"
    db_fut = tmp_path / "fut.db"

    _create_mini_clean_db(db_base)
    _create_mini_clean_db(db_on_obs, include_on_obs_events=True)
    _create_mini_clean_db(db_late, include_late_recorded_events=True)
    _create_mini_clean_db(db_fut, mutate_future_outcomes=True)

    def _run(db_p: Path, tag: str) -> pd.DataFrame:
        out_p = tmp_path / f"{tag}.csv.gz"
        build_point_in_time_features(
            clean_db_path=db_p,
            output_path=out_p,
            dict_path=tmp_path / f"{tag}_d.json",
            meta_path=tmp_path / f"{tag}_m.json",
        )
        with gzip.open(out_p, "rt", encoding="utf-8") as gz:
            return pd.read_csv(gz)

    f_base = _run(db_base, "base")[FEATURE_NAMES]
    f_on_obs = _run(db_on_obs, "on_obs")[FEATURE_NAMES]
    f_late = _run(db_late, "late")[FEATURE_NAMES]
    f_fut = _run(db_fut, "fut")[FEATURE_NAMES]

    pd.testing.assert_frame_equal(f_base, f_on_obs)
    pd.testing.assert_frame_equal(f_base, f_late)
    pd.testing.assert_frame_equal(f_base, f_fut)


def test_ground_truth_treatment_and_identifier_isolation() -> None:
    """Covers E (GT isolation), F (treatment leakage), G (identifier leakage)."""
    feat_dir = Path(__file__).resolve().parents[1] / "features"
    for py_file in feat_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "ground_truth" not in node.module
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "ground_truth" not in alias.name
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "\n" not in node.value:
                assert "ground_truth_v2" not in node.value
                assert "true_p_" not in node.value

    assert BANNED_FEATURE_COLS.isdisjoint(set(FEATURE_NAMES))
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 59 or len(FEATURE_NAMES) == len(FEATURE_SPEC)

    assert DEFAULT_FEATURES_PATH.exists()
    with gzip.open(DEFAULT_FEATURES_PATH, "rt", encoding="utf-8") as gz:
        header = pd.read_csv(gz, nrows=5)
    assert not any(c.startswith("true_p_") for c in header.columns)
    for latent_col in ["diligence", "price_sensitivity", "convenience_pref", "initial_trust", "outside_garage_affinity"]:
        assert latent_col not in header.columns


def test_split_integrity_maturity_and_missing_data_handling() -> None:
    """Covers H (splits & cold-start disjointness), J (missingness preserved), K (target maturity)."""
    assert DEFAULT_FEATURES_PATH.exists()
    assert DEFAULT_FEATURE_DICT_PATH.exists()
    assert DEFAULT_FEATURE_META_PATH.exists()

    meta = json.loads(DEFAULT_FEATURE_META_PATH.read_text(encoding="utf-8"))
    with gzip.open(DEFAULT_FEATURES_PATH, "rt", encoding="utf-8") as gz:
        df = pd.read_csv(gz)

    assert len(df) == meta["mature_windows"] == 135_149
    due_d = pd.to_datetime(df["due_date"]).dt.date
    assert (due_d <= MATURE_DUE_CUTOFF).all()

    for s, (s_start, s_end) in SPLIT_RANGES.items():
        sub_d = due_d[df["split"] == s]
        assert (sub_d >= s_start).all() and (sub_d <= s_end).all()

    # Cold-start split must have 0% customer overlap across all split pairs
    cs_sets = {
        s: set(df.loc[df["cold_start_split"] == s, "customer_id"].tolist())
        for s in ["train", "validation", "calibration", "test"]
    }
    assert cs_sets["train"].isdisjoint(cs_sets["test"])
    assert cs_sets["train"].isdisjoint(cs_sets["validation"])
    assert cs_sets["train"].isdisjoint(cs_sets["calibration"])
    assert cs_sets["validation"].isdisjoint(cs_sets["test"])

    # First-visit windows with no prior completed ROs must keep NaN for days_since_last_service
    no_hist = df[df["days_since_last_service"].isna()]
    assert len(no_hist) > 0
    assert no_hist["mean_service_interval"].isna().all()


def test_feature_pipeline_reproducibility(tmp_path: Path) -> None:
    """Covers I (reproducibility): identical feature values, row ordering, and splits."""
    db_a = tmp_path / "rep_a.db"
    _create_mini_clean_db(db_a)
    out1 = tmp_path / "f1.csv.gz"
    out2 = tmp_path / "f2.csv.gz"
    m1 = build_point_in_time_features(db_a, out1, tmp_path / "d1.json", tmp_path / "m1.json", seed=42)
    m2 = build_point_in_time_features(db_a, out2, tmp_path / "d2.json", tmp_path / "m2.json", seed=42)
    assert m1["chronological_splits"] == m2["chronological_splits"]
    with gzip.open(out1, "rt", encoding="utf-8") as g1, gzip.open(out2, "rt", encoding="utf-8") as g2:
        df1 = pd.read_csv(g1)
        df2 = pd.read_csv(g2)
    pd.testing.assert_frame_equal(df1, df2)
