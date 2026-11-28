"""Phase 3 validation tests for V2 data-quality injection, cleaning, and leakage protection."""

from __future__ import annotations

import ast
import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from v2.config import DEFAULT_V2_DB_PATH, SERVICE_CATEGORIES
from v2.data_quality.cleaner import (
    DEFAULT_CLEAN_DB_PATH,
    DEFAULT_QUALITY_METRICS_PATH,
    clean_raw_v2_dataset,
)
from v2.data_quality.quality_injector import (
    DEFAULT_INJECTION_META_PATH,
    DEFAULT_RAW_DB_PATH,
    inject_raw_quality_issues,
)


@pytest.fixture(scope="module")
def quality_artifacts():
    assert DEFAULT_RAW_DB_PATH.exists(), f"Missing raw DB: {DEFAULT_RAW_DB_PATH}"
    assert DEFAULT_CLEAN_DB_PATH.exists(), f"Missing clean DB: {DEFAULT_CLEAN_DB_PATH}"
    assert DEFAULT_INJECTION_META_PATH.exists()
    assert DEFAULT_QUALITY_METRICS_PATH.exists()
    inj_meta = json.loads(DEFAULT_INJECTION_META_PATH.read_text(encoding="utf-8"))
    qual_meta = json.loads(DEFAULT_QUALITY_METRICS_PATH.read_text(encoding="utf-8"))
    raw_conn = sqlite3.connect(f"file:{DEFAULT_RAW_DB_PATH.as_posix()}?mode=ro", uri=True)
    clean_conn = sqlite3.connect(f"file:{DEFAULT_CLEAN_DB_PATH.as_posix()}?mode=ro", uri=True)
    yield inj_meta, qual_meta, raw_conn, clean_conn
    raw_conn.close()
    clean_conn.close()


def test_phase2_baseline_unmodified() -> None:
    conn = sqlite3.connect(f"file:{DEFAULT_V2_DB_PATH.as_posix()}?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT tw_id, assigned_action, booked, attended, skip FROM target_windows ORDER BY tw_id"
    ).fetchall()
    conn.close()
    sha = hashlib.sha256(repr(rows).encode()).hexdigest()
    assert sha == "b6793e0ddcf4857cbc84e58c2a9274a7a3c8cfb8160b7a98ecbb26c06ed1eb4e"


def test_injection_reproducibility(tmp_path: Path) -> None:
    # Build tiny clean DB from first 500 customers or reuse baseline on small sample
    m1 = inject_raw_quality_issues(
        source_db_path=DEFAULT_V2_DB_PATH,
        raw_db_path=tmp_path / "r1.db",
        meta_path=tmp_path / "m1.json",
        seed=42,
    )
    m2 = inject_raw_quality_issues(
        source_db_path=DEFAULT_V2_DB_PATH,
        raw_db_path=tmp_path / "r2.db",
        meta_path=tmp_path / "m2.json",
        seed=42,
    )
    assert m1["injection_counts"] == m2["injection_counts"]
    assert m1["raw_table_counts"] == m2["raw_table_counts"]

    m_diff = inject_raw_quality_issues(
        source_db_path=DEFAULT_V2_DB_PATH,
        raw_db_path=tmp_path / "r3.db",
        meta_path=tmp_path / "m3.json",
        seed=123,
    )
    assert m_diff["injection_counts"] != m1["injection_counts"]


def test_duplicate_detection_and_quarantine(quality_artifacts) -> None:
    inj_meta, qual_meta, _raw, clean_conn = quality_artifacts
    ro_m = qual_meta["entities"]["repair_orders"]
    assert ro_m["before"]["duplicate_count"] == inj_meta["injection_counts"]["ro_duplicate_rows_injected"]
    assert ro_m["after"]["duplicate_count"] == 0

    q_dups = clean_conn.execute(
        "SELECT COUNT(*) FROM quarantined_records WHERE source_table='repair_orders' AND reason='duplicate_business_key'"
    ).fetchone()[0]
    assert q_dups == ro_m["before"]["duplicate_count"]


def test_timestamp_validation_and_late_arrivals(quality_artifacts) -> None:
    inj_meta, qual_meta, _raw, clean_conn = quality_artifacts
    ro_m = qual_meta["entities"]["repair_orders"]
    assert ro_m["before"]["unparseable_ts_count"] == inj_meta["injection_counts"]["ro_unparseable_dates"]
    assert ro_m["after"]["unparseable_ts_count"] == 0
    assert ro_m["after"]["non_iso_date_count"] == 0
    assert ro_m["after"]["reversed_ts_count"] == 0
    assert ro_m["after"]["reversed_ts_clamped"] > 0

    bad_ts = clean_conn.execute(
        "SELECT COUNT(*) FROM repair_orders WHERE ro_close_ts IS NOT NULL AND datetime(ro_close_ts) < datetime(event_ts)"
    ).fetchone()[0]
    assert bad_ts == 0

    late_cnt = clean_conn.execute("SELECT COUNT(*) FROM repair_orders WHERE is_late_arrival = 1").fetchone()[0]
    assert late_cnt > 0


def test_missing_odometer_causal_imputation_and_mnar_feedback(quality_artifacts) -> None:
    _inj, _qual, _raw, clean_conn = quality_artifacts
    ro = pd.read_sql_query(
        "SELECT ro_id, vehicle_id, event_ts, odometer, is_odometer_missing, is_odo_erroneous, is_odo_imputed "
        "FROM repair_orders ORDER BY vehicle_id, event_ts, ro_id",
        clean_conn,
    )
    # Non-null odometers must never be < 0 or > 900k
    non_null = ro[ro["odometer"].notna()]
    assert (non_null["odometer"] >= 0).all()
    assert (non_null["odometer"] <= 900_000).all()
    # Some first-ever ROs with missing odometer must stay NULL (no future peeking!)
    still_null = ro[(ro["is_odometer_missing"] == 1) & (ro["odometer"].isna())]
    assert len(still_null) > 0
    assert ro["is_odo_imputed"].sum() > 0

    # Feedback MNAR missingness preserved & flagged
    fb = pd.read_sql_query("SELECT csat_score, is_csat_missing FROM feedback_complaints", clean_conn)
    assert (fb["csat_score"].isna() == (fb["is_csat_missing"] == 1)).all()
    assert fb["is_csat_missing"].sum() > 0


def test_category_normalization(quality_artifacts) -> None:
    inj_meta, qual_meta, _raw, clean_conn = quality_artifacts
    sl_m = qual_meta["entities"]["service_lines"]
    assert sl_m["before"]["inconsistent_category_count"] == inj_meta["injection_counts"]["service_lines_inconsistent_categories"]
    assert sl_m["after"]["normalized_count"] > 0
    assert sl_m["after"]["unresolved_count"] == 0

    cats = {
        r[0]
        for r in clean_conn.execute("SELECT DISTINCT category FROM service_lines").fetchall()
    }
    assert cats.issubset(set(SERVICE_CATEGORIES))


def test_foreign_key_validation_and_quarantine(quality_artifacts) -> None:
    _inj, qual_meta, _raw, clean_conn = quality_artifacts
    assert qual_meta["entities"]["appointments"]["after"]["orphan_fk_count"] == 0
    assert qual_meta["entities"]["feedback_complaints"]["after"]["orphan_fk_count"] == 0

    orphan_appts = clean_conn.execute(
        "SELECT COUNT(*) FROM appointments WHERE customer_id NOT IN (SELECT customer_id FROM customers)"
    ).fetchone()[0]
    orphan_fb = clean_conn.execute(
        "SELECT COUNT(*) FROM feedback_complaints WHERE ro_id NOT IN (SELECT ro_id FROM repair_orders)"
    ).fetchone()[0]
    assert orphan_appts == 0
    assert orphan_fb == 0

    q_total = clean_conn.execute("SELECT COUNT(*) FROM quarantined_records").fetchone()[0]
    assert q_total == qual_meta["total_quarantined"] > 0


def test_invoice_outliers_and_legitimate_high_ticket_preserved(quality_artifacts) -> None:
    inj_meta, qual_meta, _raw, clean_conn = quality_artifacts
    pay_m = qual_meta["entities"]["payments_invoices"]
    assert pay_m["before"]["erroneous_negative_count"] == inj_meta["injection_counts"]["erroneous_negative_invoices"]
    assert pay_m["before"]["legitimate_high_ticket_count"] == inj_meta["injection_counts"]["legitimate_high_ticket_invoices"]
    assert pay_m["after"]["erroneous_nullified_and_flagged"] > 0
    assert pay_m["after"]["legitimate_high_ticket_preserved"] > 0

    high_cnt = clean_conn.execute(
        "SELECT COUNT(*) FROM payments_invoices WHERE is_high_ticket_valid = 1 AND total_paid >= 1800.0"
    ).fetchone()[0]
    assert high_cnt == pay_m["after"]["legitimate_high_ticket_preserved"]

    neg_cnt = clean_conn.execute(
        "SELECT COUNT(*) FROM payments_invoices WHERE total_paid < 0 OR subtotal < 0"
    ).fetchone()[0]
    assert neg_cnt == 0


def test_no_ground_truth_or_future_leakage_in_data_quality_code() -> None:
    dq_dir = Path(__file__).resolve().parents[1] / "data_quality"
    for py_file in dq_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "ground_truth" not in node.module, f"{py_file.name} imports ground_truth"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "ground_truth" not in alias.name
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Ignore module/function docstrings; check string literals used in code
                if "\n" not in node.value:
                    assert "ground_truth_v2" not in node.value
                    assert "true_p_skip" not in node.value


def test_late_arriving_prior_ro_not_used_for_odometer_imputation(tmp_path: Path) -> None:
    """Regression test for Phase 3.1: late-arriving prior RO must not impute an earlier-recorded RO."""
    raw_db = tmp_path / "mini_raw.db"
    clean_db = tmp_path / "mini_clean.db"
    metrics_json = tmp_path / "mini_metrics.json"

    conn = sqlite3.connect(raw_db)
    pd.DataFrame([{"dealership_id": 1, "name": "D1", "region": "N", "daily_bay_capacity": 20, "price_tier": 1.0, "base_csi_profile": 0.85}]).to_sql("dealerships", conn, index=False)
    pd.DataFrame([{"advisor_id": 1, "dealership_id": 1, "name": "A1", "experience_years": 5}]).to_sql("service_advisors", conn, index=False)
    pd.DataFrame([{"customer_id": 1, "name": "C1", "email": "c1@x.com", "phone": "111", "home_dealership_id": 1, "tenure_start_date": "2020-01-01", "recorded_ts": "2020-01-01 09:00:00"}]).to_sql("customers", conn, index=False)
    pd.DataFrame([
        {"vehicle_id": 10, "customer_id": 1, "make": "Toyota", "model": "Camry", "year": 2020, "vin": "VIN10", "warranty_end_date": "2023-01-01", "annual_km_est": 12000, "created_ts": "2020-01-01 09:00:00"},
        {"vehicle_id": 20, "customer_id": 1, "make": "Honda", "model": "Civic", "year": 2020, "vin": "VIN20", "warranty_end_date": "2023-01-01", "annual_km_est": 12000, "created_ts": "2020-01-01 09:00:00"},
    ]).to_sql("vehicles", conn, index=False)
    pd.DataFrame(columns=["pref_event_id", "customer_id", "sms_consent", "email_consent", "call_consent", "opted_out", "preferred_channel", "event_ts", "recorded_ts"]).to_sql("contact_preference_events", conn, index=False)
    pd.DataFrame(columns=["appt_id", "customer_id", "vehicle_id", "dealership_id", "scheduled_ts", "slot_type", "rescheduled_count", "status", "event_ts", "recorded_ts"]).to_sql("appointments", conn, index=False)
    pd.DataFrame(columns=["event_id", "appt_id", "event_type", "reason_code", "event_ts", "recorded_ts"]).to_sql("cancellations_no_shows", conn, index=False)
    pd.DataFrame([
        # Vehicle 10: RO 1 is earlier event_ts (Jan 1) but recorded_ts is LATE (Jan 10 > Jan 5)
        {"ro_id": 1, "appt_id": None, "vehicle_id": 10, "dealership_id": 1, "advisor_id": 1, "odometer": 25000.0, "promised_hours": 2.0, "actual_hours": 2.0, "status": "completed", "is_repeat_repair": 0, "event_ts": "2024-01-01 10:00:00", "ro_close_ts": "2024-01-01 12:00:00", "recorded_ts": "2024-01-10 12:00:00"},
        {"ro_id": 2, "appt_id": None, "vehicle_id": 10, "dealership_id": 1, "advisor_id": 1, "odometer": None, "promised_hours": 2.0, "actual_hours": 2.0, "status": "completed", "is_repeat_repair": 0, "event_ts": "2024-01-05 10:00:00", "ro_close_ts": "2024-01-05 12:00:00", "recorded_ts": "2024-01-05 12:30:00"},
        # Vehicle 20: RO 3 satisfies BOTH prior.event_ts < curr.event_ts AND prior.recorded_ts <= curr.recorded_ts
        {"ro_id": 3, "appt_id": None, "vehicle_id": 20, "dealership_id": 1, "advisor_id": 1, "odometer": 40000.0, "promised_hours": 2.0, "actual_hours": 2.0, "status": "completed", "is_repeat_repair": 0, "event_ts": "2024-01-01 10:00:00", "ro_close_ts": "2024-01-01 12:00:00", "recorded_ts": "2024-01-01 12:30:00"},
        {"ro_id": 4, "appt_id": None, "vehicle_id": 20, "dealership_id": 1, "advisor_id": 1, "odometer": None, "promised_hours": 2.0, "actual_hours": 2.0, "status": "completed", "is_repeat_repair": 0, "event_ts": "2024-01-05 10:00:00", "ro_close_ts": "2024-01-05 12:00:00", "recorded_ts": "2024-01-05 12:30:00"},
    ]).to_sql("repair_orders", conn, index=False)
    pd.DataFrame(columns=["line_id", "ro_id", "category", "description", "quoted_price", "final_price", "status"]).to_sql("service_lines", conn, index=False)
    pd.DataFrame(columns=["invoice_id", "ro_id", "subtotal", "discount_amount", "tax", "total_paid", "payment_method", "event_ts", "recorded_ts"]).to_sql("payments_invoices", conn, index=False)
    pd.DataFrame(columns=["reminder_id", "customer_id", "vehicle_id", "channel", "campaign_action", "event_ts", "recorded_ts"]).to_sql("reminders", conn, index=False)
    pd.DataFrame(columns=["response_id", "reminder_id", "response_type", "event_ts", "recorded_ts"]).to_sql("reminder_responses", conn, index=False)
    pd.DataFrame(columns=["feedback_id", "ro_id", "customer_id", "csat_score", "complaint_flag", "complaint_type", "event_ts", "recorded_ts"]).to_sql("feedback_complaints", conn, index=False)
    pd.DataFrame(columns=["tw_id", "customer_id", "vehicle_id", "dealership_id", "due_date", "observation_date", "assigned_action", "assignment_prob", "action_exposure_ts", "booked", "booking_ts", "attended", "completion_ts", "skip", "is_mature", "split"]).to_sql("target_windows", conn, index=False)
    conn.commit()
    conn.close()

    clean_raw_v2_dataset(raw_db_path=raw_db, clean_db_path=clean_db, metrics_path=metrics_json)

    c_conn = sqlite3.connect(clean_db)
    ros = pd.read_sql_query("SELECT ro_id, odometer, is_odo_imputed FROM repair_orders ORDER BY ro_id", c_conn)
    c_conn.close()

    # RO 2 must remain NULL (not imputed from late-arriving RO 1)
    r2 = ros[ros["ro_id"] == 2].iloc[0]
    assert pd.isna(r2["odometer"])
    assert int(r2["is_odo_imputed"]) == 0

    # RO 4 must be imputed from valid prior RO 3
    r4 = ros[ros["ro_id"] == 4].iloc[0]
    assert r4["odometer"] == pytest.approx(40000.0)
    assert int(r4["is_odo_imputed"]) == 1
