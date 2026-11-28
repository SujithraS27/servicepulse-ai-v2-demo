"""Phase 2 validation tests for ServicePulse AI V2 event-based data generation."""

from __future__ import annotations

import gzip
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from v2.config import (
    ACTION_PROBS,
    ACTIONS,
    DEFAULT_V2_DB_PATH,
    DEFAULT_V2_GT_PATH,
    EVAL_SEEDS,
    MATURE_DUE_CUTOFF,
    MIN_DUE_GAP_DAYS,
    OBSERVATION_OFFSET_DAYS,
    P_IN_WINDOW_SCHEDULE,
    QUALIFYING_EARLY_DAYS,
    QUALIFYING_LATE_DAYS,
)
from v2.data_gen.ground_truth import (
    CustomerLatentProfile,
    compute_true_arm_probabilities,
    exact_p_walkin_in_window,
)
from v2.data_gen.simulator import generate_v2_dataset


@pytest.fixture(scope="module")
def full_v2_conn():
    assert DEFAULT_V2_DB_PATH.exists(), f"Missing generated V2 DB at {DEFAULT_V2_DB_PATH}"
    conn = sqlite3.connect(DEFAULT_V2_DB_PATH)
    conn.execute("PRAGMA foreign_keys=ON")
    yield conn
    conn.close()


def test_15_entities_and_foreign_keys(full_v2_conn: sqlite3.Connection) -> None:
    cur = full_v2_conn.cursor()
    tables = {
        row[0]
        for row in cur.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        ).fetchall()
    }
    expected = {
        "dealerships",
        "service_advisors",
        "customers",
        "vehicles",
        "contact_preference_events",
        "appointments",
        "cancellations_no_shows",
        "repair_orders",
        "service_lines",
        "payments_invoices",
        "reminders",
        "reminder_responses",
        "feedback_complaints",
        "target_windows",
        "service_category_state_view",
    }
    assert expected.issubset(tables)

    fk_violations = cur.execute("PRAGMA foreign_key_check").fetchall()
    assert fk_violations == [], f"Foreign key violations found: {fk_violations[:5]}"

    n_cust = cur.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    n_veh = cur.execute("SELECT COUNT(*) FROM vehicles").fetchone()[0]
    assert n_cust == 25_000
    assert n_veh >= 25_000


def test_appt_walkin_and_cancellation_linkage(full_v2_conn: sqlite3.Connection) -> None:
    cur = full_v2_conn.cursor()
    scheduled_ros = cur.execute("SELECT COUNT(*) FROM repair_orders WHERE appt_id IS NOT NULL").fetchone()[0]
    walkin_ros = cur.execute("SELECT COUNT(*) FROM repair_orders WHERE appt_id IS NULL").fetchone()[0]
    assert scheduled_ros > 0
    assert walkin_ros > 0

    # Cancelled / no-show appointments must never have a completed RO
    bad_cancel_ros = cur.execute(
        """
        SELECT COUNT(*)
        FROM cancellations_no_shows c
        JOIN repair_orders ro ON ro.appt_id = c.appt_id
        WHERE ro.status = 'completed'
        """
    ).fetchone()[0]
    assert bad_cancel_ros == 0


def test_recorded_ts_not_before_event_ts_and_late_arrivals(full_v2_conn: sqlite3.Connection) -> None:
    cur = full_v2_conn.cursor()
    event_tables = [
        "contact_preference_events",
        "appointments",
        "cancellations_no_shows",
        "repair_orders",
        "payments_invoices",
        "reminders",
        "reminder_responses",
        "feedback_complaints",
    ]
    for tbl in event_tables:
        bad = cur.execute(
            f"SELECT COUNT(*) FROM {tbl} WHERE datetime(recorded_ts) < datetime(event_ts)"
        ).fetchone()[0]
        assert bad == 0, f"{tbl} has {bad} rows with recorded_ts < event_ts"

    late_ros = cur.execute(
        "SELECT COUNT(*) FROM repair_orders WHERE julianday(recorded_ts) - julianday(event_ts) >= 1.5"
    ).fetchone()[0]
    assert late_ros > 0, "Expected realistic late-arriving repair_orders records"


def test_target_windows_non_overlapping_and_maturity(full_v2_conn: sqlite3.Connection) -> None:
    df = pd.read_sql_query(
        "SELECT tw_id, vehicle_id, due_date, observation_date, is_mature, split, assigned_action, skip "
        "FROM target_windows ORDER BY vehicle_id, due_date",
        full_v2_conn,
    )
    df["due_d"] = pd.to_datetime(df["due_date"]).dt.date
    df["obs_d"] = pd.to_datetime(df["observation_date"]).dt.date

    # Observation offset exact 14 days
    assert ((df["due_d"] - df["obs_d"]).apply(lambda d: d.days) == OBSERVATION_OFFSET_DAYS).all()

    # Consecutive due_date gap >= 45 days per vehicle
    df["prev_due"] = df.groupby("vehicle_id")["due_d"].shift(1)
    gaps = (df["due_d"] - df["prev_due"]).dropna().apply(lambda d: d.days)
    assert (gaps >= MIN_DUE_GAP_DAYS).all(), f"Min gap found: {gaps.min()}"

    # Maturity rule: due_date <= 2025-07-01
    mature_mask = df["due_d"] <= MATURE_DUE_CUTOFF
    assert (df.loc[mature_mask, "is_mature"] == 1).all()
    assert df.loc[mature_mask, "split"].notna().all()
    assert df.loc[mature_mask, "assigned_action"].notna().all()
    assert df.loc[mature_mask, "skip"].notna().all()

    immature_mask = ~mature_mask
    assert immature_mask.sum() > 0, "Expected immature windows in 2025-07-02..2025-07-31"
    assert (df.loc[immature_mask, "is_mature"] == 0).all()
    assert df.loc[immature_mask, "split"].isna().all()
    assert df.loc[immature_mask, "assigned_action"].isna().all()
    assert df.loc[immature_mask, "skip"].isna().all()


def test_exact_skip_window_derivation(full_v2_conn: sqlite3.Connection) -> None:
    tws = pd.read_sql_query(
        "SELECT tw_id, vehicle_id, due_date, skip FROM target_windows WHERE is_mature = 1 LIMIT 3000",
        full_v2_conn,
    )
    ros = pd.read_sql_query(
        "SELECT vehicle_id, COALESCE(ro_close_ts, event_ts) AS close_ts "
        "FROM repair_orders WHERE status = 'completed'",
        full_v2_conn,
    )
    ros["close_d"] = pd.to_datetime(ros["close_ts"]).dt.date
    ro_by_veh = ros.groupby("vehicle_id")["close_d"].apply(list).to_dict()

    for row in tws.itertuples(index=False):
        due_d = date.fromisoformat(row.due_date)
        w_start = due_d - timedelta(days=QUALIFYING_EARLY_DAYS)
        w_end = due_d + timedelta(days=QUALIFYING_LATE_DAYS)
        dates = ro_by_veh.get(row.vehicle_id, [])
        has_ro = any(w_start <= d <= w_end for d in dates)
        assert bool(row.skip) == (not has_ro), f"Mismatch on tw_id={row.tw_id}"


def test_stratified_treatment_and_ground_truth_isolation(full_v2_conn: sqlite3.Connection) -> None:
    df = pd.read_sql_query(
        "SELECT tw_id, dealership_id, due_date, observation_date, assigned_action, assignment_prob, action_exposure_ts "
        "FROM target_windows WHERE is_mature = 1",
        full_v2_conn,
    )
    assert set(df["assigned_action"].unique()) == set(ACTIONS)
    counts = df["assigned_action"].value_counts(normalize=True)
    for a, target_p in ACTION_PROBS.items():
        assert abs(counts[a] - target_p) < 0.01, f"Arm {a} share {counts[a]} != {target_p}"

    # Verify assignment_prob matches ACTION_PROBS
    for a, target_p in ACTION_PROBS.items():
        sub = df[df["assigned_action"] == a]
        assert (sub["assignment_prob"] - target_p).abs().max() < 1e-6

    # Verify exposure ts date == observation_date
    exp_d = pd.to_datetime(df["action_exposure_ts"]).dt.date.astype(str)
    assert (exp_d == df["observation_date"]).all()

    # Ground-truth isolation: no latent or true_p columns in any SQLite table
    cur = full_v2_conn.cursor()
    all_cols = set()
    for (tbl,) in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()]
        all_cols.update(cols)
    forbidden = {"diligence", "price_sensitivity", "convenience_pref", "initial_trust", "outside_garage_affinity"}
    assert forbidden.isdisjoint(all_cols)
    assert not any(c.startswith("true_p_") for c in all_cols)

    # Ground truth file exists and matches mature target windows
    assert DEFAULT_V2_GT_PATH.exists()
    with gzip.open(DEFAULT_V2_GT_PATH, "rt", encoding="utf-8") as gz:
        gt_df = pd.read_csv(gz)
    assert len(gt_df) == len(df)
    for a in ACTIONS:
        assert gt_df[f"true_p_skip_{a}"].between(0.0, 1.0).all()


def test_deterministic_reproducibility_and_multi_seed(tmp_path: Path) -> None:
    m1 = generate_v2_dataset(
        seed=42,
        n_customers=300,
        db_path=tmp_path / "s42_a.db",
        gt_path=tmp_path / "s42_a_gt.csv.gz",
        meta_path=tmp_path / "s42_a_meta.json",
    )
    m2 = generate_v2_dataset(
        seed=42,
        n_customers=300,
        db_path=tmp_path / "s42_b.db",
        gt_path=tmp_path / "s42_b_gt.csv.gz",
        meta_path=tmp_path / "s42_b_meta.json",
    )
    assert m1["table_counts"] == m2["table_counts"]
    assert m1["split_stats"] == m2["split_stats"]
    assert m1["arm_stats"] == m2["arm_stats"]

    m_diff = generate_v2_dataset(
        seed=123,
        n_customers=300,
        db_path=tmp_path / "s123.db",
        gt_path=tmp_path / "s123_gt.csv.gz",
        meta_path=tmp_path / "s123_meta.json",
    )
    assert m_diff["table_counts"]["appointments"] != m1["table_counts"]["appointments"]

    # Smoke test remaining evaluation seeds
    for s in EVAL_SEEDS:
        if s in (42, 123):
            continue
        ms = generate_v2_dataset(
            seed=s,
            n_customers=150,
            db_path=tmp_path / f"s{s}.db",
            gt_path=tmp_path / f"s{s}_gt.csv.gz",
            meta_path=tmp_path / f"s{s}_meta.json",
        )
        assert ms["table_counts"]["customers"] == 150
        assert ms["table_counts"]["target_windows_mature"] > 0


def _customer_clustered_bootstrap_ci(
    customer_ids: np.ndarray,
    values: np.ndarray,
    *,
    n_boot: int = 400,
    alpha: float = 0.001,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute customer-clustered bootstrap CI (mean, ci_low, ci_high) accounting for repeated windows."""
    _, inv = np.unique(customer_ids, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    cluster_sums = np.bincount(inv, weights=values, minlength=n_clusters)
    cluster_counts = np.bincount(inv, minlength=n_clusters).astype(float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = cluster_sums[idx].sum(axis=1) / cluster_counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(values.mean()), float(lo), float(hi)


def test_phase2_1_unit_walkin_and_skip_formula() -> None:
    assert P_IN_WINDOW_SCHEDULE == pytest.approx(0.94, abs=1e-12)

    # Boundary tests for exact_p_walkin_in_window
    assert exact_p_walkin_in_window(date(2022, 12, 1)) == 0.0
    assert exact_p_walkin_in_window(date(2024, 6, 15)) == pytest.approx(0.12 * 38 / 860, abs=1e-12)
    # 2025-05-15 -> window [2025-05-08, 2025-06-14], overlap with [2023-01-21, 2025-05-29] is 22 days
    assert exact_p_walkin_in_window(date(2025, 5, 15)) == pytest.approx(0.12 * 22 / 860, abs=1e-12)
    assert exact_p_walkin_in_window(date(2025, 6, 6)) == 0.0
    assert exact_p_walkin_in_window(date(2025, 7, 1)) == 0.0

    latent = CustomerLatentProfile(
        diligence=0.55,
        price_sensitivity=0.60,
        convenience_pref=0.50,
        initial_trust=0.70,
        outside_garage_affinity=0.35,
    )
    p_walkin = exact_p_walkin_in_window(date(2024, 6, 15))
    probs = compute_true_arm_probabilities(
        latent,
        warranty_active=True,
        vehicle_age_years=2.5,
        mileage_km=32000.0,
        is_ev_or_hybrid=False,
        dealership_price_tier=1.0,
        capacity_load_ratio=0.75,
        dealership_csi=0.84,
        prior_delay_shock=0.0,
        prior_price_surprise_shock=0.0,
        declined_safety_jobs_count=0,
        dynamic_trust=0.70,
        days_since_last_service=160.0,
        seasonality_month=6,
        opt_in_sms=1,
        opt_in_whatsapp=1,
        opt_in_email=1,
        opt_in_call=1,
        expected_base_bill=350.0,
        p_in_window_schedule=P_IN_WINDOW_SCHEDULE,
        p_walkin_in_window=p_walkin,
    )
    for a in ACTIONS:
        expected_comp = (
            probs["p_book"][a]
            * probs["p_attend_given_book"][a]
            * probs["p_complete_given_attend"][a]
        )
        assert probs["p_complete"][a] == pytest.approx(expected_comp, abs=1e-12)
        expected_skip = (1.0 - P_IN_WINDOW_SCHEDULE * expected_comp) * (1.0 - p_walkin)
        assert probs["p_skip"][a] == pytest.approx(expected_skip, abs=1e-12)


def test_phase2_1_empirical_vs_ground_truth_clustered_ci(full_v2_conn: sqlite3.Connection) -> None:
    tw = pd.read_sql_query(
        "SELECT tw_id, customer_id, assigned_action, skip FROM target_windows WHERE is_mature = 1",
        full_v2_conn,
    )
    with gzip.open(DEFAULT_V2_GT_PATH, "rt", encoding="utf-8") as gz:
        gt = pd.read_csv(gz)
    df = tw.merge(gt, on=["tw_id", "customer_id", "assigned_action"])

    for a in ACTIONS:
        sub = df[df["assigned_action"] == a]
        obs_mean, ci_lo, ci_hi = _customer_clustered_bootstrap_ci(
            sub["customer_id"].to_numpy(),
            sub["skip"].to_numpy(dtype=float),
            n_boot=400,
            alpha=0.001,
            seed=42,
        )
        true_mean = float(sub[f"true_p_skip_{a}"].mean())
        assert ci_lo <= true_mean <= ci_hi, (
            f"Arm {a}: true_mean={true_mean:.4f} outside 99.9% clustered CI [{ci_lo:.4f}, {ci_hi:.4f}] "
            f"(obs_mean={obs_mean:.4f})"
        )

    # Verify treatment-effect ranking & positive Qini gain using corrected ground truth
    for a in ["reminder", "proof_flex_slot", "discount", "advisor_call"]:
        tau = df["true_p_skip_none"] - df[f"true_p_skip_{a}"]
        ranked = df.assign(tau=tau).sort_values("tau", ascending=False)
        top_q = ranked.iloc[: len(ranked) // 5]["tau"].mean()
        bot_q = ranked.iloc[-len(ranked) // 5 :]["tau"].mean()
        assert top_q > bot_q > -0.05


def test_phase2_1_five_seed_clustered_consistency(tmp_path: Path) -> None:
    frames = []
    for s in EVAL_SEEDS:
        db_p = tmp_path / f"v2_{s}.db"
        gt_p = tmp_path / f"v2_{s}_gt.csv.gz"
        meta_p = tmp_path / f"v2_{s}_meta.json"
        generate_v2_dataset(seed=s, n_customers=600, db_path=db_p, gt_path=gt_p, meta_path=meta_p)
        conn = sqlite3.connect(db_p)
        tw = pd.read_sql_query(
            "SELECT tw_id, customer_id, assigned_action, skip FROM target_windows WHERE is_mature = 1",
            conn,
        )
        conn.close()
        with gzip.open(gt_p, "rt", encoding="utf-8") as gz:
            gt = pd.read_csv(gz)
        m = tw.merge(gt, on=["tw_id", "assigned_action"])
        m["cluster_key"] = f"{s}_" + m["customer_id_x"].astype(str)
        frames.append(m)

    pooled = pd.concat(frames, ignore_index=True)
    for a in ACTIONS:
        sub = pooled[pooled["assigned_action"] == a]
        obs_mean, ci_lo, ci_hi = _customer_clustered_bootstrap_ci(
            sub["cluster_key"].to_numpy(),
            sub["skip"].to_numpy(dtype=float),
            n_boot=400,
            alpha=0.001,
            seed=123,
        )
        true_mean = float(sub[f"true_p_skip_{a}"].mean())
        assert ci_lo <= true_mean <= ci_hi, (
            f"5-seed pooled arm {a}: true={true_mean:.4f} outside [{ci_lo:.4f}, {ci_hi:.4f}] (obs={obs_mean:.4f})"
        )
