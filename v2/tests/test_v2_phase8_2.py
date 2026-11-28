"""Phase 8.2 validation tests: independent common-22 comparison, PIT reconstruction, and artifact integrity."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from v2.config import EVAL_SEEDS, V2_ROOT
from v2.evaluation.common_feature_adapter import (
    FEATURE_MAPPING_AUDIT,
    build_common_22_matrix,
    compute_customer_interval_lateness_pit,
)
from v2.evaluation.paired_comparison import SHARED_MODEL_FAMILIES
from v2.evaluation.run_phase8_2 import (
    fit_and_predict_v1_independent,
    fit_and_predict_v2_common_independent,
    paired_clustered_bootstrap_deltas_full,
)
from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS
from v2.features.point_in_time import BANNED_FEATURE_COLS
from v2.models.churn_pipeline import load_reminder_population

PHASE8_DIR = V2_ROOT / "artifacts" / "phase8"
PHASE8_2_DIR = V2_ROOT / "artifacts" / "phase8_2"


def test_common_22_schema_and_no_banned_columns() -> None:
    assert len(V1_FEATURE_COLUMNS) == 22
    assert BANNED_FEATURE_COLS.isdisjoint(set(V1_FEATURE_COLUMNS))
    rem_df, _ = load_reminder_population()
    X_corr = build_common_22_matrix(rem_df, use_reconstructed_lateness=True)
    assert list(X_corr.columns) == V1_FEATURE_COLUMNS
    assert len(X_corr) == len(rem_df) == 47_299


def test_pit_lateness_reconstruction_edge_cases() -> None:
    """Verify strict event_ts < obs AND recorded_ts < obs, deduplication, and missing history."""
    tw = pd.DataFrame({
        "customer_id": [1, 2, 3, 4],
        "observation_date": ["2024-06-01", "2024-06-01", "2024-06-01", "2024-06-01"],
    })
    ros = pd.DataFrame([
        # Customer 1: 3 valid ROs with gaps 100d, 130d -> mean=115d, days_late=[0, 15] -> frac=0.5, mean=7.5
        {"ro_id": 101, "customer_id": 1, "status": "completed", "event_ts": "2023-08-01", "recorded_ts": "2023-08-02"},
        {"ro_id": 102, "customer_id": 1, "status": "completed", "event_ts": "2023-11-09", "recorded_ts": "2023-11-10"},
        {"ro_id": 103, "customer_id": 1, "status": "completed", "event_ts": "2024-03-18", "recorded_ts": "2024-03-19"},
        # Duplicate ro_id 103 (must be deduplicated)
        {"ro_id": 103, "customer_id": 1, "status": "completed", "event_ts": "2024-03-18", "recorded_ts": "2024-03-19"},
        # Late-arriving event: event_ts < obs, but recorded_ts >= obs (must be excluded)
        {"ro_id": 104, "customer_id": 1, "status": "completed", "event_ts": "2024-05-20", "recorded_ts": "2024-06-05"},
        # Future / post-outcome RO (must be excluded)
        {"ro_id": 105, "customer_id": 1, "status": "completed", "event_ts": "2024-06-20", "recorded_ts": "2024-06-21"},
        # Reversed timestamp with future event_ts (must be excluded)
        {"ro_id": 106, "customer_id": 1, "status": "completed", "event_ts": "2024-06-10", "recorded_ts": "2024-05-01"},
        # Customer 2: only 1 prior RO -> missing history -> 0.0
        {"ro_id": 201, "customer_id": 2, "status": "completed", "event_ts": "2024-01-10", "recorded_ts": "2024-01-11"},
        # Customer 3: only cancelled ROs -> 0.0
        {"ro_id": 301, "customer_id": 3, "status": "cancelled", "event_ts": "2024-01-10", "recorded_ts": "2024-01-11"},
        # Customer 4: no ROs at all -> 0.0
    ])
    out = compute_customer_interval_lateness_pit(tw, ros)
    assert np.isclose(out.loc[0, "historical_late_fraction"], 0.5, atol=1e-6)
    assert np.isclose(out.loc[0, "mean_days_late"], 7.5, atol=1e-6)
    for idx in [1, 2, 3]:
        assert out.loc[idx, "historical_late_fraction"] == 0.0
        assert out.loc[idx, "mean_days_late"] == 0.0


def test_independent_v1_and_v2_execution_and_isolation() -> None:
    """Verify V1 and V2 execute independently without prediction sharing on identical splits."""
    rem_df, _ = load_reminder_population()
    X_corr = build_common_22_matrix(rem_df, use_reconstructed_lateness=True)

    v1 = fit_and_predict_v1_independent(X_corr, rem_df, split_col="split", seed=42)
    v2 = fit_and_predict_v2_common_independent(X_corr, rem_df, split_col="split", seed=42)

    for m in SHARED_MODEL_FAMILIES:
        p1 = v1[m]["p_te_cal"]
        p2 = v2[m]["p_te_cal"]
        assert not np.shares_memory(p1, p2)
        assert len(p1) == len(p2) == 8657
        if m in ("xgboost", "catboost"):
            # Distinct V1 vs V2 hyperparameters must yield genuinely different raw predictions
            assert np.max(np.abs(v2[m]["p_te_raw"] - v1[m]["p_te_raw"])) > 1e-4


def test_paired_clustered_bootstrap_full_math() -> None:
    cids = np.repeat(np.arange(40), 4)
    y = np.repeat(np.array([1] * 26 + [0] * 14), 4)
    rng = np.random.default_rng(7)
    p1r = np.clip(y * 0.5 + 0.25 + rng.normal(0, 0.08, 160), 0.05, 0.95)
    p2r = np.clip(y * 0.6 + 0.20 + rng.normal(0, 0.06, 160), 0.05, 0.95)
    ci = paired_clustered_bootstrap_deltas_full(cids, y, p1r, p2r, p1r, p2r, n_boot=50, seed=42)
    assert len(ci) == 11
    for k, v in ci.items():
        assert v["ci_low"] <= v["mean"] <= v["ci_high"], f"Bad CI ordering for {k}"


def test_phase8_2_artifacts_reconcile_and_phase8_preserved() -> None:
    """Verify saved Phase 8.2 artifacts match prediction arrays and Phase 8 expanded-59 is intact."""
    summary_path = PHASE8_2_DIR / "phase8_2_summary.json"
    assert summary_path.exists(), "Run `python -m v2.evaluation.run_phase8_2` first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["seeds"] == EVAL_SEEDS
    assert summary["shared_models_evaluated"] == SHARED_MODEL_FAMILIES
    assert set(summary["unavailable_v1_models"].keys()) == {"random_forest", "lightgbm"}
    assert set(summary["feature_mapping_audit"].keys()) == {"historical_late_fraction", "mean_days_late"}
    assert summary["independence_verification"]["all_pairs_distinct_memory"] is True

    corr_df = pd.read_csv(PHASE8_2_DIR / "common_22_corrected_per_seed.csv")
    prox_df = pd.read_csv(PHASE8_2_DIR / "common_22_proxy_per_seed.csv")
    ind_df = pd.read_csv(PHASE8_2_DIR / "prediction_independence_audit.csv")
    assert len(corr_df) == len(prox_df) == len(EVAL_SEEDS) * len(SHARED_MODEL_FAMILIES)
    assert len(ind_df) == 2 * len(EVAL_SEEDS) * len(SHARED_MODEL_FAMILIES)
    assert sorted(corr_df["seed"].unique().tolist()) == sorted(EVAL_SEEDS)

    # Reconcile saved .npz prediction arrays directly against CSV metrics for seed 42
    preds = np.load(PHASE8_2_DIR / "predictions" / "predictions_reconstructed_lateness.npz")
    y_test = preds["y_test"]
    for m in SHARED_MODEL_FAMILIES:
        row = corr_df[(corr_df["seed"] == 42) & (corr_df["model"] == m)].iloc[0]
        p1c = preds[f"s42_{m}_v1_cal"]
        p2c = preds[f"s42_{m}_v2_cal"]
        assert np.isclose(row["v1_pr_auc"], average_precision_score(y_test, p1c), atol=1e-6)
        assert np.isclose(row["v2_pr_auc"], average_precision_score(y_test, p2c), atol=1e-6)
        assert np.isclose(row["v1_roc_auc"], roc_auc_score(y_test, p1c), atol=1e-6)
        assert np.isclose(row["v2_roc_auc"], roc_auc_score(y_test, p2c), atol=1e-6)
        assert np.isclose(row["v1_cal_brier"], brier_score_loss(y_test, p1c), atol=1e-6)
        assert np.isclose(row["v2_cal_brier"], brier_score_loss(y_test, p2c), atol=1e-6)

    # Verify plots exist
    for pname in [
        "common22_independent_roc_pr.png",
        "common22_paired_deltas_ci.png",
        "common22_prediction_scatter_seed42.png",
    ]:
        p = PHASE8_2_DIR / "plots" / pname
        assert p.exists() and p.stat().st_size > 1000

    # Verify original Phase 8 expanded-59 artifacts are preserved untouched
    p8_summary = json.loads((PHASE8_DIR / "phase8_summary.json").read_text(encoding="utf-8"))
    assert p8_summary["paired_ci95_expanded_5seed"]["catboost"]["delta_pr_auc"]["mean"] == 0.0037
    assert (PHASE8_DIR / "expanded_59_per_seed.csv").exists()
