"""Phase 5 validation tests: 5-model churn pipeline, calibration, thresholds, clustered CI & isolation."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from v2.config import EVAL_SEEDS, V2_ROOT
from v2.evaluation.metrics import (
    compute_classification_metrics,
    compute_ece,
    customer_clustered_bootstrap_ci,
)
from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS, map_v2_to_v1_features, run_v1_churn_on_v2_splits
from v2.features.point_in_time import BANNED_FEATURE_COLS
from v2.models.churn_pipeline import (
    MODEL_NAMES,
    load_reminder_population,
    select_val_f1_threshold,
    train_five_churn_models,
)


def test_reminder_only_population_and_exclusions() -> None:
    rem_df, predictors = load_reminder_population()
    assert (rem_df["assigned_action"] == "reminder").all()
    assert (rem_df["is_mature"] == 1).all()
    assert BANNED_FEATURE_COLS.isdisjoint(set(predictors))
    assert "assigned_action" not in predictors
    assert "skip" not in predictors
    assert "customer_id" not in predictors
    assert len(predictors) == 59

    # Confirm v2/models/ never imports or reads ground_truth
    models_dir = V2_ROOT / "models"
    for py_file in models_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "ground_truth" not in node.module
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "\n" not in node.value:
                assert "ground_truth_v2" not in node.value
                assert "true_p_" not in node.value


def test_train_only_preprocessing_and_test_isolation() -> None:
    rem_df, predictors = load_reminder_population()
    # Subsample deterministically preserving all 4 splits for fast unit test
    sub = pd.concat(
        [rem_df[rem_df["split"] == s].head(400) for s in ["train", "validation", "calibration", "test"]],
        ignore_index=True,
    )
    res_a = train_five_churn_models(sub, predictors, split_col="split", seed=42)

    # Corrupt test labels & test vehicle_age — training, preprocessing, calibration & threshold must be identical!
    sub_corrupt = sub.copy()
    te_mask = sub_corrupt["split"] == "test"
    sub_corrupt.loc[te_mask, "skip"] = 1 - sub_corrupt.loc[te_mask, "skip"]
    sub_corrupt.loc[te_mask, "vehicle_age"] = np.nan
    res_b = train_five_churn_models(sub_corrupt, predictors, split_col="split", seed=42)

    for m in MODEL_NAMES:
        assert res_a[m]["best_calibrator"] == res_b[m]["best_calibrator"]
        assert res_a[m]["threshold_val_f1"] == res_b[m]["threshold_val_f1"]
        for k in res_a[m]["cal_cv_brier"]:
            assert res_a[m]["cal_cv_brier"][k] == pytest.approx(res_b[m]["cal_cv_brier"][k], abs=1e-12)

    # Verify LogisticRegression imputer used TRAIN median for vehicle_age (not test median)
    lr_prep = res_a["logistic_regression"]["wrapper"].preprocessor
    num_imputer = lr_prep.named_transformers_["num"].named_steps["imputer"]
    num_cols = [c for c in predictors if c != "dealership_id"]
    vage_idx = num_cols.index("vehicle_age")
    expected_train_med = float(sub.loc[sub["split"] == "train", "vehicle_age"].median())
    assert num_imputer.statistics_[vage_idx] == pytest.approx(expected_train_med, abs=1e-6)


def test_controlled_metrics_and_clustered_bootstrap() -> None:
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.4])
    m = compute_classification_metrics(y, p, threshold=0.50)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["specificity"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert 0.0 <= compute_ece(y, p, n_bins=5) <= 0.3

    # Clustered bootstrap: 40 customers, each with 5 identical rows
    cids = np.repeat(np.arange(40), 5)
    yb = np.repeat(np.array([1] * 28 + [0] * 12), 5)
    pb = np.clip(yb * 0.75 + 0.12 + np.random.default_rng(7).normal(0, 0.05, size=200), 0.05, 0.95)
    ci = customer_clustered_bootstrap_ci(cids, yb, pb, threshold=0.50, n_boot=100, seed=42)
    assert ci["pr_auc"]["ci_low"] <= ci["pr_auc"]["mean"] <= ci["pr_auc"]["ci_high"]
    assert ci["brier"]["ci_low"] <= ci["brier"]["mean"] <= ci["brier"]["ci_high"]


def test_v1_adapter_alignment() -> None:
    rem_df, _ = load_reminder_population()
    sub = pd.concat(
        [rem_df[rem_df["split"] == s].head(300) for s in ["train", "validation", "calibration", "test"]],
        ignore_index=True,
    )
    X_v1 = map_v2_to_v1_features(sub)
    assert list(X_v1.columns) == V1_FEATURE_COLUMNS
    assert len(X_v1) == len(sub)
    v1_out = run_v1_churn_on_v2_splits(sub, split_col="split", seed=42)
    assert set(v1_out.keys()) == {"v1_logistic_regression", "v1_xgboost", "v1_catboost"}
    for m in v1_out.values():
        assert m["n"] == 300


def test_phase5_artifacts_exist_and_complete() -> None:
    metrics_dir = V2_ROOT / "artifacts" / "metrics"
    summary_path = metrics_dir / "phase5_summary.json"
    assert summary_path.exists(), "Run `python -m v2.evaluation.run_phase5` first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert set(summary["five_seed_summary"].keys()) == set(MODEL_NAMES)
    assert set(summary["cold_start_seed42"].keys()) == set(MODEL_NAMES)
    assert set(summary["seed42_clustered_ci_95"].keys()) == set(MODEL_NAMES)
    assert "pr_auc" in summary["latent_oracle_test"]
    assert set(summary["v1_v2_paired_summary"].keys()) == {"logistic_regression", "xgboost", "catboost"}

    per_seed = pd.read_csv(metrics_dir / "phase5_per_seed.csv")
    assert sorted(per_seed["seed"].unique().tolist()) == sorted(EVAL_SEEDS)
    assert len(per_seed) == len(EVAL_SEEDS) * len(MODEL_NAMES)

    for plot_name in ["roc_curves.png", "pr_curves.png", "calibration_curves.png", "feature_importance.png"]:
        assert (metrics_dir / plot_name).exists()


def test_phase5_2_calibrated_threshold_consistency() -> None:
    """Verify threshold_val_f1 comes from calibrated validation probs (not raw), and raw vs cal differ."""
    # 1. Synthetic probability example showing calibration shifts optimal F1 threshold
    y_syn = np.array([0] * 50 + [1] * 50)
    # Uncalibrated probs compressed in [0.10, 0.40]
    p_raw_syn = np.linspace(0.10, 0.40, 100)
    # Calibrated probs mapped to [0.20, 0.85]
    p_cal_syn = np.linspace(0.20, 0.85, 100)
    thr_raw_syn = select_val_f1_threshold(y_syn, p_raw_syn)
    thr_cal_syn = select_val_f1_threshold(y_syn, p_cal_syn)
    assert thr_raw_syn != thr_cal_syn

    # 2. Pipeline check across all 5 models: wrapper.threshold_val_f1 == select_val_f1_threshold(y_va, p_va_cal)
    rem_df, predictors = load_reminder_population()
    sub = pd.concat(
        [rem_df[rem_df["split"] == s].head(400) for s in ["train", "validation", "calibration", "test"]],
        ignore_index=True,
    )
    va_df = sub[sub["split"] == "validation"]
    X_va, y_va = va_df[predictors], va_df["skip"].to_numpy(dtype=int)

    res = train_five_churn_models(sub, predictors, split_col="split", seed=42)
    for m in MODEL_NAMES:
        w = res[m]["wrapper"]
        expected_cal_thr = select_val_f1_threshold(y_va, w.predict_calibrated_proba(X_va))
        expected_raw_thr = select_val_f1_threshold(y_va, w.predict_raw_proba(X_va))
        assert w.threshold_val_f1 == pytest.approx(expected_cal_thr, abs=1e-12)
        assert w.threshold_val_f1_raw == pytest.approx(expected_raw_thr, abs=1e-12)
