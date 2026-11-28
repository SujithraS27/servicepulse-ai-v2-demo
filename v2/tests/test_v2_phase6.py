"""Phase 6 validation tests: ablation, subgroup, cold-start, paired V1/V2 & plot artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from v2.config import EVAL_SEEDS, V2_ROOT
from v2.models.churn_pipeline import MODEL_NAMES

PHASE6_DIR = V2_ROOT / "artifacts" / "phase6"
PLOTS_DIR = PHASE6_DIR / "plots"


def test_phase6_artifacts_and_plots_complete() -> None:
    summary_path = PHASE6_DIR / "phase6_summary.json"
    assert summary_path.exists(), "Run `python -m v2.evaluation.run_phase6` first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert "majority_always_skip" in summary["baselines_test"]
    assert "minority_always_return" in summary["baselines_test"]
    assert set(summary["probability_separation_seed42"].keys()) == set(MODEL_NAMES)
    assert set(summary["error_profile_catboost_seed42"].keys()) == {"TP", "TN", "FP", "FN"}
    assert set(summary["cold_start_5seed_summary"].keys()) == set(MODEL_NAMES)
    assert set(summary["v1_v2_expanded_paired_ci95_seed42"].keys()) == {"logistic_regression", "xgboost", "catboost"}

    ab_df = pd.read_csv(PHASE6_DIR / "ablation_per_seed.csv")
    assert len(ab_df) == 7 * len(EVAL_SEEDS)
    assert sorted(ab_df["seed"].unique().tolist()) == sorted(EVAL_SEEDS)

    cs_df = pd.read_csv(PHASE6_DIR / "cold_start_per_seed.csv")
    assert len(cs_df) == len(MODEL_NAMES) * len(EVAL_SEEDS)

    sub_df = pd.read_csv(PHASE6_DIR / "subgroup_analysis.csv")
    assert {"dealership_id", "test_month", "warranty_active_flag", "history_group", "latent_risk_tercile"}.issubset(
        set(sub_df["dimension"].unique())
    )

    common_df = pd.read_csv(PHASE6_DIR / "v1_v2_common_22_paired.csv")
    assert len(common_df) == len(EVAL_SEEDS)

    expected_plots = [
        "01_accuracy_vs_baselines.png",
        "02_pr_curves.png",
        "03_roc_curves.png",
        "04_confusion_matrices.png",
        "05_threshold_sensitivity.png",
        "06_calibration_reliability.png",
        "07_feature_ablation.png",
        "08_subgroup_performance.png",
        "09_longitudinal_vs_cold_start.png",
        "10_v1_vs_v2_paired.png",
    ]
    for p_name in expected_plots:
        p = PLOTS_DIR / p_name
        assert p.exists() and p.stat().st_size > 1000, f"Missing or empty plot: {p}"
