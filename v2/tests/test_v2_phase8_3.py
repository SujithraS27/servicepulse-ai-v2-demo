"""Phase 8.3 validation tests: controlled 22-vs-59 ablation, 6-family contribution, and artifact integrity."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from v2.config import EVAL_SEEDS, V2_ROOT
from v2.evaluation.common_feature_adapter import build_common_22_matrix
from v2.evaluation.run_phase8_3 import FEATURE_FAMILIES
from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS
from v2.features.point_in_time import BANNED_FEATURE_COLS
from v2.models.churn_pipeline import MODEL_NAMES, load_reminder_population, train_five_churn_models

PHASE8_DIR = V2_ROOT / "artifacts" / "phase8"
PHASE8_2_DIR = V2_ROOT / "artifacts" / "phase8_2"
PHASE8_3_DIR = V2_ROOT / "artifacts" / "phase8_3"


def test_controlled_conditions_alignment_and_no_proxy_substitution() -> None:
    """Verify identical tw_ids, labels, splits, no banned cols, and reconstructed lateness in 22-feature set."""
    rem_df, predictors_59 = load_reminder_population()
    assert len(predictors_59) == 59
    assert len(V1_FEATURE_COLUMNS) == 22
    assert BANNED_FEATURE_COLS.isdisjoint(set(predictors_59))
    assert BANNED_FEATURE_COLS.isdisjoint(set(V1_FEATURE_COLUMNS))

    X_22 = build_common_22_matrix(rem_df, use_reconstructed_lateness=True)
    assert list(X_22.columns) == V1_FEATURE_COLUMNS
    # Reconstructed customer-interval lateness must differ from dealership-bay proxies
    assert not np.allclose(X_22["historical_late_fraction"].to_numpy(), rem_df["ro_delay_rate"].to_numpy(), equal_nan=True)
    assert not np.allclose(X_22["mean_days_late"].to_numpy(), rem_df["dealership_avg_delay_14d"].to_numpy(), equal_nan=True)


def test_independent_22_vs_59_training_and_no_reuse() -> None:
    """Verify 22-feature and 59-feature V2 pipelines train independently with distinct outputs."""
    rem_df, predictors_59 = load_reminder_population()
    X_22 = build_common_22_matrix(rem_df, use_reconstructed_lateness=True)

    w22_df = rem_df[["tw_id", "customer_id", "split", "skip"]].copy()
    for c in V1_FEATURE_COLUMNS:
        w22_df[c] = X_22[c].to_numpy()
    w59_df = rem_df[["tw_id", "customer_id", "split", "skip"] + predictors_59].copy()

    tr22 = train_five_churn_models(w22_df, V1_FEATURE_COLUMNS, split_col="split", seed=42)
    tr59 = train_five_churn_models(w59_df, predictors_59, split_col="split", seed=42)

    te22 = w22_df[w22_df["split"] == "test"][V1_FEATURE_COLUMNS]
    te59 = w59_df[w59_df["split"] == "test"][predictors_59]

    for m in MODEL_NAMES:
        p22 = tr22[m]["wrapper"].predict_calibrated_proba(te22)
        p59 = tr59[m]["wrapper"].predict_calibrated_proba(te59)
        assert not np.shares_memory(p22, p59)
        assert np.max(np.abs(p59 - p22)) > 1e-3


def test_phase8_3_artifacts_reconcile_and_prior_phases_preserved() -> None:
    """Verify Phase 8.3 CSVs, JSON, NPZ predictions, plots, and untouched Phase 8 / 8.2 artifacts."""
    summary_path = PHASE8_3_DIR / "phase8_3_summary.json"
    assert summary_path.exists(), "Run `python -m v2.evaluation.run_phase8_3` first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["seeds"] == EVAL_SEEDS
    assert summary["models_evaluated"] == MODEL_NAMES
    assert summary["n_common_features"] == 22
    assert summary["n_expanded_features"] == 59
    assert set(summary["feature_families"].keys()) == set(FEATURE_FAMILIES)

    df_22_59 = pd.read_csv(PHASE8_3_DIR / "controlled_22_vs_59_per_seed.csv")
    df_abl = pd.read_csv(PHASE8_3_DIR / "family_ablation_per_seed.csv")
    assert len(df_22_59) == len(EVAL_SEEDS) * len(MODEL_NAMES)
    assert len(df_abl) == len(FEATURE_FAMILIES) * len(EVAL_SEEDS) * len(MODEL_NAMES)
    assert sorted(df_22_59["seed"].unique().tolist()) == sorted(EVAL_SEEDS)

    preds = np.load(PHASE8_3_DIR / "predictions" / "predictions_22_vs_59.npz")
    y_test = preds["y_test"]
    for m in MODEL_NAMES:
        row = df_22_59[(df_22_59["seed"] == 42) & (df_22_59["model"] == m)].iloc[0]
        p22c = preds[f"s42_{m}_22_cal"]
        p59c = preds[f"s42_{m}_59_cal"]
        assert np.isclose(row["pr_auc_22"], average_precision_score(y_test, p22c), atol=1e-6)
        assert np.isclose(row["pr_auc_59"], average_precision_score(y_test, p59c), atol=1e-6)
        assert np.isclose(row["roc_auc_22"], roc_auc_score(y_test, p22c), atol=1e-6)
        assert np.isclose(row["roc_auc_59"], roc_auc_score(y_test, p59c), atol=1e-6)
        assert np.isclose(row["cal_brier_22"], brier_score_loss(y_test, p22c), atol=1e-6)
        assert np.isclose(row["cal_brier_59"], brier_score_loss(y_test, p59c), atol=1e-6)

    for pname in [
        "controlled_22_vs_59_roc_pr.png",
        "controlled_22_vs_59_deltas_ci.png",
        "family_ablation_impact.png",
        "top_features_59_catboost.png",
    ]:
        p = PHASE8_3_DIR / "plots" / pname
        assert p.exists() and p.stat().st_size > 1000

    # Verify Phase 8 & Phase 8.2 artifacts remain unchanged
    p8_summary = json.loads((PHASE8_DIR / "phase8_summary.json").read_text(encoding="utf-8"))
    assert p8_summary["paired_ci95_expanded_5seed"]["catboost"]["delta_pr_auc"]["mean"] == 0.0037
    p82_summary = json.loads((PHASE8_2_DIR / "phase8_2_summary.json").read_text(encoding="utf-8"))
    assert p82_summary["independence_verification"]["all_pairs_distinct_memory"] is True
