"""Phase 8 validation tests: paired V1 vs V2 comparison, CIs, cold-start & reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from v2.config import EVAL_SEEDS, V2_ROOT
from v2.evaluation.paired_comparison import SHARED_MODEL_FAMILIES, paired_clustered_bootstrap_deltas
from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS, map_v2_to_v1_features
from v2.models.churn_pipeline import load_reminder_population

PHASE8_DIR = V2_ROOT / "artifacts" / "phase8"
PLOTS_DIR = PHASE8_DIR / "plots"


def test_phase8_population_and_schemas() -> None:
    rem_df, predictors = load_reminder_population()
    assert len(predictors) == 59
    X_v1 = map_v2_to_v1_features(rem_df)
    assert list(X_v1.columns) == V1_FEATURE_COLUMNS
    assert len(X_v1) == len(rem_df) == 47_299

    cs_tr = set(rem_df.loc[rem_df["cold_start_split"] == "train", "customer_id"])
    cs_te = set(rem_df.loc[rem_df["cold_start_split"] == "test", "customer_id"])
    assert cs_tr.isdisjoint(cs_te)


def test_paired_clustered_bootstrap_ci_math() -> None:
    cids = np.repeat(np.arange(50), 4)
    y = np.repeat(np.array([1] * 32 + [0] * 18), 4)
    rng = np.random.default_rng(10)
    p1 = np.clip(y * 0.6 + 0.2 + rng.normal(0, 0.08, 200), 0.05, 0.95)
    p2 = np.clip(y * 0.7 + 0.15 + rng.normal(0, 0.06, 200), 0.05, 0.95)
    ci = paired_clustered_bootstrap_deltas(cids, y, p1, p2, n_boot=100, seed=42)
    for k, v in ci.items():
        assert v["ci_low"] <= v["mean"] <= v["ci_high"], f"Bad CI ordering on {k}"


def test_phase8_artifacts_and_plots_complete() -> None:
    summary_path = PHASE8_DIR / "phase8_summary.json"
    assert summary_path.exists(), "Run `python -m v2.evaluation.run_phase8` first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["shared_models_evaluated"] == SHARED_MODEL_FAMILIES
    assert set(summary["unavailable_v1_models"].keys()) == {"random_forest", "lightgbm"}
    assert set(summary["paired_ci95_expanded_5seed"].keys()) == set(SHARED_MODEL_FAMILIES)
    assert set(summary["paired_ci95_cold_start_5seed"].keys()) == set(SHARED_MODEL_FAMILIES)

    for fname in ["common_22_per_seed.csv", "expanded_59_per_seed.csv", "cold_start_paired_per_seed.csv"]:
        df = pd.read_csv(PHASE8_DIR / fname)
        assert sorted(df["seed"].unique().tolist()) == sorted(EVAL_SEEDS)
        assert len(df) == len(EVAL_SEEDS) * len(SHARED_MODEL_FAMILIES)

    for pname in ["common_vs_expanded_roc_pr.png", "paired_deltas_ci.png", "calibration_v1_vs_v2.png", "cold_start_v1_vs_v2.png"]:
        p = PLOTS_DIR / pname
        assert p.exists() and p.stat().st_size > 1000
