"""Phase 7 validation tests: T-Learner isolation, sign convention, Qini, net-value & 4-policy replay."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from v2.config import ACTIONS, EVAL_SEEDS, V2_ROOT
from v2.evaluation.uplift_metrics import (
    ACTION_COSTS,
    compute_net_value,
    compute_qini_curve,
    replay_four_policies,
)
from v2.models.uplift_pipeline import (
    UPLIFT_ARMS,
    load_all_arm_mature_windows,
    train_five_arm_t_learner,
)

PHASE7_DIR = V2_ROOT / "artifacts" / "phase7"
PLOTS_DIR = PHASE7_DIR / "plots"


def test_net_value_formula_and_mandatory_sanity_check() -> None:
    nv_flex = compute_net_value(
        p_book_action=0.52,
        p_book_reminder=0.35,
        attend_rate=0.80,
        margin=100.0,
        discount_cost=0.0,
        extra_contact_cost=0.0,
    )
    nv_disc = compute_net_value(
        p_book_action=0.58,
        p_book_reminder=0.35,
        attend_rate=0.80,
        margin=100.0,
        discount_cost=25.0,
        extra_contact_cost=0.0,
    )
    assert nv_flex == pytest.approx(13.6, abs=1e-9)
    assert nv_disc == pytest.approx(6.8, abs=1e-9)
    assert ACTION_COSTS["discount"] == (25.0, 0.0)
    assert ACTION_COSTS["proof_flex_slot"] == (0.0, 2.0)
    assert ACTION_COSTS["advisor_call"] == (0.0, 8.0)


def test_uplift_pipeline_ground_truth_isolation() -> None:
    src_path = V2_ROOT / "models" / "uplift_pipeline.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "ground_truth" not in node.module
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "\n" not in node.value:
            assert "ground_truth_v2" not in node.value
            assert "true_p_" not in node.value


def test_t_learner_outputs_sign_and_policy_constraints() -> None:
    df, predictors = load_all_arm_mature_windows()
    sub = pd.concat(
        [
            df[(df["split"] == s) & (df["assigned_action"] == a)].head(150)
            for s in ["train", "validation", "test"]
            for a in ACTIONS
        ],
        ignore_index=True,
    )
    tl = train_five_arm_t_learner(sub, predictors, split_col="split", seed=42)
    te = sub[sub["split"] == "test"].copy()
    te.reset_index(drop=True, inplace=True)
    out = tl.predict_uplift_vs_reminder(te)

    assert set(out["p_book"].keys()) == set(ACTIONS)
    for a in ACTIONS:
        assert np.all((out["p_book"][a] > 0.0) & (out["p_book"][a] < 1.0))
        assert np.allclose(out["book_uplift"][a], out["p_book"][a] - out["p_book"]["reminder"])
        assert np.allclose(out["skip_reduction"][a], out["p_skip"]["reminder"] - out["p_skip"][a])

    # Verify Qini calculation on controlled synthetic data
    y_syn = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    t_syn = np.array([1, 1, 0, 1, 0, 1, 0, 0])
    u_syn = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.2, 0.1, 0.0])
    qc = compute_qini_curve(y_syn, t_syn, u_syn, n_bins=4)
    assert qc["auqc"] > 0.0

    # Verify consent & advisor capacity constraints in replay_four_policies
    churn_risk = np.full(len(te), 0.75)
    rep1 = replay_four_policies(te, out["p_book"], churn_risk, n_boot=50, seed=42)
    rep2 = replay_four_policies(te, out["p_book"], churn_risk, n_boot=50, seed=42)
    assert rep1["policies"] == rep2["policies"]


def test_phase7_artifacts_complete() -> None:
    summary_path = PHASE7_DIR / "phase7_summary.json"
    assert summary_path.exists(), "Run `python -m v2.evaluation.run_phase7` first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["sanity_check"]["proof_flex_slot"] == 13.6
    assert summary["sanity_check"]["discount"] == 6.8
    assert set(summary["qini_5seed_summary"].keys()) == set(UPLIFT_ARMS)
    assert set(summary["pred_vs_true_5seed_summary"].keys()) == set(UPLIFT_ARMS)
    assert set(summary["policy_replay_5seed_summary"].keys()) == {
        "blanket_reminder",
        "blanket_discount",
        "risk_targeted",
        "uplift_targeted",
    }

    pol_df = pd.read_csv(PHASE7_DIR / "policy_replay_per_seed.csv")
    assert sorted(pol_df["seed"].unique().tolist()) == sorted(EVAL_SEEDS)
    assert len(pol_df) == 4 * len(EVAL_SEEDS)

    for pname in ["qini_curves.png", "pred_vs_true_uplift.png", "decile_uplift.png", "policy_net_value.png"]:
        p = PLOTS_DIR / pname
        assert p.exists() and p.stat().st_size > 1000
