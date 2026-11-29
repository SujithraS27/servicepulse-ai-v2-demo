"""18 tests for the isolated simulated closed-loop feedback cycle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from v2.closed_loop.bandit import EpsilonGreedyBandit, determine_eligible_actions
from v2.closed_loop.config import CLOSED_LOOP_DISCLOSURE, ClosedLoopConfig
from v2.closed_loop.evaluator import evaluate_heldout_ipw_qini, evaluate_monthly_holdout
from v2.closed_loop.retrainer import evaluate_promotion_gate, verify_no_leakage
from v2.closed_loop.service import get_closed_loop_summary
from v2.config import ACTIONS, EVAL_SEEDS, V2_ROOT


def test_config_bounds():
    cfg = ClosedLoopConfig(epsilon=0.05)
    assert cfg.epsilon == 0.05
    with pytest.raises(ValueError):
        ClosedLoopConfig(epsilon=0.01)
    with pytest.raises(ValueError):
        ClosedLoopConfig(epsilon=0.20)
    with pytest.raises(ValueError):
        ClosedLoopConfig(holdout_rate=0.001)


def test_canonical_five_actions_preserved():
    assert ACTIONS == ["none", "reminder", "proof_flex_slot", "discount", "advisor_call"]
    b = EpsilonGreedyBandit(epsilon=0.05)
    assert list(b.arms.keys()) == ACTIONS


def test_sleeping_dog_blocks_exploration():
    eligible, consent_ok, is_sd = determine_eligible_actions(
        sms_consent=1,
        email_consent=1,
        call_consent=1,
        min_uplift_vs_reminder=-0.04,
        max_uplift_vs_reminder=0.005,
        advisor_cap_remaining=10,
    )
    assert consent_ok is True
    assert is_sd is True
    assert eligible == ["none"]

    b = EpsilonGreedyBandit(epsilon=0.10)
    rng = np.random.default_rng(42)
    sel = b.select_action(
        model_net_values={a: 10.0 for a in ACTIONS},
        eligible_actions=eligible,
        consent_ok=consent_ok,
        is_sleeping_dog=is_sd,
        rng=rng,
    )
    assert sel["action"] == "none"
    assert sel["propensity"] == 1.0
    assert sel["is_explored"] is False
    assert sel["guardrail_blocked"] is True


def test_opted_out_blocks_exploration():
    eligible, consent_ok, is_sd = determine_eligible_actions(
        sms_consent=0,
        email_consent=0,
        call_consent=0,
        min_uplift_vs_reminder=0.05,
        max_uplift_vs_reminder=0.10,
        advisor_cap_remaining=10,
    )
    assert consent_ok is False
    assert is_sd is False
    assert eligible == ["none"]


def test_missing_digital_consent_only_allows_call_or_none():
    eligible, consent_ok, is_sd = determine_eligible_actions(
        sms_consent=0,
        email_consent=0,
        call_consent=1,
        min_uplift_vs_reminder=0.01,
        max_uplift_vs_reminder=0.05,
        advisor_cap_remaining=5,
    )
    assert consent_ok is True
    assert is_sd is False
    assert eligible == ["none", "advisor_call"]


def test_advisor_capacity_cap_blocks_advisor_call():
    eligible, _, _ = determine_eligible_actions(
        sms_consent=1,
        email_consent=0,
        call_consent=1,
        min_uplift_vs_reminder=0.01,
        max_uplift_vs_reminder=0.05,
        advisor_cap_remaining=0,
    )
    assert "advisor_call" not in eligible
    assert "discount" in eligible


def test_nv_le_zero_falls_back_to_reminder():
    b = EpsilonGreedyBandit(epsilon=0.05)
    # Force exploitation branch by setting epsilon=0.0 on bandit instance after init
    b.epsilon = 0.0
    rng = np.random.default_rng(7)
    sel = b.select_action(
        model_net_values={"none": 0.0, "reminder": 0.0, "proof_flex_slot": -2.0, "discount": -5.0, "advisor_call": -8.0},
        model_abs_values={"none": 25.0, "reminder": 35.0, "proof_flex_slot": 33.0, "discount": 30.0, "advisor_call": 27.0},
        eligible_actions=ACTIONS,
        consent_ok=True,
        is_sleeping_dog=False,
        rng=rng,
    )
    assert sel["base_action"] == "reminder"
    assert sel["action"] == "reminder"


def test_propensity_logging_exact():
    b = EpsilonGreedyBandit(epsilon=0.08)
    rng = np.random.default_rng(123)
    eligible = ["none", "reminder", "proof_flex_slot", "discount"]
    k = 3  # active_candidates count
    nvs = {"none": 0.0, "reminder": 0.0, "proof_flex_slot": 4.0, "discount": 1.0}
    abs_v = {"none": 20.0, "reminder": 30.0, "proof_flex_slot": 34.0, "discount": 31.0}
    for _ in range(50):
        sel = b.select_action(
            model_net_values=nvs,
            model_abs_values=abs_v,
            eligible_actions=eligible,
            consent_ok=True,
            is_sleeping_dog=False,
            rng=rng,
        )
        if sel["is_explored"]:
            assert pytest.approx(sel["propensity"], abs=1e-9) == 0.08 / k
        else:
            assert pytest.approx(sel["propensity"], abs=1e-9) == (1.0 - 0.08) + (0.08 / k)


def test_ipw_bandit_updates_only_on_matured_records():
    b = EpsilonGreedyBandit(epsilon=0.05)
    n_upd = b.update_matured(
        [
            {"chosen_action": "discount", "propensity": 0.5, "realized_net_value": 95.0},
            {"chosen_action": "discount", "propensity": 0.5, "realized_net_value": -25.0},
        ]
    )
    assert n_upd == 2
    assert pytest.approx(b.effective_sample_sizes()["discount"], abs=1e-6) == 2.0
    assert pytest.approx(b.arm_estimates()["discount"], abs=1e-6) == 35.0
    assert b.effective_sample_sizes()["reminder"] == 0.0


def test_verify_no_leakage_rejects_future_mature_date():
    df = pd.DataFrame({"outcome_mature_date": ["2025-02-01", "2025-03-10"]})
    with pytest.raises(AssertionError, match="Temporal leakage"):
        verify_no_leakage(df, pd.Timestamp("2025-03-01"), ["days_since_last_service"])


def test_verify_no_leakage_rejects_banned_and_gt_cols():
    df = pd.DataFrame({"outcome_mature_date": ["2025-01-01"]})
    with pytest.raises(AssertionError, match="Banned"):
        verify_no_leakage(df, pd.Timestamp("2025-02-01"), ["customer_id", "days_since_last_service"])
    with pytest.raises(AssertionError, match="Ground-truth"):
        verify_no_leakage(df, pd.Timestamp("2025-02-01"), ["true_p_book_reminder"])


def test_promotion_gate_blocks_low_ess():
    cfg = ClosedLoopConfig()
    dec = evaluate_promotion_gate(
        incumbent_metrics={"pr_auc": 0.81, "brier": 0.19},
        challenger_metrics={"pr_auc": 0.82, "brier": 0.18},
        val_rows=5000,
        ess_by_arm={a: (10.0 if a == "advisor_call" else 50.0) for a in ACTIONS},
        dq_ok=True,
        dq_issues=[],
        config=cfg,
    )
    assert dec.promoted is False
    assert "insufficient_effective_sample_size" in dec.reason


def test_promotion_gate_blocks_pr_auc_and_brier_regression():
    cfg = ClosedLoopConfig()
    dec = evaluate_promotion_gate(
        incumbent_metrics={"pr_auc": 0.81, "brier": 0.190},
        challenger_metrics={"pr_auc": 0.80, "brier": 0.195},
        val_rows=5000,
        ess_by_arm={a: 50.0 for a in ACTIONS},
        dq_ok=True,
        dq_issues=[],
        config=cfg,
    )
    assert dec.promoted is False
    assert "pr_auc_regression" in dec.reason
    assert "brier_regression" in dec.reason


def test_promotion_gate_passes_valid_challenger():
    cfg = ClosedLoopConfig()
    dec = evaluate_promotion_gate(
        incumbent_metrics={"pr_auc": 0.810, "brier": 0.196},
        challenger_metrics={"pr_auc": 0.812, "brier": 0.195},
        val_rows=5000,
        ess_by_arm={a: 45.0 for a in ACTIONS},
        dq_ok=True,
        dq_issues=[],
        config=cfg,
    )
    assert dec.promoted is True
    assert dec.reason == "all_gates_passed"


def test_monthly_holdout_eval_and_cis():
    rows = []
    for i in range(180):
        rows.append(
            {
                "customer_id": i,
                "group": "policy",
                "realized_completed": 1 if i % 2 == 0 else 0,
                "realized_net_value": 40.0 if i % 2 == 0 else -5.0,
                "exploration_cost": 2.0 if i < 10 else 0.0,
                "is_explored": i < 10,
                "guardrail_blocked": False,
            }
        )
    for i in range(180, 220):
        rows.append(
            {
                "customer_id": i,
                "group": "holdout",
                "realized_completed": 1 if i % 4 == 0 else 0,
                "realized_net_value": 30.0 if i % 4 == 0 else 0.0,
                "exploration_cost": 0.0,
                "is_explored": False,
                "guardrail_blocked": False,
            }
        )
    res = evaluate_monthly_holdout(pd.DataFrame(rows), seed=42, n_boot=50)
    assert res["policy_size"] == 180
    assert res["holdout_size"] == 40
    assert res["exploration_cost"] == 20.0
    lift = res["completion_rate_lift"]
    assert lift["ci_low"] <= lift["point"] <= lift["ci_high"]


def test_ipw_qini_unavailable_on_small_sample():
    df = pd.DataFrame(
        {
            "chosen_action": ["discount"] * 20 + ["reminder"] * 20,
            "propensity": [0.5] * 40,
            "realized_completed": [1, 0] * 20,
        }
    )
    res = evaluate_heldout_ipw_qini(df, np.linspace(0.0, 0.1, 40), min_samples=200)
    assert res["available"] is False


def test_artifacts_exist_and_zero_leakage_months_1_to_3():
    art_dir = V2_ROOT.parent / "artifacts" / "closed_loop"
    summary_path = art_dir / "closed_loop_summary.json"
    csv_path = art_dir / "closed_loop_monthly_metrics.csv"
    assert summary_path.exists()
    assert csv_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["disclosure"] == CLOSED_LOOP_DISCLOSURE
    assert summary["config"]["seeds"] == EVAL_SEEDS
    assert len(summary["monthly_summary"]) == 6
    for m in summary["monthly_summary"][:3]:
        assert m["matured_feedback_mean"] == 0.0
        assert m["promotions_across_seeds"] == 0


def test_closed_loop_endpoint_and_frozen_models_untouched():
    summary = get_closed_loop_summary()
    assert summary["available"] is True
    assert summary["disclosure"] == CLOSED_LOOP_DISCLOSURE
    assert len(summary["monthly_summary"]) == 6
    assert (V2_ROOT / "artifacts" / "models" / "churn_bundle_seed42.joblib").exists()
    assert (V2_ROOT / "artifacts" / "models" / "t_learner_seed42.joblib").exists()
