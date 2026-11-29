"""Tests for the additive Pilot Design & Readiness module and its 8 safeguards."""

from __future__ import annotations

from v2.backend.services.pilot_service import (
    PILOT_DISCLOSURE,
    compute_unequal_two_prop_sample_size,
    get_pilot_design_summary,
)


def test_unequal_two_prop_sample_size_formula_and_rounding():
    res_3pp = compute_unequal_two_prop_sample_size(baseline_rate=0.337, mde_pp=3.0, alpha=0.05, power=0.80, treatment_share=0.90)
    assert res_3pp["allocation_ratio_r"] == 9.0
    assert res_3pp["holdout_n"] == 2223
    assert res_3pp["treatment_n"] == 20001
    assert res_3pp["total_n"] == 22224

    res_5pp = compute_unequal_two_prop_sample_size(baseline_rate=0.337, mde_pp=5.0, alpha=0.05, power=0.80, treatment_share=0.90)
    assert res_5pp["holdout_n"] == 812
    assert res_5pp["treatment_n"] == 7305
    assert res_5pp["total_n"] == 8117

    # Also verify ~20,900 / ~7,650 approximation at ~30% baseline rate
    b30_3 = compute_unequal_two_prop_sample_size(baseline_rate=0.30, mde_pp=3.0, alpha=0.05, power=0.80, treatment_share=0.90)
    b30_5 = compute_unequal_two_prop_sample_size(baseline_rate=0.30, mde_pp=5.0, alpha=0.05, power=0.80, treatment_share=0.90)
    assert 20500 <= b30_3["total_n"] <= 21500
    assert 7400 <= b30_5["total_n"] <= 7900


def test_pilot_design_summary_safeguards():
    s1 = get_pilot_design_summary(seed=42, opt_out_stop_pp=1.5, advisor_cap_stop=15)
    s2 = get_pilot_design_summary(seed=42, opt_out_stop_pp=1.5, advisor_cap_stop=15)

    assert s1["disclosure"] == PILOT_DISCLOSURE

    # Deterministic 90:10 randomisation
    rp1 = s1["randomisation_preview"]
    rp2 = s2["randomisation_preview"]
    assert rp1["treatment_n"] == rp2["treatment_n"] == 22500
    assert rp1["holdout_n"] == rp2["holdout_n"] == 2500
    assert rp1["by_dealership"] == rp2["by_dealership"]
    assert rp1["by_risk_tier"] == rp2["by_risk_tier"]
    assert rp1["by_segment"] == rp2["by_segment"]
    assert len(rp1["by_dealership"]) == 5
    assert len(rp1["by_risk_tier"]) == 3
    assert len(rp1["by_segment"]) == 4

    # Readiness checklist never marks real dealership integration complete
    for item in s1["readiness_checklist"]:
        assert item["real_dealer_status"].startswith("Not Integrated")

    # Stop rules configurable and labelled Proposed (Unvalidated)
    by_id = {r["rule_id"]: r for r in s1["stop_rules"]}
    assert by_id["opt_out_spike"]["threshold_value"] == 1.5
    assert by_id["advisor_daily_cap"]["threshold_value"] == 15
    assert all(r["status"] == "Proposed (Unvalidated)" for r in s1["stop_rules"])
