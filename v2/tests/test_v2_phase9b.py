"""Phase 9B/9C comprehensive backend API tests for ServicePulse AI V2."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from v2.backend.main import app
from v2.backend.routers.analytics import (
    churn_intelligence,
    customer_segments,
    executive_overview,
    experiment_analytics,
    model_performance,
    simulator_what_if,
    wallet_gap,
    winback_recommendations,
)
from v2.backend.schemas import SimulatorRequest


def test_phase9b_all_analytics_routes_registered() -> None:
    paths = {r.path for r in app.routes}
    expected = {
        "/api/v2/health",
        "/api/v2/customers",
        "/api/v2/customers/{customer_id}",
        "/api/v2/predict",
        "/api/v2/overview",
        "/api/v2/churn-intelligence",
        "/api/v2/wallet-gap",
        "/api/v2/segments",
        "/api/v2/recommendations",
        "/api/v2/simulator/what-if",
        "/api/v2/experiments",
        "/api/v2/model-performance",
    }
    assert expected.issubset(paths)


def test_phase9b_overview_churn_wallet_segments_recommendations() -> None:
    ov = executive_overview()
    assert ov["kpis"]["total_customers"] > 20_000
    assert ov["kpis"]["high_risk_customers"] > 0
    assert len(ov["service_category_leakage"]) == 6
    assert len(ov["segment_distribution"]) == 4

    ci = churn_intelligence()
    assert len(ci["risk_tiers"]) == 3
    assert len(ci["top_risk_drivers"]) == 12
    assert ci["calibration_context"]["primary_model"] == "catboost"

    wg = wallet_gap()
    assert len(wg["categories"]) == 6
    n_cust = wg["total_customers"]
    for cat in wg["categories"]:
        s = (
            cat["completed_with_dealership"]
            + cat["declined"]
            + cat["potentially_serviced_elsewhere"]
            + cat["never_offered"]
            + cat["unknown"]
        )
        assert s == n_cust
        assert cat["confidence_label"] in {"Low", "N/A"}

    seg = customer_segments()
    assert {s["segment"] for s in seg["segments"]} == {"Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"}
    assert len(seg["threshold_sensitivity"]) >= 6

    rec = winback_recommendations(action=None, page=1, page_size=10)
    assert len(rec["action_summary"]) == 5
    assert len(rec["items"]) == 10


def test_phase9b_simulator_and_evaluation_artifacts() -> None:
    sim = simulator_what_if(
        SimulatorRequest(
            customer_id=1,
            action="proof_flex_slot",
            attend_rate=0.80,
            service_margin=100.0,
        )
    )
    assert sim.customer_id == 1
    assert len(sim.all_actions) == 4
    sel = sim.selected_result
    expected_nv = sel.p_book_action * 0.80 * (100.0 - sel.discount_cost) - sel.p_book_reminder * 0.80 * 100.0 - sel.contact_cost
    assert abs(sel.expected_net_incremental_value - expected_nv) < 0.05

    with pytest.raises(HTTPException) as exc_404:
        simulator_what_if(SimulatorRequest(customer_id=99_999_999, action="reminder"))
    assert exc_404.value.status_code == 404

    with pytest.raises(ValidationError):
        SimulatorRequest(customer_id=1, action="invalid_action")

    exp = experiment_analytics()
    assert len(exp["policies"]) == 5
    assert any(p["policy"] == "risk_targeted_v1_tiered" for p in exp["policies"])
    assert "simulated" in exp["simulated_label"].lower()

    mp = model_performance()
    assert set(mp["five_seed_models_59"].keys()) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
    }
    assert mp["majority_baseline"]["specificity"] == 0.0
    assert mp["warranty_baseline"]["roc_auc"] > 0.60
    assert len(mp["seed42_roc_curve"]) > 10
    assert len(mp["family_ablation_5seed"]) == 6
