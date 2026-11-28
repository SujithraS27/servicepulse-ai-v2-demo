"""Phase 9A backend vertical-slice tests for ServicePulse AI V2."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from v2.backend.database import SessionLocal
from v2.backend.main import app
from v2.backend.routers.customers import get_customer_profile, get_customers, predict_churn
from v2.backend.routers.health import health_check
from v2.backend.schemas import PredictRequest
from v2.backend.services.model_service import evaluate_customer_actions, get_expected_feature_names


@pytest.fixture(scope="module")
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_phase9a_routes_registered() -> None:
    paths = {r.path for r in app.routes}
    assert {"/api/v2/health", "/api/v2/customers", "/api/v2/customers/{customer_id}", "/api/v2/predict"}.issubset(paths)


def test_phase9a_health_and_customers_vertical_slice(db) -> None:
    # 1. Health endpoint
    hd = health_check(db=db)
    assert hd.status == "ok"
    assert hd.database_connected is True
    assert hd.customers_count == 25_000
    assert hd.t_learner_loaded is True
    assert set(hd.churn_models_loaded) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
    }

    # 2. Customer list + pagination + filters
    ld = get_customers(
        search=None,
        risk_category="High",
        dealership_id=None,
        segment=None,
        service_category=None,
        recommended_action=None,
        sort_by="churn_prob",
        sort_dir="desc",
        page=1,
        page_size=5,
    )
    assert ld.total > 0
    assert len(ld.items) == 5
    first_cid = ld.items[0].customer_id
    assert ld.items[0].risk_category == "High"

    # 3. Customer profile drilldown
    pd_res = get_customer_profile(customer_id=first_cid, db=db)
    assert pd_res.customer_id == first_cid
    assert len(pd_res.top_risk_factors) > 0
    assert len(pd_res.wallet_gaps) == 6
    assert pd_res.recommendation.recommended_action in {
        "none",
        "reminder",
        "proof_flex_slot",
        "discount",
        "advisor_call",
    }

    # 4. Live prediction endpoint by customer_id
    pr_res = predict_churn(PredictRequest(customer_id=first_cid, model_name="catboost"))
    assert 0.0 < pr_res.calibrated_churn_probability < 1.0
    assert pr_res.model_name == "catboost"

    # 5. Feature validation error handling (422 on incomplete feature dict, Pydantic error on bad model_name)
    with pytest.raises(HTTPException) as exc_inf:
        predict_churn(PredictRequest(features={"vehicle_age": 5.0}))
    assert exc_inf.value.status_code == 422

    with pytest.raises(ValidationError):
        PredictRequest(customer_id=first_cid, model_name="invalid_model")

    # 6. Unknown customer 404
    with pytest.raises(HTTPException) as exc_nf:
        get_customer_profile(customer_id=99_999_999, db=db)
    assert exc_nf.value.status_code == 404


def test_phase9a_consent_gating_and_net_value_formula() -> None:
    assert len(get_expected_feature_names()) == 59
    p_book = {
        "none": 0.25,
        "reminder": 0.35,
        "proof_flex_slot": 0.52,
        "discount": 0.58,
        "advisor_call": 0.55,
    }
    chosen_opt, _ = evaluate_customer_actions(p_book, True, True, True, True)
    assert chosen_opt == "none"

    chosen_call, comps = evaluate_customer_actions(p_book, False, False, True, False)
    comp_map = {c["action"]: c for c in comps}
    assert comp_map["discount"]["eligible"] is False
    assert comp_map["proof_flex_slot"]["eligible"] is False
    assert comp_map["advisor_call"]["eligible"] is True
    assert chosen_call == "advisor_call"

    _, comps_flex = evaluate_customer_actions(p_book, True, True, False, False, attend_rate=0.80, service_margin=100.0)
    flex_nv = next(c["expected_net_incremental_value"] for c in comps_flex if c["action"] == "proof_flex_slot")
    assert abs(flex_nv - ((0.52 - 0.35) * 0.80 * 100.0 - 2.0)) < 0.02
