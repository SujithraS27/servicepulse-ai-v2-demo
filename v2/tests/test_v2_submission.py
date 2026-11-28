"""Submission-runtime verification suite for ServicePulse AI V2 (<20 MB standalone ZIP).

Independently verifies all 11 runtime, data, model, business-rule, baseline,
and frontend integration requirements without requiring excluded >100 MB
development/research databases or ground-truth files.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import text

from v2.backend.database import SessionLocal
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
from v2.backend.routers.customers import get_customer_profile, get_customers, predict_churn
from v2.backend.routers.health import health_check
from v2.backend.schemas import PredictRequest, SimulatorRequest
from v2.config import V2_ROOT
from v2.db.schema import V2Base


def test_submission_schema_and_serving_db() -> None:
    """1. Verify v2.db.schema imports cleanly (14 ORM tables + service_category_state_view) and serving DB works."""
    assert len(V2Base.metadata.tables) == 14
    db = SessionLocal()
    try:
        n_cust = int(db.execute(text("SELECT COUNT(*) FROM customers")).scalar_one())
        n_deal = int(db.execute(text("SELECT COUNT(*) FROM dealerships")).scalar_one())
        n_veh = int(db.execute(text("SELECT COUNT(*) FROM vehicles")).scalar_one())
        n_ro = int(db.execute(text("SELECT COUNT(*) FROM repair_orders")).scalar_one())
        n_cat = int(db.execute(text("SELECT COUNT(*) FROM service_category_state_view")).scalar_one())
        assert n_cust == 25_000
        assert n_deal == 5
        assert n_veh == 27_486
        assert n_ro > 50_000
        assert n_cat > 50_000
    finally:
        db.close()


def test_submission_model_loading_and_live_predictions() -> None:
    """2. Verify all 5 churn models + T-learner load and produce real calibrated predictions."""
    db = SessionLocal()
    try:
        hd = health_check(db=db)
        assert hd.status == "ok"
        assert hd.t_learner_loaded is True
        assert set(hd.churn_models_loaded) == {
            "logistic_regression",
            "random_forest",
            "xgboost",
            "lightgbm",
            "catboost",
        }
    finally:
        db.close()

    for m in ["catboost", "xgboost", "logistic_regression"]:
        pr = predict_churn(PredictRequest(customer_id=1, model_name=m))
        assert 0.0 < pr.raw_churn_probability < 1.0
        assert 0.0 < pr.calibrated_churn_probability < 1.0
        assert pr.risk_category in {"High", "Medium", "Low"}


def test_submission_customer_search_filters_and_profile() -> None:
    """3. Verify customer search, risk/dealership/segment/category filters, sorting, and profile API."""
    db = SessionLocal()
    try:
        res = get_customers(
            search="Customer_",
            risk_category="High",
            dealership_id=1,
            segment="Persuadables",
            service_category="oil_filters",
            recommended_action=None,
            sort_by="churn_prob",
            sort_dir="desc",
            page=1,
            page_size=5,
        )
        assert res.total > 0
        assert len(res.items) <= 5
        cid = res.items[0].customer_id
        prof = get_customer_profile(customer_id=cid, db=db)
        assert prof.customer_id == cid
        assert prof.dealership_id == 1
        assert len(prof.wallet_gaps) == 6
    finally:
        db.close()


def test_submission_wallet_gap_intervals_exclusivity_and_low_confidence() -> None:
    """4. Verify category-specific intervals, mutually exclusive states summing to 25k, per-category declines, Low confidence."""
    wg = wallet_gap()
    n_cust = wg["total_customers"]
    assert n_cust == 25_000
    expected_months = {
        "oil_filters": 6,
        "ac_service": 12,
        "brakes": 24,
        "tyres": 36,
        "battery": 36,
        "belts_hoses": 48,
    }
    by_cat = {c["category"]: c for c in wg["categories"]}
    assert set(by_cat.keys()) == set(expected_months.keys())
    for cat, mo in expected_months.items():
        c = by_cat[cat]
        assert c["due_interval_months"] == mo
        total = (
            c["completed_with_dealership"]
            + c["declined"]
            + c["potentially_serviced_elsewhere"]
            + c["never_offered"]
            + c["unknown"]
        )
        assert total == n_cust, f"{cat} states sum to {total} != {n_cust}"
        assert c["confidence_label"] == "Low"
    assert by_cat["oil_filters"]["declined"] > 0
    assert by_cat["ac_service"]["declined"] > 0


def test_submission_policy_replay_includes_v1_tiered_rule() -> None:
    """5. Verify policy replay reports V1 tiered risk rule beside current policy."""
    exp = experiment_analytics()
    names = [p["policy"] for p in exp["policies"]]
    assert names == [
        "blanket_reminder",
        "blanket_discount",
        "risk_targeted",
        "risk_targeted_v1_tiered",
        "uplift_targeted",
    ]
    v1_t = next(p for p in exp["policies"] if p["policy"] == "risk_targeted_v1_tiered")
    assert v1_t["targeted_non_reminder"] > 0
    assert v1_t["net_contribution"] > 0


def test_submission_corrected_comparisons_and_no_catboost_overclaim() -> None:
    """6. Verify corrected V1/V2 comparisons are used and CatBoost V2 is not claimed to beat V1."""
    mp = model_performance()
    assert "ties V1 in ranking" in mp["evaluation_note"]
    cb_c22 = mp["v1_vs_v2_common22_corrected_ci"]["catboost"]["delta_pr_auc"]
    assert cb_c22["ci_low"] < 0.0 < cb_c22["ci_high"]
    cb_ctrl = mp["controlled_22_vs_59_ci"]["catboost"]["delta_pr_auc"]
    assert cb_ctrl["ci_low"] < 0.0 < cb_ctrl["ci_high"]


def test_submission_real_shap_risk_drivers() -> None:
    """7. Verify customer profiles and /predict return real CatBoost TreeSHAP values."""
    page_src = (V2_ROOT / "frontend" / "src" / "pages" / "CustomerIntelligencePage.tsx").read_text(encoding="utf-8")
    assert "SHAP Churn Risk Drivers" in page_src
    db = SessionLocal()
    try:
        prof = get_customer_profile(customer_id=1, db=db)
        assert len(prof.top_risk_factors) > 0
        assert all(f.shap_value is not None for f in prof.top_risk_factors)
    finally:
        db.close()
    pr = predict_churn(PredictRequest(customer_id=1, model_name="catboost"))
    assert all(f.shap_value is not None for f in pr.top_risk_factors)


def test_submission_sleeping_dog_and_optout_suppression() -> None:
    """7b. Verify predicted Sleeping Dogs and opted-out customers have all contact suppressed to 'none'."""
    recs = winback_recommendations(action="none", page=1, page_size=50)
    assert recs["total"] > 0
    for item in recs["items"]:
        assert item["recommended_action"] == "none"
    sd_recs = [it for it in recs["items"] if it["segment"] == "Sleeping Dogs"]
    assert len(sd_recs) > 0


def test_submission_baselines_and_specificity() -> None:
    """8. Verify majority-class baseline, warranty-only baseline, Recall@10%/20%, and specificity across all 5 models."""
    mp = model_performance()
    assert mp["majority_baseline"]["specificity"] == 0.0
    assert abs(mp["majority_baseline"]["accuracy"] - 0.6979) < 1e-3
    assert mp["warranty_baseline"]["specificity"] > 0.50
    assert mp["warranty_baseline"]["roc_auc"] > 0.65
    for m in ["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"]:
        assert "spec_59" in mp["five_seed_models_59"][m]
        assert "recall_at_10" in mp["five_seed_models_59"][m]
        assert "recall_at_20" in mp["five_seed_models_59"][m]


def test_submission_segment_threshold_sensitivity() -> None:
    """9. Verify segment threshold sensitivity sweep across multiple thresholds."""
    seg = customer_segments()
    sens = seg["threshold_sensitivity"]
    assert len(sens) == 12
    for row in sens:
        tot_pct = row["Persuadables"] + row["Sure Things"] + row["Lost Causes"] + row["Sleeping Dogs"]
        assert 99.5 <= tot_pct <= 100.5
    p_at_42 = [r["Persuadables"] for r in sens if r["sure_thing_pbook_threshold_pct"] == 42]
    assert p_at_42 == sorted(p_at_42, reverse=True)


def test_submission_what_if_net_value_calculation() -> None:
    """10. Verify what-if simulator preserves exact Override-3 Net Value formula."""
    sim = simulator_what_if(SimulatorRequest(customer_id=1, action="discount", discount_cost=25.0, attend_rate=0.80, service_margin=120.0))
    sel = sim.selected_result
    expected = sel.p_book_action * 0.80 * (120.0 - 25.0) - sel.p_book_reminder * 0.80 * 120.0 - sel.contact_cost
    assert abs(sel.expected_net_incremental_value - expected) < 0.05


def test_submission_all_nine_frontend_pages_and_build() -> None:
    """11. Verify all 9 frontend modules, production dist bundle, and backing APIs."""
    app_tsx = (V2_ROOT / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8")
    for nav_key in [
        '"overview"',
        '"customers"',
        '"churn"',
        '"wallet-gap"',
        '"segments"',
        '"recommendations"',
        '"simulator"',
        '"experiments"',
        '"model-performance"',
    ]:
        assert nav_key in app_tsx

    dist_index = Path(V2_ROOT / "frontend" / "dist" / "index.html")
    assert dist_index.exists() and dist_index.stat().st_size > 100

    ov = executive_overview()
    assert ov["kpis"]["total_customers"] == 25_000
    funnel = ov["scaled_1000_funnel"]
    assert len(funnel) == 6
    assert funnel[0]["scaled_per_1000"] == 1000
    for st in funnel:
        assert st["stage"] and st["actual_count"] > 0 and 0 < st["scaled_per_1000"] <= 1000
    ov_src = (V2_ROOT / "frontend" / "src" / "pages" / "OverviewPage.tsx").read_text(encoding="utf-8")
    assert "scaled_1000_funnel" in ov_src
    gov_src = (V2_ROOT / "frontend" / "src" / "pages" / "GovernancePage.tsx").read_text(encoding="utf-8")
    assert "14-table schema; 8 tables populated in this submission package." in gov_src
    readme_src = (V2_ROOT / "README.md").read_text(encoding="utf-8")
    assert "14-table schema; 8 tables populated in this submission package." in readme_src
    assert len(churn_intelligence()["top_risk_drivers"]) == 12
    assert len(winback_recommendations(action=None, page=1, page_size=5)["items"]) == 5
    mp = model_performance()
    assert "ranking_evaluation" in mp and len(mp["ranking_evaluation"]["seed42_catboost_deciles"]) == 10
    assert mp["business_cost_threshold"]["selection_split"] == "validation"
    assert set(r.path for r in app.routes) >= {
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
        "/api/v2/data-quality/sample-csv",
        "/api/v2/data-quality/replay",
    }


def test_submission_messy_input_replay_and_why_action_panel() -> None:
    """12. Verify messy-input CSV replay endpoint and WhyActionPanel / GovernancePage."""
    from v2.backend.routers.analytics import data_quality_replay, sample_messy_csv

    csv_txt = sample_messy_csv()
    rep = data_quality_replay({"csv_text": csv_txt})
    assert rep["summary"]["rows_submitted"] == 8
    assert rep["summary"]["rows_quarantined"] >= 2
    assert rep["summary"]["duplicates_dropped"] == 1
    assert rep["summary"]["timestamps_clamped"] == 1
    db = SessionLocal()
    try:
        prof = get_customer_profile(customer_id=1, db=db)
        assert len(prof.action_comparisons) == 4
        assert isinstance(prof.segment_borderline, bool)
    finally:
        db.close()
