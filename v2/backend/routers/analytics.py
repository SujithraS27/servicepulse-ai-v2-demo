"""Analytics, Wallet-Gap, Segments, Recommendations, Simulator, Experiments & Model Performance routers."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import PlainTextResponse

from v2.backend.schemas import SimulatorRequest, SimulatorResponse
from v2.backend.services.analytics_service import (
    get_churn_intelligence,
    get_executive_overview,
    get_experiment_analytics,
    get_model_performance,
    get_recommendations_queue,
    get_sample_messy_csv,
    get_segments_summary,
    get_wallet_gap_summary,
    replay_messy_csv,
    run_what_if_simulation,
)

router = APIRouter(prefix="/api/v2", tags=["Analytics & Intelligence"])


@router.get("/overview")
def executive_overview() -> Dict[str, Any]:
    return get_executive_overview()


@router.get("/churn-intelligence")
def churn_intelligence() -> Dict[str, Any]:
    return get_churn_intelligence()


@router.get("/wallet-gap")
def wallet_gap() -> Dict[str, Any]:
    return get_wallet_gap_summary()


@router.get("/segments")
def customer_segments() -> Dict[str, Any]:
    return get_segments_summary()


from v2.backend.services.worklist_service import get_recommendations_worklist_csv


@router.get("/recommendations")
def winback_recommendations(
    action: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=1, le=100),
) -> Dict[str, Any]:
    return get_recommendations_queue(action=action, page=page, page_size=page_size)


@router.get("/recommendations/worklist.csv", response_class=PlainTextResponse)
def winback_worklist_csv(action: Optional[str] = Query(default=None)) -> PlainTextResponse:
    """Additive CSV worklist export preserving all consent, eligibility, Sleeping Dog, and capacity gates."""
    csv_text = get_recommendations_worklist_csv(action=action)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="winback_worklist.csv"'},
    )


@router.post("/simulator/what-if", response_model=SimulatorResponse)
def simulator_what_if(req: SimulatorRequest) -> SimulatorResponse:
    res = run_what_if_simulation(req)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Customer {req.customer_id} not found")
    return SimulatorResponse(**res)


from v2.closed_loop.service import get_closed_loop_summary
from v2.backend.services.pilot_service import get_pilot_design_summary


@router.get("/experiments")
def experiment_analytics() -> Dict[str, Any]:
    return get_experiment_analytics()


@router.get("/closed-loop")
def closed_loop_simulation() -> Dict[str, Any]:
    """Additive endpoint returning precomputed 5-seed simulated closed-loop results."""
    return get_closed_loop_summary()


@router.get("/pilot-design")
def pilot_design(
    baseline_rate: float = Query(default=0.337, ge=0.01, le=0.95),
    mde_pp: float = Query(default=3.0, ge=0.5, le=40.0),
    alpha: float = Query(default=0.05, ge=0.001, le=0.25),
    power: float = Query(default=0.80, ge=0.50, le=0.99),
    seed: int = Query(default=42, ge=0),
    opt_out_stop_pp: float = Query(default=1.0, ge=0.1, le=20.0),
    complaint_mult_stop: float = Query(default=2.0, ge=1.1, le=10.0),
    advisor_cap_stop: int = Query(default=20, ge=1, le=200),
    min_net_contrib_stop: float = Query(default=0.0),
) -> Dict[str, Any]:
    """Additive read-only endpoint for Pilot Design sample size, readiness, 90:10 balance, and proposed stop rules."""
    return get_pilot_design_summary(
        baseline_rate=baseline_rate,
        mde_pp=mde_pp,
        alpha=alpha,
        power=power,
        seed=seed,
        opt_out_stop_pp=opt_out_stop_pp,
        complaint_mult_stop=complaint_mult_stop,
        advisor_cap_stop=advisor_cap_stop,
        min_net_contrib_stop=min_net_contrib_stop,
    )


@router.get("/model-performance")
def model_performance() -> Dict[str, Any]:
    return get_model_performance()


@router.get("/data-quality/sample-csv", response_class=PlainTextResponse)
def sample_messy_csv() -> str:
    return get_sample_messy_csv()


@router.post("/data-quality/replay")
def data_quality_replay(payload: Dict[str, str] = Body(...)) -> Dict[str, Any]:
    csv_text = payload.get("csv_text", "")
    if not csv_text.strip():
        raise HTTPException(status_code=422, detail="csv_text is required")
    try:
        return replay_messy_csv(csv_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
