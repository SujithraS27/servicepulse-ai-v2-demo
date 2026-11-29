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


@router.get("/experiments")
def experiment_analytics() -> Dict[str, Any]:
    return get_experiment_analytics()


@router.get("/closed-loop")
def closed_loop_simulation() -> Dict[str, Any]:
    """Additive endpoint returning precomputed 5-seed simulated closed-loop results."""
    return get_closed_loop_summary()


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
