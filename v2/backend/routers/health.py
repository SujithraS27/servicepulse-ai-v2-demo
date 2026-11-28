"""Health check router for ServicePulse AI V2."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from v2.backend.database import get_db
from v2.backend.schemas import HealthResponse
from v2.backend.services.customer_service import get_customer_store
from v2.backend.services.model_service import load_model_bundle

router = APIRouter(prefix="/api/v2", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Return database connectivity, loaded model artifacts, and scored customer count."""
    n_customers = int(db.execute(text("SELECT COUNT(*) FROM customers")).scalar_one())
    bundle = load_model_bundle()
    store = get_customer_store()
    return HealthResponse(
        status="ok",
        database_connected=True,
        customers_count=n_customers,
        mature_windows_scored=store.mature_windows_total,
        churn_models_loaded=list(bundle["churn_bundle"].keys()),
        t_learner_loaded=bundle["t_learner"] is not None,
        simulated_data_only=True,
    )
