"""Customer Intelligence & Prediction endpoints for ServicePulse AI V2."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from v2.backend.database import get_db
from v2.backend.schemas import (
    CustomerDetailResponse,
    CustomerListResponse,
    PredictRequest,
    PredictResponse,
)
from v2.backend.services.customer_service import (
    get_customer_detail,
    get_customer_store,
    list_customers,
)
from v2.backend.services.model_service import (
    classify_risk,
    compute_customer_shap_factors,
    load_model_bundle,
    validate_feature_dict,
)

router = APIRouter(prefix="/api/v2", tags=["Customers & Predictions"])


@router.get("/customers", response_model=CustomerListResponse)
def get_customers(
    search: Optional[str] = Query(default=None, max_length=80),
    risk_category: Optional[str] = Query(default=None),
    dealership_id: Optional[int] = Query(default=None, ge=1, le=5),
    segment: Optional[str] = Query(default=None),
    service_category: Optional[str] = Query(default=None),
    recommended_action: Optional[str] = Query(default=None),
    sort_by: str = Query(default="churn_prob"),
    sort_dir: str = Query(default="desc", pattern="^(asc|desc)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> CustomerListResponse:
    """Paginated, searchable, filterable, sortable customer intelligence list."""
    res = list_customers(
        search=search,
        risk_category=risk_category,
        dealership_id=dealership_id,
        segment=segment,
        service_category=service_category,
        recommended_action=recommended_action,
        sort_by=sort_by,
        sort_dir=sort_dir,
        page=page,
        page_size=page_size,
    )
    return CustomerListResponse(**res)


@router.get("/customers/{customer_id}", response_model=CustomerDetailResponse)
def get_customer_profile(customer_id: int, db: Session = Depends(get_db)) -> CustomerDetailResponse:
    """Full customer profile, vehicle/service history, churn explanation, and policy recommendation."""
    detail = get_customer_detail(customer_id, db)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found in mature scored population")
    return CustomerDetailResponse(**detail)


@router.post("/predict", response_model=PredictResponse)
def predict_churn(payload: PredictRequest) -> PredictResponse:
    """Run live V2 churn inference for a customer_id or validated 59-feature vector."""
    bundle = load_model_bundle()
    store = get_customer_store()
    model_entry = bundle["churn_bundle"].get(payload.model_name)
    if model_entry is None:
        raise HTTPException(status_code=422, detail=f"Unsupported model_name: {payload.model_name}")
    wrapper = model_entry["wrapper"]

    if payload.customer_id is not None:
        idx = store.by_cid.get(payload.customer_id)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Customer {payload.customer_id} not found")
        row = store.df.iloc[idx]
        X_df = store.df.iloc[[idx]][bundle["feature_names"]]
    elif payload.features is not None:
        try:
            X_df = validate_feature_dict(payload.features)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        row = X_df.iloc[0]
    else:
        raise HTTPException(status_code=422, detail="Provide either customer_id or features")

    p_raw = float(wrapper.predict_raw_proba(X_df)[0])
    p_cal = float(wrapper.predict_calibrated_proba(X_df)[0])
    factors = compute_customer_shap_factors(
        wrapper,
        X_df,
        model_entry["feature_importance"],
        store.feature_means,
        store.feature_stds,
        top_k=5,
    )
    return PredictResponse(
        customer_id=payload.customer_id,
        model_name=payload.model_name,
        calibrator_type=str(wrapper.calibrator_type),
        threshold_val_f1=float(wrapper.threshold_val_f1),
        raw_churn_probability=round(p_raw, 4),
        calibrated_churn_probability=round(p_cal, 4),
        risk_category=classify_risk(p_cal),
        predicted_skip=bool(p_cal >= wrapper.threshold_val_f1),
        top_risk_factors=factors,
    )
