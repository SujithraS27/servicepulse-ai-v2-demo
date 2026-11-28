"""Pydantic schemas for ServicePulse AI V2 API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    api_version: str = "2.0.0"
    database_connected: bool
    customers_count: int
    mature_windows_scored: int
    churn_models_loaded: List[str]
    t_learner_loaded: bool
    simulated_data_only: bool = True


class RiskFactorItem(BaseModel):
    feature: str
    label: str
    value: Optional[float]
    importance: float
    shap_value: Optional[float] = None
    direction: str  # "increases_risk" | "reduces_risk" | "neutral"


class ConsentStatus(BaseModel):
    sms_consent: bool
    email_consent: bool
    call_consent: bool
    preferred_channel: str
    opted_out: bool


class RecommendationSummary(BaseModel):
    recommended_action: str  # canonical: none | reminder | proof_flex_slot | discount | advisor_call
    display_action: str
    eligible: bool
    eligibility_reason: str
    p_book_action: float
    p_book_reminder: float
    expected_attendance_rate: float
    estimated_incremental_completions: float
    expected_contribution: float
    contact_cost: float
    discount_cost: float
    estimated_incremental_net_value: float
    simulated_label: str = "Simulated estimate (synthetic V2 policy model)"


class CustomerListItem(BaseModel):
    customer_id: int
    name: str
    dealership_id: int
    dealership_name: str
    vehicle_make: Optional[str] = None
    vehicle_model: Optional[str] = None
    vehicle_year: Optional[int] = None
    last_service_date: Optional[str] = None
    next_due_date: Optional[str] = None
    churn_probability: float
    risk_category: str  # High | Medium | Low
    segment: str  # Persuadables | Sure Things | Lost Causes | Sleeping Dogs
    recommended_action: str
    estimated_incremental_net_value: float
    wallet_gap_count: int


class CustomerListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[CustomerListItem]


class ServiceHistoryItem(BaseModel):
    ro_id: int
    event_ts: str
    status: str
    odometer: Optional[float] = None
    final_total: Optional[float] = None
    is_repeat_repair: bool = False
    advisor_name: Optional[str] = None


class DeclinedJobItem(BaseModel):
    ro_id: int
    category: str
    description: str
    quoted_price: float


class WalletCategoryItem(BaseModel):
    category: str
    label: str
    state: str  # Completed with dealership | Declined | Never offered | Potentially serviced elsewhere | Unknown
    confidence_label: str = "N/A"  # Observed | Low | N/A
    last_completed_ts: Optional[str] = None
    completed_count: int = 0
    declined_count: int = 0


class CustomerDetailResponse(BaseModel):
    customer_id: int
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    dealership_id: int
    dealership_name: str
    dealership_region: str
    tenure_start_date: Optional[str] = None
    vehicle: Dict[str, Any]
    last_service_date: Optional[str] = None
    next_due_date: Optional[str] = None
    observation_date: Optional[str] = None
    churn_probability: float
    churn_raw_probability: float
    churn_calibrator: str
    risk_category: str
    segment: str
    segment_note: str
    segment_borderline: bool = False
    segment_confidence: str = "Clear margin from threshold"
    segment_threshold_margin: float = 0.0
    top_risk_factors: List[RiskFactorItem]
    consent: ConsentStatus
    recommendation: RecommendationSummary
    action_comparisons: List[Dict[str, Any]] = Field(default_factory=list)
    service_history: List[ServiceHistoryItem]
    declined_jobs: List[DeclinedJobItem]
    wallet_gaps: List[WalletCategoryItem]


class PredictRequest(BaseModel):
    customer_id: Optional[int] = None
    features: Optional[Dict[str, Optional[float]]] = None
    model_name: str = Field(default="catboost", pattern="^(logistic_regression|random_forest|xgboost|lightgbm|catboost)$")


class PredictResponse(BaseModel):
    customer_id: Optional[int] = None
    model_name: str
    calibrator_type: str
    threshold_val_f1: float
    raw_churn_probability: float
    calibrated_churn_probability: float
    risk_category: str
    predicted_skip: bool
    top_risk_factors: List[RiskFactorItem]


class SimulatorRequest(BaseModel):
    customer_id: int
    action: str = Field(pattern="^(reminder|proof_flex_slot|discount|advisor_call)$")
    discount_cost: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    attend_rate: float = Field(default=0.80, ge=0.05, le=1.0)
    service_margin: float = Field(default=120.0, ge=10.0, le=2000.0)


class SimulatorActionComparison(BaseModel):
    action: str
    display_action: str
    eligible: bool
    eligibility_reason: str
    p_book_action: float
    p_book_reminder: float
    attend_rate: float
    incremental_completions: float
    discount_cost: float
    contact_cost: float
    expected_net_incremental_value: float


class SimulatorResponse(BaseModel):
    customer_id: int
    customer_name: str
    selected_action: str
    selected_result: SimulatorActionComparison
    all_actions: List[SimulatorActionComparison]
    formula: str = "P(book|a) * attend * (margin - discount_cost) - P(book|reminder) * attend * margin - extra_contact_cost"
    simulated_label: str = "Simulated what-if estimate (not causal real-world proof)"
