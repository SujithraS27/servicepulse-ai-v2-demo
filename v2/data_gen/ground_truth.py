"""Isolated ground-truth propensity and counterfactual probability generator for V2.

This module MUST NEVER be imported by feature engineering, cleaning, ML training,
calibration, or policy code. It is used solely by the Phase 2 simulator to generate
events and write the isolated `ground_truth_v2.csv.gz` artifact for offline evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict

import numpy as np

from v2.config import (
    ACTIONS,
    FIXED_DISCOUNT_AMOUNT,
    P_IN_WINDOW_SCHEDULE,
    QUALIFYING_EARLY_DAYS,
    QUALIFYING_LATE_DAYS,
    SIM_START_DATE,
    WALKIN_OFFSET_MAX,
    WALKIN_OFFSET_MIN,
    WALKIN_VEHICLE_PROB,
)


def exact_p_walkin_in_window(due_d: date) -> float:
    """Exact marginal probability of an independent walk-in RO landing in [due_d - 7d, due_d + 30d]."""
    walkin_start = SIM_START_DATE + timedelta(days=WALKIN_OFFSET_MIN)
    walkin_end = SIM_START_DATE + timedelta(days=WALKIN_OFFSET_MAX - 1)
    span_days = WALKIN_OFFSET_MAX - WALKIN_OFFSET_MIN
    win_start = due_d - timedelta(days=QUALIFYING_EARLY_DAYS)
    win_end = due_d + timedelta(days=QUALIFYING_LATE_DAYS)
    ov_start = max(win_start, walkin_start)
    ov_end = min(win_end, walkin_end)
    if ov_end < ov_start or span_days <= 0:
        return 0.0
    overlap_days = (ov_end - ov_start).days + 1
    return float(WALKIN_VEHICLE_PROB * (overlap_days / span_days))


@dataclass(frozen=True)
class CustomerLatentProfile:
    """Continuous unobserved customer propensities (not stored in operational DB)."""

    diligence: float
    price_sensitivity: float
    convenience_pref: float
    initial_trust: float
    outside_garage_affinity: float


def sample_customer_latent_profile(rng: np.random.Generator) -> CustomerLatentProfile:
    """Sample continuous unobserved propensities without discrete latent-type tables."""
    # Correlated continuous factors via Gaussian copula-like transform
    z = rng.normal(0.0, 1.0, size=5)
    # Mild correlation: higher diligence slightly correlates with higher initial_trust
    # and lower outside_garage_affinity; price_sensitivity correlates with outside_garage_affinity.
    diligence_raw = z[0]
    price_raw = 0.25 * z[1] + 0.90 * z[2]
    conv_raw = 0.20 * z[0] + 0.95 * z[3]
    trust_raw = 0.35 * z[0] - 0.25 * z[1] + 0.85 * z[4]
    outside_raw = -0.35 * z[0] + 0.45 * price_raw - 0.30 * trust_raw + 0.70 * z[1]

    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    return CustomerLatentProfile(
        diligence=_sigmoid(0.9 * diligence_raw),
        price_sensitivity=_sigmoid(0.9 * price_raw),
        convenience_pref=_sigmoid(0.9 * conv_raw),
        initial_trust=_sigmoid(0.85 * trust_raw + 0.25),
        outside_garage_affinity=_sigmoid(0.85 * outside_raw - 0.20),
    )


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 30.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -30.0))
    return z / (1.0 + z)


def compute_true_arm_probabilities(
    latent: CustomerLatentProfile,
    *,
    warranty_active: bool,
    vehicle_age_years: float,
    mileage_km: float,
    is_ev_or_hybrid: bool,
    dealership_price_tier: float,
    capacity_load_ratio: float,
    dealership_csi: float,
    prior_delay_shock: float,
    prior_price_surprise_shock: float,
    declined_safety_jobs_count: int,
    dynamic_trust: float,
    days_since_last_service: float,
    seasonality_month: int,
    opt_in_sms: int,
    opt_in_whatsapp: int,
    opt_in_email: int,
    opt_in_call: int,
    expected_base_bill: float,
    p_in_window_schedule: float = P_IN_WINDOW_SCHEDULE,
    p_walkin_in_window: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    """Compute nonlinear counterfactual booking, attendance, completion, and skip probabilities.

    Returns a dictionary keyed by metric name ('p_book', 'p_attend_given_book',
    'p_complete_given_attend', 'p_complete', 'p_skip', 'expected_gross_bill'),
    each mapping action -> float.
    """
    # Seasonal effect: spring/autumn/year-end peaks slightly shift baseline propensity
    season_angle = 2.0 * math.pi * (seasonality_month - 1) / 12.0
    seasonal_term = 0.12 * math.sin(season_angle) + 0.08 * math.cos(2.0 * season_angle)

    # Nonlinear warranty x outside_garage interaction
    warranty_bonus = 0.85 if warranty_active else -0.35 * (1.0 + 0.6 * latent.outside_garage_affinity)
    age_decay = -0.09 * max(0.0, vehicle_age_years - 2.0) ** 1.15
    mileage_need = 0.22 * math.tanh((mileage_km - 40000.0) / 35000.0)
    ev_factor = 0.18 if (is_ev_or_hybrid and warranty_active) else (-0.08 if is_ev_or_hybrid else 0.0)

    # Trust & shock nonlinearities
    trust_term = 1.15 * (dynamic_trust - 0.5)
    delay_penalty = -0.75 * prior_delay_shock * (0.5 + 0.8 * latent.convenience_pref)
    price_penalty = -0.80 * prior_price_surprise_shock * (0.4 + 0.9 * latent.price_sensitivity)
    price_tier_drag = -0.55 * (dealership_price_tier - 1.0) * (0.4 + 0.9 * latent.price_sensitivity)

    # Safety job urgency
    safety_urgency = 0.28 * min(declined_safety_jobs_count, 3)

    # Gap since last service (too long -> drift away)
    recency_drag = -0.35 * max(0.0, (days_since_last_service - 240.0) / 180.0)

    # Capacity congestion drag
    congestion_drag = -0.45 * max(0.0, capacity_load_ratio - 0.78) * (0.5 + latent.convenience_pref)

    # Baseline ("none") booking logit
    base_logit = (
        -0.45
        + 1.35 * (latent.diligence - 0.5)
        + 0.40 * (dealership_csi - 0.80) * 5.0
        + warranty_bonus
        + age_decay
        + mileage_need
        + ev_factor
        + trust_term
        + delay_penalty
        + price_penalty
        + price_tier_drag
        + safety_urgency
        + recency_drag
        + congestion_drag
        + seasonal_term
    )

    digital_reach = 1.0 if (opt_in_sms or opt_in_whatsapp or opt_in_email) else 0.25
    call_reach = 1.0 if opt_in_call else 0.15

    # Heterogeneous nonlinear treatment uplifts on booking log-odds
    uplifts = {
        "none": 0.0,
        "reminder": digital_reach * (
            0.22
            + 0.35 * (1.0 - abs(latent.diligence - 0.55) * 1.4)
            + 0.12 * (1.0 if warranty_active else 0.0)
        ),
        "proof_flex_slot": digital_reach * (
            0.28
            + 0.85 * latent.convenience_pref
            + 0.70 * max(0.0, capacity_load_ratio - 0.70)
            + 0.65 * prior_delay_shock
            - 0.15 * latent.price_sensitivity * (1.0 - latent.convenience_pref)
        ),
        "discount": digital_reach * (
            0.18
            + 0.95 * latent.price_sensitivity * (1.0 + 0.5 * latent.outside_garage_affinity)
            + 0.55 * (0.0 if warranty_active else 1.0) * latent.outside_garage_affinity
            + 0.60 * prior_price_surprise_shock
            - 0.18 * (1.0 if (warranty_active and latent.diligence > 0.72) else 0.0)
        ),
        "advisor_call": call_reach * (
            0.20
            + 0.80 * min(declined_safety_jobs_count, 2) * 0.6
            + 0.65 * max(0.0, 0.65 - dynamic_trust)
            + 0.40 * (1.0 if is_ev_or_hybrid else 0.0)
            + 0.35 * prior_delay_shock
            - 0.22 * (1.0 if (latent.diligence > 0.75 and declined_safety_jobs_count == 0) else 0.0)
        ),
    }

    p_book: Dict[str, float] = {}
    p_attend_given_book: Dict[str, float] = {}
    p_complete_given_attend: Dict[str, float] = {}
    p_complete: Dict[str, float] = {}
    p_skip: Dict[str, float] = {}
    expected_gross_bill: Dict[str, float] = {}

    for action in ACTIONS:
        pb = _sigmoid(base_logit + uplifts[action])
        # Attendance given booking: higher diligence & convenience; flex slot & advisor call boost show-up
        attend_logit = (
            1.35
            + 0.90 * (latent.diligence - 0.5)
            + 0.45 * (dynamic_trust - 0.5)
            - 0.55 * max(0.0, capacity_load_ratio - 0.82)
            + (0.45 if action == "proof_flex_slot" else 0.0)
            + (0.35 if action == "advisor_call" else 0.0)
            + (0.20 if action == "reminder" else 0.0)
        )
        pa = _sigmoid(attend_logit)

        # Completion given attendance: ~96-99%, slight drop on severe price shock or congestion
        comp_logit = (
            3.35
            - 0.45 * prior_price_surprise_shock
            - 0.35 * max(0.0, capacity_load_ratio - 0.88)
        )
        pc_attend = _sigmoid(comp_logit)

        pc = pb * pa * pc_attend
        p_in_win_complete = p_in_window_schedule * pc
        ps = (1.0 - p_in_win_complete) * (1.0 - p_walkin_in_window)

        p_book[action] = pb
        p_attend_given_book[action] = pa
        p_complete_given_attend[action] = pc_attend
        p_complete[action] = pc
        p_skip[action] = ps

        discount_deduction = FIXED_DISCOUNT_AMOUNT if action == "discount" else 0.0
        expected_gross_bill[action] = max(0.0, expected_base_bill - discount_deduction)

    return {
        "p_book": p_book,
        "p_attend_given_book": p_attend_given_book,
        "p_complete_given_attend": p_complete_given_attend,
        "p_complete": p_complete,
        "p_skip": p_skip,
        "expected_gross_bill": expected_gross_bill,
    }
