"""Read-only Pilot Design service for ServicePulse AI V2.

Demonstrates:
1. Two-proportion unequal-allocation (90:10) sample-size calculation.
2. Readiness checklist distinguishing synthetic prototype vs. real DMS integration.
3. Deterministic in-memory 90:10 randomisation balance preview (no DB writes, no contacts, no CRM tasks).
4. Configurable proposed pilot stop-rule thresholds.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from v2.backend.services.customer_service import get_customer_store

PILOT_DISCLOSURE = (
    "Pilot design demonstration only. No dealership pilot has been conducted "
    "and no real customer outcomes are represented."
)


def compute_unequal_two_prop_sample_size(
    *,
    baseline_rate: float = 0.337,
    mde_pp: float = 3.0,
    alpha: float = 0.05,
    power: float = 0.80,
    treatment_share: float = 0.90,
) -> Dict[str, Any]:
    """Two-sided two-proportion z-test sample size with unequal allocation (Fleiss/pooled-H0, unpooled-H1).

    Allocation ratio r = n_treatment / n_holdout = treatment_share / (1 - treatment_share) (default r = 9 for 90:10).
    Rounds holdout_n and treatment_n upward with math.ceil.
    """
    p0 = float(baseline_rate)
    delta = float(mde_pp) / 100.0
    p1 = p0 + delta
    if not (0.01 <= p0 <= 0.95):
        raise ValueError("baseline_rate must be in [0.01, 0.95]")
    if not (0.005 <= delta <= 0.40) or p1 >= 0.99:
        raise ValueError("mde_pp produces out-of-range target rate")
    if not (0.001 <= alpha <= 0.25):
        raise ValueError("alpha must be in [0.001, 0.25]")
    if not (0.50 <= power <= 0.99):
        raise ValueError("power must be in [0.50, 0.99]")
    if not (0.50 <= treatment_share <= 0.95):
        raise ValueError("treatment_share must be in [0.50, 0.95]")

    r = treatment_share / (1.0 - treatment_share)
    nd = NormalDist()
    z_alpha = nd.inv_cdf(1.0 - alpha / 2.0)
    z_beta = nd.inv_cdf(power)

    p_bar = (p1 * r + p0) / (r + 1.0)
    num = z_alpha * math.sqrt(p_bar * (1.0 - p_bar) * (1.0 + 1.0 / r)) + z_beta * math.sqrt(
        (p1 * (1.0 - p1)) / r + p0 * (1.0 - p0)
    )
    n_holdout_exact = (num ** 2) / (delta ** 2)
    n_holdout = int(math.ceil(n_holdout_exact))
    n_treatment = int(math.ceil(r * n_holdout_exact))
    n_total = n_holdout + n_treatment

    return {
        "baseline_rate": round(p0, 4),
        "target_rate": round(p1, 4),
        "mde_pp": round(float(mde_pp), 2),
        "alpha": round(float(alpha), 4),
        "power": round(float(power), 4),
        "treatment_share": round(float(treatment_share), 4),
        "holdout_share": round(1.0 - float(treatment_share), 4),
        "allocation_ratio_r": round(r, 4),
        "treatment_n": n_treatment,
        "holdout_n": n_holdout,
        "total_n": n_total,
        "formula_name": "Two-sided two-proportion z-test with unequal allocation (pooled H0 variance, unpooled H1 variance, upward ceiling rounding)",
    }


def _balance_table(df: pd.DataFrame, group_col: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, sub in df.groupby(group_col, sort=True):
        n_tot = int(len(sub))
        n_treat = int((sub["_sim_arm"] == "treatment").sum())
        n_hold = n_tot - n_treat
        rows.append({
            "group": str(key),
            "total_n": n_tot,
            "treatment_n": n_treat,
            "holdout_n": n_hold,
            "treatment_pct": round(100.0 * n_treat / max(1, n_tot), 2),
            "holdout_pct": round(100.0 * n_hold / max(1, n_tot), 2),
        })
    return rows


def get_pilot_design_summary(
    *,
    baseline_rate: float = 0.337,
    mde_pp: float = 3.0,
    alpha: float = 0.05,
    power: float = 0.80,
    seed: int = 42,
    opt_out_stop_pp: float = 1.0,
    complaint_mult_stop: float = 2.0,
    advisor_cap_stop: int = 20,
    min_net_contrib_stop: float = 0.0,
) -> Dict[str, Any]:
    """Return read-only pilot sample-size, readiness checklist, 90:10 balance preview, and proposed stop rules."""
    calc = compute_unequal_two_prop_sample_size(
        baseline_rate=baseline_rate,
        mde_pp=mde_pp,
        alpha=alpha,
        power=power,
        treatment_share=0.90,
    )
    bench_3pp = compute_unequal_two_prop_sample_size(
        baseline_rate=baseline_rate, mde_pp=3.0, alpha=alpha, power=power, treatment_share=0.90
    )
    bench_5pp = compute_unequal_two_prop_sample_size(
        baseline_rate=baseline_rate, mde_pp=5.0, alpha=alpha, power=power, treatment_share=0.90
    )

    # Deterministic in-memory 90:10 customer-level randomisation preview (read-only; never persisted)
    store = get_customer_store()
    df = store.df[["customer_id", "dealership_name", "risk_category", "segment"]].copy()
    rng = np.random.default_rng(int(seed))
    n = len(df)
    target_holdout = int(round(0.10 * n))
    perm = rng.permutation(n)
    arm_arr = np.full(n, "treatment", dtype=object)
    arm_arr[perm[:target_holdout]] = "holdout"
    df["_sim_arm"] = arm_arr

    n_treat = int((df["_sim_arm"] == "treatment").sum())
    n_hold = int((df["_sim_arm"] == "holdout").sum())

    readiness_checklist = [
        {
            "item": "Customer, Vehicle, RO & Service-Line Schema",
            "synthetic_status": "Ready (Synthetic DB)",
            "real_dealer_status": "Not Integrated — DMS Feed Required",
            "note": "Synthetic 14-table schema exists; real dealership DMS extract & VIN mapping are not connected.",
        },
        {
            "item": "Point-in-Time Feature Filtering (event_ts & recorded_ts < obs)",
            "synthetic_status": "Ready (Synthetic Pipeline)",
            "real_dealer_status": "Not Integrated — Live DMS Timestamps Needed",
            "note": "Leakage guards are implemented in Python, pending validation against real DMS lag distributions.",
        },
        {
            "item": "Consent, Opt-Out & 20/Day Advisor Capacity Gates",
            "synthetic_status": "Ready (Synthetic Guardrails)",
            "real_dealer_status": "Not Integrated — Live CRM/TCPA Sync Needed",
            "note": "Synthetic flags enforce rules locally; real SMS/Email/Call opt-out webhooks and CRM routing are not built.",
        },
        {
            "item": "Realized Margin, Contact Cost & 45-Day Outcome Capture",
            "synthetic_status": "Simulated Only",
            "real_dealer_status": "Not Integrated — Pilot Instrumentation Required",
            "note": "No live dealership outcomes have been captured; current evaluations rely on synthetic simulator probabilities.",
        },
    ]

    stop_rules = [
        {
            "rule_id": "opt_out_spike",
            "label": "Opt-Out Rate Increase vs. Baseline (pp)",
            "threshold_value": float(opt_out_stop_pp),
            "unit": "+pp",
            "status": "Proposed (Unvalidated)",
            "action": "Pause outreach if treatment opt-outs exceed baseline by more than threshold.",
        },
        {
            "rule_id": "complaint_multiplier",
            "label": "Customer Complaint Rate Multiplier vs. 30d Avg",
            "threshold_value": float(complaint_mult_stop),
            "unit": "x",
            "status": "Proposed (Unvalidated)",
            "action": "Pause outreach if complaints exceed multiplier of trailing 30-day average.",
        },
        {
            "rule_id": "advisor_daily_cap",
            "label": "Advisor Call Queue Cap per Dealership/Day",
            "threshold_value": int(advisor_cap_stop),
            "unit": "calls/day",
            "status": "Proposed (Unvalidated)",
            "action": "Cap advisor calls per dealership per day and route overflow to digital/reminder.",
        },
        {
            "rule_id": "min_net_contribution",
            "label": "Minimum 14-Day Incremental Net Contribution ($)",
            "threshold_value": float(min_net_contrib_stop),
            "unit": "$",
            "status": "Proposed (Unvalidated)",
            "action": "Review or pause if 14-day net contribution vs. holdout falls below threshold.",
        },
    ]

    return {
        "disclosure": PILOT_DISCLOSURE,
        "sample_size": calc,
        "benchmarks": {
            "plus_3pp": bench_3pp,
            "plus_5pp": bench_5pp,
            "discrepancy_note": (
                f"At baseline_rate={baseline_rate:.3f} (matching V2 Overview's 33.7% observed completion rate), "
                f"this exact pooled-H0/unpooled-H1 formula yields {bench_3pp['total_n']:,} (+3 pp) and {bench_5pp['total_n']:,} (+5 pp), "
                f"slightly above the ~20,900 / ~7,650 planning approximations (which correspond to a ~30% baseline rate)."
            ),
        },
        "randomisation_preview": {
            "seed": int(seed),
            "read_only_note": "Deterministic in-memory preview only; no customer assignments, messages, or CRM tasks are created or saved.",
            "total_customers": int(n),
            "treatment_n": n_treat,
            "holdout_n": n_hold,
            "treatment_pct": round(100.0 * n_treat / max(1, n), 2),
            "holdout_pct": round(100.0 * n_hold / max(1, n), 2),
            "by_dealership": _balance_table(df, "dealership_name"),
            "by_risk_tier": _balance_table(df, "risk_category"),
            "by_segment": _balance_table(df, "segment"),
        },
        "readiness_checklist": readiness_checklist,
        "stop_rules": stop_rules,
    }
