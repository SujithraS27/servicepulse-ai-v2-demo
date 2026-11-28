"""Event-based dealership ecosystem simulator for ServicePulse AI V2.

Generates the 15-entity operational SQLite database (`servicepulse_v2.db`),
isolated counterfactual ground truth (`ground_truth_v2.csv.gz`), and
generation metadata (`generation_meta.json`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import time as time_mod
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text

from v2.config import (
    ACTION_PROBS,
    ACTIONS,
    DATASET_VERSION,
    DEFAULT_SEED,
    DEFAULT_V2_DB_PATH,
    DEFAULT_V2_GT_PATH,
    DEFAULT_V2_META_PATH,
    FIXED_DISCOUNT_AMOUNT,
    MATURE_DUE_CUTOFF,
    MIN_DUE_GAP_DAYS,
    N_ADVISORS,
    N_CUSTOMERS,
    N_DEALERSHIPS,
    OBSERVATION_OFFSET_DAYS,
    P_IN_WINDOW_SCHEDULE,
    QUALIFYING_EARLY_DAYS,
    QUALIFYING_LATE_DAYS,
    SERVICE_CATEGORIES,
    SIM_END_DATE,
    SIM_START_DATE,
    SPLIT_RANGES,
    WALKIN_OFFSET_MAX,
    WALKIN_OFFSET_MIN,
    WALKIN_VEHICLE_PROB,
)
from v2.data_gen.ground_truth import (
    CustomerLatentProfile,
    compute_true_arm_probabilities,
    exact_p_walkin_in_window,
    sample_customer_latent_profile,
)
from v2.db.schema import (
    Appointment,
    CancellationNoShow,
    ContactPreferenceEvent,
    Customer,
    Dealership,
    FeedbackComplaint,
    PaymentInvoice,
    Reminder,
    ReminderResponse,
    RepairOrder,
    ServiceAdvisor,
    ServiceLine,
    TargetWindow,
    V2Base,
    Vehicle,
    create_v2_engine,
    init_v2_db,
)

_REGIONS = ["North", "South", "East", "West", "Central"]
_DEALER_NAMES = [
    "Apex Metro Motors",
    "Harborview Auto Care",
    "Summit Valley Service",
    "Crestline Automotive",
    "Central Park Dealership",
]
_MAKES_MODELS = [
    ("Toyota", "Camry", False, 340.0),
    ("Toyota", "RAV4", False, 380.0),
    ("Honda", "Civic", False, 320.0),
    ("Honda", "CR-V", False, 370.0),
    ("Hyundai", "Tucson", False, 350.0),
    ("Kia", "Sorento", False, 390.0),
    ("Ford", "Escape", False, 360.0),
    ("Mazda", "CX-5", False, 365.0),
    ("Toyota", "Prius", True, 410.0),
    ("Hyundai", "Ioniq 5", True, 440.0),
]
_SERVICE_DESCRIPTIONS = {
    "oil_filters": "Synthetic oil & filter replacement",
    "brakes": "Brake pad & rotor inspection/service",
    "tyres": "Tyre rotation, balance & alignment",
    "battery": "12V/HV battery health & terminal service",
    "ac_service": "Cabin air & HVAC refrigerant service",
    "belts_hoses": "Drive belt & cooling hose inspection",
}
_CATEGORY_BASE_PRICE = {
    "oil_filters": 115.0,
    "brakes": 265.0,
    "tyres": 160.0,
    "battery": 185.0,
    "ac_service": 175.0,
    "belts_hoses": 210.0,
}


def _assign_split(due_d: date) -> Optional[str]:
    if due_d > MATURE_DUE_CUTOFF:
        return None
    for split_name, (start_d, end_d) in SPLIT_RANGES.items():
        if start_d <= due_d <= end_d:
            return split_name
    return None


def _seasonal_load_ratio(d: date, rng: np.random.Generator) -> float:
    month = d.month
    # Peak service load in spring (Mar-May) and autumn/year-end (Oct-Dec)
    base = 0.72 + 0.12 * np.sin(2.0 * np.pi * (month - 2) / 12.0) + 0.06 * np.cos(4.0 * np.pi * month / 12.0)
    return float(np.clip(base + rng.normal(0.0, 0.05), 0.45, 0.98))


def _stratified_treatment_assignment(
    mature_windows: List[Dict[str, Any]],
    rng: np.random.Generator,
) -> None:
    """Assign 5 canonical actions stratified by (dealership_id, due_month)."""
    strata: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for idx, tw in enumerate(mature_windows):
        due_month = tw["due_date"].strftime("%Y-%m")
        strata[(tw["dealership_id"], due_month)].append(idx)

    probs = [ACTION_PROBS[a] for a in ACTIONS]

    for _stratum_key, indices in sorted(strata.items()):
        n = len(indices)
        perm = rng.permutation(indices)
        # Allocate exact counts per stratum using largest-remainder rounding
        raw_counts = [p * n for p in probs]
        counts = [int(np.floor(c)) for c in raw_counts]
        remainder = n - sum(counts)
        if remainder > 0:
            fracs = [(raw_counts[i] - counts[i], i) for i in range(len(ACTIONS))]
            fracs.sort(reverse=True)
            for k in range(remainder):
                counts[fracs[k][1]] += 1

        action_pool: List[str] = []
        for action, cnt in zip(ACTIONS, counts):
            action_pool.extend([action] * cnt)
        rng.shuffle(action_pool)

        for tw_idx, action in zip(perm, action_pool):
            tw = mature_windows[int(tw_idx)]
            tw["assigned_action"] = action
            tw["assignment_prob"] = float(ACTION_PROBS[action])
            tw["action_exposure_ts"] = datetime.combine(tw["observation_date"], time(9, 0))


def _create_service_category_view(eng) -> None:
    sql = """
    CREATE VIEW IF NOT EXISTS service_category_state_view AS
    SELECT
        ro.vehicle_id,
        sl.category,
        MAX(COALESCE(ro.ro_close_ts, ro.event_ts)) AS last_completed_ts,
        COUNT(*) AS completed_count,
        SUM(CASE WHEN sl.status = 'declined' THEN 1 ELSE 0 END) AS declined_count
    FROM service_lines sl
    JOIN repair_orders ro ON ro.ro_id = sl.ro_id
    WHERE ro.status = 'completed'
    GROUP BY ro.vehicle_id, sl.category
    """
    with eng.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS service_category_state_view"))
        conn.execute(text(sql))


def _bulk_insert(eng, table, rows: List[Dict[str, Any]], chunk_size: int = 10000) -> None:
    if not rows:
        return
    with eng.begin() as conn:
        for start in range(0, len(rows), chunk_size):
            conn.execute(table.insert(), rows[start : start + chunk_size])


def generate_v2_dataset(
    seed: int = DEFAULT_SEED,
    n_customers: int = N_CUSTOMERS,
    db_path: Path | str = DEFAULT_V2_DB_PATH,
    gt_path: Path | str = DEFAULT_V2_GT_PATH,
    meta_path: Path | str = DEFAULT_V2_META_PATH,
) -> Dict[str, Any]:
    """Generate the complete V2 15-entity dataset and isolated ground truth."""
    t0 = time_mod.perf_counter()
    db_path = Path(db_path)
    gt_path = Path(gt_path)
    meta_path = Path(meta_path)

    if db_path.exists():
        db_path.unlink()
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    # Separate deterministic RNG streams
    rng_world = np.random.default_rng(seed * 100 + 1)
    rng_cust = np.random.default_rng(seed * 100 + 2)
    rng_treat = np.random.default_rng(seed * 100 + 3)
    rng_event = np.random.default_rng(seed * 100 + 4)

    # 1. Dealerships & Service Advisors
    dealership_rows: List[Dict[str, Any]] = []
    dealership_map: Dict[int, Dict[str, Any]] = {}
    for d_id in range(1, N_DEALERSHIPS + 1):
        row = {
            "dealership_id": d_id,
            "name": _DEALER_NAMES[d_id - 1],
            "region": _REGIONS[d_id - 1],
            "daily_bay_capacity": int(rng_world.integers(18, 33)),
            "price_tier": round(float(rng_world.uniform(0.92, 1.14)), 3),
            "base_csi_profile": round(float(rng_world.uniform(0.77, 0.89)), 3),
        }
        dealership_rows.append(row)
        dealership_map[d_id] = row

    advisor_rows: List[Dict[str, Any]] = []
    advisors_by_dealer: Dict[int, List[int]] = defaultdict(list)
    advisors_per_dealer = N_ADVISORS // N_DEALERSHIPS
    adv_id = 1
    for d_id in range(1, N_DEALERSHIPS + 1):
        for j in range(advisors_per_dealer):
            advisor_rows.append(
                {
                    "advisor_id": adv_id,
                    "dealership_id": d_id,
                    "name": f"Advisor_{d_id}_{j + 1}",
                    "experience_years": int(rng_world.integers(1, 16)),
                }
            )
            advisors_by_dealer[d_id].append(adv_id)
            adv_id += 1

    # 2. Customers, Vehicles, and append-only ContactPreferenceEvents
    customer_rows: List[Dict[str, Any]] = []
    latent_profiles: Dict[int, CustomerLatentProfile] = {}
    pref_rows: List[Dict[str, Any]] = []
    pref_history_by_cust: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    vehicle_rows: List[Dict[str, Any]] = []
    vehicle_meta: Dict[int, Dict[str, Any]] = {}

    pref_id = 1
    veh_id = 1
    sim_start_dt = datetime.combine(SIM_START_DATE, time(8, 0))

    for c_id in range(1, n_customers + 1):
        home_d = int(rng_cust.integers(1, N_DEALERSHIPS + 1))
        tenure_days_back = int(rng_cust.integers(30, 2000))
        tenure_d = SIM_START_DATE - timedelta(days=tenure_days_back)
        rec_ts = datetime.combine(max(tenure_d, date(2020, 1, 1)), time(9, 0))

        customer_rows.append(
            {
                "customer_id": c_id,
                "name": f"Customer_{c_id:05d}",
                "email": f"customer_{c_id:05d}@example.com",
                "phone": f"+1-555-{100000 + c_id:06d}",
                "home_dealership_id": home_d,
                "tenure_start_date": tenure_d,
                "recorded_ts": rec_ts,
            }
        )
        latent_profiles[c_id] = sample_customer_latent_profile(rng_cust)

        # Initial contact preferences
        sms_c = bool(rng_cust.random() < 0.78)
        email_c = bool(rng_cust.random() < 0.84)
        call_c = bool(rng_cust.random() < 0.58)
        opted_out = not (sms_c or email_c or call_c)
        pref_ch = "sms" if sms_c else ("email" if email_c else ("call" if call_c else "none"))
        init_ev_ts = sim_start_dt - timedelta(days=int(rng_cust.integers(1, 90)))
        p_row = {
            "pref_event_id": pref_id,
            "customer_id": c_id,
            "sms_consent": sms_c,
            "email_consent": email_c,
            "call_consent": call_c,
            "opted_out": opted_out,
            "preferred_channel": pref_ch,
            "event_ts": init_ev_ts,
            "recorded_ts": init_ev_ts + timedelta(minutes=int(rng_cust.integers(1, 60))),
        }
        pref_rows.append(p_row)
        pref_history_by_cust[c_id].append(p_row)
        pref_id += 1

        # ~12% change preferences mid-horizon (append-only!)
        if rng_cust.random() < 0.12:
            chg_days = int(rng_cust.integers(60, 820))
            chg_ts = sim_start_dt + timedelta(days=chg_days, hours=int(rng_cust.integers(9, 18)))
            if chg_ts.date() <= SIM_END_DATE:
                new_sms = bool(rng_cust.random() < 0.65)
                new_email = bool(rng_cust.random() < 0.72)
                new_call = bool(rng_cust.random() < 0.40)
                new_opt = not (new_sms or new_email or new_call)
                new_ch = "sms" if new_sms else ("email" if new_email else ("call" if new_call else "none"))
                chg_row = {
                    "pref_event_id": pref_id,
                    "customer_id": c_id,
                    "sms_consent": new_sms,
                    "email_consent": new_email,
                    "call_consent": new_call,
                    "opted_out": new_opt,
                    "preferred_channel": new_ch,
                    "event_ts": chg_ts,
                    "recorded_ts": chg_ts + timedelta(minutes=int(rng_cust.integers(5, 180))),
                }
                pref_rows.append(chg_row)
                pref_history_by_cust[c_id].append(chg_row)
                pref_id += 1

        # Vehicles: 90% have 1 vehicle, 10% have 2 vehicles
        n_veh = 2 if rng_cust.random() < 0.10 else 1
        for _ in range(n_veh):
            mm_idx = int(rng_cust.integers(0, len(_MAKES_MODELS)))
            make, model, is_ev, base_bill = _MAKES_MODELS[mm_idx]
            veh_year = int(rng_cust.integers(2016, 2025))
            warranty_end = date(veh_year + 3, int(rng_cust.integers(1, 13)), int(rng_cust.integers(1, 28)))
            annual_km = int(rng_cust.integers(7000, 27000))
            created_ts = datetime.combine(max(date(veh_year, 1, 15), tenure_d), time(10, 0))
            vin = f"V2{seed % 10}{veh_id:014d}"[:17]
            vehicle_rows.append(
                {
                    "vehicle_id": veh_id,
                    "customer_id": c_id,
                    "make": make,
                    "model": model,
                    "year": veh_year,
                    "vin": vin,
                    "warranty_end_date": warranty_end,
                    "annual_km_est": annual_km,
                    "created_ts": created_ts,
                }
            )
            vehicle_meta[veh_id] = {
                "customer_id": c_id,
                "home_dealership_id": home_d,
                "year": veh_year,
                "warranty_end_date": warranty_end,
                "annual_km_est": annual_km,
                "is_ev_or_hybrid": is_ev,
                "base_bill": base_bill,
            }
            veh_id += 1

    # 3. Pre-generate non-overlapping sequential TargetWindow skeletons per vehicle
    # First due_date starts in 2023-04-01..2023-09-30 so observation_date >= 2023-03-18
    # Consecutive due_dates spaced by [110, 210] days (>= 45 days guaranteed).
    tw_skeletons: List[Dict[str, Any]] = []
    mature_tws: List[Dict[str, Any]] = []
    immature_tws: List[Dict[str, Any]] = []

    tw_id = 1
    for v_id, vm in vehicle_meta.items():
        first_offset = int(rng_world.integers(90, 260))
        cur_due = SIM_START_DATE + timedelta(days=first_offset)
        # Base cadence depends on annual_km_est
        cadence_base = int(np.clip(215 - (vm["annual_km_est"] - 7000) / 220.0, 115, 210))

        while cur_due <= SIM_END_DATE:
            obs_d = cur_due - timedelta(days=OBSERVATION_OFFSET_DAYS)
            is_mature = cur_due <= MATURE_DUE_CUTOFF
            split_name = _assign_split(cur_due) if is_mature else None
            tw = {
                "tw_id": tw_id,
                "customer_id": vm["customer_id"],
                "vehicle_id": v_id,
                "dealership_id": vm["home_dealership_id"],
                "due_date": cur_due,
                "observation_date": obs_d,
                "assigned_action": None,
                "assignment_prob": None,
                "action_exposure_ts": None,
                "booked": None,
                "booking_ts": None,
                "attended": None,
                "completion_ts": None,
                "skip": None,
                "is_mature": is_mature,
                "split": split_name,
            }
            tw_skeletons.append(tw)
            if is_mature:
                mature_tws.append(tw)
            else:
                immature_tws.append(tw)
            tw_id += 1

            step_days = max(MIN_DUE_GAP_DAYS + 30, int(cadence_base + rng_world.integers(-20, 25)))
            cur_due = cur_due + timedelta(days=step_days)

    # 4. Stratified randomized treatment assignment on mature target windows
    _stratified_treatment_assignment(mature_tws, rng_treat)

    # Group target windows by vehicle in chronological order so dynamic state evolves causally
    tws_by_vehicle: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for tw in tw_skeletons:
        tws_by_vehicle[tw["vehicle_id"]].append(tw)

    # 5. Simulate events causally per vehicle
    appt_rows: List[Dict[str, Any]] = []
    cancel_rows: List[Dict[str, Any]] = []
    ro_rows: List[Dict[str, Any]] = []
    line_rows: List[Dict[str, Any]] = []
    payment_rows: List[Dict[str, Any]] = []
    reminder_rows: List[Dict[str, Any]] = []
    response_rows: List[Dict[str, Any]] = []
    feedback_rows: List[Dict[str, Any]] = []
    gt_rows: List[Dict[str, Any]] = []

    appt_id = 1
    cancel_id = 1
    ro_id = 1
    line_id = 1
    inv_id = 1
    rem_id = 1
    resp_id = 1
    fb_id = 1

    for v_id, v_tws in tws_by_vehicle.items():
        vm = vehicle_meta[v_id]
        c_id = vm["customer_id"]
        d_id = vm["home_dealership_id"]
        dealer = dealership_map[d_id]
        latent = latent_profiles[c_id]
        prefs_list = pref_history_by_cust[c_id]

        # Dynamic vehicle/customer state
        base_odo = int(max(3000, (2023 - vm["year"]) * vm["annual_km_est"] + rng_event.integers(-1500, 2500)))
        last_completed_dt: Optional[date] = SIM_START_DATE - timedelta(days=int(rng_event.integers(45, 190)))
        prior_delay_shock = 0.0
        prior_price_shock = 0.0
        declined_safety_cnt = 0
        dynamic_trust = latent.initial_trust
        completed_ro_dates: List[date] = []

        # Occasional unscheduled walk-in RO (~12% of vehicles have one over 31 months)
        if rng_event.random() < WALKIN_VEHICLE_PROB:
            walkin_d = SIM_START_DATE + timedelta(days=int(rng_event.integers(WALKIN_OFFSET_MIN, WALKIN_OFFSET_MAX)))
            if walkin_d <= MATURE_DUE_CUTOFF:
                walkin_ts = datetime.combine(walkin_d, time(int(rng_event.integers(8, 16)), 15))
                adv = int(rng_event.choice(advisors_by_dealer[d_id]))
                promised_h = round(float(rng_event.uniform(1.5, 4.0)), 2)
                actual_h = round(float(promised_h * rng_event.uniform(0.85, 1.30)), 2)
                close_ts = walkin_ts + timedelta(hours=actual_h)
                odo_now = base_odo + int((walkin_d - SIM_START_DATE).days * vm["annual_km_est"] / 365.0)
                ro_rows.append(
                    {
                        "ro_id": ro_id,
                        "appt_id": None,  # walk-in!
                        "vehicle_id": v_id,
                        "dealership_id": d_id,
                        "advisor_id": adv,
                        "odometer": odo_now,
                        "promised_hours": promised_h,
                        "actual_hours": actual_h,
                        "status": "completed",
                        "is_repeat_repair": False,
                        "event_ts": walkin_ts,
                        "ro_close_ts": close_ts,
                        "recorded_ts": close_ts + timedelta(minutes=int(rng_event.integers(10, 90))),
                    }
                )
                completed_ro_dates.append(close_ts.date())
                cat = str(rng_event.choice(SERVICE_CATEGORIES))
                q_p = round(_CATEGORY_BASE_PRICE[cat] * dealer["price_tier"], 2)
                f_p = round(q_p * float(rng_event.uniform(0.96, 1.08)), 2)
                line_rows.append(
                    {
                        "line_id": line_id,
                        "ro_id": ro_id,
                        "category": cat,
                        "description": _SERVICE_DESCRIPTIONS[cat],
                        "quoted_price": q_p,
                        "final_price": f_p,
                        "status": "completed",
                    }
                )
                line_id += 1
                tax = round(f_p * 0.08, 2)
                payment_rows.append(
                    {
                        "invoice_id": inv_id,
                        "ro_id": ro_id,
                        "subtotal": f_p,
                        "discount_amount": 0.0,
                        "tax": tax,
                        "total_paid": round(f_p + tax, 2),
                        "payment_method": str(rng_event.choice(["card", "upi", "cash"])),
                        "event_ts": close_ts,
                        "recorded_ts": close_ts + timedelta(minutes=15),
                    }
                )
                inv_id += 1
                ro_id += 1

        # Process sequential target windows
        for tw in v_tws:
            obs_d: date = tw["observation_date"]
            due_d: date = tw["due_date"]
            obs_ts = datetime.combine(obs_d, time(9, 0))

            # Active contact preference as of observation_date
            active_pref = prefs_list[0]
            for pr in prefs_list:
                if pr["event_ts"] <= obs_ts:
                    active_pref = pr

            opt_sms = 1 if active_pref["sms_consent"] else 0
            opt_wa = 1 if (active_pref["preferred_channel"] == "sms" and active_pref["sms_consent"]) else 0
            opt_email = 1 if active_pref["email_consent"] else 0
            opt_call = 1 if active_pref["call_consent"] else 0

            days_since = float((obs_d - last_completed_dt).days) if last_completed_dt else 240.0
            mileage_now = base_odo + max(0.0, (obs_d - SIM_START_DATE).days * vm["annual_km_est"] / 365.0)
            veh_age = max(0.5, (obs_d - date(vm["year"], 6, 1)).days / 365.25)
            warranty_active = obs_d <= vm["warranty_end_date"]
            cap_load = _seasonal_load_ratio(due_d, rng_event)

            probs = compute_true_arm_probabilities(
                latent,
                warranty_active=warranty_active,
                vehicle_age_years=veh_age,
                mileage_km=mileage_now,
                is_ev_or_hybrid=vm["is_ev_or_hybrid"],
                dealership_price_tier=dealer["price_tier"],
                capacity_load_ratio=cap_load,
                dealership_csi=dealer["base_csi_profile"],
                prior_delay_shock=prior_delay_shock,
                prior_price_surprise_shock=prior_price_shock,
                declined_safety_jobs_count=declined_safety_cnt,
                dynamic_trust=dynamic_trust,
                days_since_last_service=days_since,
                seasonality_month=due_d.month,
                opt_in_sms=opt_sms,
                opt_in_whatsapp=opt_wa,
                opt_in_email=opt_email,
                opt_in_call=opt_call,
                expected_base_bill=vm["base_bill"] * dealer["price_tier"],
                p_in_window_schedule=P_IN_WINDOW_SCHEDULE,
                p_walkin_in_window=exact_p_walkin_in_window(due_d),
            )

            # Immature windows: remain open/unlabeled (do not simulate future outcome past cutoff)
            if not tw["is_mature"]:
                continue

            action = str(tw["assigned_action"])
            gt_row = {
                "tw_id": tw["tw_id"],
                "customer_id": c_id,
                "vehicle_id": v_id,
                "dealership_id": d_id,
                "due_date": due_d.isoformat(),
                "observation_date": obs_d.isoformat(),
                "split": tw["split"],
                "assigned_action": action,
                "assignment_prob": tw["assignment_prob"],
            }
            for a in ACTIONS:
                gt_row[f"true_p_book_{a}"] = round(probs["p_book"][a], 6)
                gt_row[f"true_p_attend_{a}"] = round(probs["p_attend_given_book"][a], 6)
                gt_row[f"true_p_complete_{a}"] = round(probs["p_complete"][a], 6)
                gt_row[f"true_p_skip_{a}"] = round(probs["p_skip"][a], 6)
                gt_row[f"true_expected_bill_{a}"] = round(probs["expected_gross_bill"][a], 2)
            gt_rows.append(gt_row)

            # Emit Reminder & ReminderResponse if action != 'none'
            if action != "none":
                if action == "advisor_call":
                    ch = "call" if opt_call else ("sms" if opt_sms else "email")
                else:
                    ch = "sms" if opt_sms else ("email" if opt_email else "call")
                rem_ev_ts = obs_ts + timedelta(hours=int(rng_event.integers(0, 6)))
                reminder_rows.append(
                    {
                        "reminder_id": rem_id,
                        "customer_id": c_id,
                        "vehicle_id": v_id,
                        "channel": ch,
                        "campaign_action": action,
                        "event_ts": rem_ev_ts,
                        "recorded_ts": rem_ev_ts + timedelta(minutes=int(rng_event.integers(1, 30))),
                    }
                )
                # Response event
                resp_p = 0.62 if not active_pref["opted_out"] else 0.15
                if rng_event.random() < resp_p:
                    r_type = str(
                        rng_event.choice(
                            ["opened", "clicked", "replied", "ignored"],
                            p=[0.40, 0.30, 0.15, 0.15],
                        )
                    )
                    resp_ev_ts = rem_ev_ts + timedelta(hours=int(rng_event.integers(1, 72)))
                    late_lag = (
                        timedelta(days=int(rng_event.integers(2, 11)))
                        if rng_event.random() < 0.04
                        else timedelta(minutes=int(rng_event.integers(5, 120)))
                    )
                    response_rows.append(
                        {
                            "response_id": resp_id,
                            "reminder_id": rem_id,
                            "response_type": r_type,
                            "event_ts": resp_ev_ts,
                            "recorded_ts": resp_ev_ts + late_lag,
                        }
                    )
                    resp_id += 1
                rem_id += 1

            # Sample booking -> attendance -> completion
            p_b = probs["p_book"][action]
            booked = bool(rng_event.random() < p_b)
            tw["booked"] = booked

            if not booked:
                tw["attended"] = False
                continue

            book_offset = int(rng_event.integers(1, 22))
            booking_ts = obs_ts + timedelta(days=book_offset, hours=int(rng_event.integers(1, 10)))
            tw["booking_ts"] = booking_ts

            # Scheduled date: mostly inside [due_date - 7d, due_date + 27d], ~6% slightly late
            if rng_event.random() < P_IN_WINDOW_SCHEDULE:
                sched_offset = int(rng_event.integers(-QUALIFYING_EARLY_DAYS, QUALIFYING_LATE_DAYS - 2))
            else:
                sched_offset = int(rng_event.integers(QUALIFYING_LATE_DAYS + 1, QUALIFYING_LATE_DAYS + 9))
            sched_d = due_d + timedelta(days=sched_offset)
            if sched_d <= booking_ts.date():
                sched_d = booking_ts.date() + timedelta(days=1)
            scheduled_ts = datetime.combine(sched_d, time(int(rng_event.integers(8, 16)), 0))

            slot_type = "flex" if action == "proof_flex_slot" else str(rng_event.choice(["standard", "express"]))
            resched_cnt = 1 if rng_event.random() < (0.08 if action == "proof_flex_slot" else 0.16) else 0

            p_a = probs["p_attend_given_book"][action]
            attended = bool(rng_event.random() < p_a)
            tw["attended"] = attended

            if not attended:
                is_cancel = rng_event.random() < 0.60
                appt_status = "cancelled" if is_cancel else "no_show"
                appt_rows.append(
                    {
                        "appt_id": appt_id,
                        "customer_id": c_id,
                        "vehicle_id": v_id,
                        "dealership_id": d_id,
                        "scheduled_ts": scheduled_ts,
                        "slot_type": slot_type,
                        "rescheduled_count": resched_cnt,
                        "status": appt_status,
                        "event_ts": booking_ts,
                        "recorded_ts": booking_ts + timedelta(minutes=int(rng_event.integers(5, 60))),
                    }
                )
                c_ev_ts = scheduled_ts - timedelta(hours=int(rng_event.integers(2, 24))) if is_cancel else scheduled_ts + timedelta(hours=2)
                cancel_rows.append(
                    {
                        "event_id": cancel_id,
                        "appt_id": appt_id,
                        "event_type": "cancellation" if is_cancel else "no_show",
                        "reason_code": str(rng_event.choice(["schedule_conflict", "price_concern", "forgot", "other"])),
                        "event_ts": c_ev_ts,
                        "recorded_ts": c_ev_ts + timedelta(minutes=int(rng_event.integers(5, 90))),
                    }
                )
                cancel_id += 1
                appt_id += 1
                # Slight trust decay on cancellation
                dynamic_trust = float(np.clip(dynamic_trust - 0.02, 0.1, 0.98))
                continue

            # Attended!
            p_c = probs["p_complete_given_attend"][action]
            completed = bool(rng_event.random() < p_c)

            appt_rows.append(
                {
                    "appt_id": appt_id,
                    "customer_id": c_id,
                    "vehicle_id": v_id,
                    "dealership_id": d_id,
                    "scheduled_ts": scheduled_ts,
                    "slot_type": slot_type,
                    "rescheduled_count": resched_cnt,
                    "status": "completed" if completed else "aborted",
                    "event_ts": booking_ts,
                    "recorded_ts": booking_ts + timedelta(minutes=int(rng_event.integers(5, 60))),
                }
            )

            adv = int(rng_event.choice(advisors_by_dealer[d_id]))
            promised_h = round(float(rng_event.uniform(1.5, 4.5)), 2)
            delay_mult = float(rng_event.uniform(1.30, 1.85)) if rng_event.random() < (0.14 + 0.15 * max(0.0, cap_load - 0.75)) else float(rng_event.uniform(0.85, 1.15))
            actual_h = round(promised_h * delay_mult, 2)
            close_ts = scheduled_ts + timedelta(hours=actual_h)
            late_ro_lag = (
                timedelta(days=int(rng_event.integers(2, 11)))
                if rng_event.random() < 0.04
                else timedelta(minutes=int(rng_event.integers(10, 90)))
            )
            odo_now = int(base_odo + max(0.0, (sched_d - SIM_START_DATE).days * vm["annual_km_est"] / 365.0))
            is_repeat = bool(rng_event.random() < 0.035)

            ro_rows.append(
                {
                    "ro_id": ro_id,
                    "appt_id": appt_id,
                    "vehicle_id": v_id,
                    "dealership_id": d_id,
                    "advisor_id": adv,
                    "odometer": odo_now,
                    "promised_hours": promised_h,
                    "actual_hours": actual_h,
                    "status": "completed" if completed else "cancelled",
                    "is_repeat_repair": is_repeat,
                    "event_ts": scheduled_ts,
                    "ro_close_ts": close_ts if completed else None,
                    "recorded_ts": (close_ts if completed else scheduled_ts) + late_ro_lag,
                }
            )

            if completed:
                tw["completion_ts"] = close_ts
                completed_ro_dates.append(close_ts.date())
                last_completed_dt = close_ts.date()

                # Service lines (1-3 completed + occasional declined safety line)
                n_lines = int(rng_event.integers(1, 4))
                chosen_cats = list(rng_event.choice(SERVICE_CATEGORIES, size=n_lines, replace=False))
                subtotal = 0.0
                quoted_sum = 0.0
                for idx_cat, cat in enumerate(chosen_cats):
                    cat_str = str(cat)
                    q_p = round(_CATEGORY_BASE_PRICE[cat_str] * dealer["price_tier"] * float(rng_event.uniform(0.92, 1.15)), 2)
                    # Occasional price surprise on extra line
                    surprise = rng_event.random() < 0.11
                    f_p = round(q_p * (float(rng_event.uniform(1.18, 1.42)) if surprise else float(rng_event.uniform(0.97, 1.05))), 2)
                    is_declined = (idx_cat == n_lines - 1) and (n_lines >= 2) and (rng_event.random() < 0.16)
                    line_rows.append(
                        {
                            "line_id": line_id,
                            "ro_id": ro_id,
                            "category": cat_str,
                            "description": _SERVICE_DESCRIPTIONS[cat_str],
                            "quoted_price": q_p,
                            "final_price": 0.0 if is_declined else f_p,
                            "status": "declined" if is_declined else "completed",
                        }
                    )
                    line_id += 1
                    if is_declined:
                        if cat_str in ("brakes", "tyres", "belts_hoses"):
                            declined_safety_cnt += 1
                    else:
                        quoted_sum += q_p
                        subtotal += f_p

                disc = FIXED_DISCOUNT_AMOUNT if action == "discount" else 0.0
                net_sub = max(0.0, subtotal - disc)
                tax = round(net_sub * 0.08, 2)
                payment_rows.append(
                    {
                        "invoice_id": inv_id,
                        "ro_id": ro_id,
                        "subtotal": round(subtotal, 2),
                        "discount_amount": round(disc, 2),
                        "tax": tax,
                        "total_paid": round(net_sub + tax, 2),
                        "payment_method": str(rng_event.choice(["card", "upi", "cash"])),
                        "event_ts": close_ts,
                        "recorded_ts": close_ts + timedelta(minutes=20),
                    }
                )
                inv_id += 1

                # Update dynamic shocks & trust
                delay_shock_now = 1.0 if actual_h > promised_h * 1.32 else 0.0
                price_shock_now = 1.0 if (quoted_sum > 0 and subtotal > quoted_sum * 1.18) else 0.0
                prior_delay_shock = 0.5 * prior_delay_shock + 0.5 * delay_shock_now
                prior_price_shock = 0.5 * prior_price_shock + 0.5 * price_shock_now

                if delay_shock_now or price_shock_now or is_repeat:
                    dynamic_trust = float(np.clip(dynamic_trust - 0.12 - 0.08 * float(is_repeat), 0.10, 0.98))
                else:
                    dynamic_trust = float(np.clip(dynamic_trust + 0.04, 0.10, 0.98))

                # Feedback / Complaint (~36% leave feedback)
                if rng_event.random() < 0.36:
                    csat_mean = 4.55 * dealer["base_csi_profile"] + 0.3 - 1.1 * delay_shock_now - 1.2 * price_shock_now - 1.3 * float(is_repeat)
                    csat = round(float(np.clip(csat_mean + rng_event.normal(0.0, 0.45), 1.0, 5.0)), 2)
                    c_flag = bool(csat <= 2.6 or (rng_event.random() < 0.03))
                    c_type = None
                    if c_flag:
                        if delay_shock_now:
                            c_type = "delay"
                        elif price_shock_now:
                            c_type = "billing_surprise"
                        elif is_repeat:
                            c_type = "repeat_issue"
                        else:
                            c_type = "advisor_communication"
                    fb_ev_ts = close_ts + timedelta(hours=int(rng_event.integers(4, 72)))
                    feedback_rows.append(
                        {
                            "feedback_id": fb_id,
                            "ro_id": ro_id,
                            "customer_id": c_id,
                            "csat_score": csat,
                            "complaint_flag": c_flag,
                            "complaint_type": c_type,
                            "event_ts": fb_ev_ts,
                            "recorded_ts": fb_ev_ts + timedelta(minutes=int(rng_event.integers(5, 60))),
                        }
                    )
                    fb_id += 1

            ro_id += 1
            appt_id += 1

        # Derive exact `skip` for each mature target window from completed ROs in [due_d - 7d, due_d + 30d]
        for tw in v_tws:
            if not tw["is_mature"]:
                continue
            win_start = tw["due_date"] - timedelta(days=QUALIFYING_EARLY_DAYS)
            win_end = tw["due_date"] + timedelta(days=QUALIFYING_LATE_DAYS)
            has_qualifying = any(win_start <= d <= win_end for d in completed_ro_dates)
            tw["skip"] = not has_qualifying

    # 6. Persist to SQLite DB
    eng = create_v2_engine(db_path)
    init_v2_db(eng)
    _create_service_category_view(eng)

    tables = V2Base.metadata.tables
    _bulk_insert(eng, tables["dealerships"], dealership_rows)
    _bulk_insert(eng, tables["service_advisors"], advisor_rows)
    _bulk_insert(eng, tables["customers"], customer_rows)
    _bulk_insert(eng, tables["vehicles"], vehicle_rows)
    _bulk_insert(eng, tables["contact_preference_events"], pref_rows)
    _bulk_insert(eng, tables["appointments"], appt_rows)
    _bulk_insert(eng, tables["cancellations_no_shows"], cancel_rows)
    _bulk_insert(eng, tables["repair_orders"], ro_rows)
    _bulk_insert(eng, tables["service_lines"], line_rows)
    _bulk_insert(eng, tables["payments_invoices"], payment_rows)
    _bulk_insert(eng, tables["reminders"], reminder_rows)
    _bulk_insert(eng, tables["reminder_responses"], response_rows)
    _bulk_insert(eng, tables["feedback_complaints"], feedback_rows)
    _bulk_insert(eng, tables["target_windows"], tw_skeletons)
    eng.dispose()

    # 7. Write isolated ground_truth_v2.csv.gz
    gt_df = pd.DataFrame(gt_rows)
    with gzip.open(gt_path, "wt", encoding="utf-8", newline="") as gz:
        gt_df.to_csv(gz, index=False)

    # 8. Compute summary metadata & save generation_meta.json
    mature_df = pd.DataFrame(mature_tws)
    split_stats: Dict[str, Dict[str, Any]] = {}
    for s_name in ["train", "validation", "calibration", "test"]:
        sub = mature_df[mature_df["split"] == s_name]
        split_stats[s_name] = {
            "target_windows": int(len(sub)),
            "unique_customers": int(sub["customer_id"].nunique()),
            "skip_rate": round(float(sub["skip"].mean()), 4) if len(sub) else 0.0,
        }

    arm_stats: Dict[str, Dict[str, Any]] = {}
    for a in ACTIONS:
        sub = mature_df[mature_df["assigned_action"] == a]
        arm_stats[a] = {
            "count": int(len(sub)),
            "share": round(float(len(sub) / len(mature_df)), 4) if len(mature_df) else 0.0,
            "booked_rate": round(float(sub["booked"].mean()), 4) if len(sub) else 0.0,
            "attended_rate": round(float(sub["attended"].mean()), 4) if len(sub) else 0.0,
            "skip_rate": round(float(sub["skip"].mean()), 4) if len(sub) else 0.0,
        }

    elapsed = round(time_mod.perf_counter() - t0, 2)
    meta = {
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "sim_start_date": SIM_START_DATE.isoformat(),
        "sim_end_date": SIM_END_DATE.isoformat(),
        "mature_due_cutoff": MATURE_DUE_CUTOFF.isoformat(),
        "table_counts": {
            "dealerships": len(dealership_rows),
            "service_advisors": len(advisor_rows),
            "customers": len(customer_rows),
            "vehicles": len(vehicle_rows),
            "contact_preference_events": len(pref_rows),
            "appointments": len(appt_rows),
            "cancellations_no_shows": len(cancel_rows),
            "repair_orders": len(ro_rows),
            "walkin_repair_orders": sum(1 for r in ro_rows if r["appt_id"] is None),
            "service_lines": len(line_rows),
            "payments_invoices": len(payment_rows),
            "reminders": len(reminder_rows),
            "reminder_responses": len(response_rows),
            "feedback_complaints": len(feedback_rows),
            "target_windows_total": len(tw_skeletons),
            "target_windows_mature": len(mature_tws),
            "target_windows_immature": len(immature_tws),
            "ground_truth_rows": len(gt_rows),
        },
        "split_stats": split_stats,
        "arm_stats": arm_stats,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ServicePulse AI V2 synthetic dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-customers", type=int, default=N_CUSTOMERS)
    args = parser.parse_args()
    meta = generate_v2_dataset(seed=args.seed, n_customers=args.n_customers)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
