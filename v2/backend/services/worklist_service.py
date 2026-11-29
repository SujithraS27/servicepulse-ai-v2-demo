"""Additive CSV worklist export for Win-Back Recommendations.

Strictly preserves all Sleeping Dog, opt-out, channel-consent, eligibility,
and 20-call/day advisor capacity guardrails without modifying existing endpoints.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from collections import defaultdict
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from v2.backend.config import ADVISOR_DAILY_CAPACITY, DB_PATH
from v2.backend.services.customer_service import (
    CATEGORY_DUE_INTERVALS,
    CATEGORY_LABELS,
    get_customer_store,
)
from v2.backend.services.model_service import evaluate_customer_actions
from v2.config import ACTIONS, SERVICE_CATEGORIES


@lru_cache(maxsize=1)
def _load_never_offered_map() -> Dict[int, str]:
    """Compute per-customer 'Never offered' wallet-gap category labels (read-only)."""
    store = get_customer_store()
    df = store.df
    n_cust = len(df)
    cids = df["customer_id"].astype(int).to_numpy()
    veh_ids = df["vehicle_id"].astype(int).to_numpy()
    obs_dt = pd.to_datetime(df["observation_date"])
    veh_age = df["vehicle_age"].to_numpy(dtype=float)
    odo = df["odometer_imputed"].to_numpy(dtype=float)
    unknown_mask = np.isnan(veh_age) & np.isnan(odo)

    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        cat_view = pd.read_sql_query(
            """
            SELECT ro.vehicle_id, sl.category,
                   MAX(CASE WHEN sl.status = 'completed' THEN ro.event_ts END) AS last_completed_ts,
                   SUM(CASE WHEN sl.status = 'completed' THEN 1 ELSE 0 END) AS completed_count,
                   SUM(CASE WHEN sl.status = 'declined' THEN 1 ELSE 0 END) AS declined_count
            FROM service_lines sl
            JOIN repair_orders ro ON ro.ro_id = sl.ro_id
            GROUP BY ro.vehicle_id, sl.category
            """,
            conn,
        )
    finally:
        conn.close()

    never_cats_by_idx: Dict[int, List[str]] = defaultdict(list)
    for cat in SERVICE_CATEGORIES:
        mile_thresh, month_thresh = CATEGORY_DUE_INTERVALS[cat]
        sub_v = cat_view[cat_view["category"] == cat].set_index("vehicle_id")
        last_ts = sub_v["last_completed_ts"].reindex(veh_ids).to_numpy()
        comp_cnt = sub_v["completed_count"].reindex(veh_ids).fillna(0).to_numpy(dtype=int)
        decl_cnt = sub_v["declined_count"].reindex(veh_ids).fillna(0).to_numpy(dtype=int)

        last_dt = pd.to_datetime(last_ts, errors="coerce")
        days_since = (obs_dt - last_dt).dt.days.to_numpy()
        within_interval = (comp_cnt > 0) & (~np.isnan(days_since)) & (days_since <= int(round(month_thresh * 30.4375)))

        is_due = np.zeros(n_cust, dtype=bool)
        is_due |= (~np.isnan(veh_age)) & ((veh_age * 12.0) >= month_thresh)
        if mile_thresh is not None:
            is_due |= (~np.isnan(odo)) & (odo >= mile_thresh)

        completed = within_interval
        declined = (~completed) & (decl_cnt > 0)
        unknown = (~completed) & (~declined) & unknown_mask
        pot_else = (~completed) & (~declined) & (~unknown) & is_due
        never_off = (~completed) & (~declined) & (~unknown) & (~pot_else)

        label = CATEGORY_LABELS.get(cat, cat)
        for idx in np.where(never_off)[0]:
            never_cats_by_idx[int(idx)].append(label)

    out: Dict[int, str] = {}
    for idx, labels in never_cats_by_idx.items():
        out[int(cids[idx])] = f"Never offered → Manager (review tag only; no task created: {', '.join(labels)})"
    return out


def get_recommendations_worklist_csv(action: Optional[str] = None) -> str:
    """Build RFC-4180 CSV worklist for eligible, consent-compliant contact actions only."""
    store = get_customer_store()
    df = store.df.sort_values("estimated_incremental_net_value", ascending=False, kind="mergesort")
    if action and action != "all":
        df = df[df["recommended_action"] == action]

    never_map = _load_never_offered_map()
    advisor_counts: Dict[Tuple[int, str], int] = defaultdict(int)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([
        "customer_id",
        "action",
        "segment",
        "consent_channels",
        "simulated_net_value",
        "never_offered_manager_review",
    ])

    for _, r in df.iterrows():
        act = str(r["recommended_action"])
        # Exclude non-contact actions and Sleeping Dogs
        if act == "none" or act not in ACTIONS:
            continue
        seg = str(r["segment"])
        if seg == "Sleeping Dogs":
            continue

        opt_o = bool((r.get("opted_out") or 0) == 1)
        if opt_o:
            continue

        sms_c = bool((r.get("sms_consent") or 0) == 1)
        email_c = bool((r.get("email_consent") or 0) == 1)
        call_c = bool((r.get("call_consent") or 0) == 1)
        consent_channels = ", ".join([k for k, v in [("SMS", sms_c), ("Email", email_c), ("Call", call_c)] if v])
        if not consent_channels:
            continue

        # Re-verify action eligibility under canonical consent & Sleeping Dog rules
        p_b_map = {a: float(r[f"p_book_{a}"]) for a in ACTIONS}
        _, comps = evaluate_customer_actions(p_b_map, sms_c, email_c, call_c, opt_o, is_sleeping_dog=False)
        comp = next((c for c in comps if c["action"] == act), None)
        if comp is None or not bool(comp["eligible"]):
            continue

        # Enforce 20-call/day per-dealership capacity cap for advisor_call
        if act == "advisor_call":
            cap_key = (int(r["dealership_id"]), str(r["observation_date"]))
            if advisor_counts[cap_key] >= ADVISOR_DAILY_CAPACITY:
                continue
            advisor_counts[cap_key] += 1

        cid = int(r["customer_id"])
        sim_nv = round(float(r["estimated_incremental_net_value"]), 2)
        review_tag = never_map.get(cid, "")
        writer.writerow([cid, act, seg, consent_channels, f"{sim_nv:.2f}", review_tag])

    return buf.getvalue()
