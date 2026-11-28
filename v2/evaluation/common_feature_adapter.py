"""Isolated common 22-feature adapter for Phase 8.2 independent V1-vs-V2 comparison.

Reconstructs V1's exact customer service-interval lateness features
(`historical_late_fraction` and `mean_days_late`) from V2's cleaned database
(`servicepulse_v2_clean.db`) under strict point-in-time enforcement:

    event_ts < observation_date AND recorded_ts < observation_date

Leaves V1 files, V2's 59-feature matrix (`features_v2.csv.gz`), and original
Phase 8 artifacts completely untouched.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS, map_v2_to_v1_features
from v2.features.point_in_time import DEFAULT_CLEAN_DB_PATH

_NS_PER_DAY = 86_400_000_000_000


FEATURE_MAPPING_AUDIT: Dict[str, Dict[str, Any]] = {
    "historical_late_fraction": {
        "original_v1_formula": (
            "Mean of (days_late > 7.0) over consecutive completed RO gaps < prediction_date, "
            "where days_late = max(0.0, gap_days - mean_service_interval); 0.0 when < 2 completed ROs."
        ),
        "original_v1_sources": "repair_orders (ro_open_date, ro_close_date, status='completed'), vehicles, target_windows (prediction_date)",
        "original_v1_time_restrictions": "ro_open_date < prediction_date AND ro_close_date < prediction_date",
        "phase8_v2_proxy_formula": "v2_df['ro_delay_rate'] = fraction of prior completed ROs with actual_hours > 1.25 * promised_hours",
        "semantic_difference": (
            "Materially different: original V1 measures customer service-interval lateness across visits; "
            "the Phase 8 proxy measured dealership service-bay turnaround delay."
        ),
        "exact_v2_reconstructable": True,
        "pit_safe_without_future_info": True,
        "missing_history_behavior": "0.0 when customer has < 2 completed ROs with event_ts < observation_date AND recorded_ts < observation_date.",
    },
    "mean_days_late": {
        "original_v1_formula": (
            "Mean of max(0.0, gap_days - mean_service_interval) over consecutive completed RO gaps < prediction_date; "
            "0.0 when < 2 completed ROs."
        ),
        "original_v1_sources": "repair_orders (ro_open_date, ro_close_date, status='completed'), vehicles, target_windows (prediction_date)",
        "original_v1_time_restrictions": "ro_open_date < prediction_date AND ro_close_date < prediction_date",
        "phase8_v2_proxy_formula": "v2_df['dealership_avg_delay_14d'] = mean max(0, actual_hours - promised_hours) at dealership in [obs-14d, obs)",
        "semantic_difference": (
            "Materially different: original V1 measures customer-level days past mean service interval; "
            "the Phase 8 proxy measured 14-day dealership-level bay delay hours."
        ),
        "exact_v2_reconstructable": True,
        "pit_safe_without_future_info": True,
        "missing_history_behavior": "0.0 when customer has < 2 completed ROs with event_ts < observation_date AND recorded_ts < observation_date.",
    },
}


def _to_ns(series: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(series, format="mixed", errors="coerce")
    vals = dt.to_numpy(dtype="datetime64[ns]")
    return vals.astype(np.int64)


def compute_customer_interval_lateness_pit(
    tw_df: pd.DataFrame,
    ro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute exact V1-equivalent `historical_late_fraction` and `mean_days_late` point-in-time.

    Enforces `event_ts < observation_date AND recorded_ts < observation_date` (i.e.,
    `max(event_ts, recorded_ts) < observation_date`) and deduplicates repair orders.
    """
    n_rows = len(tw_df)
    hist_late = np.zeros(n_rows, dtype=np.float64)
    mean_late = np.zeros(n_rows, dtype=np.float64)

    if ro_df.empty or n_rows == 0:
        return pd.DataFrame(
            {"historical_late_fraction": hist_late, "mean_days_late": mean_late},
            index=tw_df.index,
        )

    work = ro_df[ro_df["status"] == "completed"].copy()
    if work.empty:
        return pd.DataFrame(
            {"historical_late_fraction": hist_late, "mean_days_late": mean_late},
            index=tw_df.index,
        )

    # Deduplicate by ro_id if present, otherwise by (customer_id, event_ts, recorded_ts)
    if "ro_id" in work.columns:
        work = work.sort_values(["ro_id", "recorded_ts"]).drop_duplicates(subset=["ro_id"], keep="first")
    else:
        work = work.drop_duplicates(subset=["customer_id", "event_ts", "recorded_ts", "status"], keep="first")

    ev_ns = _to_ns(work["event_ts"])
    rec_ns = _to_ns(work["recorded_ts"])
    nat_val = np.iinfo(np.int64).min
    valid_ts = (ev_ns != nat_val) & (rec_ns != nat_val)
    work = work.loc[valid_ts].copy()
    if work.empty:
        return pd.DataFrame(
            {"historical_late_fraction": hist_late, "mean_days_late": mean_late},
            index=tw_df.index,
        )

    ev_ns = ev_ns[valid_ts]
    rec_ns = rec_ns[valid_ts]
    work["_ev_ns"] = ev_ns
    work["_avail_ns"] = np.maximum(ev_ns, rec_ns)
    work.sort_values(["customer_id", "_avail_ns", "_ev_ns"], inplace=True)

    ro_by_cust: Dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cid, grp in work.groupby("customer_id", sort=False):
        ro_by_cust[int(cid)] = (
            grp["_avail_ns"].to_numpy(dtype=np.int64),
            grp["_ev_ns"].to_numpy(dtype=np.int64),
        )

    obs_ns_arr = _to_ns(tw_df["observation_date"])
    cids = tw_df["customer_id"].to_numpy(dtype=np.int64)

    for i in range(n_rows):
        cid = int(cids[i])
        obs_ns = int(obs_ns_arr[i])
        entry = ro_by_cust.get(cid)
        if entry is None:
            continue
        avail_arr, ev_arr = entry
        k = int(np.searchsorted(avail_arr, obs_ns, side="left"))
        if k < 2:
            continue
        ev_slice = np.sort(ev_arr[:k])
        diffs = np.diff(ev_slice) / float(_NS_PER_DAY)
        mean_interval = float(np.mean(diffs))
        days_late = np.maximum(0.0, diffs - mean_interval)
        hist_late[i] = float(np.mean(days_late > 7.0))
        mean_late[i] = float(np.mean(days_late))

    return pd.DataFrame(
        {"historical_late_fraction": hist_late, "mean_days_late": mean_late},
        index=tw_df.index,
    )


def load_reconstructed_lateness_from_db(
    tw_df: pd.DataFrame,
    clean_db_path: Path | str = DEFAULT_CLEAN_DB_PATH,
) -> pd.DataFrame:
    """Read completed ROs read-only from `servicepulse_v2_clean.db` and reconstruct V1 lateness."""
    clean_db_path = Path(clean_db_path)
    conn = sqlite3.connect(f"file:{clean_db_path.as_posix()}?mode=ro", uri=True)
    try:
        ro_df = pd.read_sql_query(
            "SELECT r.ro_id, v.customer_id, r.status, r.event_ts, r.recorded_ts "
            "FROM repair_orders r JOIN vehicles v ON v.vehicle_id = r.vehicle_id "
            "WHERE r.status = 'completed'",
            conn,
        )
    finally:
        conn.close()
    return compute_customer_interval_lateness_pit(tw_df, ro_df)


def build_common_22_matrix(
    rem_df: pd.DataFrame,
    *,
    use_reconstructed_lateness: bool = True,
    clean_db_path: Path | str = DEFAULT_CLEAN_DB_PATH,
) -> pd.DataFrame:
    """Build exact 22-feature common matrix for Phase 8.2 independent V1-vs-V2 evaluation."""
    X = map_v2_to_v1_features(rem_df).copy()
    if use_reconstructed_lateness:
        lateness = load_reconstructed_lateness_from_db(rem_df, clean_db_path=clean_db_path)
        X["historical_late_fraction"] = lateness["historical_late_fraction"].to_numpy(dtype=np.float64)
        X["mean_days_late"] = lateness["mean_days_late"].to_numpy(dtype=np.float64)
    return X[V1_FEATURE_COLUMNS]
