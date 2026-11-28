"""Controlled, deterministic raw data-quality injection for ServicePulse AI V2.

Reads the authoritative Phase 2 baseline (`v2/db/servicepulse_v2.db`) in read-only mode
and writes a separate raw corrupted SQLite database (`v2/db/raw/servicepulse_v2_raw.db`)
plus injection manifest (`v2/db/raw/injection_meta.json`).

Never modifies `servicepulse_v2.db` or `ground_truth_v2.csv.gz`, and never conditions
corruption or MNAR missingness on future churn outcomes (`skip`, `booked`, `attended`).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time as time_mod
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from v2.config import DEFAULT_SEED, DEFAULT_V2_DB_PATH, RAW_DB_DIR

DEFAULT_RAW_DB_PATH = RAW_DB_DIR / "servicepulse_v2_raw.db"
DEFAULT_INJECTION_META_PATH = RAW_DB_DIR / "injection_meta.json"

_CATEGORY_SYNONYMS = {
    "oil_filters": ["Oil Change", "oil & filter", "OIL_FILTER_SVC"],
    "brakes": ["Brakes & Rotors", "brake pad svc", "BRAKE_SERVICE"],
    "tyres": ["tires", "Tyre Alignment", "TIRE_ROTATION"],
    "battery": ["Battery Check", "12V Battery", "BATTERY_SVC"],
    "ac_service": ["A/C", "AC Recharge", "HVAC Service"],
    "belts_hoses": ["Belts/Hoses", "Belt & Hose", "COOLING_BELTS"],
}

_DATE_FORMATS = ["%m/%d/%Y %H:%M", "%d-%b-%y %H:%M", "%Y/%m/%d %H:%M:%S"]


def _format_messy_ts(ts_str: str, rng: np.random.Generator, unparseable: bool = False) -> str:
    if unparseable:
        return "99/99/9999 INVALID"
    dt = pd.to_datetime(ts_str)
    fmt = str(rng.choice(_DATE_FORMATS))
    return dt.strftime(fmt)


def inject_raw_quality_issues(
    source_db_path: Path | str = DEFAULT_V2_DB_PATH,
    raw_db_path: Path | str = DEFAULT_RAW_DB_PATH,
    meta_path: Path | str = DEFAULT_INJECTION_META_PATH,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Copy clean baseline tables into raw SQLite and inject reproducible quality defects."""
    t0 = time_mod.perf_counter()
    source_db_path = Path(source_db_path)
    raw_db_path = Path(raw_db_path)
    meta_path = Path(meta_path)

    raw_db_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_db_path.exists():
        raw_db_path.unlink()

    rng = np.random.default_rng(seed * 1000 + 7)

    src_conn = sqlite3.connect(f"file:{source_db_path.as_posix()}?mode=ro", uri=True)
    table_names = [
        r[0]
        for r in src_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]

    dfs: Dict[str, pd.DataFrame] = {
        tbl: pd.read_sql_query(f"SELECT * FROM {tbl}", src_conn) for tbl in table_names
    }
    src_conn.close()

    stats: Dict[str, int] = {}

    # 1. Legitimate extreme high-ticket invoices (~2.0% of payments_invoices)
    #    Injected BEFORE erroneous negative invoices so both coexist cleanly.
    pay = dfs["payments_invoices"].copy()
    n_pay = len(pay)
    high_ticket_mask = rng.random(n_pay) < 0.020
    n_high_ticket = int(high_ticket_mask.sum())
    high_vals = np.round(rng.uniform(1800.0, 3500.0, size=n_high_ticket), 2)
    pay.loc[high_ticket_mask, "subtotal"] = high_vals
    pay.loc[high_ticket_mask, "tax"] = np.round(high_vals * 0.08, 2)
    pay.loc[high_ticket_mask, "total_paid"] = np.round(
        high_vals - pay.loc[high_ticket_mask, "discount_amount"].to_numpy(dtype=float) + pay.loc[high_ticket_mask, "tax"].to_numpy(dtype=float),
        2,
    )
    stats["legitimate_high_ticket_invoices"] = n_high_ticket

    # 2. Erroneous negative/corrupt invoices (~1.5% of non-high-ticket payments_invoices)
    err_inv_mask = (~high_ticket_mask) & (rng.random(n_pay) < 0.015)
    n_err_inv = int(err_inv_mask.sum())
    pay.loc[err_inv_mask, "total_paid"] = -np.abs(pay.loc[err_inv_mask, "total_paid"])
    pay.loc[err_inv_mask, "subtotal"] = -np.abs(pay.loc[err_inv_mask, "subtotal"])
    dfs["payments_invoices"] = pay
    stats["erroneous_negative_invoices"] = n_err_inv

    # 3. Repair Orders: MNAR missing odometer, erroneous odometer, reversed ts, messy dates, duplicates
    ro = dfs["repair_orders"].copy()
    veh = dfs["vehicles"][["vehicle_id", "year"]].copy()
    ro = ro.merge(veh, on="vehicle_id", how="left")
    ro["event_dt"] = pd.to_datetime(ro["event_ts"])
    ro["veh_age_at_event"] = ro["event_dt"].dt.year - ro["year"]
    n_ro = len(ro)

    # 3a. MNAR missing odometer: 8% base + 12% extra for veh_age >= 8 (independent of future skip)
    miss_prob = np.where(ro["veh_age_at_event"] >= 8, 0.20, 0.08)
    odo_miss_mask = rng.random(n_ro) < miss_prob
    ro["odometer"] = ro["odometer"].astype("float64")
    ro.loc[odo_miss_mask, "odometer"] = np.nan
    stats["ro_mnar_missing_odometer"] = int(odo_miss_mask.sum())

    # 3b. Erroneous odometer (~1.5% on non-missing): negative/drop or >900k
    odo_err_mask = (~odo_miss_mask) & (rng.random(n_ro) < 0.015)
    err_indices = ro.index[odo_err_mask].to_numpy()
    half = len(err_indices) // 2
    ro.loc[err_indices[:half], "odometer"] = rng.integers(910_000, 1_450_000, size=half).astype(float)
    ro.loc[err_indices[half:], "odometer"] = -rng.integers(50, 5000, size=len(err_indices) - half).astype(float)
    stats["ro_erroneous_odometer"] = int(odo_err_mask.sum())

    # 3c. Reversed timestamps (~1.0% of completed ROs with ro_close_ts)
    has_close = ro["ro_close_ts"].notna().to_numpy()
    rev_ts_mask = has_close & (rng.random(n_ro) < 0.010)
    rev_idx = ro.index[rev_ts_mask]
    rev_ev_dt = pd.to_datetime(ro.loc[rev_idx, "event_ts"]) - pd.to_timedelta(rng.integers(1, 5, size=len(rev_idx)), unit="h")
    ro.loc[rev_idx, "ro_close_ts"] = rev_ev_dt.dt.strftime("%Y-%m-%d %H:%M:%S")
    stats["ro_reversed_timestamps"] = int(rev_ts_mask.sum())

    # 3d. Malformed / inconsistent date formats (~6.0% of ROs, ~0.2% unparseable)
    ro["event_ts"] = ro["event_ts"].astype(str)
    messy_ro_mask = rng.random(n_ro) < 0.060
    unparse_ro_mask = messy_ro_mask & (rng.random(n_ro) < 0.035)  # ~0.21% of total ROs
    for idx in ro.index[messy_ro_mask]:
        ro.at[idx, "event_ts"] = _format_messy_ts(
            ro.at[idx, "event_ts"], rng, unparseable=bool(unparse_ro_mask[idx])
        )
    stats["ro_messy_date_formats"] = int(messy_ro_mask.sum())
    stats["ro_unparseable_dates"] = int(unparse_ro_mask.sum())

    ro.drop(columns=["year", "event_dt", "veh_age_at_event"], inplace=True)

    # 3e. Duplicate / near-duplicate ROs (~2.5% of clean ROs without unparseable dates)
    dup_candidates = ro.loc[~unparse_ro_mask].sample(frac=0.025, random_state=int(rng.integers(1, 1_000_000))).copy()
    max_ro_id = int(ro["ro_id"].max())
    dup_candidates["ro_id"] = np.arange(max_ro_id + 1, max_ro_id + 1 + len(dup_candidates))
    dup_rec = pd.to_datetime(dup_candidates["recorded_ts"]) + pd.to_timedelta(
        rng.integers(5, 180, size=len(dup_candidates)), unit="m"
    )
    dup_candidates["recorded_ts"] = dup_rec.dt.strftime("%Y-%m-%d %H:%M:%S")
    ro = pd.concat([ro, dup_candidates], ignore_index=True)
    dfs["repair_orders"] = ro
    stats["ro_duplicate_rows_injected"] = int(len(dup_candidates))

    # 4. Reminders: inconsistent date formats (~6.0%)
    rem = dfs["reminders"].copy()
    messy_rem_mask = rng.random(len(rem)) < 0.060
    rem["event_ts"] = rem["event_ts"].astype(str)
    for idx in rem.index[messy_rem_mask]:
        rem.at[idx, "event_ts"] = _format_messy_ts(rem.at[idx, "event_ts"], rng, unparseable=False)
    dfs["reminders"] = rem
    stats["reminders_messy_date_formats"] = int(messy_rem_mask.sum())

    # 5. Service Lines: inconsistent category labels (~7.0%)
    sl = dfs["service_lines"].copy()
    messy_cat_mask = rng.random(len(sl)) < 0.070
    for idx in sl.index[messy_cat_mask]:
        canon = sl.at[idx, "category"]
        if canon in _CATEGORY_SYNONYMS:
            sl.at[idx, "category"] = str(rng.choice(_CATEGORY_SYNONYMS[canon]))
    dfs["service_lines"] = sl
    stats["service_lines_inconsistent_categories"] = int(messy_cat_mask.sum())

    # 6. Contact Preference Events: conflicting records (~3.0% of customers)
    cpe = dfs["contact_preference_events"].copy()
    max_pref_id = int(cpe["pref_event_id"].max())
    conf_sample = cpe.sample(frac=0.030, random_state=int(rng.integers(1, 1_000_000))).copy()
    conf_sample["pref_event_id"] = np.arange(max_pref_id + 1, max_pref_id + 1 + len(conf_sample))
    conf_sample["sms_consent"] = 1 - conf_sample["sms_consent"].astype(int)
    conf_rec = pd.to_datetime(conf_sample["recorded_ts"]) + pd.to_timedelta(
        rng.integers(10, 240, size=len(conf_sample)), unit="m"
    )
    conf_sample["recorded_ts"] = conf_rec.dt.strftime("%Y-%m-%d %H:%M:%S")
    dfs["contact_preference_events"] = pd.concat([cpe, conf_sample], ignore_index=True)
    stats["contact_pref_conflicts_injected"] = int(len(conf_sample))

    # 7. Feedback / Complaints: MNAR missing CSAT (~15% extra missingness) + orphan FK (~0.8%)
    fb = dfs["feedback_complaints"].copy()
    n_fb = len(fb)
    # Dissatisfied (complaint_flag == 1) missing CSAT at 8%, non-complaint at 18%
    fb_miss_p = np.where(fb["complaint_flag"] == 1, 0.08, 0.18)
    fb_miss_mask = rng.random(n_fb) < fb_miss_p
    fb["csat_score"] = fb["csat_score"].astype("float64")
    fb.loc[fb_miss_mask, "csat_score"] = np.nan
    stats["feedback_mnar_missing_csat"] = int(fb_miss_mask.sum())

    fb_orphan_mask = rng.random(n_fb) < 0.008
    fb.loc[fb_orphan_mask, "ro_id"] = 9_999_999
    dfs["feedback_complaints"] = fb
    stats["feedback_orphan_fk"] = int(fb_orphan_mask.sum())

    # 8. Appointments: orphan customer_id FK (~0.8%)
    appt = dfs["appointments"].copy()
    appt_orphan_mask = rng.random(len(appt)) < 0.008
    appt.loc[appt_orphan_mask, "customer_id"] = 9_999_999
    dfs["appointments"] = appt
    stats["appointments_orphan_fk"] = int(appt_orphan_mask.sum())

    # Write raw SQLite DB (PRAGMA foreign_keys=OFF so raw orphans/defects persist)
    raw_conn = sqlite3.connect(raw_db_path)
    raw_conn.execute("PRAGMA foreign_keys=OFF")
    for tbl, df in dfs.items():
        df.to_sql(tbl, raw_conn, if_exists="replace", index=False)
    raw_conn.commit()
    raw_conn.close()

    elapsed = round(time_mod.perf_counter() - t0, 2)
    meta = {
        "seed": seed,
        "source_db": str(source_db_path),
        "raw_db": str(raw_db_path),
        "elapsed_seconds": elapsed,
        "injection_counts": stats,
        "raw_table_counts": {tbl: int(len(df)) for tbl, df in dfs.items()},
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject Phase 3 raw data-quality defects.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    meta = inject_raw_quality_issues(seed=args.seed)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
