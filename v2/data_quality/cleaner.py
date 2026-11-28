"""Reproducible data-cleaning pipeline and before/after quality measurement for V2.

Reads `v2/db/raw/servicepulse_v2_raw.db` (read-only), applies documented cleaning
rules without leaking future information, quarantines unrecoverable/orphan rows
with full auditability, and writes `v2/db/processed/servicepulse_v2_clean.db` +
`v2/db/processed/quality_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time as time_mod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from v2.config import PROCESSED_DB_DIR, SERVICE_CATEGORIES
from v2.data_quality.quality_injector import DEFAULT_RAW_DB_PATH

DEFAULT_CLEAN_DB_PATH = PROCESSED_DB_DIR / "servicepulse_v2_clean.db"
DEFAULT_QUALITY_METRICS_PATH = PROCESSED_DB_DIR / "quality_metrics.json"

_SYNONYM_TO_CANONICAL = {
    "oil_filters": "oil_filters",
    "oil change": "oil_filters",
    "oil & filter": "oil_filters",
    "oil_filter_svc": "oil_filters",
    "brakes": "brakes",
    "brakes & rotors": "brakes",
    "brake pad svc": "brakes",
    "brake_service": "brakes",
    "tyres": "tyres",
    "tires": "tyres",
    "tyre alignment": "tyres",
    "tire_rotation": "tyres",
    "battery": "battery",
    "battery check": "battery",
    "12v battery": "battery",
    "battery_svc": "battery",
    "ac_service": "ac_service",
    "a/c": "ac_service",
    "ac recharge": "ac_service",
    "hvac service": "ac_service",
    "belts_hoses": "belts_hoses",
    "belts/hoses": "belts_hoses",
    "belt & hose": "belts_hoses",
    "cooling_belts": "belts_hoses",
}

_ACCEPTED_DATE_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d",
    "%m/%d/%Y %H:%M",
    "%d-%b-%y %H:%M",
    "%Y/%m/%d %H:%M:%S",
]


def _parse_timestamps_multi(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Parse timestamps across known formats; return (parsed_dt_series, is_unparseable_bool)."""
    raw_str = series.astype(str).str.strip()
    is_null = series.isna() | (raw_str == "") | (raw_str.str.lower() == "none") | (raw_str.str.lower() == "nan")
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    remaining = ~is_null
    for fmt in _ACCEPTED_DATE_FORMATS:
        if not remaining.any():
            break
        attempt = pd.to_datetime(raw_str[remaining], format=fmt, errors="coerce")
        ok = attempt.notna()
        if ok.any():
            parsed.loc[attempt.index[ok]] = attempt[ok]
            remaining.loc[attempt.index[ok]] = False

    # Fallback ISO parser for any remaining valid ISO strings
    if remaining.any():
        attempt = pd.to_datetime(raw_str[remaining], errors="coerce")
        ok = attempt.notna()
        if ok.any():
            parsed.loc[attempt.index[ok]] = attempt[ok]
            remaining.loc[attempt.index[ok]] = False

    unparseable = (~is_null) & parsed.isna()
    return parsed, unparseable


def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 4) if total > 0 else 0.0


def clean_raw_v2_dataset(
    raw_db_path: Path | str = DEFAULT_RAW_DB_PATH,
    clean_db_path: Path | str = DEFAULT_CLEAN_DB_PATH,
    metrics_path: Path | str = DEFAULT_QUALITY_METRICS_PATH,
) -> Dict[str, Any]:
    """Clean raw V2 database deterministically and emit before/after quality metrics."""
    t0 = time_mod.perf_counter()
    raw_db_path = Path(raw_db_path)
    clean_db_path = Path(clean_db_path)
    metrics_path = Path(metrics_path)

    clean_db_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if clean_db_path.exists():
        clean_db_path.unlink()

    raw_conn = sqlite3.connect(f"file:{raw_db_path.as_posix()}?mode=ro", uri=True)
    table_names = [
        r[0]
        for r in raw_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    raw_dfs = {tbl: pd.read_sql_query(f"SELECT * FROM {tbl}", raw_conn) for tbl in table_names}
    raw_conn.close()

    quarantine_rows: List[Dict[str, Any]] = []

    def _quarantine(table_name: str, id_col: str, bad_df: pd.DataFrame, reason: str) -> None:
        if bad_df.empty:
            return
        for row in bad_df.to_dict(orient="records"):
            quarantine_rows.append(
                {
                    "source_table": table_name,
                    "record_id": str(row.get(id_col, "")),
                    "reason": reason,
                    "raw_payload": json.dumps({k: (None if pd.isna(v) else str(v)) for k, v in row.items()}),
                }
            )

    valid_dealerships = set(raw_dfs["dealerships"]["dealership_id"].tolist())
    valid_advisors = set(raw_dfs["service_advisors"]["advisor_id"].tolist())
    valid_customers = set(raw_dfs["customers"]["customer_id"].tolist())
    valid_vehicles = set(raw_dfs["vehicles"]["vehicle_id"].tolist())

    entity_metrics: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. Appointments: validate FKs (quarantine orphans)
    # ------------------------------------------------------------------
    appt_raw = raw_dfs["appointments"].copy()
    n_appt_raw = len(appt_raw)
    appt_orphan_mask = (
        (~appt_raw["customer_id"].isin(valid_customers))
        | (~appt_raw["vehicle_id"].isin(valid_vehicles))
        | (~appt_raw["dealership_id"].isin(valid_dealerships))
    )
    n_appt_orphan = int(appt_orphan_mask.sum())
    _quarantine("appointments", "appt_id", appt_raw[appt_orphan_mask], "orphan_fk")
    appt_clean = appt_raw[~appt_orphan_mask].copy()
    valid_appts = set(appt_clean["appt_id"].tolist())

    entity_metrics["appointments"] = {
        "raw_count": n_appt_raw,
        "clean_count": len(appt_clean),
        "excluded_quarantined": n_appt_orphan,
        "before": {"orphan_fk_count": n_appt_orphan, "orphan_fk_pct": _pct(n_appt_orphan, n_appt_raw)},
        "after": {"orphan_fk_count": 0, "orphan_fk_pct": 0.0},
    }

    # ------------------------------------------------------------------
    # 2. Repair Orders: parse dates, quarantine unparseable, dedup, clamp reversed ts,
    #    causal odometer validation & prior-only imputation, late-arrival flag
    # ------------------------------------------------------------------
    ro_raw = raw_dfs["repair_orders"].copy()
    n_ro_raw = len(ro_raw)

    ev_dt, ev_unparse = _parse_timestamps_multi(ro_raw["event_ts"])
    rec_dt, rec_unparse = _parse_timestamps_multi(ro_raw["recorded_ts"])
    close_dt, close_unparse = _parse_timestamps_multi(ro_raw["ro_close_ts"])
    ro_raw["_ev_dt"] = ev_dt
    ro_raw["_rec_dt"] = rec_dt
    ro_raw["_close_dt"] = close_dt

    unparse_mask = ev_unparse | rec_unparse | close_unparse
    n_ro_unparse = int(unparse_mask.sum())
    _quarantine("repair_orders", "ro_id", ro_raw[unparse_mask].drop(columns=["_ev_dt", "_rec_dt", "_close_dt"]), "irrecoverable_timestamp")
    ro_work = ro_raw[~unparse_mask].copy()

    # Check raw messy date format count (non-ISO strings that parsed cleanly)
    iso_pat = r"^\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}:\d{2}(?:\.\d+)?)?$"
    n_ro_non_iso = int((~ro_raw.loc[~unparse_mask, "event_ts"].astype(str).str.match(iso_pat)).sum())

    # Deduplicate on business key (vehicle_id, _ev_dt, status), keeping earliest ro_id / latest recorded_ts
    # Note: keep original ro_id if duplicates share business key by sorting _rec_dt desc, ro_id asc
    # Actually: original row has smaller ro_id while injected duplicate has higher ro_id and later recorded_ts;
    # to preserve FK links from service_lines/payments (which point to original ro_id), we sort ro_id asc
    # or check if duplicate has identical business key and keep the row whose ro_id is referenced or smallest ro_id.
    ro_work["_ev_iso"] = ro_work["_ev_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ro_work.sort_values(["vehicle_id", "_ev_iso", "status", "ro_id"], ascending=[True, True, True, True], inplace=True)
    dup_mask = ro_work.duplicated(subset=["vehicle_id", "_ev_iso", "status"], keep="first")
    n_ro_dup = int(dup_mask.sum())
    _quarantine("repair_orders", "ro_id", ro_work[dup_mask].drop(columns=["_ev_dt", "_rec_dt", "_close_dt", "_ev_iso"]), "duplicate_business_key")
    ro_work = ro_work[~dup_mask].copy()

    # Reversed timestamps: _close_dt < _ev_dt
    rev_mask = ro_work["_close_dt"].notna() & (ro_work["_close_dt"] < ro_work["_ev_dt"])
    n_ro_rev = int(rev_mask.sum())
    ro_work["has_invalid_ts"] = rev_mask.astype(int)
    ro_work.loc[rev_mask, "_close_dt"] = ro_work.loc[rev_mask, "_ev_dt"]

    # Late-arriving flag: recorded_ts - event_ts >= 1 day
    lag_days = (ro_work["_rec_dt"] - ro_work["_ev_dt"]).dt.total_seconds() / 86400.0
    ro_work["is_late_arrival"] = (lag_days >= 1.0).astype(int)
    n_ro_late = int(ro_work["is_late_arrival"].sum())

    # Odometer missingness & strictly causal validation / prior-only imputation
    odo_missing_raw = ro_work["odometer"].isna()
    n_odo_miss_raw = int(odo_missing_raw.sum())
    odo_vals = ro_work["odometer"].to_numpy(dtype=float)
    odo_err_raw_mask = (~odo_missing_raw) & ((odo_vals < 0) | (odo_vals > 900_000))
    n_odo_err_raw = int(odo_err_raw_mask.sum())

    ro_work["is_odometer_missing"] = odo_missing_raw.astype(int)
    ro_work["is_odo_erroneous"] = 0
    ro_work["is_odo_imputed"] = 0

    # Sort strictly chronologically by (vehicle_id, _ev_dt, _rec_dt) for causal prior-only check
    ro_work.sort_values(["vehicle_id", "_ev_dt", "_rec_dt", "ro_id"], inplace=True)
    ro_work.reset_index(drop=True, inplace=True)

    veh_ids = ro_work["vehicle_id"].to_numpy()
    ev_dts = ro_work["_ev_dt"].to_numpy()
    rec_dts = ro_work["_rec_dt"].to_numpy()
    odos = ro_work["odometer"].to_numpy(dtype=float)
    is_miss = ro_work["is_odometer_missing"].to_numpy()
    is_err = np.zeros(len(ro_work), dtype=int)
    is_imp = np.zeros(len(ro_work), dtype=int)

    prev_veh = -1
    prior_valid: List[Tuple[Any, Any, float]] = []
    for i in range(len(ro_work)):
        v = veh_ids[i]
        if v != prev_veh:
            prev_veh = v
            prior_valid = []

        curr_ev = ev_dts[i]
        curr_rec = rec_dts[i]
        # Only a prior RO with BOTH prior.event_ts < curr.event_ts AND prior.recorded_ts <= curr.recorded_ts
        # is point-in-time available for causal validation or imputation.
        eligible_odo: Optional[float] = None
        for p_ev, p_rec, p_odo in reversed(prior_valid):
            if p_ev < curr_ev and p_rec <= curr_rec:
                eligible_odo = p_odo
                break

        val = odos[i]
        if is_miss[i]:
            if eligible_odo is not None:
                odos[i] = eligible_odo
                is_imp[i] = 1
            else:
                odos[i] = np.nan  # preserve uncertainty if no point-in-time valid prior RO
        else:
            if val < 0 or val > 900_000 or (eligible_odo is not None and val < eligible_odo - 100.0):
                is_err[i] = 1
                if eligible_odo is not None:
                    odos[i] = eligible_odo
                    is_imp[i] = 1
                else:
                    odos[i] = np.nan
            else:
                prior_valid.append((curr_ev, curr_rec, val))

    ro_work["odometer"] = odos
    ro_work["is_odo_erroneous"] = is_err
    ro_work["is_odo_imputed"] = is_imp

    # Check FK integrity for repair_orders
    ro_orphan_mask = (
        (~ro_work["vehicle_id"].isin(valid_vehicles))
        | (~ro_work["dealership_id"].isin(valid_dealerships))
        | (~ro_work["advisor_id"].isin(valid_advisors))
        | (ro_work["appt_id"].notna() & (~ro_work["appt_id"].isin(valid_appts)))
    )
    # Nullify orphan appt_id only if appointment was quarantined, rather than dropping valid RO?
    # Wait: if an appointment was an orphan customer_id, its RO shouldn't remain silently inconsistent;
    # nullify appt_id and flag orphan_appt_unlinked OR quarantine? Let's check: in injector we only injected
    # orphan customer_id on appointments; if an attended appt had orphan customer_id, nullifying appt_id
    # breaks link; quarantining orphan ROs keeps PRAGMA foreign_key_check = 0!
    n_ro_orphan = int(ro_orphan_mask.sum())
    _quarantine("repair_orders", "ro_id", ro_work[ro_orphan_mask].drop(columns=["_ev_dt", "_rec_dt", "_close_dt", "_ev_iso"]), "orphan_fk")
    ro_clean = ro_work[~ro_orphan_mask].copy()

    ro_clean["event_ts"] = ro_clean["_ev_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ro_clean["recorded_ts"] = ro_clean["_rec_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ro_clean["ro_close_ts"] = np.where(
        ro_clean["_close_dt"].notna(),
        ro_clean["_close_dt"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        None,
    )
    ro_clean.drop(columns=["_ev_dt", "_rec_dt", "_close_dt", "_ev_iso"], inplace=True)
    valid_ros = set(ro_clean["ro_id"].tolist())

    n_odo_still_null = int(ro_clean["odometer"].isna().sum())
    entity_metrics["repair_orders"] = {
        "raw_count": n_ro_raw,
        "clean_count": len(ro_clean),
        "excluded_quarantined": n_ro_unparse + n_ro_dup + n_ro_orphan,
        "before": {
            "duplicate_count": n_ro_dup,
            "duplicate_pct": _pct(n_ro_dup, n_ro_raw),
            "non_iso_date_count": n_ro_non_iso,
            "non_iso_date_pct": _pct(n_ro_non_iso, n_ro_raw),
            "unparseable_ts_count": n_ro_unparse,
            "unparseable_ts_pct": _pct(n_ro_unparse, n_ro_raw),
            "reversed_ts_count": n_ro_rev,
            "reversed_ts_pct": _pct(n_ro_rev, n_ro_raw),
            "odometer_missing_count": n_odo_miss_raw,
            "odometer_missing_pct": _pct(n_odo_miss_raw, n_ro_raw),
            "odometer_erroneous_count": n_odo_err_raw,
            "odometer_erroneous_pct": _pct(n_odo_err_raw, n_ro_raw),
            "late_arrival_count": n_ro_late,
            "late_arrival_pct": _pct(n_ro_late, n_ro_raw),
        },
        "after": {
            "duplicate_count": 0,
            "duplicate_pct": 0.0,
            "non_iso_date_count": 0,
            "non_iso_date_pct": 0.0,
            "unparseable_ts_count": 0,
            "unparseable_ts_pct": 0.0,
            "reversed_ts_count": 0,
            "reversed_ts_pct": 0.0,
            "reversed_ts_clamped": n_ro_rev,
            "odometer_imputed_causal": int(ro_clean["is_odo_imputed"].sum()),
            "odometer_unresolved_null_count": n_odo_still_null,
            "odometer_unresolved_null_pct": _pct(n_odo_still_null, len(ro_clean)),
            "odometer_erroneous_flagged": int(ro_clean["is_odo_erroneous"].sum()),
            "late_arrival_flagged": int(ro_clean["is_late_arrival"].sum()),
        },
    }

    # ------------------------------------------------------------------
    # 3. Service Lines: normalize categories & validate FK to clean ROs
    # ------------------------------------------------------------------
    sl_raw = raw_dfs["service_lines"].copy()
    n_sl_raw = len(sl_raw)
    n_sl_inconsistent_raw = int((~sl_raw["category"].astype(str).str.strip().isin(SERVICE_CATEGORIES)).sum())
    sl_orphan = ~sl_raw["ro_id"].isin(valid_ros)
    _quarantine("service_lines", "line_id", sl_raw[sl_orphan], "orphan_parent_ro")
    sl_clean = sl_raw[~sl_orphan].copy()

    raw_cat = sl_clean["category"].astype(str).str.strip()
    mapped = raw_cat.str.lower().map(_SYNONYM_TO_CANONICAL)
    inconsistent_before = ~raw_cat.isin(SERVICE_CATEGORIES)
    unresolved_mask = mapped.isna()
    n_sl_unresolved = int(unresolved_mask.sum())

    sl_clean["category_was_normalized"] = (inconsistent_before & (~unresolved_mask)).astype(int)
    sl_clean["is_unresolved_category"] = unresolved_mask.astype(int)
    sl_clean["category"] = mapped.fillna("unresolved")

    entity_metrics["service_lines"] = {
        "raw_count": n_sl_raw,
        "clean_count": len(sl_clean),
        "excluded_quarantined": int(sl_orphan.sum()),
        "before": {
            "inconsistent_category_count": n_sl_inconsistent_raw,
            "inconsistent_category_pct": _pct(n_sl_inconsistent_raw, n_sl_raw),
        },
        "after": {
            "normalized_count": int(sl_clean["category_was_normalized"].sum()),
            "normalized_pct": _pct(int(sl_clean["category_was_normalized"].sum()), len(sl_clean)),
            "unresolved_count": n_sl_unresolved,
            "unresolved_pct": _pct(n_sl_unresolved, len(sl_clean)),
        },
    }

    # ------------------------------------------------------------------
    # 4. Payments & Invoices: flag negative erroneous vs preserve legitimate high-ticket
    # ------------------------------------------------------------------
    pay_raw = raw_dfs["payments_invoices"].copy()
    n_pay_raw = len(pay_raw)
    err_inv_raw = (pay_raw["total_paid"] < 0) | (pay_raw["subtotal"] < 0)
    high_valid_raw = (~err_inv_raw) & (pay_raw["subtotal"] >= 1800.0)
    pay_orphan = ~pay_raw["ro_id"].isin(valid_ros)
    _quarantine("payments_invoices", "invoice_id", pay_raw[pay_orphan], "orphan_parent_ro")
    pay_clean = pay_raw[~pay_orphan].copy()

    err_inv = (pay_clean["total_paid"] < 0) | (pay_clean["subtotal"] < 0)
    high_valid = (~err_inv) & (pay_clean["subtotal"] >= 1800.0)
    pay_clean["is_invoice_erroneous"] = err_inv.astype(int)
    pay_clean["is_high_ticket_valid"] = high_valid.astype(int)
    pay_clean.loc[err_inv, ["subtotal", "tax", "total_paid"]] = np.nan

    entity_metrics["payments_invoices"] = {
        "raw_count": n_pay_raw,
        "clean_count": len(pay_clean),
        "excluded_quarantined": int(pay_orphan.sum()),
        "before": {
            "erroneous_negative_count": int(err_inv_raw.sum()),
            "erroneous_negative_pct": _pct(int(err_inv_raw.sum()), n_pay_raw),
            "legitimate_high_ticket_count": int(high_valid_raw.sum()),
            "legitimate_high_ticket_pct": _pct(int(high_valid_raw.sum()), n_pay_raw),
        },
        "after": {
            "erroneous_nullified_and_flagged": int(err_inv.sum()),
            "legitimate_high_ticket_preserved": int(high_valid.sum()),
            "unresolved_null_count": int(pay_clean["total_paid"].isna().sum()),
        },
    }

    # ------------------------------------------------------------------
    # 5. Reminders & Reminder Responses: parse messy dates, flag late arrivals
    # ------------------------------------------------------------------
    rem_raw = raw_dfs["reminders"].copy()
    n_rem_raw = len(rem_raw)
    rem_dt, rem_unparse = _parse_timestamps_multi(rem_raw["event_ts"])
    n_rem_non_iso = int((~rem_raw.loc[~rem_unparse, "event_ts"].astype(str).str.match(iso_pat)).sum())
    _quarantine("reminders", "reminder_id", rem_raw[rem_unparse], "irrecoverable_timestamp")
    rem_clean = rem_raw[~rem_unparse].copy()
    rem_clean["event_ts"] = rem_dt[~rem_unparse].dt.strftime("%Y-%m-%d %H:%M:%S")
    valid_rems = set(rem_clean["reminder_id"].tolist())

    entity_metrics["reminders"] = {
        "raw_count": n_rem_raw,
        "clean_count": len(rem_clean),
        "excluded_quarantined": int(rem_unparse.sum()),
        "before": {"non_iso_date_count": n_rem_non_iso, "non_iso_date_pct": _pct(n_rem_non_iso, n_rem_raw)},
        "after": {"non_iso_date_count": 0, "non_iso_date_pct": 0.0},
    }

    resp_raw = raw_dfs["reminder_responses"].copy()
    resp_orphan = ~resp_raw["reminder_id"].isin(valid_rems)
    _quarantine("reminder_responses", "response_id", resp_raw[resp_orphan], "orphan_parent_reminder")
    resp_clean = resp_raw[~resp_orphan].copy()
    resp_ev = pd.to_datetime(resp_clean["event_ts"])
    resp_rec = pd.to_datetime(resp_clean["recorded_ts"])
    resp_clean["is_late_arrival"] = ((resp_rec - resp_ev).dt.total_seconds() / 86400.0 >= 1.0).astype(int)

    entity_metrics["reminder_responses"] = {
        "raw_count": len(resp_raw),
        "clean_count": len(resp_clean),
        "excluded_quarantined": int(resp_orphan.sum()),
        "before": {"late_arrival_count": int(resp_clean["is_late_arrival"].sum())},
        "after": {"late_arrival_flagged": int(resp_clean["is_late_arrival"].sum())},
    }

    # ------------------------------------------------------------------
    # 6. Contact Preference Events: detect & flag conflicting records (preserve append-only)
    # ------------------------------------------------------------------
    cpe_clean = raw_dfs["contact_preference_events"].copy()
    n_cpe_raw = len(cpe_clean)
    cpe_clean["_ev_iso"] = pd.to_datetime(cpe_clean["event_ts"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    # Conflict if same (customer_id, _ev_iso) appears >1 time
    conflict_mask = cpe_clean.duplicated(subset=["customer_id", "_ev_iso"], keep=False)
    cpe_clean["has_conflicting_record"] = conflict_mask.astype(int)
    cpe_clean.drop(columns=["_ev_iso"], inplace=True)

    entity_metrics["contact_preference_events"] = {
        "raw_count": n_cpe_raw,
        "clean_count": len(cpe_clean),
        "excluded_quarantined": 0,
        "before": {"conflicting_records_count": int(conflict_mask.sum()), "conflicting_pct": _pct(int(conflict_mask.sum()), n_cpe_raw)},
        "after": {"conflicting_records_flagged": int(conflict_mask.sum()), "append_only_preserved": True},
    }

    # ------------------------------------------------------------------
    # 7. Feedback / Complaints: quarantine orphan FKs, preserve MNAR missing CSAT
    # ------------------------------------------------------------------
    fb_raw = raw_dfs["feedback_complaints"].copy()
    n_fb_raw = len(fb_raw)
    fb_orphan = (~fb_raw["ro_id"].isin(valid_ros)) | (~fb_raw["customer_id"].isin(valid_customers))
    _quarantine("feedback_complaints", "feedback_id", fb_raw[fb_orphan], "orphan_fk")
    fb_clean = fb_raw[~fb_orphan].copy()
    fb_miss = fb_clean["csat_score"].isna()
    fb_clean["is_csat_missing"] = fb_miss.astype(int)

    entity_metrics["feedback_complaints"] = {
        "raw_count": n_fb_raw,
        "clean_count": len(fb_clean),
        "excluded_quarantined": int(fb_orphan.sum()),
        "before": {
            "orphan_fk_count": int(fb_orphan.sum()),
            "orphan_fk_pct": _pct(int(fb_orphan.sum()), n_fb_raw),
            "csat_missing_count": int(fb_raw["csat_score"].isna().sum()),
            "csat_missing_pct": _pct(int(fb_raw["csat_score"].isna().sum()), n_fb_raw),
        },
        "after": {
            "orphan_fk_count": 0,
            "orphan_fk_pct": 0.0,
            "csat_missing_preserved_and_flagged": int(fb_miss.sum()),
            "csat_missing_pct": _pct(int(fb_miss.sum()), len(fb_clean)),
        },
    }

    # ------------------------------------------------------------------
    # 8. Cancellations/No-Shows: validate FK to clean appointments
    # ------------------------------------------------------------------
    cn_raw = raw_dfs["cancellations_no_shows"].copy()
    cn_orphan = ~cn_raw["appt_id"].isin(valid_appts)
    _quarantine("cancellations_no_shows", "event_id", cn_raw[cn_orphan], "orphan_parent_appt")
    cn_clean = cn_raw[~cn_orphan].copy()
    entity_metrics["cancellations_no_shows"] = {
        "raw_count": len(cn_raw),
        "clean_count": len(cn_clean),
        "excluded_quarantined": int(cn_orphan.sum()),
    }

    # ------------------------------------------------------------------
    # 9. Write clean SQLite DB + quarantine table + view
    # ------------------------------------------------------------------
    clean_tables = {
        "dealerships": raw_dfs["dealerships"],
        "service_advisors": raw_dfs["service_advisors"],
        "customers": raw_dfs["customers"],
        "vehicles": raw_dfs["vehicles"],
        "contact_preference_events": cpe_clean,
        "appointments": appt_clean,
        "cancellations_no_shows": cn_clean,
        "repair_orders": ro_clean,
        "service_lines": sl_clean,
        "payments_invoices": pay_clean,
        "reminders": rem_clean,
        "reminder_responses": resp_clean,
        "feedback_complaints": fb_clean,
        "target_windows": raw_dfs["target_windows"],
        "quarantined_records": pd.DataFrame(
            quarantine_rows, columns=["source_table", "record_id", "reason", "raw_payload"]
        ),
    }

    clean_conn = sqlite3.connect(clean_db_path)
    for tbl, df in clean_tables.items():
        df.to_sql(tbl, clean_conn, if_exists="replace", index=False)

    # Recreate dynamic service_category_state_view
    clean_conn.execute("DROP VIEW IF EXISTS service_category_state_view")
    clean_conn.execute(
        """
        CREATE VIEW service_category_state_view AS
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
    )
    clean_conn.commit()
    clean_conn.close()

    elapsed = round(time_mod.perf_counter() - t0, 2)
    report = {
        "raw_db": str(raw_db_path),
        "clean_db": str(clean_db_path),
        "elapsed_seconds": elapsed,
        "total_quarantined": len(quarantine_rows),
        "entities": entity_metrics,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean V2 raw database and emit quality metrics.")
    parser.add_argument("--raw-db", type=str, default=str(DEFAULT_RAW_DB_PATH))
    parser.add_argument("--clean-db", type=str, default=str(DEFAULT_CLEAN_DB_PATH))
    args = parser.parse_args()
    res = clean_raw_v2_dataset(raw_db_path=args.raw_db, clean_db_path=args.clean_db)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
