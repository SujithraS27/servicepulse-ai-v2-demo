# ServicePulse AI V2 — Phase 3 Data Quality Injection, Cleaning & Before/After Report

**Injection Seed**: `42` (deterministic `np.random.default_rng(seed * 1000 + 7)`)  
**Authoritative Baseline Preserved**: `v2/db/servicepulse_v2.db` (`target_windows` SHA-256 unchanged: `b6793e0ddcf4857cbc84e58c2a9274a7a3c8cfb8160b7a98ecbb26c06ed1eb4e`)  
**Raw Corrupted Layer**: `v2/db/raw/servicepulse_v2_raw.db` + `v2/db/raw/injection_meta.json` (`6.63s`)  
**Cleaned Processed Layer**: `v2/db/processed/servicepulse_v2_clean.db` + `v2/db/processed/quality_metrics.json` (`4.66s`)  

---

## 1. Injection Methodology & Exact Quality Problems Introduced

[v2/data_quality/quality_injector.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/data_quality/quality_injector.py) reads the Phase 2 baseline in read-only mode (`mode=ro`) and writes a separate raw SQLite database (`PRAGMA foreign_keys=OFF`) without conditioning any defect or MNAR pattern on future churn outcomes (`skip`, `booked`, `attended`):

| Category | Target Table | Defect / Pattern | Injected Count |
|---|---|---|---:|
| Artificial | `payments_invoices` | Legitimate extreme high-ticket repairs (`$1,800–$3,500`) | 1,079 |
| Artificial | `payments_invoices` | Erroneous negative invoice totals (`total_paid < 0`, `subtotal < 0`) | 816 |
| MNAR | `repair_orders` | Missing odometer (`8%` base + `20%` when `vehicle_age >= 8`) | 4,842 |
| Artificial | `repair_orders` | Erroneous odometer (`< 0` or `> 900,000`) | 799 |
| Artificial | `repair_orders` | Reversed timestamps (`ro_close_ts < event_ts`) | 523 |
| Artificial | `repair_orders` | Non-ISO date formats (`MM/DD/YYYY`, `DD-Mon-YY`, `YYYY/MM/DD`) | 3,388 |
| Artificial | `repair_orders` | Unparseable timestamps (`99/99/9999 INVALID`) | 123 |
| Artificial | `repair_orders` | Duplicate / near-duplicate ROs on `(vehicle_id, event_ts, status)` | 1,392 |
| Artificial | `reminders` | Non-ISO date formats | 7,001 |
| Artificial | `service_lines` | Inconsistent category labels (`"Oil Change"`, `"A/C"`, `"tires"`, etc.) | 7,461 |
| Artificial | `contact_preference_events` | Conflicting consent records at identical `event_ts` | 839 |
| MNAR | `feedback_complaints` | Missing `csat_score` (`8%` if `complaint_flag=1`, `18%` otherwise) | 3,065 |
| Artificial | `feedback_complaints` | Orphan FK (`ro_id = 9999999`) | 161 |
| Artificial | `appointments` | Orphan FK (`customer_id = 9999999`) | 473 |

---

## 2. Documented Cleaning Rules & Leakage Protection

[v2/data_quality/cleaner.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/data_quality/cleaner.py) reads `servicepulse_v2_raw.db` (`mode=ro`) and applies deterministic rules while tracking every exclusion in `quarantined_records` (`4,296` total rows quarantined, never silently deleted):

1. **Foreign-Key Validation & Orphan Quarantine**: Invalid `customer_id`/`ro_id` rows (and dependent child rows whose parent RO/appointment was quarantined) are moved to `quarantined_records` with `reason` (`orphan_fk`, `orphan_parent_ro`, `orphan_parent_appt`, `orphan_parent_reminder`).
2. **Multi-Format Timestamp Parsing & Reversal Repair**: Parses ISO and messy string formats to standardized `%Y-%m-%d %H:%M:%S`. Irrecoverable dates (`123` ROs) are quarantined (`irrecoverable_timestamp`); reversed `ro_close_ts < event_ts` (`519` ROs) are clamped to `event_ts` and flagged `has_invalid_ts = 1`.
3. **Business-Key Deduplication**: Deduplicates `repair_orders` on `(vehicle_id, event_ts, status)` (`1,392` duplicates quarantined as `duplicate_business_key`).
4. **Causal Odometer Validation & Prior-Only Imputation**: Flags `is_odometer_missing` and `is_odo_erroneous` (`< 0`, `> 900,000`, or `< prior_valid_odo - 100`). Imputes **strictly from the vehicle's prior valid ROs** (`3,197` imputed) and leaves `2,394` (`4.33%`) as `NULL` where no prior valid RO exists — never peeking at future ROs.
5. **Category Normalization**: Maps synonyms case-insensitively to the 6 canonical categories (`7,394` normalized, `0` unresolved), flagging `category_was_normalized = 1`.
6. **Invoice Validation vs. Extreme Preservation**: Nullifies and flags `808` negative invoices (`is_invoice_erroneous = 1`) while preserving all `1,069` surviving legitimate `$1,800–$3,500` repairs (`is_high_ticket_valid = 1`).
7. **Late Arrivals & Preference Conflicts**: Flags `is_late_arrival = 1` (`2,093` ROs, `2,876` reminder responses) and `has_conflicting_record = 1` (`1,678` preference rows) so Phase 4 point-in-time queries enforce `event_ts < observation_date AND recorded_ts < observation_date`.
8. **Feedback MNAR Preservation**: Flags `is_csat_missing = 1` (`3,009` rows, `16.84%`) without inventing fake CSAT scores.

---

## 3. Before/After Data-Quality Metrics by Entity

| Entity | Raw Count | Clean Count | Quarantined | Key Before Metric | Key After Metric |
|---|---:|---:|---:|---|---|
| `appointments` | 63,359 | 62,886 | 473 | `473` orphan FKs (`0.75%`) | `0` orphan FKs (`0.00%`) |
| `repair_orders` | 57,203 | 55,297 | 1,906 | `1,392` dups (`2.43%`), `3,351` non-ISO (`5.86%`), `123` unparseable (`0.22%`), `519` reversed (`0.91%`), `4,829` missing odo (`8.44%`), `797` err odo (`1.39%`) | `0` dups, `0` non-ISO, `0` unparseable, `0` reversed (`519` clamped), `3,197` causal-imputed, `2,394` unresolved `NULL` (`4.33%`), `2,093` late flagged |
| `service_lines` | 105,441 | 104,443 | 998 | `7,461` inconsistent categories (`7.08%`) | `7,394` normalized (`7.08%` of clean), `0` unresolved (`0.00%`) |
| `payments_invoices` | 54,037 | 53,539 | 498 | `816` negative (`1.51%`), `1,079` high-ticket (`2.00%`) | `808` nullified & flagged, `1,069` high-ticket preserved intact |
| `reminders` | 114,876 | 114,876 | 0 | `7,001` non-ISO dates (`6.09%`) | `0` non-ISO dates (`0.00%`) |
| `reminder_responses` | 70,409 | 70,409 | 0 | `2,876` late arrivals | `2,876` late arrivals flagged (`0` dropped) |
| `contact_preference_events` | 28,805 | 28,805 | 0 | `1,678` conflicting rows (`5.83%`) | `1,678` flagged, append-only preserved |
| `feedback_complaints` | 18,211 | 17,870 | 341 | `341` orphan FKs (`1.87%`), `3,065` missing CSAT (`16.83%`) | `0` orphan FKs, `3,009` missing CSAT preserved & flagged (`16.84%`) |
| `cancellations_no_shows` | 10,760 | 10,680 | 80 | `80` child rows of orphan appts | `0` orphan FKs (`0.00%`) |

---

## 4. Known Limitations & Test Results

- **Known Limitations**:
  - `2,394` (`4.33%`) of clean `repair_orders` retain `odometer = NULL` when a vehicle's first-ever RO had missing/erroneous mileage (deliberate choice to preserve uncertainty rather than leak future ROs).
  - `123` unparseable ROs and `473` orphan appointments (plus dependent child rows) are quarantined rather than repaired, slightly reducing event counts in `servicepulse_v2_clean.db` relative to `servicepulse_v2.db`.
  - All data and defects are synthetic (`seed = 42`).
- **Pytest Results**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **19 passed in 47.55s** (`10` Phase 2/2.1 tests + `9` Phase 3 tests, 0 failures, 0 skipped).
