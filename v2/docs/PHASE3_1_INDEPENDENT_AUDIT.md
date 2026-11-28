# ServicePulse AI V2 — Phase 3.1 Independent Data Quality & Cleaning Audit (Read-Only)

**Audit Scope**: Verification of `v2/db/servicepulse_v2.db` (Phase 2 baseline), `v2/db/raw/servicepulse_v2_raw.db` (Phase 3 raw), `v2/db/processed/servicepulse_v2_clean.db` (Phase 3 clean), `v2/data_quality/`, and `v2/tests/test_v2_phase3.py`, including the targeted Phase 3.1 odometer imputation correction.  
**Overall Verdict**: **PASS (All 8 Checks Pass)** — zero baseline or raw DB tampering, exact 100% quarantine accounting (`4,296` rows), `0` late-arrival odometer imputation violations (`1 -> 0`), and **20 passed in 34.38s**.

---

### 1. Baseline Preservation & Isolation — **PASS**
- **Files/Tables Inspected**: `v2/db/servicepulse_v2.db`, `v2/db/raw/servicepulse_v2_raw.db`, `v2/db/processed/servicepulse_v2_clean.db`.
- **Evidence**:
  - `target_windows` SHA-256 in `servicepulse_v2.db` is unchanged: `b6793e0ddcf4857cbc84e58c2a9274a7a3c8cfb8160b7a98ecbb26c06ed1eb4e`.
  - Raw (`v2/db/raw/servicepulse_v2_raw.db`) and clean (`v2/db/processed/servicepulse_v2_clean.db`) databases are separate files; `cleaner.py` reads `servicepulse_v2_raw.db` in `mode=ro`.
  - `PRAGMA table_info` across all tables in both `raw` and `clean` DBs confirms **0** `true_p_*` or latent propensity columns (`diligence`, `price_sensitivity`, `convenience_pref`, `initial_trust`, `outside_garage_affinity`).

---

### 2. Duplicate Handling — **PASS**
- **Business Key**: `(vehicle_id, event_ts, status)` on `repair_orders` (in `v2/data_quality/cleaner.py`).
- **Evidence**:
  - In `servicepulse_v2.db` (clean baseline), there are **0** collisions on `(vehicle_id, event_ts, status)` — confirming legitimate repeated ROs never share the exact second-level `(vehicle_id, event_ts, status)` key.
  - In `servicepulse_v2_clean.db`, **0** collisions remain; all **1,392** injected duplicate ROs were quarantined with `reason = 'duplicate_business_key'`.
  - Traceability: `1,380` quarantined duplicates match a surviving RO in `clean_db` on `(vehicle_id, event_ts, status)`, and the remaining `12` match an original RO that was itself quarantined for `orphan_fk` (child of an orphan appointment).

---

### 3. Timestamp Integrity — **PASS**
- **Files/Tables Inspected**: `repair_orders` and all 8 event tables in `servicepulse_v2_clean.db`.
- **Evidence**:
  - `cleaner.py` clamped `519` reversed ROs (`ro_close_ts < event_ts`) to `ro_close_ts = event_ts` and flagged `has_invalid_ts = 1` (`4` of those `519` were subsequently quarantined for `orphan_fk`, leaving `515` in `clean_db`, 100% with `ro_close_ts == event_ts`).
  - Clamping `ro_close_ts = event_ts` (`ro_open_ts`) does not fabricate earlier availability because `recorded_ts >= event_ts` holds on **0 violations** across all 8 event tables (`contact_preference_events`, `appointments`, `cancellations_no_shows`, `repair_orders`, `payments_invoices`, `reminders`, `reminder_responses`, `feedback_complaints`), and point-in-time extraction gates by `event_ts < observation_date AND recorded_ts < observation_date`.
  - All `123` unparseable RO timestamps were quarantined (`irrecoverable_timestamp`) rather than guessed.

---

### 4. Odometer Imputation — **PASS (Targeted Phase 3.1 Correction Verified)**
- **Original Audit Finding**: `1` of `3,197` (`0.03%`) imputed ROs inherited `odometer` from an immediate prior RO with `prior.event_ts < curr.event_ts` but `prior.recorded_ts > curr.recorded_ts` (late-arriving prior RO).
- **Exact Code Correction**: Updated `v2/data_quality/cleaner.py` to track `prior_valid` `(event_ts, recorded_ts, odometer)` per `vehicle_id` and require **both** `prior.event_ts < curr.event_ts` **and** `prior.recorded_ts <= curr.recorded_ts` for causal validation and imputation.
- **Regression Test**: Added `test_late_arriving_prior_ro_not_used_for_odometer_imputation` in `v2/tests/test_v2_phase3.py` (verifying a late-arriving prior RO is NOT used, while a point-in-time valid prior RO IS used).
- **Before vs. After Counts** (`servicepulse_v2_clean.db` rebuilt solely from unchanged `servicepulse_v2_raw.db`, SHA-256 `65CDB8D8700FD0FEC7D36B17EF94E8365A39E4AF3F7F447CB063CC22A36E89BB`):
  - Imputed ROs: `3,197` → **`3,196`** (`-1` row)
  - Unresolved first-visit / unavailable `NULL` odometers: `2,394` → **`2,395`** (`+1` row, `4.3312%`)
  - Late-arrival imputation violations (`prior.recorded_ts > curr.recorded_ts`): `1` → **`0`**
  - Negative odometers, `>900,000`, backward jumps: **`0`**
- **Unrelated Metrics Unchanged**: `4,296` quarantined rows, `515` clamped reversed-ts ROs, `7,394` normalized categories, `808` nullified negative invoices, `1,069` preserved high-ticket invoices.
- **Remaining Limitation**: `2,395` (`4.33%`) ROs retain `odometer = NULL` where no point-in-time valid prior RO exists (deliberate preservation of uncertainty).

---

### 5. Category Normalization — **PASS**
- **Files/Tables Inspected**: `service_lines`, `quarantined_records` in `servicepulse_v2_clean.db`, `_SYNONYM_TO_CANONICAL` in `cleaner.py`.
- **Evidence**:
  - Raw `service_lines` had `7,461` inconsistent category labels (`7.08%`).
  - Of the `998` `service_lines` quarantined under `reason = 'orphan_parent_ro'`, exactly **67** carried inconsistent category labels (`7,461 - 67 = 7,394`), reconciling the 67-label difference 100%.
  - All `7,394` surviving inconsistent labels were normalized (`0` unresolved, `0.00%`). `_SYNONYM_TO_CANONICAL` maps disjoint synonym sets to the 6 canonical categories (`oil_filters`, `brakes`, `tyres`, `battery`, `ac_service`, `belts_hoses`), with `"unresolved"` fallback for unknown strings.

---

### 6. Invoice Quality — **PASS**
- **Files/Tables Inspected**: `payments_invoices`, `quarantined_records` in `servicepulse_v2_clean.db`.
- **Evidence**:
  - Raw `payments_invoices`: `816` erroneous negative invoices, `1,079` legitimate high-ticket invoices (`$1,800–$3,500`).
  - Quarantined (`orphan_parent_ro`, `498` rows): `8` negative + `10` high-ticket.
  - Surviving clean `payments_invoices` (`53,539` rows): all `808` negative invoices (`808 + 8 = 816`) are nullified and flagged `is_invoice_erroneous = 1`; all `1,069` legitimate high-ticket invoices (`1,069 + 10 = 1,079`) are preserved intact with `is_high_ticket_valid = 1`. High-ticket injection uses `rng.random(n_pay) < 0.020`, completely independent of `target_windows.skip`.

---

### 7. Quarantine & Data Accounting — **PASS**
- **Quarantine Breakdown (`4,296` total rows, zero double-counting)**:
  - `appointments` / `orphan_fk`: `473`
  - `cancellations_no_shows` / `orphan_parent_appt`: `80`
  - `feedback_complaints` / `orphan_fk`: `341`
  - `payments_invoices` / `orphan_parent_ro`: `498`
  - `repair_orders` / `duplicate_business_key`: `1,392`
  - `repair_orders` / `irrecoverable_timestamp`: `123`
  - `repair_orders` / `orphan_fk`: `391`
  - `service_lines` / `orphan_parent_ro`: `998`
- **Exact Reconciliation**: Across all 14 physical tables, `raw_count - clean_count == quarantined_count` holds with **0** discrepancies.
- **Unresolved Quality Issues Retained & Flagged**:
  - `2,394` (`4.33%`) first-visit `repair_orders.odometer = NULL`
  - `808` (`1.51%`) `payments_invoices` with nullified negative amounts (`is_invoice_erroneous = 1`)
  - `3,009` (`16.84%`) `feedback_complaints` with MNAR `csat_score = NULL` (`is_csat_missing = 1`)

---

### 8. Final Verification & V1 Preservation — **PASS**
- **V2 Test Suite**: `C:\Users\sujit\.gemini\antigravity\scratch\servicepulse-ai\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **20 passed in 34.38s** (`10` Phase 2/2.1 tests + `10` Phase 3/3.1 tests, 0 failures, 0 skipped).
- **V1 Preservation**: Zero V1 files modified (`artifacts/`, `backend/`, `data/`, `frontend/`, `tests/`, `PLAN.md`, `README.md` untouched).
