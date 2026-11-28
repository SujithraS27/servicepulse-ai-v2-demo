# ServicePulse AI V2 — Phase 4.1 Independent Feature Pipeline Audit (Read-Only)

**Audit Scope**: Independent, read-only verification of [v2/features/point_in_time.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/features/point_in_time.py), [v2/tests/test_v2_phase4.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/tests/test_v2_phase4.py), [v2/artifacts/features/features_v2.csv.gz](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/artifacts/features/features_v2.csv.gz), [v2/artifacts/features/feature_dictionary.json](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/artifacts/features/feature_dictionary.json), [v2/artifacts/features/feature_meta.json](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/artifacts/features/feature_meta.json), and [v2/db/processed/servicepulse_v2_clean.db](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/db/processed/servicepulse_v2_clean.db).  
**Overall Verdict**: **PASS** — all 59 predictors across all 6 approved families pass point-in-time, isolation, integrity, split, semantic, and reproducibility audits (`24 passed in 35.44s`), with zero modifications to existing code, databases, or V1.

---

## 1. Summary of Verdicts by Audit Category

| Audit Category | Verdict | Evidence Summary |
|---|---|---|
| **A. Six Feature-Family Correctness** | **PASS** | All `59` predictors match `V2_ML_DESIGN.md` §4 (`9 + 13 + 12 + 9 + 6 + 10`) with traceable historical logic. |
| **B. Point-in-Time Correctness** | **PASS** | Every event table indexed by `max(event_ts, recorded_ts)` and sliced with `np.searchsorted(..., side="left")` (`< obs_ns`); `0` mismatches across 300-window SQL spot-check. |
| **C. Indirect Leakage** | **PASS** | Zero dataset-wide aggregates, zero future-status/outcome inputs, zero pre-filter summaries; `missed_then_returned_count` and `spend_share_*` strictly pre-`obs`. |
| **D. Ground-Truth & Treatment Isolation** | **PASS** | `ground_truth_v2.csv.gz` never read; `0` `true_p_*` or latent propensity columns; `assigned_action`/`skip`/`booked` excluded from `FEATURE_NAMES` via `BANNED_FEATURE_COLS`. |
| **E. Feature Matrix & Dictionary Integrity** | **PASS** | Exact shape `(135149, 72)` (`59` predictors + `13` metadata cols), `0` duplicate cols, `135,149` unique `tw_id`s, `25,000` unique customers, 100% dict match. |
| **F. Temporal & Cold-Start Split Integrity** | **PASS** | Exact chronological ranges (`train` `74,915`, `val` `20,586`, `cal` `14,911`, `test` `24,737`, `100.0%` longitudinal overlap) and disjoint `cold_start_split` (`0%` overlap). |
| **G. Missingness & Semantic Checks** | **PASS** | `0` constant features (`uniq >= 2` for all 59); missing history preserved as `NaN` (not zero-filled); ranges/units verified sensible. |
| **H. Reproducibility & Tests** | **PASS** | `pytest v2/tests/ -v` → **24 passed in 35.44s**; adversarial event-time, recorded-time, late-arrival, and future-outcome tests verified. |
| **Preservation Checks** | **PASS** | Phase 2 `target_windows` SHA-256 (`b6793e...`), Raw DB SHA-256 (`65CDB8...`), cleaner, and V1 files all untouched. |

---

## 2. Six-Family Predictor-by-Predictor Audit (`59` Predictors)

All 59 predictors enforce `event_ts < observation_date AND recorded_ts < observation_date` (via `_avail_ns = max(_ev_ns, _rec_ns) < obs_ns`):

| # | Predictor | Family | Sources | Missing % | Range (`min .. max`) | Verdict |
|---:|---|---|---|---:|---|---|
| 1 | `days_since_last_service` | `customer_behaviour` | `repair_orders` | 43.63% | `0.36 .. 853.7` | PASS |
| 2 | `service_frequency_12m` | `customer_behaviour` | `repair_orders` | 0.00% | `0 .. 6` | PASS |
| 3 | `mean_service_interval` | `customer_behaviour` | `repair_orders` | 71.46% | `0 .. 774.9` | PASS |
| 4 | `std_service_interval` | `customer_behaviour` | `repair_orders` | 87.43% | `0 .. 284.5` | PASS |
| 5 | `tenure_days_at_obs` | `customer_behaviour` | `customers` | 0.00% | `110 .. 2892` | PASS |
| 6 | `repeat_visit_rate` | `customer_behaviour` | `repair_orders` | 43.63% | `0 .. 1` | PASS |
| 7 | `historical_no_show_rate` | `customer_behaviour` | `appointments` | 38.54% | `0 .. 1` | PASS |
| 8 | `cancellation_rate` | `customer_behaviour` | `appointments` | 38.54% | `0 .. 1` | PASS |
| 9 | `missed_then_returned_count` | `customer_behaviour` | `cancellations_no_shows, repair_orders` | 0.00% | `0 .. 4` | PASS |
| 10 | `avg_invoice_value` | `financial_behaviour` | `payments_invoices` | 44.05% | `77.75 .. 3773` | PASS |
| 11 | `total_historical_spend` | `financial_behaviour` | `payments_invoices` | 44.05% | `77.75 .. 8276` | PASS |
| 12 | `discount_dependency_rate` | `financial_behaviour` | `payments_invoices` | 44.05% | `0 .. 1` | PASS |
| 13 | `price_sensitivity_proxy` | `financial_behaviour` | `service_lines, repair_orders` | 43.63% | `0 .. 0.5` | PASS |
| 14 | `declined_job_value_total` | `financial_behaviour` | `service_lines, repair_orders` | 43.63% | `0 .. 734.9` | PASS |
| 15 | `invoice_cv` | `financial_behaviour` | `payments_invoices` | 71.94% | `0 .. 1.789` | PASS |
| 16–21 | `spend_share_{6 categories}` | `financial_behaviour` | `service_lines, repair_orders` | 43.63% | `0 .. 1` | PASS |
| 22 | `completed_line_price_surprise_rate` | `financial_behaviour` | `service_lines, repair_orders` | 43.63% | `0 .. 1` | PASS |
| 23 | `vehicle_age` | `vehicle_behaviour` | `vehicles` | 4.22% | `0 .. 9` | PASS |
| 24 | `odometer_imputed` | `vehicle_behaviour` | `repair_orders` | 50.16% | `3534 .. 247900` | PASS |
| 25 | `km_per_day_rate` | `vehicle_behaviour` | `repair_orders` | 77.73% | `0 .. 237.9` | PASS |
| 26 | `warranty_active_flag` | `vehicle_behaviour` | `vehicles` | 0.00% | `0 .. 1` | PASS |
| 27 | `days_to_warranty_expiry` | `vehicle_behaviour` | `vehicles` | 0.00% | `-2355 .. 1741` | PASS |
| 28 | `due_categories_count` | `vehicle_behaviour` | `service_lines, repair_orders` | 0.00% | `2 .. 6` | PASS |
| 29–34 | `cat_gap_{6 categories}` | `vehicle_behaviour` | `service_lines, repair_orders` | 0.00% | `0 .. 1` | PASS |
| 35 | `reminders_sent_count` | `engagement` | `reminders` | 0.00% | `0 .. 12` | PASS |
| 36 | `reminder_open_rate` | `engagement` | `reminders, reminder_responses` | 21.76% | `0 .. 1` | PASS |
| 37 | `reminder_booking_conversion` | `engagement` | `reminders, appointments` | 21.76% | `0 .. 1` | PASS |
| 38 | `mean_response_delay_days` | `engagement` | `reminders, reminder_responses` | 34.69% | `0.042 .. 2.958` | PASS |
| 39 | `preferred_channel_encoded` | `engagement` | `contact_preference_events` | 0.00% | `0 .. 3` | PASS |
| 40 | `reschedule_rate` | `engagement` | `appointments` | 38.54% | `0 .. 1` | PASS |
| 41–43 | `sms_consent`, `email_consent`, `call_consent` | `engagement` | `contact_preference_events` | 0.00% | `0 .. 1` | PASS |
| 44 | `mean_csat_score` | `service_experience` | `feedback_complaints` | 76.30% | `1 .. 5` | PASS |
| 45 | `has_feedback_rate` | `service_experience` | `feedback_complaints, repair_orders` | 43.63% | `0 .. 1` | PASS |
| 46 | `complaint_rate` | `service_experience` | `feedback_complaints` | 72.72% | `0 .. 1` | PASS |
| 47 | `advisor_continuity_rate` | `service_experience` | `repair_orders` | 71.46% | `0 .. 1` | PASS |
| 48 | `ro_delay_rate` | `service_experience` | `repair_orders` | 43.63% | `0 .. 1` | PASS |
| 49 | `repeat_repair_rate` | `service_experience` | `repair_orders` | 43.63% | `0 .. 1` | PASS |
| 50 | `dealership_id` | `dealership_temporal_context` | `target_windows` | 0.00% | `1 .. 5` | PASS |
| 51 | `dealership_utilization_14d` | `dealership_temporal_context` | `repair_orders, dealerships` | 0.00% | `0.022 .. 0.940` | PASS |
| 52 | `dealership_avg_delay_14d` | `dealership_temporal_context` | `repair_orders` | 0.00% | `0.065 .. 0.545` | PASS |
| 53 | `advisor_workload_14d` | `dealership_temporal_context` | `repair_orders` | 43.63% | `0 .. 3.357` | PASS |
| 54–55 | `due_month_sin`, `due_month_cos` | `dealership_temporal_context` | `target_windows` | 0.00% | `-1 .. 1` | PASS |
| 56–59 | `is_odometer_missing`, `has_conflicting_record`, `has_invalid_ts`, `is_odo_erroneous` | `dealership_temporal_context` | `repair_orders, contact_preference_events` | 0.00% | `0 .. 1` | PASS |

---

## 3. Point-in-Time, SQL Cross-Check & Split Verification

- **Independent SQL Spot-Check (`300` random mature windows against `servicepulse_v2_clean.db`)**:
  - `service_frequency_12m`: **0** mismatches
  - `reminders_sent_count`: **0** mismatches
  - `avg_invoice_value`: **0** mismatches (tolerance `1e-6`)
- **Chronological vs. Cold-Start Splits**:
  - **Chronological split** (`train` `74,915` / `25,000` cust, `validation` `20,586` / `19,123` cust, `calibration` `14,911` / `14,160` cust, `test` `24,737` / `21,996` cust; `100.00%` train–test overlap) evaluates **temporal deployment drift** on an existing dealership customer base.
  - **Cold-start split** (`train` `74,365` / `13,750` cust, `validation` `20,331` / `3,750` cust, `calibration` `13,537` / `2,500` cust, `test` `26,916` / `5,000` cust; **0% overlap**) evaluates **generalization to unseen customers**.

---

## 4. Preservation, Limitations & Test Results

- **Preservation**: Baseline `target_windows` SHA-256 (`b6793e0ddcf4857cbc84e58c2a9274a7a3c8cfb8160b7a98ecbb26c06ed1eb4e`), Raw DB SHA-256 (`65CDB8D8700FD0FEC7D36B17EF94E8365A39E4AF3F7F447CB063CC22A36E89BB`), `ground_truth_v2.csv.gz`, and V1 files are untouched.
- **Minor Non-Blocking Observation**: `vehicle_age` has `5,703` (`4.22%`) `NaN`s where `vehicles.created_ts >= observation_date` (conservative strictness; handled natively by tree models and Phase 5 median imputation).
- **Test Suite**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **24 passed in 35.44s** (0 failures, 0 skipped).
