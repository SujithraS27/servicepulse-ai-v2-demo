# ServicePulse AI V2 — Phase 4 Point-in-Time Feature Pipeline Report

**Source Database**: `v2/db/processed/servicepulse_v2_clean.db` (Phase 3.1 cleaned layer)  
**Feature Matrix**: `v2/artifacts/features/features_v2.csv.gz` (`135,149` mature target windows, `25,000` unique customers)  
**Feature Dictionary**: `v2/artifacts/features/feature_dictionary.json` (`59` predictors across 6 families)  
**Metadata & Audit**: `v2/artifacts/features/feature_meta.json`  
**Generation Runtime**: `66.37s`  

---

## 1. Six Point-in-Time Feature Families (`59` Predictors)

| Family | Count | Implemented Features | Source Tables |
|---|---:|---|---|
| **1. Customer Behaviour** | 9 | `days_since_last_service`, `service_frequency_12m`, `mean_service_interval`, `std_service_interval`, `tenure_days_at_obs`, `repeat_visit_rate`, `historical_no_show_rate`, `cancellation_rate`, `missed_then_returned_count` | `repair_orders`, `customers`, `appointments`, `cancellations_no_shows` |
| **2. Financial Behaviour** | 13 | `avg_invoice_value`, `total_historical_spend`, `discount_dependency_rate`, `price_sensitivity_proxy`, `declined_job_value_total`, `invoice_cv`, `spend_share_{oil_filters,brakes,tyres,battery,ac_service,belts_hoses}`, `completed_line_price_surprise_rate` | `payments_invoices`, `service_lines`, `repair_orders` |
| **3. Vehicle Behaviour** | 12 | `vehicle_age`, `odometer_imputed`, `km_per_day_rate`, `warranty_active_flag`, `days_to_warranty_expiry`, `due_categories_count`, `cat_gap_{oil_filters,brakes,tyres,battery,ac_service,belts_hoses}` | `vehicles`, `repair_orders`, `service_lines` |
| **4. Engagement** | 9 | `reminders_sent_count`, `reminder_open_rate`, `reminder_booking_conversion`, `mean_response_delay_days`, `preferred_channel_encoded`, `reschedule_rate`, `sms_consent`, `email_consent`, `call_consent` | `reminders`, `reminder_responses`, `appointments`, `contact_preference_events` |
| **5. Service Experience** | 6 | `mean_csat_score`, `has_feedback_rate`, `complaint_rate`, `advisor_continuity_rate`, `ro_delay_rate`, `repeat_repair_rate` | `feedback_complaints`, `repair_orders` |
| **6. Dealership & Temporal Context** | 10 | `dealership_id`, `dealership_utilization_14d`, `dealership_avg_delay_14d`, `advisor_workload_14d`, `due_month_sin`, `due_month_cos`, `is_odometer_missing`, `has_conflicting_record`, `has_invalid_ts`, `is_odo_erroneous` | `target_windows`, `repair_orders`, `dealerships`, `contact_preference_events` |

---

## 2. Point-in-Time Rules & Identifier/Treatment Separation

- **Observation Date**: `observation_date = due_date - 14 days`.
- **Strict Timestamp Filtering**: Every event query indexes records by `max(event_ts, recorded_ts)` and slices strictly `< observation_date` (`np.searchsorted(..., side="left")`), enforcing **`event_ts < observation_date AND recorded_ts < observation_date`**. Late-arriving records with `event_ts < observation_date <= recorded_ts` are excluded.
- **Metadata & Identifier Separation**: `tw_id`, `customer_id`, `vehicle_id`, `due_date`, `observation_date`, `split`, `cold_start_split`, `assigned_action`, `assignment_prob`, `booked`, `attended`, `skip`, and `is_mature` are kept strictly in metadata columns (`BANNED_FEATURE_COLS`) and excluded from `FEATURE_NAMES`. Ground truth (`ground_truth_v2.csv.gz`) and latent variables are never read or present.

---

## 3. Chronological Splits, Customer Overlap & Cold-Start Split

### Primary Chronological Deployment Split (`due_date <= 2025-07-01`)
| Split | Date Range | Target Windows | Unique Customers | Skip Rate |
|---|---|---:|---:|---:|
| `train` | `2023-04-01` .. `2024-06-30` | 74,915 | 25,000 | 61.52% |
| `validation` | `2024-07-01` .. `2024-10-31` | 20,586 | 19,123 | 67.24% |
| `calibration` | `2024-11-01` .. `2025-01-31` | 14,911 | 14,160 | 67.47% |
| `test` | `2025-02-01` .. `2025-07-01` | 24,737 | 21,996 | 69.19% |

- **Train–Test Customer Overlap**: `21,996` customers (`100.0%` of test customers appear in train, expected under longitudinal dealership cohorts).
- **Secondary Customer-Grouped Cold-Start Split (`cold_start_split`, 0% customer overlap)**:
  - `train`: `74,365` windows (`13,750` unique customers)
  - `validation`: `20,331` windows (`3,750` unique customers)
  - `calibration`: `13,537` windows (`2,500` unique customers)
  - `test`: `26,916` windows (`5,000` unique customers)

---

## 4. Missing-Value Treatment & Known Limitations

- Missing historical aggregates (e.g., `days_since_last_service` `43.63%` missing on first-ever windows, `mean_service_interval` `71.46%`, `odometer_imputed` `50.16%`, `mean_csat_score` `76.30%`) are **preserved as `NaN`** rather than imputed from future visits or global medians.
- **Known Limitations**:
  - `4.22%` (`5,703` windows) have `vehicle_age = NaN` where `vehicles.created_ts >= observation_date` (conservative strictness when vehicle creation timestamp is on/after `observation_date`).
  - `advisor_workload_14d` is `NaN` (`43.63%`) when a customer has no prior completed RO before `observation_date` (no prior advisor to look up).
  - First-cycle windows naturally have sparse historical features, reflecting realistic cold-start uncertainty.

---

## 5. Leakage & Reproducibility Test Results

- **Suite Run**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **24 passed in 36.27s** (0 failures, 0 skipped):
  - `test_event_time_recorded_time_late_arrival_and_future_outcome_isolation`: Verified events with `event_ts >= obs`, `recorded_ts >= obs` (late arrivals), and mutated future outcomes/treatments produce **bit-for-bit identical** features.
  - `test_ground_truth_treatment_and_identifier_isolation`: Verified AST/import isolation, `BANNED_FEATURE_COLS` exclusion, and zero `true_p_*`/latent columns in `features_v2.csv.gz`.
  - `test_split_integrity_maturity_and_missing_data_handling`: Verified split date bounds, `due_date <= 2025-07-01`, `0%` customer overlap in `cold_start_split`, and preserved `NaN` on first-visit windows.
  - `test_feature_pipeline_reproducibility`: Verified two independent runs produce identical feature values, row ordering, and splits.
