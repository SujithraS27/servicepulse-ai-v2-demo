# ServicePulse AI V2 — Feature Coverage & Leakage Audit (Priority 1.2)

All 59 predictors in `v2/features/point_in_time.py` enforce `event_ts < observation_date AND recorded_ts < observation_date` (14 days before `due_date`).

| Business Concept / Feature | Available in dataset | Used in training | Used in inference | Missing / issue |
|---|---|---|---|---|
| Days since last visit relative to customer's own service interval | Numerator (`days_since_last_service`) & denominator (`mean_service_interval`) both present | Separate features used | Separate features used | Explicit derived ratio (`days_since / mean_interval`) not materialized; retained 59-feature schema for Phase 4–8.3 compatibility |
| Customer-specific expected service interval (`mean_service_interval`, `std_service_interval`) | Yes | Yes | Yes | `NaN` when `<2` completed ROs; median-imputed on `train` only |
| Per-category service gaps (`cat_gap_*`, `due_categories_count`) | Yes (6 categories) | Yes | Yes | Model features use 180-day window; Wallet Gap UI uses category-specific intervals (6–48 mo) |
| Cancellation rate (`cancellation_rate`, `historical_no_show_rate`) | Yes | Yes | Yes | `0.0` / `NaN` when no prior appointments |
| Reminder-to-booking lag (`mean_response_delay_days`, `reminder_booking_conversion`) | Yes | Yes | Yes | `mean_response_delay_days` measures reminder-to-response lag; booking within 14d captured by `reminder_booking_conversion` |
| Warranty-related features (`warranty_active_flag`, `days_to_warranty_expiry`) | Yes | Yes | Yes | Complete coverage |
| Price surprise (`completed_line_price_surprise_rate`, `price_sensitivity_proxy`, `declined_job_value_total`) | Yes | Yes | Yes | Complete coverage |
| Customer tenure (`tenure_days_at_obs`) | Yes | Yes | Yes | Clamped `>= 0` |
| Service history & vehicle behaviour (`service_frequency_12m`, `repeat_visit_rate`, `vehicle_age`, `odometer_imputed`, `km_per_day_rate`) | Yes | Yes | Yes | `vehicle_age` missingness handled via train-only median imputation |
| Customer experience (`mean_csat_score`, `has_feedback_rate`, `complaint_rate`, `ro_delay_rate`, `advisor_continuity_rate`, `repeat_repair_rate`) | Yes | Yes | Yes | `mean_csat_score` is MNAR (present only when feedback submitted) |
| Dealership & temporal context (`dealership_id`, `dealership_utilization_14d`, `dealership_avg_delay_14d`, `advisor_workload_14d`, `due_month_sin/cos`, quality flags) | Yes | Yes | Yes | Complete coverage; no target leakage or post-outcome columns |
