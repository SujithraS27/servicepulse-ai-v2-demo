# ServicePulse AI V2 — Machine Learning, Point-in-Time & Uplift Design (Revised)

---

## 1. Event-Based Data-Generating Process (31-Month Horizon)

V2 simulates an **event-driven dealership ecosystem** over **31 months (Jan 1, 2023 – Jul 31, 2025)** across **25,000 customers**, **5 dealerships**, and **35 service advisors**:

1. **Unobserved Customer & Vehicle Propensities**: Continuous internal parameters (diligence, price sensitivity, convenience sensitivity, dealership trust, outside-garage affinity) plus vehicle maintenance schedules. **Never exported to features or processed tables.**
2. **Chronological Event Generation**:
   - Maintenance needs arise from mileage accumulation and calendar intervals across the 6 categories.
   - Seasonal demand (summer A/C, winter battery/tyres) and dealership capacity create realistic bay utilization and advisor workload spikes.
   - **Nonlinear Interactions**:
     - `warranty_expired × high_mileage × price_sensitivity` drives independent-garage leakage.
     - `price_surprise × delay_hours × low_csat` triggers complaints, trust decay, and emergent negative reaction to aggressive discounts ("Sleeping Dog" behavior).
     - `declined_safety_job × convenience_sensitivity` increases responsiveness to `proof_flex_slot`.

---

## 2. Target-Window Sampling, Outcome Maturity & Censoring Rule

- **Multiple Sequential Mature Windows**: Each customer/vehicle contributes multiple sequential mature target windows across the 31-month horizon (`2023-01-01` to `2025-07-31`), with **`due_date_{k+1} - due_date_k >= 45 days`** enforced per vehicle so prediction and outcome windows never overlap (`due_date_k + 30d < observation_date_{k+1} = due_date_{k+1} - 14d`).
- **Simulation End Date**: `2025-07-31`.
- **Qualifying Service Window**: **`[due_date - 7 days, due_date + 30 days]`** (early arrivals within 7 days prior to `due_date` count as qualifying; failure to complete within 30 days after `due_date` sets `skip = True`). Identical across V1 and V2 paired evaluations.
- **Maturity Rule**: A target window is mature (`is_mature = True`) **if and only if** `due_date + 30 days <= 2025-07-31` (i.e., `due_date <= 2025-07-01`).
- **Exclusion**: Target windows with `due_date > 2025-07-01` are marked `is_mature = False` and **excluded** from all training, validation, calibration, and test splits.
- **Automated Test**: `test_v2_maturity_exclusion()` and `test_v2_non_overlapping_windows()` verify zero immature or overlapping windows exist.

---

## 3. Point-in-Time & Identity Leakage Controls

- **Observation Date**: `observation_date = due_date - 14 days`.
- **Strict Timestamp Rule**: Every feature queries only events where **`event_ts < observation_date AND recorded_ts < observation_date`**.
- **Dynamic Reconstruction**:
  - Consent (`sms_consent`, `email_consent`, `call_consent`, `opted_out`) is reconstructed from `contact_preference_events` at `observation_date` (never overwritten).
  - Dealership utilization (`dealership_utilization_14d`) and advisor workload (`advisor_workload_14d`) are computed from ROs/appointments in `[observation_date - 14d, observation_date)` with `recorded_ts < observation_date`.
  - Category history (`service_category_state_view`) is reconstructed dynamically from pre-`observation_date` ROs/lines.
- **Identity & Proxy Controls**:
  - `customer_id`, `vehicle_id`, `ro_id`, `appt_id`, `advisor_id` are **explicitly banned** from model feature matrices (`X`).
  - No static `loyalty_score_obs_proxy` exists; customer loyalty is computed strictly from historical pre-`observation_date` ROs (`tenure_days_at_obs`, `past_completed_ros_at_obs`, `prior_12m_visit_rate`).
  - `assigned_action`, `booked`, `attended`, `completion_ts`, `skip`, `true_p_book_by_arm`, and internal propensities are **never** in `X`.

---

## 4. Six Point-in-Time Feature Families

1. **Customer Behaviour**: `days_since_last_service`, `service_frequency_12m`, `mean_service_interval`, `std_service_interval`, `tenure_days_at_obs`, `repeat_visit_rate`, `historical_no_show_rate`, `cancellation_rate`, `missed_then_returned_count`.
2. **Financial Behaviour**: `avg_invoice_value`, `total_historical_spend`, `discount_dependency_rate`, `price_sensitivity_proxy`, `declined_job_value_total`, `invoice_cv`, `per_category_spend_shares` (6), `completed_line_price_surprise_rate`.
3. **Vehicle Behaviour**: `vehicle_age`, `odometer_imputed`, `km_per_day_rate`, `warranty_active_flag`, `days_to_warranty_expiry`, `due_categories_count`, `per_category_gap_flags` (6).
4. **Engagement**: `reminders_sent_count`, `reminder_open_rate`, `reminder_booking_conversion`, `mean_response_delay_days`, `preferred_channel_encoded`, `reschedule_rate`, `sms_consent`, `email_consent`, `call_consent`.
5. **Service Experience**: `mean_csat_score`, `has_feedback_rate`, `complaint_rate`, `advisor_continuity_rate`, `ro_delay_rate`, `repeat_repair_rate`.
6. **Dealership & Temporal Context**: `dealership_id` (categorical 1–5, not customer/advisor ID), `dealership_utilization_14d`, `dealership_avg_delay_14d`, `advisor_workload_14d`, `due_month_sin`, `due_month_cos`, plus missingness indicators (`is_odometer_missing`, `has_conflicting_record`, `has_invalid_ts`, `is_odo_erroneous`).

---

## 5. Five-Model Churn Comparison & Calibration

Trained on the **reminder-only arm** (`assigned_action == 'reminder'`):
1. **Logistic Regression** (L2, `StandardScaler` + median imputation + one-hot `dealership_id`/channel)
2. **Random Forest** (tuned on validation)
3. **XGBoost** (native missingness + early stopping on validation)
4. **LightGBM** (native missingness + categorical handling + early stopping on validation)
5. **CatBoost** (native missingness + categorical handling + early stopping on validation)

- **Calibration**: Raw vs. Platt/Sigmoid vs. Isotonic fitted exclusively on `calibration` split; selected via 5-fold CV on `calibration` split.
- **Thresholds**: F1-optimal and cost-weighted thresholds selected on `validation` split only.

---

## 6. Treatment Assignment, Ground-Truth Isolation & Uplift

- **Target-Window Randomization**: Each mature target window is assigned **exactly one** canonical action from `{none: 0.15, reminder: 0.35, proof_flex_slot: 0.20, discount: 0.20, advisor_call: 0.10}`, **stratified by `(dealership_id, due_month)`**, with `action_exposure_ts = observation_date`.
- **Outcome Generation**: `booked`, `booking_ts`, `attended`, `completion_ts`, and `skip` are generated from the isolated DGP response function (`v2/data_gen/ground_truth.py`).
- **Isolation**: True counterfactual action probabilities (`true_p_book_by_arm`) are stored in `v2/db/ground_truth_v2.parquet` and read **only** by `v2/evaluation/`.
- **Uplift & Net Value**: 5-arm T-learner (`P(book | X, a) - P(book | X, reminder)`), observed-data Qini curves, predicted-vs-true synthetic uplift, and 4-policy replay using the exact Override 3 net-value formula.
