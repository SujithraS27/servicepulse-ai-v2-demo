# ServicePulse AI V2 — Data Dictionary & Quality Specification (Revised)

---

## 1. Fifteen-Entity Schema & Relationships

```mermaid
erDiagram
    DEALERSHIP ||--o{ SERVICE_ADVISOR : employs
    DEALERSHIP ||--o{ REPAIR_ORDER : hosts
    DEALERSHIP ||--o{ APPOINTMENT : schedules
    CUSTOMER ||--o{ VEHICLE : owns
    CUSTOMER ||--o{ CONTACT_PREFERENCE_EVENT : logs_consent
    CUSTOMER ||--o{ REMINDER : receives
    CUSTOMER ||--o{ FEEDBACK_COMPLAINT : submits
    CUSTOMER ||--o{ TARGET_WINDOW : evaluated_in
    VEHICLE ||--o{ REPAIR_ORDER : undergoes
    VEHICLE ||--o{ TARGET_WINDOW : has_due_window
    SERVICE_ADVISOR ||--o{ REPAIR_ORDER : manages
    APPOINTMENT ||--o| REPAIR_ORDER : converts_to
    APPOINTMENT ||--o| CANCELLATION_NO_SHOW : may_result_in
    REPAIR_ORDER ||--o{ SERVICE_LINE : contains
    REPAIR_ORDER ||--o| PAYMENT_INVOICE : billed_by
    REMINDER ||--o| REMINDER_RESPONSE : may_elicit
```

### 1.1 Entity Summary & Timestamp Governance (Processed Clean Layer)

Every event table includes both **`event_ts`** (when the real-world event occurred, required) and **`recorded_ts`** (when the system recorded it, required; `recorded_ts >= event_ts`). Point-in-time feature extraction enforces **`event_ts < observation_date AND recorded_ts < observation_date`**.

| # | Table | Key Columns & Foreign Keys | Timestamp Fields (`event_ts` / `recorded_ts`) | Notes |
|---|---|---|---|---|
| 1 | `customers` | `customer_id (PK)`, `name`, `email`, `phone`, `home_dealership_id (FK)`, `tenure_start_date` | `tenure_start_date` (required), `recorded_ts` (required) | **No** `loyalty_score_obs_proxy` or latent vars; loyalty is computed strictly point-in-time at `observation_date`. `customer_id` is never a model feature. |
| 2 | `vehicles` | `vehicle_id (PK)`, `customer_id (FK)`, `make`, `model`, `year`, `vin`, `warranty_end_date`, `annual_km_est` | `created_ts` (required), `warranty_end_date` (derived/static) | `vehicle_id` is never a model feature. |
| 3 | `dealerships` | `dealership_id (PK)`, `name`, `region`, `daily_bay_capacity`, `price_tier`, `base_csi_profile` | Static master | 5 distinct dealerships. Capacity utilization at `observation_date` is reconstructed from historical ROs/appointments. |
| 4 | `service_advisors` | `advisor_id (PK)`, `dealership_id (FK)`, `name`, `experience_years` | Static master | 35 advisors across 5 dealerships. `advisor_id` is never used as a direct model feature. |
| 5 | `appointments` | `appt_id (PK)`, `customer_id (FK)`, `vehicle_id (FK)`, `dealership_id (FK)`, `scheduled_ts`, `slot_type`, `rescheduled_count`, `status` | `event_ts = created_ts` (required), `scheduled_ts` (required), `recorded_ts` (required) | `status`: `scheduled \| attended \| cancelled \| no_show`. |
| 6 | `cancellations_no_shows` | `event_id (PK)`, `appt_id (FK)`, `event_type`, `event_ts`, `recorded_ts`, `reason_code` | `event_ts` (required), `recorded_ts` (required) | `event_type`: `cancelled \| no_show`. No linked completed RO is created for these appointments. |
| 7 | `repair_orders` | `ro_id (PK)`, `appt_id (FK, nullable)`, `vehicle_id (FK)`, `dealership_id (FK)`, `advisor_id (FK)`, `odometer`, `promised_hours`, `actual_hours`, `status`, `is_repeat_repair` | `event_ts = ro_open_ts` (required), `ro_close_ts` (required for completed, nullable otherwise), `recorded_ts` (required) | **Linkage**: `appt_id` links scheduled appointments (`attended`) to ROs; **walk-ins** have `appt_id IS NULL`. `ro_id` is never a model feature. |
| 8 | `service_lines` | `line_id (PK)`, `ro_id (FK)`, `category`, `description`, `quoted_price`, `final_price`, `status` | Inherits `ro_open_ts` / `recorded_ts` from parent `repair_orders` | `status`: `completed \| declined \| recommended`. |
| 9 | `payments_invoices` | `invoice_id (PK)`, `ro_id (FK)`, `subtotal`, `discount_amount`, `tax`, `total_paid`, `payment_method` | `event_ts = paid_ts` (required), `recorded_ts` (required) | Financial & discount-dependency history. |
| 10 | `reminders` | `reminder_id (PK)`, `customer_id (FK)`, `vehicle_id (FK)`, `channel`, `campaign_action` | `event_ts = sent_ts` (required), `recorded_ts` (required) | Historical outreach events. |
| 11 | `reminder_responses` | `response_id (PK)`, `reminder_id (FK)`, `response_type` | `event_ts = response_ts` (required), `recorded_ts` (required, 2–10d lag on 4%) | `opened \| clicked \| booked \| unsubscribed`. |
| 12 | `feedback_complaints` | `feedback_id (PK)`, `ro_id (FK)`, `customer_id (FK)`, `csat_score`, `complaint_flag`, `complaint_type` | `event_ts = submitted_ts` (required), `recorded_ts` (required) | Linked to completed ROs (`submitted_ts >= ro_close_ts`). |
| 13 | `contact_preference_events` | `pref_event_id (PK)`, `customer_id (FK)`, `sms_consent`, `email_consent`, `call_consent`, `opted_out`, `preferred_channel` | `event_ts = effective_ts` (required), `recorded_ts` (required) | **Append-only consent log** (never overwritten). Consent at `observation_date` is the latest row with `recorded_ts < observation_date`. |
| 14 | `service_category_state_view` | Derived view: `(vehicle_id, category, observation_date)` | Reconstructed dynamically from `repair_orders` + `service_lines` with `recorded_ts < observation_date` | Replaces static materialized table so future services can never leak into historical snapshots. |
| 15 | `target_windows` | `tw_id (PK)`, `customer_id (FK)`, `vehicle_id (FK)`, `dealership_id (FK)`, `due_date`, `observation_date`, `assigned_action`, `action_exposure_ts`, `booked`, `booking_ts`, `attended`, `completion_ts`, `skip`, `is_mature`, `split` | `observation_date = due_date - 14d`, `action_exposure_ts = observation_date` | Outcomes (`booked`, `attended`, `completion_ts`, `skip`) and `assigned_action` are **never** model features. Immature windows (`is_mature = False`) are excluded. |

### 1.2 Appointment-to-Repair-Order Conversion & Qualifying Service Rule
- **Scheduled & Attended**: `appointments.status == 'attended'` converts to a `repair_orders` row with `repair_orders.appt_id = appointments.appt_id`.
- **Walk-In Service**: Customer arrives without an appointment; `repair_orders.appt_id IS NULL`.
- **Cancelled / No-Show**: Recorded in `appointments` (`status in {'cancelled', 'no_show'}`) and `cancellations_no_shows`; no `repair_orders` row is created.
- **Sequential Target-Window Spacing**: Each customer/vehicle can generate **multiple sequential mature target windows** across the 31-month horizon, subject to **`due_date_{k+1} - due_date_k >= 45 days`** for the same vehicle. This guarantees zero overlap between window $k$'s outcome window (`due_date_k + 30d`) and window $k+1$'s observation date (`due_date_{k+1} - 14d >= due_date_k + 31d`) or qualifying service window (`due_date_{k+1} - 7d >= due_date_k + 38d`).
- **Qualifying Completed Service (Selected Window: `[due_date - 7 days, due_date + 30 days]`)**: A target window has a qualifying completion (`skip = False`) if and only if there exists a `repair_orders` row for that `vehicle_id` with `status == 'completed'` AND `ro_close_ts` within **`[due_date - 7 days, due_date + 30 days]`** (whether booked via appointment or walk-in). Otherwise `skip = True`. This exact definition is used identically across both V1 (via `v1_adapter.py`) and V2 in all paired comparisons.

---

## 2. Controlled Raw Data-Quality Challenges (Corruption vs. Natural MNAR)

Raw records are stored in `v2/db/raw/` before deterministic cleaning into `v2/db/processed/`. **Neither mechanism ever uses future churn outcomes (`skip`, `booked`, `attended`).**

### 2.1 Artificial Data Corruption (System/Ingestion Defects — Independent of Churn)
| # | Corruption Type | Target Table(s) | Rate | Mechanism | Cleaning Rule (`cleaner.py`) |
|---|---|---|---|---|---|
| 1 | **Duplicate / near-duplicate ROs** | `repair_orders` | 2.5% | Uniform random by dealership DMS batch | Deduplicate on `(vehicle_id, ro_open_ts, status)` keeping latest `recorded_ts`; log count. |
| 2 | **Conflicting contact records** | `contact_preference_events`, `customers` | 3.0% | Random CRM sync conflict | Append conflict event with earlier/later `recorded_ts`; resolve point-in-time by latest `recorded_ts < observation_date`; retain `has_conflicting_record`. |
| 3 | **Inconsistent date formats** | `repair_orders`, `reminders` | 6.0% | Random string formatting (`MM/DD/YYYY`, `DD-Mon-YY`, ISO) | Multi-format parser; log parse failures. |
| 4 | **Reversed timestamps** | `repair_orders` | 1.0% | `ro_close_ts < ro_open_ts` (random) | Clamp `ro_close_ts = ro_open_ts`, set `has_invalid_ts = 1`. |
| 5 | **Late-arriving records** | `repair_orders`, `reminder_responses` | 4.0% | `recorded_ts = event_ts + 2..10 days` | Enforced via `recorded_ts < observation_date` filter (excluded if not yet recorded at observation time). |
| 6 | **Erroneous vs. valid extreme values** | `repair_orders`, `payments_invoices` | 1.5% erroneous (`odo < prev_odo`, `total < 0`, `odo > 900k`), 2.0% valid high-ticket (`$1,800–$3,500`) | Erroneous injected randomly; high-ticket driven by major mechanical lines | Nullify/impute erroneous values + flag `is_odo_erroneous`; **preserve** valid high-ticket invoices. |
| 7 | **Inconsistent category names** | `service_lines` | 7.0% | `"Oil Change"`, `"A/C"`, `"tires"`, `"Brakes & Rotors"` | Canonical synonym mapping to 6 categories. |
| 8 | **Orphan foreign IDs** | `appointments`, `feedback_complaints` | 0.8% | Random invalid FK | Quarantine orphan rows in quality report; never silently drop. |

### 2.2 Natural MNAR Missingness (Driven by Historical / Latent Conditions, Never Future Churn)
| # | MNAR Pattern | Target Table(s) | Rate & Mechanism | Expected Relationship to Churn & Cleaning |
|---|---|---|---|---|
| 1 | **Missing odometer** | `repair_orders` | 8% random + 12% on `vehicle_age >= 8` (older vehicles / quick-lube visits skip DMS mileage entry) | Older vehicles have higher churn risk, so missingness correlates indirectly with churn via `vehicle_age`. Impute using **prior** ROs only (`< observation_date`); retain `is_odometer_missing` indicator. |
| 2 | **Missing feedback (CSAT)** | `feedback_complaints` | ~35% missing overall: dissatisfied visits (`actual_hours > promised_hours * 1.2` or price surprise) respond at 78%, neutral/satisfied at 58% | Missingness indicates lower probability of extreme dissatisfaction. Retain `has_feedback_rate` and impute `csat_score` with dealership historical median (strictly `< observation_date`). |
