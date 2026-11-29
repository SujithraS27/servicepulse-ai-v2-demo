# ServicePulse AI V2 — One-Page Dealership Pilot Validation Plan (Priority 4.2)

> **Status:** Proposed pilot design (not completed research). Synthetic V2 results cannot validate real-world causal impact.

## 1. Required Dealership DMS / CRM Data Fields
- **Identifiers**: `customer_id`, `vehicle_id`, `vin`, `dealership_id`, `advisor_id`.
- **Service & Repair History**: `ro_id`, `event_ts` (service completion), `recorded_ts` (DMS entry), `status`, `odometer`, `is_repeat_repair`.
- **Service-Category Lines & Intervals**: `category` (6 canonical groups), `quoted_price`, `final_price`, `line_status` (`completed`/`declined`), OEM category intervals.
- **Warranty**: `warranty_end_date`, `warranty_active_flag`.
- **Appointments & Attendance**: `appt_id`, `scheduled_ts`, `status` (`completed`/`cancelled`/`no_show`), `rescheduled_count`.
- **Reminders & Consent**: `reminder_id`, `sent_ts`, `channel`, `opened_ts`, `sms_consent`, `email_consent`, `call_consent`, `opted_out`.
- **Economics**: realized `service_contribution_margin`, `discount_cost`, `contact_cost`, and logged `assigned_treatment` + `outcome_ts`.

## 2. Experimental Design
- **Randomization Unit**: Customer-level (clustered by `customer_id` / household to prevent cross-vehicle contamination).
- **Holdout / Control**: **10% randomized control group** (receiving standard baseline reminder only), subject to dealer approval and pre-pilot statistical power analysis.
- **Measurement Window**: **2-week initial measurement window** for booking conversion, with a **45-day follow-up** to capture completed service attendance (`[due_date - 7d, due_date + 30d]`).
- **Primary KPI / Endpoint**: `service completion within 30 days after the due date` (`[due_date - 7d, due_date + 30d]`) and incremental contribution margin net of discount & contact costs.
- **Secondary KPIs**: Booking conversion rate, show-up/attendance rate, cancellation rate, contact cost, discount cost, opt-out rate, and advisor call utilization.

## 3. Stopping Rules & Contamination Controls
- **Stopping Rules**: Immediate pause if (a) opt-out rate exceeds baseline by `> +1.0 pp`, (b) customer complaint rate spikes `> 2x` trailing 30-day average, (c) advisor call queue exceeds `20 calls/day/dealership`, or (d) 14-day net contribution turns negative vs. control.
- **Contamination & Measurement**: Enforce `event_ts < observation_date` & `recorded_ts < observation_date` before assignment; log all treatments identically across control and treatment arms.
