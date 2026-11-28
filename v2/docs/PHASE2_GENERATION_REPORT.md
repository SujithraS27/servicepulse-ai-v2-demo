# ServicePulse AI V2 — Phase 2 Event-Based Data Generation Report

**Dataset Version**: `v2.0`  
**Primary Seed**: `42` (also verified across `EVAL_SEEDS = [42, 123, 456, 789, 2026]`)  
**Generation Runtime**: `33.62s`  
**Simulation Horizon**: `2023-01-01` to `2025-07-31` (31 months)  
**Mature Due-Date Cutoff**: `2025-07-01`  

## 1. Generated Artifacts

- Operational SQLite Database: `v2/db/servicepulse_v2.db`
- Isolated Counterfactual Ground Truth: `v2/db/ground_truth_v2.csv.gz` (`135,149` rows, mature windows only)
- Generation Metadata: `v2/db/generation_meta.json`

## 2. 15-Entity Operational Row Counts

| Entity | Row Count | Notes |
| --- | ---: | --- |
| `dealerships` | 5 | Distinct regions, bay capacities, price tiers, CSI profiles |
| `service_advisors` | 35 | 7 advisors per dealership |
| `customers` | 25,000 | Unique customers with home dealership & tenure |
| `vehicles` | 27,486 | ~10% multi-vehicle households |
| `contact_preference_events` | 27,966 | Append-only consent & channel preference history |
| `appointments` | 63,359 | Scheduled service bookings (`standard`, `express`, `flex`) |
| `cancellations_no_shows` | 10,760 | Explicit cancellation & no-show events (no completed RO) |
| `repair_orders` | 55,811 | `52,599` appointment-linked + `3,212` walk-ins (`appt_id IS NULL`) |
| `service_lines` | 105,441 | Line-level categories, quoted/final prices, `completed`/`declined` |
| `payments_invoices` | 54,037 | 1:1 with completed ROs, including `$25` discount deductions |
| `reminders` | 114,876 | Outreach events for non-`none` treatment arms |
| `reminder_responses` | 70,409 | `opened`, `clicked`, `replied`, `ignored` with late-arrival lag |
| `feedback_complaints` | 18,211 | Post-RO CSAT scores and structured complaint types |
| `target_windows` (Total) | 140,095 | `135,149` mature (`due_date <= 2025-07-01`) + `4,946` immature |
| `service_category_state_view` | View | Dynamic per-vehicle, per-category completed/declined history |

## 3. Target Window Maturity & Chronological Splits

- **Non-overlapping spacing**: All consecutive `due_date` values per `vehicle_id` are spaced by `>= 45` days (`MIN_DUE_GAP_DAYS = 45`).
- **Prediction timing**: `observation_date = due_date - 14 days`.
- **Qualifying service window**: `[due_date - 7 days, due_date + 30 days]` (`status == 'completed'`).
- **Immature windows (`2025-07-02` to `2025-07-31`)**: `4,946` rows marked `is_mature = False` with `split = NULL`, `assigned_action = NULL`, `skip = NULL`.

| Split | Date Range (`due_date`) | Target Windows | Unique Customers | Skip Rate |
| --- | --- | ---: | ---: | ---: |
| `train` | `2023-04-01` .. `2024-06-30` | 74,915 | 25,000 | 61.52% |
| `validation` | `2024-07-01` .. `2024-10-31` | 20,586 | 19,123 | 67.24% |
| `calibration` | `2024-11-01` .. `2025-01-31` | 14,911 | 14,160 | 67.47% |
| `test` | `2025-02-01` .. `2025-07-01` | 24,737 | 21,996 | 69.19% |

## 4. Stratified Treatment Allocation & Observed Funnel Rates

Treatment assignment was stratified by `(dealership_id, due_month)` on all `135,149` mature target windows, with `action_exposure_ts` set to `observation_date 09:00:00`:

| Action | Count | Share | Target Share | Booked Rate | Attended Rate | Skip Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `none` | 20,273 | 15.00% | 15.00% | 36.71% | 29.74% | 72.72% |
| `reminder` | 47,299 | 35.00% | 35.00% | 46.32% | 38.73% | 64.68% |
| `proof_flex_slot` | 27,019 | 19.99% | 20.00% | 50.73% | 43.59% | 60.24% |
| `discount` | 27,044 | 20.01% | 20.00% | 54.68% | 43.66% | 60.15% |
| `advisor_call` | 13,514 | 10.00% | 10.00% | 40.81% | 34.50% | 68.27% |

## 5. Governance, Isolation & Validation

- **Timestamp governance**: `recorded_ts >= event_ts` holds across 100% of rows in all 8 event tables, with ~4% late-arriving lag (2–10 days) on `repair_orders` and `reminder_responses`.
- **Ground-truth isolation**: Continuous latent propensities (`diligence`, `price_sensitivity`, `convenience_pref`, `initial_trust`, `outside_garage_affinity`) and counterfactual probabilities (`true_p_*`) are absent from `servicepulse_v2.db` and isolated in `v2/data_gen/ground_truth.py` and `v2/db/ground_truth_v2.csv.gz`.
- **Phase 2 pytest suite**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` — **10 passed in 13.95s** (0 failures, 0 skipped), covering 15-entity FK integrity, appointment/walk-in/cancellation linkage, timestamp governance, `>= 45`-day window spacing, maturity exclusion, exact `[due_date - 7d, due_date + 30d]` skip derivation, stratified treatment integrity, ground-truth isolation, deterministic reproducibility across all 5 evaluation seeds (`42, 123, 456, 789, 2026`), and Phase 2.1 in-window `true_p_skip` vs. customer-clustered 99.9% bootstrap CI consistency.
- **V1 Preservation**: Zero V1 files were modified.
