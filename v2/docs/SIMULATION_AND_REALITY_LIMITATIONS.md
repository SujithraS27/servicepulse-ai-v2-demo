# ServicePulse AI V2 — Simulation vs. Reality, Risks & Limitations (Priority 4.3 & 5.6)

## 1. What Is Simulated vs. What Is Real?
- **Real Engineering & Software Artifacts**:
  - 14-table SQLite schema (`v2/db/schema.py`) and `service_category_state_view`.
  - Deterministic Phase 3 data-quality pipeline (duplicate removal, timestamp clamping, synonym normalization, quarantine logging).
  - 59 point-in-time SQL/Python predictors (`event_ts < observation_date AND recorded_ts < observation_date`).
  - Five calibrated churn models (`LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`), exact CatBoost TreeSHAP explanations, 5-arm T-learner and X-learner uplift models.
  - FastAPI backend (`v2/backend/`) and 10-page React SaaS frontend (`v2/frontend/`).
- **Simulated Data & Counterfactuals (Not Real Dealership Validation)**:
  - All 25,000 customers, 5 dealerships, repair orders, consent records, ground-truth booking/attendance probabilities, uplift segments, policy-replay net contribution, and recoverable revenue (`$140,105`) come from a synthetic simulator.
  - Synthetic uplift and policy replay are **not** causal proof of real-world dealership ROI; external validation requires the live 10% randomized pilot described in [PILOT_VALIDATION_PLAN.md](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/PILOT_VALIDATION_PLAN.md).

## 2. What Could Go Wrong? (Risks & Practical Mitigations)
| Risk | Practical Mitigation |
|---|---|
| **Reminder fatigue** | Suppress all contact for predicted Sleeping Dogs (`2,410`), enforce opt-out (`534`), keep `reminder` only when `NV <= 0`. |
| **Consent & privacy violations** | Hard-gate every action on `sms_consent`, `email_consent`, `call_consent`, and `opted_out`. |
| **Advisor capacity overload** | Enforce strict `20 calls/day/dealership` cap; overflow automatically falls back to best eligible digital/reminder arm. |
| **Incorrect or stale customer data** | Run Phase 3 deterministic validation & quarantine; never impute future-leaked odometers. |
| **Data drift** | Track monthly observed skip rate vs. predicted risk and input missingness rates. |
| **Model degradation** | Monitor rolling PR-AUC, ECE, and business-cost threshold performance against Warranty-Only baselines. |
| **Discount cannibalisation** | Use Net-Value optimization deducting `$25` discount cost on predicted bookings (`Uplift-Targeted` vs `Blanket Discount`: `+$49,331` vs `-$80,828`). |
| **Incorrect treatment recommendations** | Surface `"Borderline — low assignment certainty"` when within `±1.5 pp` of segment thresholds; retain T-learner's conservative Sleeping-Dog suppression. |
| **Selection bias** | Never train uplift models on observational self-selected actions; require randomized assignment in pilot. |
| **Churn vs. responsiveness mismatch** | Keep churn probability (`P(skip)`), booking uplift (`τ`), and Net Value (`NV`) as three separate concepts in UI and API. |
