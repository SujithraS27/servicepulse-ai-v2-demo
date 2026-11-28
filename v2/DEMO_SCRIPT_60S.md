# ServicePulse AI V2 — 60-Second Demo Recording Script (Priority 5.7)

- **0:00–0:08 — Overview (`Overview`)**:
  *"ServicePulse AI V2 scores 25,000 dealership customers on point-in-time churn risk (`16,648` high-risk, `$6.06M` risk-weighted invoice) and pairs a scaled 1,000-customer population breakdown with simulated Net-Value optimization (`$140,105` recoverable net value)."*
- **0:08–0:18 — Customer Risk Explanation (`Customers`)**:
  *"Selecting `Customer_02312` shows calibrated `92.7%` skip risk alongside exact CatBoost TreeSHAP log-odds drivers (expired warranty `+0.300`, repeat repair `+0.240`, age `+0.240`) and real SQLite RO history."*
- **0:18–0:26 — Wallet Gap Analysis (`Wallet Gap Analysis`)**:
  *"Wallet Gap tracks 6 service categories with category-specific intervals (`6–48` months), mutually exclusive states summing to `25,000`, and `Low` confidence for inferred external service."*
- **0:26–0:36 — Recommended Action & Financial Calculation (`Win-Back Recommendations` / `Why This Action?`)**:
  *"We suppress all contact (`No Action`: `2,835`) for `2,410` Sleeping Dogs and `534` opted-out customers, keep `Reminder Only` (`3,428`) when `NV <= 0`, and show the exact backend Net-Value equation for every customer."*
- **0:36–0:44 — What-If Simulation (`What-If Simulator`)**:
  *"Dealers can adjust margins and attendance live—seeing on `Customer_02312` that `Discount ($25)` yields `+$5.24` while `Proof + Flexible Slot` yields `-$6.11`."*
- **0:44–0:53 — Experiment & Model Evaluation (`Experiment Analytics` & `Model Performance`)**:
  *"In 5-Policy Replay, `Uplift-Targeted` (`$49,331`) beats `Risk-Targeted V2` (`$20,778`) and `V1 Tiered` (`$44,604`), while `Proof + Flexible Slot` Qini AUQC (`-3.00 ± 9.39`) is indistinguishable from zero. CatBoost achieves `92.0%` `Precision@10%` (`1.32x` lift) and a validation-selected `0.42` business-cost threshold."*
- **0:53–1:00 — Limitations & Pilot Plan (`Data Quality & Risks` & `PILOT_VALIDATION_PLAN.md`)**:
  *"All data is synthetic, demonstrated transparently alongside a live messy-input CSV replay and a 10%-holdout dealership pilot plan."*
