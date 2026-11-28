# ServicePulse AI V2 — Three-Minute Hackathon Demo Script

**Event:** Tekion Innovation – Women of Impact 2026  
**Target Duration:** 3:00 (180 seconds)  
**App URL:** `http://localhost:5174` (FastAPI backend on `http://127.0.0.1:8001`)

---

## Timed Walkthrough

### 0:00–0:20 — Problem & ServicePulse AI Introduction
- **Screen:** `Overview` (sidebar brand + top KPIs visible).
- **What to say:** *"Automotive dealerships lose high-margin after-sales service revenue when warranty periods expire or customers drift to independent garages. Sending blanket $25 discounts wastes margin on customers who would have returned anyway, and ignores consent or advisor capacity. ServicePulse AI V2 combines point-in-time churn risk, 5-arm T-learner response modelling, and net-value optimization across 5 simulated dealerships."*
- **Key Takeaway:** Shifts dealerships from blanket discounting to consent-gated, net-value-driven retention.

### 0:20–0:45 — Executive Dashboard, Population Breakdown & Business Impact
- **Screen:** `Overview` (`/api/v2/overview`).
- **Action:** Point to the 6 KPI cards and the **Illustrative Population Breakdown (Scaled from 25,000 Customers)** (`1,000` considered; `551` with service history; `666` high-risk; `885` eligible; `749` positive NV; `749` selected — separate population measures, not sequential stages).
- **What to explain:** *"Across 25,000 scored customers in our cleaned V2 database, 16,648 are flagged high-risk (≥65% skip probability), representing $6.06M in risk-weighted revenue. Our scaled population breakdown shows each independent population measure per 1,000 customers alongside $140,105 simulated recoverable net value. Every recovery metric is explicitly labeled as a simulated estimate."*
- **Key Takeaway:** Clear executive visibility separating observed completion rates (33.7%) from simulated recovery.

### 0:45–1:20 — Customer Intelligence & Churn Prediction
- **Screen:** Click `Customers` (`/api/v2/customers`), filter `Risk = High`, click a top customer row (e.g., `Customer_02312`).
- **Action:** Show the customer profile drilldown: vehicle details, last service & next due date, calibrated CatBoost skip probability, SHAP Churn Risk Drivers (CatBoost TreeSHAP), consent badges, and recent repair orders / declined jobs.
- **What to explain:** *"Every prediction uses 59 point-in-time filtered features computed before observation date (`event_ts < observation_date AND recorded_ts < observation_date`). For this customer, we see their calibrated skip risk, exact CatBoost TreeSHAP log-odds risk drivers, active SMS/Email/Call consent, and their real SQLite RO history."*
- **Key Takeaway:** Transparent, point-in-time customer-level churn scoring.

### 1:20–1:50 — Wallet Gap Analysis & Customer Segments
- **Screen:** Click `Wallet Gap Analysis`, then click `Customer Segments`.
- **Action:** Show the 6 service categories with category-specific mileage/month due intervals and mutually exclusive states summing to 25,000, then show the 4 uplift segments and the Segment Threshold Sensitivity table.
- **What to explain:** *"Wallet Gap Analysis assigns mutually exclusive states per category using category-specific due intervals and per-category declined lines, marking 'Potentially serviced elsewhere' with Low confidence—never claiming definite competitor visits. Customer Segments classifies customers using our 5-arm T-learner booking uplift—not churn probability alone—and we report how segment shares shift across uplift thresholds."*
- **Key Takeaway:** Separates churn risk from treatment responsiveness and avoids false certainty.

### 1:50–2:25 — Win-Back Recommendations & What-If Simulator
- **Screen:** Click `Win-Back Recommendations`, then click `What-If Simulator`.
- **Action:** Show the 5 canonical actions (`No Action`, `Reminder Only`, `Proof + Flexible Slot`, `Discount ($25)`, `Advisor Call`) and adjust *Expected Attendance* or *Service Margin* in the simulator.
- **What to explain:** *"Win-Back Recommendations suppress all contact (`No Action`: 2,835 customers — 2,410 predicted Sleeping Dogs and 534 opted-out customers, with 109 overlap), keep standard service reminders (`Reminder Only`: 3,428 customers) when net value is `<= 0`, and rank positive-NV interventions (`Proof + Flexible Slot`: 11,995; `Discount ($25)`: 6,628; `Advisor Call`: 114) under SMS/Email/Call consent and 20-call/day advisor capacity using our exact Net Value formula: `P(book|a) × attend × (margin − discount) − P(book|reminder) × attend × margin − extra contact cost`. In the What-If Simulator on `Customer_02312`, `Discount ($25)` yields `+$5.24` simulated net value while `Proof + Flexible Slot` yields `-$6.11`—showing that which intervention wins depends on each customer's modeled booking uplift versus discount and contact costs, and that simulated booking probability is not real-world proof of treatment impact."*
- **Key Takeaway:** Operationalizes response estimates into financially disciplined, consent-compliant actions.

### 2:25–2:45 — Experiment Analytics, Model Performance & Data Quality Replay
- **Screen:** Click `Experiment Analytics`, `Model Performance`, and `Data Quality & Risks`.
- **Action:** Highlight the 5-policy replay table, Qini Uplift Curves, and **T-Learner vs. X-Learner** comparison (`80.35%` segment agreement); on `Model Performance`, show **Precision@k / Lift@k** (`92.0%` Prec@10%, `1.32x` Lift@10%, 10-decile table) and the **Business-Cost Threshold Sensitivity** table (`0.42`, nearly flat `0.25–0.42`); on `Data Quality & Risks`, click `Load Sample Messy CSV` → `Run Quality Pipeline` (`8` rows → `5` cleaned, `3` quarantined).
- **What to explain:** *"In 5-Policy Replay—with all contact suppressed for opted-out and predicted Sleeping Dogs—Uplift-Targeted ($49,331) outperforms Blanket Discounts (-$80,828), Risk-Targeted V2 ($20,778), and V1 Tiered ($44,604). Note that Qini AUQC for Proof + Flexible Slot (-3.00 ± 9.39 across 5 seeds) is not distinguishable from zero, and T-Learner vs. X-Learner diverge on Advisor Call (-4.07 vs. +7.64 AUQC). On Model Performance, CatBoost hits 92.0% Precision@10% (1.32x lift vs. 1.43x mathematical ceiling), and business-cost sensitivity aligns at 0.42 under illustrative assumptions requiring dealer validation. Finally, our messy-CSV replay demonstrates deterministic data cleaning without touching production data."*
- **Key Takeaway:** Honest, multi-seed scientific reporting without overstating CatBoost gains.

### 2:45–3:00 — Business Value, Limitations & Closing
- **Screen:** Return to `Overview`.
- **What to say:** *"ServicePulse AI V2 delivers a full-stack, point-in-time retention engine. Because this version is built on a 5-dealership synthetic simulation, our next step for production is a live randomized pilot with a Tekion dealer group to validate real-world impact on actual repair orders. Thank you!"*

---

## Likely Judge Questions & Technical Answers

1. **Why did you use synthetic data?**  
   Real multi-dealership RO, reminder, consent, and counterfactual outcome logs are proprietary and cannot be shared in a hackathon. Our 15-entity event-based simulator reproduces realistic nonlinear interactions (warranty expiry × mileage × advisor delay × seasonality) and controlled data quality issues (late arrivals, duplicates, MNAR feedback) while keeping ground-truth counterfactuals isolated for evaluation.
2. **How is the churn target (`skip`) defined?**  
   Binary `skip = 1` if the customer has no qualifying completed repair order in `[due_date - 7 days, due_date + 30 days]` on mature target windows (`due_date + 30d <= 2025-07-31`), predicted at `observation_date = due_date - 14 days`.
3. **How do you guard against future leakage in feature engineering?**  
   Every feature enforces `event_ts < observation_date AND recorded_ts < observation_date`, excluding late-arriving logs, future ROs, identifiers (`customer_id`, `tw_id`), target outcomes, and ground-truth/latent variables. Automated point-in-time tests in `test_v2_phase4.py` verify these filters.
4. **How did you handle data cleaning and missing values?**  
   Phase 3 separates artificial corruption (duplicates, invalid timestamps, erroneous odometers) from natural MNAR missingness (e.g., missing CSAT when no feedback was submitted), cleaning the DB deterministically without peeking at future outcomes. Numeric imputation (`median`) is fitted strictly on `train`.
5. **How were churn models selected and calibrated?**  
   Five models (`LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`) were trained on `train`, early-stopped on `validation`, calibrated via 5-fold CV on a dedicated `calibration` split (Raw vs. Sigmoid vs. Isotonic by Brier), and thresholded for F1 on calibrated `validation` predictions before touching `test`.
6. **How does the T-Learner uplift model work?**  
   Five separate CatBoost outcome models estimate $P(\text{book} \mid X, a)$ for each canonical arm (`none`, `reminder`, `proof_flex_slot`, `discount`, `advisor_call`), computing predicted response difference $\hat{\tau}_a(X) = \hat{P}(\text{book} \mid X, a) - \hat{P}(\text{book} \mid X, \text{reminder})$.
7. **What is the exact Net-Value formula?**  
   $\text{NV}(a) = P(\text{book}\mid a)\cdot \text{attend}\cdot (\text{margin} - \text{discount\_cost}) - P(\text{book}\mid \text{reminder})\cdot \text{attend}\cdot \text{margin} - \text{extra\_contact\_cost}$, gated by active channel consent and 20-call/day advisor capacity.
8. **What are the main limitations before real-world deployment?**  
   Synthetic 5-dealership data cannot capture full real-world dealer heterogeneity, and simulated policy replay is not a substitute for a live randomized A/B pilot.
