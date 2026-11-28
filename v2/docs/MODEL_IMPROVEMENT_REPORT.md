# ServicePulse AI V2 — Model Improvement & Evaluation Report

## 1. Synthetic Skip-Label Generator Audit (Priority 1.1)
We audited `v2/data_gen/ground_truth.py` (`compute_true_arm_probabilities` and `sample_customer_latent_profile`) and `v2/data_gen/simulator.py`.
- **Verified Business Signal Coverage**: `base_logit` incorporates `warranty_active` (`+0.85` vs `-0.35*(1 + 0.6*outside_garage_affinity)`), `vehicle_age_years` (`-0.09 * max(0, age - 2)^1.15`), `mileage_km` (`+0.22 * tanh((km - 40000)/35000)`), `prior_price_surprise_shock` (`-0.80 * ...`), `dealership_price_tier`, `days_since_last_service` (`-0.35 * max(0, (days - 240)/180)`), `prior_delay_shock` (`-0.75 * ...`), `declined_safety_jobs_count`, `dealership_csi`, `capacity_load_ratio`, and `seasonality_month`.
- **Randomness & Irreducible Noise**: Customer-level latent traits (`diligence`, `price_sensitivity`, `convenience_pref`, `initial_trust`, `outside_garage_affinity`) are continuous Gaussian-copula latent variables never stored in the operational DB, and `skip` is realized via `p_skip = (1 - P_IN_WINDOW_SCHEDULE * p_complete) * (1 - p_walkin)` with Bernoulli sampling.
- **Decision**: Because the generator already encodes realistic nonlinear automotive business drivers alongside realistic unobservable customer heterogeneity, **no synthetic generator coefficients were modified** (avoiding artificial score inflation).

## 2. Five-Model Test Metrics (5-Seed Mean ± SD, Held-Out Test n = 8,657, Prevalence = 69.79%)
All models use the 59 Phase 4 point-in-time predictors (`train`/`validation`/`calibration`/`test` chronological split, evaluated on held-out `test` across seeds `42, 123, 456, 789, 2025`):

| Model | PR-AUC | ROC-AUC | Acc | Prec | Rec | Spec | F1 | Cal Brier | LogLoss | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| `majority_always_skip` | 0.6979 | 0.5000 | 0.6979 | 0.6979 | 1.0000 | 0.0000 | 0.8221 | — | — | — |
| `warranty_only_logreg` | 0.7859 | 0.6561 | 0.6948 | 0.7793 | 0.7848 | 0.5277 | 0.7820 | 0.1948 | 0.5738 | 0.0365 |
| `logistic_regression` | 0.8313 | 0.7069 | 0.7204 | 0.7318 | 0.9462 | 0.1991 | 0.8253 | 0.1897 | 0.5620 | 0.0252 |
| `random_forest` | 0.8400 | 0.7183 | 0.7242 | 0.7351 | 0.9457 | 0.2127 | 0.8272 | 0.1859 | 0.5535 | 0.0268 |
| `xgboost` | 0.8388 | 0.7165 | 0.7255 | 0.7429 | 0.9277 | 0.2587 | 0.8250 | 0.1862 | 0.5540 | 0.0241 |
| `lightgbm` | 0.8364 | 0.7134 | 0.7224 | 0.7354 | 0.9403 | 0.2194 | 0.8253 | 0.1873 | 0.5567 | 0.0249 |
| `catboost` | 0.8422 | 0.7211 | 0.7244 | 0.7354 | 0.9453 | 0.2143 | 0.8273 | 0.1843 | 0.5499 | 0.0229 |

*Limitations*: `catboost` V2 statistically ties V1 on Corrected Common-22 (`ΔPR +0.0004`, 95% CI includes 0) and Controlled 59-vs-22 (`ΔPR -0.0004`).

## 3. Ranking Evaluation: Precision@k, Recall@k & Lift@k (Priority 1.3)
Held-out `test` (`n = 8,657`, `pos = 6,042`, `prevalence = 69.79%`):

| Model (5-Seed Mean) | Prec@10% | Rec@10% | Lift@10% | Prec@20% | Rec@20% | Lift@20% |
|---|---|---|---|---|---|---|
| `logistic_regression` | 0.8939 | 0.1281 | 1.28x | 0.8906 | 0.2552 | 1.28x |
| `random_forest` | 0.9238 | 0.1324 | 1.32x | 0.9114 | 0.2612 | 1.31x |
| `xgboost` | 0.9212 | 0.1320 | 1.32x | 0.9125 | 0.2615 | 1.31x |
| `lightgbm` | 0.9151 | 0.1311 | 1.31x | 0.9010 | 0.2582 | 1.29x |
| `catboost` | 0.9203 | 0.1319 | 1.32x | 0.9095 | 0.2606 | 1.30x |

**Why `Recall@10% ≈ 13.2%` does NOT indicate weak top-decile precision**: Because the overall positive skip rate is `69.79%`, the **mathematical upper bound** for `Recall@10%` (even for a 100%-precision oracle) is `0.10 / 0.6979 = 14.33%` (`Lift@10%` ceiling = `1.43x`). CatBoost achieves **`92.03%` precision in the top 10% (`1.32x` lift)** and **`43.42%` skip rate in Decile 10 (`0.62x` lift)** (`seed42` D1: `92.15%` actual skip vs D10: `43.42%`). For a dealer, this means targeting the top deciles yields high risk concentration, but **churn risk alone cannot identify who will respond**—requiring the separate T-learner uplift layer.

## 4. Business-Cost Threshold Selection (Priority 1.4, Validation Split Only)
Evaluated strictly on `validation` (`n = 5,500+` reminder-arm windows) under documented unit economics: `C_FP = $15.00` (wasted contact/discount on returning customer) and `C_FN = $24.00` (missed recoverable margin `0.25 * 0.80 * $120`).
- **Selected Threshold on Validation**: **`0.42`** (minimizes validation business cost at `$35,766.00`; aligns with `val_f1_threshold = 0.42`).
- **Held-out Test at `0.42`**: `TP = 5,690`, `FP = 2,154`, `TN = 461`, `FN = 352`, `Precision = 0.7254`, `Recall = 0.9417`, `F1 = 0.8195`, `Test Business Cost = $40,758.00`.
- **Separation from Intervention Policy**: The classification threshold (`0.42`) flags elevated skip risk for monitoring; actual outreach decisions (`none`, `reminder`, `proof_flex_slot`, `discount`, `advisor_call`) are governed separately by the T-learner net-value policy + consent/Sleeping-Dog rules.

## 5. Public Dataset Robustness Check (Priority 4.1)
We assessed public customer-churn and vehicle-maintenance datasets (e.g., Telco Customer Churn, Bank Churn, AI4I 2020 Predictive Maintenance). **No public dataset** combines automotive after-sales repair orders, warranty expiration, service-category intervals, appointment cancellations, consent preferences, and multi-arm retention offers with counterfactuals. Per project rules, we **do not** merge unrelated telecom churn data or claim external dealer validation; instead, [PILOT_VALIDATION_PLAN.md](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/PILOT_VALIDATION_PLAN.md) defines the reproducible external validation protocol on real dealership DMS data.
