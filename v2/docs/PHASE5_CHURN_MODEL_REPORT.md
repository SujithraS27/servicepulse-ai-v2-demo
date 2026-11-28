# ServicePulse AI V2 — Phase 5 Five-Model Churn Comparison, Calibration & Threshold Selection Report

**Feature Matrix**: `v2/artifacts/features/features_v2.csv.gz` (`135,149` mature windows, `59` predictors)  
**Training & Evaluation Population**: Reminder-only arm (`assigned_action == 'reminder'`, `47,299` mature windows)  
**Evaluation Seeds**: `EVAL_SEEDS = [42, 123, 456, 789, 2026]`  
**Pipeline Runtime**: `89.69s` (full 5-seed + cold-start + 300-rep customer-clustered bootstrap + oracle + V1/V2 paired comparison + plots)  

---

## 1. Reminder-Only Population & Temporal Split Boundaries

| Split | Date Range (`due_date`) | Reminder Windows | Unique Customers | Positive (`skip=1`) | Negative (`skip=0`) | Prevalence |
|---|---|---:|---:|---:|---:|---:|
| `train` | `2023-04-01` .. `2024-06-30` | 26,219 | 17,587 | 16,211 | 10,008 | 61.83% |
| `validation` | `2024-07-01` .. `2024-10-31` | 7,204 | 7,033 | 4,807 | 2,397 | 66.73% |
| `calibration` | `2024-11-01` .. `2025-01-31` | 5,219 | 5,119 | 3,532 | 1,687 | 67.68% |
| `test` | `2025-02-01` .. `2025-07-01` | 8,657 | 8,307 | 6,042 | 2,615 | **69.79%** |

- **No-Skill Test PR-AUC Baseline**: **`0.6979`**.

---

## 2. Model Configurations & Preprocessing

- **Preprocessing**:
  - `logistic_regression`: `SimpleImputer(strategy="median")` + `StandardScaler()` on numeric predictors (handles `vehicle_age` 4.22% missingness and historical `NaN`s using **`train` medians only**) + `OneHotEncoder(handle_unknown="ignore")` on `dealership_id`.
  - `random_forest`: `SimpleImputer(strategy="median")` (`train` medians only) + `OneHotEncoder` on `dealership_id`.
  - `xgboost`, `lightgbm`, `catboost`: native `NaN` missingness handling + categorical `dealership_id` + early stopping (`30` rounds) on `validation` only.
- **Controlled Defaults**:
  - `logistic_regression`: `C=1.0`, `max_iter=1000`
  - `random_forest`: `n_estimators=200`, `max_depth=12`, `min_samples_leaf=20`
  - `xgboost`: `n_estimators=400`, `lr=0.05`, `max_depth=5`, `subsample=0.85`, `colsample_bytree=0.85`
  - `lightgbm`: `n_estimators=400`, `lr=0.05`, `num_leaves=31`, `subsample=0.85`, `colsample_bytree=0.85`
  - `catboost`: `iterations=500`, `lr=0.05`, `depth=6`, `allow_writing_files=False`

---

## 3. Five-Seed Chronological Test Results (`mean ± std`, `n = 8,657`)

| Model | PR-AUC | ROC-AUC | Raw Brier | Calibrated Brier | Calibrated LogLoss | Calibrated ECE | F1 @ 0.50 | F1 @ Val-F1 | Acc @ Val-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.8378 ± 0.0000 | 0.7091 ± 0.0000 | 0.1876 ± 0.0000 | 0.1878 ± 0.0001 | 0.5571 ± 0.0001 | 0.0328 ± 0.0017 | 0.8072 ± 0.0003 | 0.8197 ± 0.0011 | 0.7061 ± 0.0004 |
| `random_forest` | **0.8478 ± 0.0048** | **0.7230 ± 0.0011** | **0.1872 ± 0.0002** | **0.1841 ± 0.0002** | **0.5478 ± 0.0003** | 0.0253 ± 0.0048 | **0.8122 ± 0.0027** | **0.8219 ± 0.0005** | 0.7010 ± 0.0037 |
| `xgboost` | 0.8435 ± 0.0059 | 0.7173 ± 0.0014 | 0.1881 ± 0.0003 | 0.1857 ± 0.0004 | 0.5530 ± 0.0034 | 0.0225 ± 0.0052 | 0.8101 ± 0.0021 | 0.8201 ± 0.0029 | 0.7020 ± 0.0017 |
| `lightgbm` | 0.8397 ± 0.0064 | 0.7139 ± 0.0018 | 0.1886 ± 0.0002 | 0.1860 ± 0.0003 | 0.5524 ± 0.0007 | **0.0201 ± 0.0036** | 0.8094 ± 0.0022 | **0.8219 ± 0.0003** | 0.6992 ± 0.0010 |
| `catboost` | 0.8422 ± 0.0046 | 0.7211 ± 0.0018 | **0.1872 ± 0.0005** | 0.1843 ± 0.0004 | 0.5485 ± 0.0017 | 0.0229 ± 0.0062 | 0.8099 ± 0.0025 | 0.8217 ± 0.0012 | 0.7008 ± 0.0055 |

All five models substantially beat the no-skill PR-AUC baseline (`0.6979`) by `+0.140` to `+0.150`.

---

## 4. Seed 42 Calibration, Threshold Selection & Confusion Matrices (Updated Phase 5.2)

Calibrators (`raw`, `sigmoid`, `isotonic`) were compared via 5-fold CV on the `calibration` split (`n = 5,219`). Operating thresholds were selected by maximizing F1 over `[0.15, 0.85]` on **calibrated** `validation` probabilities (`n = 7,204`) and frozen before test evaluation (Phase 5.2 correction; previous raw-validation thresholds are retained in `v2/PHASE5_2_THRESHOLD_CALIBRATION_CORRECTION.md`):

| Model | Selected Calibrator | Raw Brier → Cal Brier | Raw ECE → Cal ECE | Cal Intercept / Slope | Cal Val-F1 Thr (Prev Raw) | Test Confusion (`TP / FP / TN / FN`) |
|---|---|---|---|---|---:|---|
| `logistic_regression` | `sigmoid` | `0.1876 → 0.1879` | `0.0358 → 0.0320` | `0.180 / 0.959` | 0.36 (0.38) | `5,876 / 2,349 / 266 / 166` |
| `random_forest` | `sigmoid` | `0.1870 → 0.1842` | `0.0496 → 0.0320` | `0.030 / 1.041` | 0.35 (0.37) | `6,026 / 2,598 / 17 / 16` |
| `xgboost` | `sigmoid` | `0.1879 → 0.1853` | `0.0551 → 0.0258` | `0.073 / 1.042` | 0.44 (0.42) | `5,532 / 2,077 / 538 / 510` |
| `lightgbm` | `isotonic` | `0.1888 → 0.1859` | `0.0534 → 0.0161` | `0.088 / 0.990` | 0.38 (0.37) | `5,787 / 2,337 / 278 / 255` |
| `catboost` | `sigmoid` | `0.1869 → 0.1840` | `0.0548 → 0.0219` | `0.066 / 1.027` | 0.42 (0.42) | `5,690 / 2,154 / 461 / 352` |

*Note*: Under ~70% positive prevalence, unconstrained F1 maximization on `validation` selects aggressive thresholds (`0.37–0.42`), driving very high recall (`94–100%`) at the expense of specificity (`0–18%`). In Phase 7, policy decisions will use calibrated probabilities and net-value expected contribution rather than F1 thresholds.

---

## 5. Customer-Clustered 95% Bootstrap Confidence Intervals (`seed = 42`, `300` replicates)

Resampling unit: `customer_id` (`8,307` test customers, preserving all repeated windows per customer):

| Model | PR-AUC 95% CI | ROC-AUC 95% CI | Brier 95% CI | F1 (@ Val-F1) 95% CI |
|---|---|---|---|---|
| `logistic_regression` | `[0.8260, 0.8472]` | `[0.6962, 0.7196]` | `[0.1842, 0.1922]` | `[0.8131, 0.8251]` |
| `random_forest` | `[0.8410, 0.8589]` | `[0.7129, 0.7344]` | `[0.1806, 0.1883]` | `[0.8158, 0.8277]` |
| `xgboost` | `[0.8379, 0.8571]` | `[0.7064, 0.7290]` | `[0.1818, 0.1892]` | `[0.8096, 0.8224]` |
| `lightgbm` | `[0.8252, 0.8429]` | `[0.6998, 0.7228]` | `[0.1822, 0.1901]` | `[0.8158, 0.8281]` |
| `catboost` | `[0.8383, 0.8574]` | `[0.7112, 0.7340]` | `[0.1806, 0.1881]` | `[0.8134, 0.8254]` |

---

## 6. Cold-Start Evaluation (`seed = 42`, `0%` customer overlap, `n = 9,502`, prevalence `65.39%`)

- `catboost`: `PR-AUC = 0.8120`, `ROC-AUC = 0.7093`, `Brier = 0.1990`, `ECE = 0.0176`
- `xgboost`: `PR-AUC = 0.8118`, `ROC-AUC = 0.7091`, `Brier = 0.1990`, `ECE = 0.0112`
- `lightgbm`: `PR-AUC = 0.8113`, `ROC-AUC = 0.7069`, `Brier = 0.1997`, `ECE = 0.0095`

---

## 7. Restricted-Information Latent-Type Oracle Benchmark (Evaluation-Only)

Using `true_p_skip_reminder` from `v2/db/ground_truth_v2.csv.gz` on the held-out test set (`n = 8,657`):
- **Oracle Test**: `PR-AUC = 0.8757`, `ROC-AUC = 0.7604`, `Brier = 0.1740`, `LogLoss = 0.5199`, `ECE = 0.0105`, `F1@0.5 = 0.8232`.
- **Why not deployable**: Uses unobserved continuous customer propensities (`diligence`, `price_sensitivity`, `convenience_pref`, `initial_trust`, `outside_garage_affinity`) and exact DGP parameters unavailable in any real dealership. Deployable V2 models (`PR-AUC ~ 0.848`, `ROC-AUC ~ 0.723`) capture ~85–90% of the oracle's lift over no-skill.

---

## 8. Paired V1 vs. V2 Churn Comparison (5 Seeds, Identical V2 Splits)

Using [v2/evaluation/v1_adapter.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/evaluation/v1_adapter.py) (V1's 22-feature schema vs. V2's 59-feature 6-family schema on identical V2 reminder-only splits):

| Model | V1 PR-AUC | V2 PR-AUC | Δ PR-AUC | V1 ROC-AUC | V2 ROC-AUC | Δ ROC-AUC | Δ Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.8229 ± 0.0000 | 0.8378 ± 0.0000 | **+0.0149 ± 0.0000** | 0.6964 ± 0.0000 | 0.7091 ± 0.0000 | **+0.0127 ± 0.0000** | **-0.0039 ± 0.0000** |
| `xgboost` | 0.8417 ± 0.0010 | 0.8435 ± 0.0059 | **+0.0018 ± 0.0057** | 0.7110 ± 0.0018 | 0.7173 ± 0.0014 | **+0.0063 ± 0.0016** | **-0.0012 ± 0.0008** |
| `catboost` | 0.8438 ± 0.0014 | 0.8422 ± 0.0046 | -0.0016 ± 0.0044 | 0.7163 ± 0.0018 | 0.7211 ± 0.0018 | **+0.0048 ± 0.0008** | **-0.0009 ± 0.0002** |

V2's 6-family feature set consistently improves `ROC-AUC` (`+0.0048` to `+0.0127`) and raw `Brier` (`-0.0009` to `-0.0039`) across all 3 shared model families on identical data.

---

## 9. Top Features, Generated Artifacts & Test Results

- **Top 5 Predictors (`seed = 42`, `random_forest`)**: `days_to_warranty_expiry` (`0.259`), `warranty_active_flag` (`0.193`), `vehicle_age` (`0.095`), `odometer_imputed` (`0.042`), `tenure_days_at_obs` (`0.032`), followed by `dealership_avg_delay_14d` (`0.031`) and `dealership_utilization_14d` (`0.031`).
- **Artifacts**: `v2/artifacts/models/churn_bundle_seed42.joblib`, `v2/artifacts/metrics/phase5_summary.json`, `phase5_per_seed.csv`, `phase5_calibration.csv`, `phase5_v1_v2_paired.csv`, `phase5_feature_importance.csv`, `roc_curves.png`, `pr_curves.png`, `calibration_curves.png`, `feature_importance.png`.
- **Reproducibility**: `.\.venv\Scripts\python.exe -m v2.evaluation.run_phase5`
- **Pytest Suite**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **30 passed in 77.67s** (0 failures, 0 skipped).
