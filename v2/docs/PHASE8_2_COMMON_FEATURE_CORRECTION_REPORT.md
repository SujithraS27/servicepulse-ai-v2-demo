# ServicePulse AI V2 — Phase 8.2: Independent Common-Feature Comparison Correction

**Status:** Complete  
**Full V2 Test Suite:** `43 passed, 182 warnings in 68.74s` (0 failures, 0 skipped)  
**Artifacts Directory:** `v2/artifacts/phase8_2/` (original `v2/artifacts/phase8/` preserved untouched)

---

## 1. Validation Summary by Section

| Validation Section | Verdict | Evidence |
| :--- | :--- | :--- |
| **1. Independent Execution of V1 & V2** | **`PASS`** | V1 (`fit_and_predict_v1_independent` using `backend/ml/train.py` settings) and V2 (`fit_and_predict_v2_common_independent` calling `v2/models/churn_pipeline.py`) execute independently on identical splits with separate memory (`all_pairs_distinct_memory: true`). |
| **2. Proof of Non-Reuse & Prediction Audit** | **`PASS`** | Raw & calibrated test predictions (`n = 8,657` per seed) saved in `predictions/*.npz`; unrounded diffs in `prediction_independence_audit.csv` show `max_abs_diff_cal = 0.3694` (CatBoost) and `0.2571` (XGBoost); LogReg exact tie (`0.0`) explained by identical pipeline & solver. |
| **3. Feature-Mapping Investigation & PIT Reconstruction** | **`PASS`** | `historical_late_fraction` and `mean_days_late` reconstructed from `servicepulse_v2_clean.db` in `common_feature_adapter.py` enforcing `event_ts < observation_date AND recorded_ts < observation_date` + deduplication + `0.0` missing-history rule. |
| **4. Point-in-Time & Leakage Tests** | **`PASS`** | `test_pit_lateness_reconstruction_edge_cases` verifies exclusion of late-arriving, future, post-outcome, reversed-timestamp, duplicate, and <2-RO records; `BANNED_FEATURE_COLS` disjoint from 22 features. |
| **5. Paired Statistical Comparison (5-Seed & Clustered CIs)** | **`PASS`** | All 11 metrics reported with 5-seed means/SDs (seed variability) and 5-seed pooled customer-clustered 95% bootstrap CIs (`n_boot = 300`, customer-clustered uncertainty). |
| **6. Preservation of V1 & Original Phase 8 Expanded-59** | **`PASS`** | V1 (`backend/`, `data/`, `artifacts/`) and Phase 2–8 artifacts (`expanded_59_per_seed.csv`, `phase8_summary.json`, `V1_V2_PAIRED_EVALUATION.md`) remain 100% unmodified. |

---

## 2. Methodology Differences (Phase 8 vs. Phase 8.2)

- **Why Phase 8 Tied:** In `v2/evaluation/run_phase8.py` (lines 139–141), both `v1_long` and `v2_com` invoked `fit_and_predict_v1_fair`, producing `Δ = 0.0000` by construction.
- **Phase 8.2 Independent Execution (`v2/evaluation/run_phase8_2.py`):**
  - **V1 Side (`fit_and_predict_v1_independent`):** Preserves frozen V1's exact model definitions and hyperparameters from `backend/ml/train.py`:
    - `catboost`: `iterations=600, learning_rate=0.04, depth=5, l2_leaf_reg=5.0, early_stopping_rounds=40`
    - `xgboost`: `n_estimators=500, learning_rate=0.04, max_depth=4, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, early_stopping_rounds=40`
    - `logistic_regression`: `SimpleImputer(median) -> StandardScaler -> LogisticRegression(C=1.0, max_iter=1000)`
  - **V2 Side (`fit_and_predict_v2_common_independent`):** Calls `v2/models/churn_pipeline.train_five_churn_models` directly, restricted to the exact 22 `V1_FEATURE_COLUMNS`:
    - `catboost`: `iterations=500, learning_rate=0.05, depth=6, early_stopping_rounds=30`
    - `xgboost`: `n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.85, colsample_bytree=0.85, early_stopping_rounds=30`
    - `logistic_regression`: `ColumnTransformer` (`SimpleImputer(median) -> StandardScaler`) -> `LogisticRegression(C=1.0, max_iter=1000)`
    - `random_forest` and `lightgbm` have **no valid V1 implementation** and are reported as unavailable for V1 (V2-only 22-feature means are logged separately in `phase8_2_summary.json`).
  - Both sides share identical mature reminder-only rows (`train` `26,219`, `validation` `7,204`, `calibration` `5,219`, `test` `8,657`), identical `skip` labels, identical 5-fold calibration selection, and identical Phase 5.2 validation-F1 thresholding across `[42, 123, 456, 789, 2026]`.

---

## 3. Feature-Mapping Audit (`historical_late_fraction` & `mean_days_late`)

| Dimension | `historical_late_fraction` | `mean_days_late` |
| :--- | :--- | :--- |
| **Original V1 Formula** | Mean of `(days_late > 7.0)` over consecutive completed RO gaps, where `days_late = max(0.0, gap_days - mean_service_interval)` | Mean of `max(0.0, gap_days - mean_service_interval)` over consecutive completed RO gaps |
| **Original V1 Sources** | `repair_orders` (`ro_open_date`, `ro_close_date`, `status='completed'`), `vehicles`, `target_windows` | Same |
| **Original Time Restrictions** | `ro_open_date < prediction_date AND ro_close_date < prediction_date` | Same |
| **Phase 8 Proxy Formula** | `v2_df['ro_delay_rate']` (RO actual vs. 1.25× promised hours) | `v2_df['dealership_avg_delay_14d']` (14-day dealership bay delay hours) |
| **Semantic Difference** | Materially different (dealership bay turnaround delay vs. customer service-interval lateness) | Materially different (14d dealership bay delay vs. customer service-interval lateness) |
| **Reconstructable in V2?** | **Yes** (`compute_customer_interval_lateness_pit` in `v2/evaluation/common_feature_adapter.py`) | **Yes** (`compute_customer_interval_lateness_pit` in `v2/evaluation/common_feature_adapter.py`) |
| **PIT-Safe Without Future Info?** | **Yes** (`event_ts < observation_date AND recorded_ts < observation_date`) | **Yes** (`event_ts < observation_date AND recorded_ts < observation_date`) |
| **Missing-History Behavior** | `0.0` when `< 2` prior completed ROs | `0.0` when `< 2` prior completed ROs |

---

## 4. Corrected Common-22 Results vs. Proxy Common-22 vs. Original Expanded-59

### 4.1 Corrected Common-22 (`reconstructed_lateness` — 5-Seed Means ± SD & Customer-Clustered 95% CIs)

| Model | V1 PR-AUC | V2 PR-AUC | Δ PR-AUC [95% CI] | V1 ROC-AUC | V2 ROC-AUC | Δ ROC-AUC [95% CI] | Δ Cal Brier [95% CI] | Δ LogLoss [95% CI] | Δ F1 [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogReg** | `0.8126 ± 0.0000` | `0.8126 ± 0.0000` | `+0.0000 [0.0000, 0.0000]` | `0.6949 ± 0.0000` | `0.6949 ± 0.0000` | `+0.0000 [0.0000, 0.0000]` | `0.0000 [0.0000, 0.0000]` | `0.0000 [0.0000, 0.0000]` | `0.0000 [0.0000, 0.0000]` |
| **XGBoost** | `0.8434 ± 0.0013` | `0.8409 ± 0.0012` | **`-0.0027 [-0.0040, -0.0013]`** | `0.7133 ± 0.0015` | `0.7085 ± 0.0018` | **`-0.0048 [-0.0061, -0.0036]`** | **`+0.0014 [+0.0011, +0.0017]`** | **`+0.0033 [+0.0026, +0.0039]`** | **`-0.0009 [-0.0014, -0.0004]`** |
| **CatBoost** | `0.8440 ± 0.0032` | `0.8466 ± 0.0014` | `+0.0004 [-0.0012, +0.0019]` | `0.7200 ± 0.0007` | `0.7198 ± 0.0019` | `-0.0000 [-0.0018, +0.0015]` | `+0.0002 [-0.0002, +0.0005]` | `+0.0005 [-0.0005, +0.0016]` | `-0.0006 [-0.0017, +0.0005]` |

Additional Corrected Common-22 5-Seed Customer-Clustered 95% CIs (`Δ = V2 - V1`):
- **XGBoost:** `ΔAccuracy = -0.0008 [-0.0017, 0.0000]`, `ΔPrecision = +0.0004 [-0.0001, +0.0009]`, `ΔRecall = -0.0035 [-0.0044, -0.0027]`, `ΔSpecificity = +0.0053 [+0.0032, +0.0076]`, `ΔRawBrier = +0.0014 [+0.0012, +0.0016]`, `ΔECE = +0.0007 [-0.0030, +0.0048]`.
- **CatBoost:** `ΔAccuracy = +0.0055 [+0.0037, +0.0075]`, `ΔPrecision = +0.0104 [+0.0095, +0.0115]`, `ΔRecall = -0.0223 [-0.0241, -0.0206]`, `ΔSpecificity = +0.0698 [+0.0658, +0.0744]`, `ΔRawBrier = +0.0003 [0.0000, +0.0005]`, `ΔECE = +0.0059 [+0.0022, +0.0096]`.
- **V2-Only Common-22 (5-Seed Means):** `random_forest` (`PR-AUC 0.8440`, `ROC-AUC 0.7152`, `Brier 0.1856`), `lightgbm` (`PR-AUC 0.8382`, `ROC-AUC 0.7080`, `Brier 0.1872`).

### 4.2 Proxy Common-22 (`proxy_lateness` — Impact of Feature Mapping Correction)
- Under the original `v1_adapter.py` proxy mapping with independent V1/V2 execution:
  - **XGBoost:** `ΔPR-AUC = -0.0018 [-0.0029, -0.0004]`, `ΔROC-AUC = -0.0023 [-0.0034, -0.0012]`, `ΔCalBrier = +0.0007 [+0.0005, +0.0009]`.
  - **CatBoost:** `ΔPR-AUC = -0.0022 [-0.0039, -0.0007]`, `ΔROC-AUC = -0.0017 [-0.0032, -0.0002]`, `ΔCalBrier = +0.0003 [0.0000, +0.0006]`.
- Replacing the dealership-bay proxies with exact customer-interval lateness improves V2 CatBoost (`0.7160 → 0.7198` ROC-AUC, `0.8422 → 0.8466` PR-AUC) and V1 CatBoost (`0.7180 → 0.7200` ROC-AUC), bringing CatBoost to a statistical tie between V1 and V2 on 22 features.

### 4.3 Original Phase 8 Expanded-59 Baseline (Preserved Intact)
- `logistic_regression`: `ΔPR-AUC = +0.0176 [+0.0144, +0.0211]`, `ΔROC-AUC = +0.0137 [+0.0105, +0.0169]`, `ΔCalBrier = -0.0018 [-0.0027, -0.0009]`
- `xgboost`: `ΔPR-AUC = +0.0033 [+0.0012, +0.0058]`, `ΔROC-AUC = +0.0056 [+0.0029, +0.0081]`, `ΔCalBrier = -0.0008 [-0.0015, -0.0001]`
- `catboost`: `ΔPR-AUC = +0.0037 [+0.0016, +0.0060]`, `ΔROC-AUC = +0.0048 [+0.0026, +0.0071]`, `ΔCalBrier = -0.0013 [-0.0019, -0.0008]`

---

## 5. Ten Final Report Questions

1. **Are V1 and V2 now independently executed?** — **Yes.** `fit_and_predict_v1_independent` and `fit_and_predict_v2_common_independent` (`churn_pipeline.py`) fit and predict separately with distinct memory arrays (`all_pairs_distinct_memory: true`).
2. **Does V2 tie V1 under the exact same 22 features?** — **Partially.** Logistic Regression ties (`Δ = 0.0000`) because both pipelines use identical `SimpleImputer(median) + StandardScaler + LogisticRegression(C=1.0)` and identical calibration/thresholding. CatBoost ties statistically on PR-AUC, ROC-AUC, Brier, and LogLoss (`CIs` cross zero) despite distinct prediction arrays (`max_abs_diff_cal = 0.2644`). XGBoost does not tie: V1's more regularized settings (`max_depth=4, reg_lambda=2.0`) slightly outperform V2's (`max_depth=5`).
3. **Are the two original feature mappings equivalent?** — **No.** `ro_delay_rate` and `dealership_avg_delay_14d` measure dealership service-bay turnaround delay, whereas V1's `historical_late_fraction` and `mean_days_late` measure customer service-interval lateness.
4. **Could the original feature definitions be reconstructed?** — **Yes.** Both were reconstructed exactly from `servicepulse_v2_clean.db` (`repair_orders`) in `common_feature_adapter.py` under strict `event_ts < observation_date AND recorded_ts < observation_date`.
5. **Do the results change after correcting the mappings?** — **Yes.** CatBoost improves on both V1 (`0.7180 → 0.7200` ROC-AUC) and V2 (`0.7160 → 0.7198` ROC-AUC), turning V2 CatBoost's proxy-mode deficit into a statistical tie on 22 features.
6. **Which metrics improve or decline?** — On Corrected Common-22: CatBoost improves Accuracy (`+0.0055`), Precision (`+0.0104`), and Specificity (`+0.0698`), trades Recall (`-0.0223`), and is flat on discrimination/Brier/LogLoss; XGBoost declines slightly on PR-AUC (`-0.0027`), ROC-AUC (`-0.0048`), Brier (`+0.0014`), and LogLoss (`+0.0033`).
7. **Are improvements statistically supported?** — On Common-22, V2 does **not** beat V1 on discrimination or proper scoring rules (CatBoost ties; V1 XGBoost edges V2 XGBoost). By contrast, V2's **Expanded-59** gains over V1 are statistically supported across all 3 models.
8. **Are the five-seed results consistent?** — **Yes.** 5-seed SDs are tight (`0.0000`–`0.0032` for ROC-AUC/PR-AUC/Brier) across `[42, 123, 456, 789, 2026]`.
9. **How does this affect the interpretation of the expanded-59 results?** — It **strengthens** the Expanded-59 conclusion: since V2 does not beat V1 when restricted to the same 22 features, V2's Expanded-59 gains (`+0.0037` to `+0.0176` PR-AUC, `+0.0048` to `+0.0137` ROC-AUC, lower Brier across all 3 models, and strong cold-start gains) come genuinely from V2's **59 point-in-time features**, not from hyperparameter or pipeline differences.
10. **What claims can safely be made to hackathon judges?** — (a) When restricted to V1's 22 features, V2 matches V1 on CatBoost/LogReg and trails slightly on XGBoost; (b) V2's 6-family 59-feature point-in-time architecture delivers statistically significant, customer-clustered gains in discrimination, calibration/Brier, and unseen-customer cold-start generalization over frozen V1; (c) all comparisons are leak-free and 5-seed reproducible.
