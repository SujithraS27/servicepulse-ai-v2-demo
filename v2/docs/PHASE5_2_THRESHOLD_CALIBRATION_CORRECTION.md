# ServicePulse AI V2 — Phase 5.2 Threshold–Calibration Consistency Correction

**Verdict**: **PASS** — Threshold selection and threshold-dependent evaluation now use a strictly consistent probability pipeline (`calibrated validation -> frozen calibrated threshold -> calibrated test`, and separately `raw validation -> frozen raw threshold -> raw test`). All **30 V2 tests pass in 77.67s**.

---

## 1. Original Issue Identified in Phase 5.1
The Phase 5.1 Independent Audit found that `train_five_churn_models` selected `threshold_val_f1` using **raw** validation probabilities (`p_va_raw`), while `run_phase5.py` evaluated `f1_val_f1` and test confusion matrices on **calibrated** test probabilities (`p_c`). For `seed = 42` LightGBM (`isotonic`), `thr = 0.37` (raw scale) fell below all isotonic-calibrated test probabilities, producing `TN = 0, FP = 2,615`.

---

## 2. Original vs. Corrected Probability & Threshold Flow

- **Original Flow**: `fit(train)` → `fit_calibrator(calibration)` → `thr_val_f1 = argmax_F1(y_va, p_va_raw)` → evaluate `(y_te, p_te_cal, thr_val_f1)`.
- **Corrected Flow**:
  1. Fit base model + training-only preprocessor on `train`.
  2. Select and fit best calibrator (`raw` / `sigmoid` / `isotonic`) via 5-fold CV on `calibration`.
  3. Generate **calibrated** validation probabilities `p_va_cal = wrapper.predict_calibrated_proba(X_va)`.
  4. Select `thr_val_f1 = select_val_f1_threshold(y_va, p_va_cal)` and freeze it (while separately recording `thr_val_f1_raw = select_val_f1_threshold(y_va, p_va_raw)`).
  5. Evaluate calibrated test probabilities `(y_te, p_te_cal)` at `thr_val_f1` (and raw test probabilities at `thr_val_f1_raw`).

---

## 3. Exact Files & Functions Modified
- [v2/models/churn_pipeline.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/models/churn_pipeline.py): Added `threshold_val_f1_raw` to `CalibratedWrapper`; updated `train_five_churn_models` to compute `p_va_cal` and select `threshold_val_f1` on `p_va_cal`.
- [v2/evaluation/run_phase5.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/evaluation/run_phase5.py): Separately records `thr_val_f1_raw`, `raw_f1_val_f1`, and `thr_val_f1` (calibrated) + `f1_val_f1` (calibrated).
- [v2/tests/test_v2_phase5.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/tests/test_v2_phase5.py): Added `test_phase5_2_calibrated_threshold_consistency`.

---

## 4. Before-vs-After Results Across All 5 Models & 5 Seeds (`n = 8,657`)

**Unchanged Metrics** (`pr_auc`, `roc_auc`, `raw_brier`, `cal_brier`, `cal_log_loss`, `cal_ece`, `best_calibrator`): **100% identical** before vs. after across all 25 `(seed, model)` runs.

| Seed | Model | Calibrator | `thr_pre` → `thr_post` | `TN_pre` → `TN_post` | `FP_pre` → `FP_post` | `F1_pre` → `F1_post` | `PR-AUC` (unchanged) |
|---:|---|---|---:|---:|---:|---:|---:|
| 42 | `logistic_regression` | `sigmoid` | `0.38 → 0.36` | `353 → 266` | `2262 → 2349` | `0.8192 → 0.8222` | 0.8378 |
| 42 | `random_forest` | `sigmoid` | `0.37 → 0.35` | `38 → 17` | `2577 → 2598` | `0.8220 → 0.8224` | 0.8501 |
| 42 | `xgboost` | `sigmoid` | `0.42 → 0.44` | `392 → 538` | `2223 → 2077` | `0.8156 → 0.8157` | 0.8487 |
| 42 | `lightgbm` | `isotonic` | `0.37 → 0.38` | **`0 → 278`** | **`2615 → 2337`** | `0.8221 → 0.8208` | 0.8341 |
| 42 | `catboost` | `sigmoid` | `0.42 → 0.42` | `461 → 461` | `2154 → 2154` | `0.8195 → 0.8195` | 0.8480 |
| 123 | `logistic_regression` | `sigmoid` | `0.38 → 0.36` | `353 → 266` | `2262 → 2349` | `0.8192 → 0.8222` | 0.8378 |
| 123 | `random_forest` | `sigmoid` | `0.38 → 0.38` | `85 → 85` | `2530 → 2530` | `0.8220 → 0.8220` | 0.8498 |
| 123 | `xgboost` | `isotonic` | `0.35 → 0.15` | `251 → 2` | `2364 → 2613` | `0.8188 → 0.8221` | 0.8367 |
| 123 | `lightgbm` | `isotonic` | `0.37 → 0.26` | `12 → 8` | `2603 → 2607` | `0.8220 → 0.8220` | 0.8316 |
| 123 | `catboost` | `isotonic` | `0.33 → 0.15` | `0 → 0` | `2615 → 2615` | `0.8221 → 0.8221` | 0.8402 |
| 456 | `logistic_regression` | `sigmoid` | `0.38 → 0.36` | `353 → 266` | `2262 → 2349` | `0.8192 → 0.8222` | 0.8378 |
| 456 | `random_forest` | `sigmoid` | `0.38 → 0.37` | `48 → 26` | `2567 → 2589` | `0.8220 → 0.8221` | 0.8496 |
| 456 | `xgboost` | `sigmoid` | `0.36 → 0.34` | `104 → 49` | `2511 → 2566` | `0.8226 → 0.8224` | 0.8486 |
| 456 | `lightgbm` | `sigmoid` | `0.37 → 0.38` | `62 → 92` | `2553 → 2523` | `0.8216 → 0.8211` | 0.8459 |
| 456 | `catboost` | `sigmoid` | `0.15 → 0.15` | `0 → 0` | `2615 → 2615` | `0.8221 → 0.8221` | 0.8460 |
| 789 | `logistic_regression` | `sigmoid` | `0.38 → 0.36` | `353 → 266` | `2262 → 2349` | `0.8192 → 0.8222` | 0.8378 |
| 789 | `random_forest` | `isotonic` | `0.41 → 0.15` | `313 → 1` | `2302 → 2614` | `0.8211 → 0.8222` | 0.8391 |
| 789 | `xgboost` | `sigmoid` | `0.34 → 0.36` | `40 → 91` | `2575 → 2524` | `0.8219 → 0.8230` | 0.8458 |
| 789 | `lightgbm` | `sigmoid` | `0.37 → 0.38` | `85 → 118` | `2530 → 2497` | `0.8216 → 0.8218` | 0.8440 |
| 789 | `catboost` | `isotonic` | `0.33 → 0.31` | `20 → 19` | `2595 → 2596` | `0.8223 → 0.8223` | 0.8397 |
| 2026 | `logistic_regression` | `raw` | `0.38 → 0.38` | `230 → 230` | `2385 → 2385` | `0.8216 → 0.8216` | 0.8378 |
| 2026 | `random_forest` | `sigmoid` | `0.35 → 0.44` | `7 → 517` | `2608 → 2098` | `0.8222 → 0.8199` | 0.8503 |
| 2026 | `xgboost` | `isotonic` | `0.35 → 0.29` | `191 → 36` | `2424 → 2579` | `0.8213 → 0.8216` | 0.8376 |
| 2026 | `lightgbm` | `sigmoid` | `0.35 → 0.36` | `56 → 78` | `2559 → 2537` | `0.8222 → 0.8222` | 0.8428 |
| 2026 | `catboost` | `isotonic` | `0.38 → 0.15` | `7 → 4` | `2608 → 2611` | `0.8222 → 0.8221` | 0.8371 |

### Explanation of LightGBM Isotonic Result & Remaining Limitation
On `seed = 42` LightGBM (`isotonic`), aligning threshold selection to isotonic-calibrated validation probabilities shifted `thr_val_f1` from `0.37` to `0.38`, resolving the `TN = 0` artifact (`TN = 0 → 278`). On `seed = 123`/`456` CatBoost (`thr = 0.15`), `TN = 0` persists naturally because under `66.7%` validation prevalence (and `69.8%` test prevalence), unconstrained F1 maximization genuinely favors high-recall / all-positive predictions (`F1 = 0.8221`). This does not affect ranking, calibration, or Phase 7 net-value policy decisions (which use calibrated continuous probabilities).

---

## 5. Regression Tests & Integrity Verification
- **Regression Test Added**: `test_phase5_2_calibrated_threshold_consistency` in [v2/tests/test_v2_phase5.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/tests/test_v2_phase5.py) — **PASSED**.
- **Full V2 Test Suite**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **30 passed in 77.67s** (0 failures, 0 skipped).
- **Preservation**: Phase 2 `target_windows` SHA-256 (`b6793e...`), Raw DB SHA-256 (`65CDB8...`), `ground_truth_v2.csv.gz`, `features_v2.csv.gz`, and V1 files remain untouched.
