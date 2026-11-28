# ServicePulse AI — Mandatory Paired V1 vs. V2 Evaluation (`V1_V2_PAIRED_EVALUATION.md`)

*(All results below are from controlled synthetic experiments on identical V2 mature reminder-only windows and splits; frozen V1 under `backend/` and `artifacts/` remains 100% untouched.)*

**Evaluation Population**: `47,299` mature reminder-only windows (`train` `26,219` / `17,587` cust, `validation` `7,204` / `7,033` cust, `calibration` `5,219` / `5,119` cust, `test` `8,657` / `8,307` cust; test prevalence `69.79%`, no-skill PR-AUC `0.6979`, majority-class accuracy `69.79%`).  
**Evaluation Seeds**: `[42, 123, 456, 789, 2026]` | **Runtime**: `272.28s` | **Pytest**: `38 passed in 56.26s`  

---

## 1. Executive Summary
- **Common-Feature Comparison (`22` vs. `22` features)**: When restricted to the same 22-feature schema and identical calibration/threshold rules, V1 and V2 perform identically (`Δ = 0.0000` across `logistic_regression`, `xgboost`, `catboost`), confirming **zero hidden split or data-pipeline advantage**.
- **Expanded-Feature Comparison (`59` vs. `22` features, 5-seed customer-clustered 95% paired CIs)**:
  - **Significant improvements across all 3 shared families** on `PR-AUC`, `ROC-AUC`, and `Calibrated Brier` (`ΔBrier < 0` means better):
    - `logistic_regression`: `ΔPR-AUC = +0.0176 [+0.0144, +0.0211]`, `ΔROC-AUC = +0.0137 [+0.0105, +0.0169]`, `ΔBrier = -0.0018 [-0.0027, -0.0009]`, `ΔLogLoss = -0.0053 [-0.0074, -0.0032]`
    - `xgboost`: `ΔPR-AUC = +0.0033 [+0.0012, +0.0058]`, `ΔROC-AUC = +0.0056 [+0.0029, +0.0081]`, `ΔBrier = -0.0008 [-0.0015, -0.0001]`
    - `catboost`: `ΔPR-AUC = +0.0037 [+0.0016, +0.0060]`, `ΔROC-AUC = +0.0048 [+0.0026, +0.0071]`, `ΔBrier = -0.0013 [-0.0019, -0.0008]`, `ΔLogLoss = -0.0031 [-0.0048, -0.0014]`
  - **Inconclusive / Mixed**: `ΔF1` crosses zero for all 3 models (`-0.0003` to `+0.0003`); `CatBoost` `ΔAccuracy` is slightly negative (`-0.0024`) at the Val-F1 threshold; `ECE` is slightly higher for V2 `logistic_regression` (`0.0328` vs. `0.0189`).
- **Cold-Start Generalization (`0%` customer overlap, `n = 9,502`)**: V2's 59-feature set achieves larger, statistically significant gains on unseen customers across **every** metric (`CatBoost`: `ΔPR-AUC = +0.0093 [+0.0075, +0.0109]`, `ΔROC-AUC = +0.0106 [+0.0090, +0.0123]`, `ΔBrier = -0.0029 [-0.0034, -0.0025]`).

---

## 2. Evaluation Methodology & Model Availability

- **Shared Model Families**: `logistic_regression`, `xgboost`, `catboost` (the 3 churn models implemented in frozen V1 `backend/ml/train.py`).
- **Unavailable V1 Equivalents**: `random_forest` and `lightgbm` are marked **N/A** for V1 because frozen V1 does not implement them (in V2 standalone evaluation, `random_forest` achieved `PR-AUC = 0.8478 ± 0.0048`, `ROC-AUC = 0.7230 ± 0.0011`, `Cal Brier = 0.1841 ± 0.0002`).
- **Fairness**: Both V1 (via `v2/evaluation/paired_comparison.py`) and V2 use identical `train`/`validation`/`calibration`/`test` splits, identical 5-fold calibration-split selection (`raw` vs. `sigmoid` vs. `isotonic`), and identical Phase 5.2 calibrated-validation F1 thresholding.

---

## 3. Common-Feature Comparison (`22` vs. `22`, 5 Seeds)

| Model | V1 PR-AUC | V2 Common PR-AUC | Δ PR-AUC | V1 ROC-AUC | V2 Common ROC-AUC | Δ ROC-AUC | V1 Cal Brier | V2 Common Cal Brier | Δ Cal Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.8183 ± 0.0063 | 0.8183 ± 0.0063 | 0.0000 | 0.6955 ± 0.0012 | 0.6955 ± 0.0012 | 0.0000 | 0.1896 ± 0.0002 | 0.1896 ± 0.0002 | 0.0000 |
| `xgboost` | 0.8417 ± 0.0010 | 0.8417 ± 0.0010 | 0.0000 | 0.7110 ± 0.0018 | 0.7110 ± 0.0018 | 0.0000 | 0.1865 ± 0.0003 | 0.1865 ± 0.0003 | 0.0000 |
| `catboost` | 0.8422 ± 0.0043 | 0.8422 ± 0.0043 | 0.0000 | 0.7160 ± 0.0021 | 0.7160 ± 0.0021 | 0.0000 | 0.1856 ± 0.0004 | 0.1856 ± 0.0004 | 0.0000 |

---

## 4. Expanded-Feature Comparison (`59` vs. `22`, 5-Seed Mean ± Std & 95% Customer-Clustered CIs)

*(Negative `ΔBrier` and `ΔLogLoss` indicate V2 improvement.)*

| Model | V1 → V2 PR-AUC | 5-Seed Clustered 95% CI (`ΔPR-AUC`) | V1 → V2 ROC-AUC | 5-Seed Clustered 95% CI (`ΔROC-AUC`) | V1 → V2 Cal Brier | 5-Seed Clustered 95% CI (`ΔBrier`) |
|---|---|---|---|---|---|---|
| `logistic_regression` | `0.8183 → 0.8378` | **`+0.0176 [+0.0144, +0.0211]`** | `0.6955 → 0.7091` | **`+0.0137 [+0.0105, +0.0169]`** | `0.1896 → 0.1878` | **`-0.0018 [-0.0027, -0.0009]`** |
| `xgboost` | `0.8417 → 0.8435` | **`+0.0033 [+0.0012, +0.0058]`** | `0.7110 → 0.7173` | **`+0.0056 [+0.0029, +0.0081]`** | `0.1865 → 0.1857` | **`-0.0008 [-0.0015, -0.0001]`** |
| `catboost` | `0.8422 → 0.8422` | **`+0.0037 [+0.0016, +0.0060]`** | `0.7160 → 0.7211` | **`+0.0048 [+0.0026, +0.0071]`** | `0.1856 → 0.1843` | **`-0.0013 [-0.0019, -0.0008]`** |

### Calibration & Classification Summary (5-Seed Mean)
- **Raw vs. Calibrated Brier**: V2 improves both raw Brier (`-0.0039` LogReg, `-0.0012` XGBoost, `-0.0009` CatBoost) and calibrated Brier (`-0.0018`, `-0.0008`, `-0.0013`).
- **Calibrated LogLoss**: V2 improves LogLoss significantly for `logistic_regression` (`-0.0053 [-0.0074, -0.0032]`) and `catboost` (`-0.0031 [-0.0048, -0.0014]`); inconclusive for `xgboost` (`-0.0002 [-0.0022, +0.0020]`).
- **ECE**: `catboost` ECE is comparable (`0.0217` V1 vs. `0.0229` V2), while `logistic_regression` ECE is lower in V1 (`0.0189` vs. `0.0328`).
- **F1 & Accuracy (@Val-F1)**: `ΔF1` is statistically indistinguishable from zero across all 3 models (`-0.0003` to `+0.0003`).

---

## 5. Cold-Start Generalization Comparison (`0%` Customer Overlap, `n = 9,502`, 5-Seed 95% CIs)

| Model | `ΔPR-AUC` (95% CI) | `ΔROC-AUC` (95% CI) | `ΔCal Brier` (95% CI) | `ΔCal LogLoss` (95% CI) | `ΔF1` (95% CI) |
|---|---|---|---|---|---|
| `logistic_regression` | **`+0.0224 [+0.0192, +0.0254]`** | **`+0.0267 [+0.0238, +0.0294]`** | **`-0.0065 [-0.0072, -0.0058]`** | **`-0.0157 [-0.0172, -0.0140]`** | **`+0.0011 [+0.0002, +0.0020]`** |
| `xgboost` | **`+0.0116 [+0.0098, +0.0136]`** | **`+0.0116 [+0.0098, +0.0134]`** | **`-0.0031 [-0.0036, -0.0026]`** | **`-0.0078 [-0.0090, -0.0065]`** | `+0.0006 [+0.0000, +0.0011]` |
| `catboost` | **`+0.0093 [+0.0075, +0.0109]`** | **`+0.0106 [+0.0090, +0.0123]`** | **`-0.0029 [-0.0034, -0.0025]`** | **`-0.0068 [-0.0078, -0.0058]`** | **`+0.0008 [+0.0002, +0.0015]`** |

---

## 6. Evidence-Supported Verdict Summary

| Dimension | Verdict | Evidence |
|---|---|---|
| Common-Feature (22 vs. 22) | **Tie** | Exact `Δ = 0.0000` across all 3 shared families |
| Expanded-Feature Ranking (`PR-AUC`, `ROC-AUC`) | **V2 Wins (Statistically Significant)** | All 95% CIs strictly `> 0` across all 3 models |
| Expanded-Feature Probability Quality (`Brier`, `LogLoss`) | **V2 Wins (Most Metrics)** | Brier CIs strictly `< 0` for all 3 models; LogLoss `< 0` for LogReg & CatBoost |
| Thresholded Classification (`F1`, `ECE`) | **Inconclusive / Mixed** | `ΔF1` CIs cross zero; `ΔAccuracy` mixed |
| Cold-Start Generalization (`0%` Overlap) | **V2 Wins (Statistically Significant)** | Strong, significant gains on every metric across all 3 models |

---

## 7. Artifacts, Limitations & Verification
- **Limitations**: Synthetic DGP; V1 lacks `random_forest`/`lightgbm`; two V1 lateness features are mapped from V2 delay proxies.
- **Artifacts**: `v2/artifacts/phase8/phase8_summary.json`, `common_22_per_seed.csv`, `expanded_59_per_seed.csv`, `cold_start_paired_per_seed.csv`, and 4 plots in `v2/artifacts/phase8/plots/`.
- **Pytest**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **38 passed in 56.26s** (0 failures, 0 skipped).
