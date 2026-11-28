# ServicePulse AI V2 — Phase 6 Comprehensive Evaluation, Ablation & Subgroup Analysis

**Evaluation Artifacts**: `v2/artifacts/phase6/phase6_summary.json`, `ablation_per_seed.csv`, `subgroup_analysis.csv`, `cold_start_per_seed.csv`, `threshold_sensitivity_val.csv`, `v1_v2_common_22_paired.csv`  
**Visualizations**: `v2/artifacts/phase6/plots/` (`01_accuracy_vs_baselines.png` through `10_v1_vs_v2_paired.png`)  
**Runtime**: `208.61s` | **Tests**: `31 passed in 47.40s`  

---

## 1. Executive Summary
- **Ranking & Calibration**: All 5 models beat the no-skill PR-AUC baseline (`0.6979`) by `+0.140` to `+0.150` (`Random Forest` `0.8478 ± 0.0048`, `XGBoost` `0.8435 ± 0.0059`, `CatBoost` `0.8422 ± 0.0046`), with `Random Forest` and `CatBoost` leading on `ROC-AUC` (`0.7230`, `0.7211`) and `Calibrated Brier` (`0.1841`, `0.1843`).
- **Why Accuracy Looks Modest**: At `69.79%` test skip prevalence, an always-positive classifier achieves `69.79%` accuracy and `F1 = 0.8221`. At the Phase 5.2 calibrated `Val-F1` threshold, model accuracy (`~70.1–70.7%`) only slightly exceeds majority-class accuracy because F1-maximization under high positive prevalence trades specificity for high recall (`>94%`). Real value comes from **probability ranking & calibration** (`+0.22` ROC-AUC over random, `-0.026` Brier vs. prevalence), not raw accuracy.
- **Why ROC-AUC is ~0.71–0.72**: Even the **Latent-Type Oracle** (using exact unobserved customer propensities) reaches only `ROC-AUC = 0.7604` due to inherent behavioral stochasticity; deployable V2 models capture **~86%** of the oracle's achievable discrimination lift above `0.50`.
- **Feature Ablation**: `vehicle_behaviour` is the single largest contributor (`-0.0555` ROC-AUC, `-0.0263` PR-AUC when dropped), followed by `engagement` (`-0.0050` PR-AUC, `-0.0020` ROC-AUC).

---

## 2. Baseline Comparisons & Five-Model Performance (`5-Seed Mean ± Std`, `n = 8,657`)

- **Majority-class (always-skip) baseline**: `Accuracy = 0.6979`, `F1 = 0.8221`, `PR-AUC = 0.6979`, `ROC-AUC = 0.5000`
- **Minority-class (always-return) baseline**: `Accuracy = 0.3021`, `F1 = 0.0000`
- **Simple rule-based (`warranty_active == 0 OR days_since_last_service > 240`)**: `Accuracy = 0.7224`

| Model | PR-AUC | ROC-AUC | Cal Brier | Cal LogLoss | Cal ECE | Acc (@Val-F1) | F1 (@Val-F1) | F1 (@0.50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.8378 ± 0.0000 | 0.7091 ± 0.0000 | 0.1878 ± 0.0001 | 0.5571 ± 0.0001 | 0.0328 ± 0.0017 | 0.7070 ± 0.0009 | 0.8221 ± 0.0003 | 0.8072 ± 0.0003 |
| `random_forest` | **0.8478 ± 0.0048** | **0.7230 ± 0.0011** | **0.1841 ± 0.0002** | **0.5478 ± 0.0003** | 0.0253 ± 0.0048 | 0.7020 ± 0.0063 | 0.8217 ± 0.0010 | **0.8122 ± 0.0027** |
| `xgboost` | 0.8435 ± 0.0059 | 0.7173 ± 0.0014 | 0.1857 ± 0.0004 | 0.5530 ± 0.0034 | 0.0225 ± 0.0052 | 0.7014 ± 0.0041 | 0.8210 ± 0.0030 | 0.8101 ± 0.0021 |
| `lightgbm` | 0.8397 ± 0.0064 | 0.7139 ± 0.0018 | 0.1860 ± 0.0003 | 0.5524 ± 0.0007 | **0.0201 ± 0.0036** | — | — | 0.8094 ± 0.0022 |
| `catboost` | 0.8422 ± 0.0046 | 0.7211 ± 0.0018 | 0.1843 ± 0.0004 | 0.5485 ± 0.0017 | 0.0229 ± 0.0062 | — | — | 0.8099 ± 0.0025 |

*(See `v2/artifacts/metrics/phase5_per_seed.csv` for all 25 per-seed rows.)*

---

## 3. Moderate ROC-AUC Investigation & Error Analysis (`seed = 42`, CatBoost)

- **Probability Separation**: Mean predicted `P(skip)` is `0.7215 ± 0.1503` for true skips vs. `0.5915 ± 0.1671` for returning customers (`+0.1300` mean separation). Overlapping distributions occur because in-warranty customers and customers without prior RO history exhibit substantial unobserved behavioral variance.
- **Error Profile (`thr = 0.42`, `TP=5,690`, `TN=461`, `FP=2,154`, `FN=352`)**:
  - **True Negatives (`461`) & False Negatives (`352`)**: `100.0%` are `warranty_active == 1`, `0.0%` have missing RO history, mean `vehicle_age ~ 1.95` yrs, mean `service_freq_12m ~ 1.85`. Thus **FNs are almost exclusively in-warranty loyal-looking vehicles** that nonetheless skipped.
  - **False Positives (`2,154`)**: `42.66%` warranty active, `8.77%` missing RO history, mean `vehicle_age = 4.22` yrs (`FP` = older/out-of-warranty vehicles that unexpectedly returned).
- **Business Trade-off**: **False negatives** (`352`) represent missed win-back opportunities; **False positives** (`2,154`) trigger unnecessary retention offers. Because `F1` thresholding produces `FPR = 82.4%`, **net-value-aware targeting in Phase 7** (rather than F1 thresholds) is essential.

---

## 4. Threshold Sensitivity (Validation Split Only, `seed = 42` CatBoost)

| Threshold | Precision | Recall | Specificity | F1 | FPR | FNR | Accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.6673 | 1.0000 | 0.0000 | 0.8004 | 1.0000 | 0.0000 | 0.6673 |
| 0.42 *(Val-F1)* | 0.6869 | 0.9648 | 0.1181 | **0.8025** | 0.8819 | 0.0352 | 0.6831 |
| 0.50 | 0.7452 | 0.8402 | 0.4239 | 0.7899 | 0.5761 | 0.1598 | **0.7017** |
| 0.60 | 0.7931 | 0.6640 | 0.6525 | 0.7228 | 0.3475 | 0.3360 | 0.6602 |
| 0.70 | 0.8229 | 0.5170 | 0.7768 | 0.6350 | 0.2232 | 0.4830 | 0.6034 |

---

## 5. Six-Family Feature Ablation (5 Seeds, CatBoost)

| Configuration | Predictors | PR-AUC (`mean ± std`) | Δ PR-AUC | ROC-AUC (`mean ± std`) | Δ ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| `full_59` | 59 | 0.8482 ± 0.0020 | 0.0000 | 0.7220 ± 0.0019 | 0.0000 | 0.1872 |
| `drop_vehicle_behaviour` | 47 | 0.8220 ± 0.0014 | **-0.0263** | 0.6665 ± 0.0027 | **-0.0555** | 0.2024 |
| `drop_engagement` | 50 | 0.8432 ± 0.0015 | **-0.0050** | 0.7200 ± 0.0007 | **-0.0020** | 0.1885 |
| `drop_financial_behaviour` | 46 | 0.8476 ± 0.0010 | -0.0006 | 0.7216 ± 0.0025 | -0.0004 | 0.1866 |
| `drop_service_experience` | 53 | 0.8478 ± 0.0017 | -0.0004 | 0.7221 ± 0.0009 | +0.0001 | 0.1871 |
| `drop_customer_behaviour` | 50 | 0.8497 ± 0.0008 | +0.0015 | 0.7227 ± 0.0004 | +0.0007 | 0.1869 |
| `drop_dealership_temporal_context` | 49 | 0.8488 ± 0.0006 | +0.0006 | 0.7233 ± 0.0008 | +0.0013 | 0.1869 |

---

## 6. Subgroup Analysis (`seed = 42` CatBoost Test)

- **Dealerships (`1..5`, `n = 1,702–1,757`)**: `ROC-AUC` spans `0.7093` (Dealership 4, `FNR = 8.32%`) to `0.7331` (Dealership 1).
- **Test Months**: `2025-02`..`2025-06` (`n = 1,643–1,800`) achieve `ROC-AUC = 0.6893–0.7405`; `2025-07` (`n = 54`, cutoff day `2025-07-01`) has insufficient sample size (`ECE = 0.1363`).
- **Warranty Status**: Out-of-warranty (`warranty_active=0`, `n = 5,975`, `79.3%` skip) has `PR-AUC = 0.8745`, `ROC-AUC = 0.6559`; in-warranty (`warranty_active=1`, `n = 2,682`, `48.6%` skip) has `ROC-AUC = 0.5819`, `FNR = 27.04%` — the **hardest subgroup to discriminate**.
- **History Length**: `no_prior_ro` (`n = 1,697`, `88.9%` skip) has `ROC-AUC = 0.6422`, `FPR = 100.0%`; `has_prior_ro` (`n = 6,960`) has `ROC-AUC = 0.6837`, `ECE = 0.0132`.
- **Latent Risk Terciles (Eval-Only)**: `low_risk` (`n = 2,886`, `46.7%` skip, `FNR = 25.3%`), `mid_risk` (`72.3%` skip), `high_risk` (`90.3%` skip, `Brier = 0.0950`).

---

## 7. Cold-Start Generalization (`5-Seed`, `0%` Customer Overlap, `n = 9,502`)

- `catboost`: `ROC-AUC = 0.7094 ± 0.0009`, `PR-AUC = 0.8116 ± 0.0009`, `Brier = 0.1990 ± 0.0002`, `ECE = 0.0146 ± 0.0018`
- `xgboost`: `ROC-AUC = 0.7088 ± 0.0005`, `PR-AUC = 0.8121 ± 0.0005`, `Brier = 0.1992 ± 0.0001`
- `lightgbm`: `ROC-AUC = 0.7073 ± 0.0004`, `PR-AUC = 0.8118 ± 0.0012`, `Brier = 0.1996 ± 0.0001`
- Compared to longitudinal (`ROC-AUC ~ 0.721–0.723`, `prevalence 69.8%`), cold-start (`prevalence 65.4%`) drops only **`~0.012` ROC-AUC**, demonstrating strong generalization to unseen customers.

---

## 8. Paired V1 vs. V2 Comparison (5 Seeds + 95% Customer-Clustered CIs)

- **Common-Feature (22 vs. 22, CatBoost)**: `V1 PR-AUC = 0.8438` vs. `V2 Common PR-AUC = 0.8438` (`Δ = 0.0000`), `ROC-AUC = 0.7163` vs. `0.7163` (`Δ = 0.0000`).
- **Expanded-Feature (59 vs. 22, `seed = 42` 95% Customer-Clustered Paired CI)**:
  - `logistic_regression`: `ΔPR-AUC = +0.0146 [+0.0077, +0.0227]`, `ΔROC-AUC = +0.0124 [+0.0052, +0.0198]`, `ΔBrier = -0.0036 [-0.0053, -0.0020]`
  - `xgboost`: `ΔPR-AUC = +0.0056 [+0.0008, +0.0102]`, `ΔROC-AUC = +0.0073 [+0.0018, +0.0131]`, `ΔBrier = -0.0039 [-0.0052, -0.0025]`
  - `catboost`: `ΔPR-AUC = +0.0023 [-0.0016, +0.0062]`, `ΔROC-AUC = +0.0055 [+0.0004, +0.0102]`, `ΔBrier = -0.0039 [-0.0052, -0.0027]`

---

## 9. Limitations, Plots & Verification
- **Limitations**: Synthetic DGP; `2025-07` has `n = 54` windows; `F1` threshold is suboptimal for business intervention costs (Phase 7 will use net-value policy rules).
- **10 Plots**: Saved in `v2/artifacts/phase6/plots/` (`01_accuracy_vs_baselines.png` .. `10_v1_vs_v2_paired.png`).
- **Pytest**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **31 passed in 47.40s** (0 failures, 0 skipped).
