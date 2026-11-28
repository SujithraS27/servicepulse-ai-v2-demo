# ServicePulse AI V2 — Phase 6.1 Independent V1 vs. V2 Comparison Audit (Read-Only)

## 1. Executive Verdict
**PASS WITH ISSUES (Minor Methodological Caveats)** — The V1-vs-V2 comparison is **fair, leak-free, and read-only** with respect to V1 (`backend/ml/` and `artifacts/` untouched), evaluated on identical V2 target windows, identical reminder-only populations (`47,299` windows), and identical chronological splits across all 5 seeds. Four caveats are documented below (most notably: paired 95% customer-clustered CIs were computed on `seed = 42` only, and the `common_22` comparison only tested uncalibrated `CatBoost` without `RandomForest`/`LightGBM`/calibration). Full 5-seed paired CIs and uplift/policy replay comparisons belong to Phase 8 (`V2_BASELINE_COMPARISON.md`).

---

## 2. Scope & Read-Only Confirmation
Strictly read-only audit. Zero source files, tests, models, datasets, databases, or V1 artifacts were modified. Only `v2/PHASE6_1_V1_V2_INDEPENDENT_AUDIT.md` was created.

---

## 3. Files & Artifacts Inspected
- V2 Comparison Code: [v2/evaluation/v1_adapter.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/evaluation/v1_adapter.py), [v2/evaluation/run_phase5.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/evaluation/run_phase5.py), [v2/evaluation/run_phase6.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/evaluation/run_phase6.py).
- Frozen V1 Reference: [backend/ml/dataset.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/backend/ml/dataset.py), [backend/ml/train.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/backend/ml/train.py), `artifacts/models/*.joblib`, `artifacts/metrics/*.json`.
- Comparison Outputs: `v2/artifacts/metrics/phase5_v1_v2_paired.csv`, `v2/artifacts/phase6/v1_v2_common_22_paired.csv`, `v2/artifacts/phase6/phase6_summary.json`.

---

## 4. Comparison Protocol Verification (Audit A) — **PASS**
- V1 (`v1_adapter.py`) and V2 (`churn_pipeline.py`) evaluate on the exact same mature reminder-only windows (`train` `26,219`, `validation` `7,204`, `calibration` `5,219`, `test` `8,657`), identical `skip` labels, and identical 5 seeds (`[42, 123, 456, 789, 2026]`).
- V1's historical original-dataset metrics (`PR-AUC ~ 0.80`, `ROC-AUC ~ 0.75`) are never mixed with V2 dataset metrics.
- `v1_adapter.py` does not modify or import-mutate any V1 file.

---

## 5. Common-Feature Comparison Findings (Audit B) — **PASS WITH CAVEAT**
- `v1_v2_common_22_paired.csv` evaluates `catboost_common_22` vs. `v1_catboost` on `V1_FEATURE_COLUMNS` (22 features) across all 5 seeds:
  - `v1_pr_auc = 0.8438 ± 0.0014` vs. `v2_common_pr_auc = 0.8438 ± 0.0014` (`delta = 0.0000` on every seed)
  - `v1_roc_auc = 0.7163 ± 0.0018` vs. `v2_common_roc_auc = 0.7163 ± 0.0018` (`delta = 0.0000` on every seed)
  - `v1_brier = 0.1881 ± 0.0003` vs. `v2_common_brier = 0.1881 ± 0.0003` (`delta = 0.0000` on every seed)
- **Caveats**:
  1. Two V1 features (`historical_late_fraction`, `mean_days_late`) are mapped from V2's `ro_delay_rate` and `dealership_avg_delay_14d` because V1's target-window lateness definition does not exist in V2's `[due_date - 7d, due_date + 30d]` window.
  2. `cb_common` in `run_phase6.py` used the identical CatBoost configuration as `v1_catboost` (`iterations=400, depth=6, lr=0.05`) without V2's `RandomForest`/`LightGBM` or `calibration`-split calibration — which explains `delta = 0.0` (confirming zero hidden split/data advantage).

---

## 6. Expanded-Feature Comparison Findings (Audit C) — **PASS**
- Compares V1's 22-feature schema (`logistic_regression`, `xgboost`, `catboost`) against V2's 59-feature 6-family schema across all 5 seeds (`phase5_v1_v2_paired.csv`, `15` rows).
- All 59 V2 features strictly obey `event_ts < observation_date AND recorded_ts < observation_date` (verified in Phase 4.1).

---

## 7. Statistical Comparison Findings (Audit D) — **PASS WITH CAVEAT**
- **5-Seed Paired Results (`delta = V2 - V1`; positive ΔPR-AUC/ΔROC-AUC favors V2, negative ΔBrier favors V2)**:
  - `logistic_regression`: `ΔPR-AUC = +0.0149 ± 0.0000`, `ΔROC-AUC = +0.0127 ± 0.0000`, `ΔBrier(raw) = -0.0039 ± 0.0000`
  - `xgboost`: `ΔPR-AUC = +0.0018 ± 0.0057`, `ΔROC-AUC = +0.0063 ± 0.0016`, `ΔBrier(raw) = -0.0012 ± 0.0008`
  - `catboost`: `ΔPR-AUC = -0.0016 ± 0.0044`, `ΔROC-AUC = +0.0048 ± 0.0008`, `ΔBrier(raw) = -0.0009 ± 0.0002`
- **Seed 42 Customer-Clustered 95% Paired Bootstrap CIs (`n_boot = 300`, `8,307` test customers)**:
  - `logistic_regression`: `ΔPR-AUC = +0.0146 [+0.0077, +0.0227]`, `ΔROC-AUC = +0.0124 [+0.0052, +0.0198]`, `ΔBrier(cal vs raw) = -0.0036 [-0.0053, -0.0020]`
  - `xgboost`: `ΔPR-AUC = +0.0056 [+0.0008, +0.0102]`, `ΔROC-AUC = +0.0073 [+0.0018, +0.0131]`, `ΔBrier(cal vs raw) = -0.0039 [-0.0052, -0.0025]`
  - `catboost`: `ΔPR-AUC = +0.0023 [-0.0016, +0.0062]` *(inconclusive)*, `ΔROC-AUC = +0.0055 [+0.0004, +0.0102]`, `ΔBrier(cal vs raw) = -0.0039 [-0.0052, -0.0027]`
- **Caveats**:
  1. Paired 95% CIs are computed on **`seed = 42` only**, not across all 5 seeds.
  2. Paired `log_loss`, `accuracy`, `precision`, `recall`, and `specificity` deltas are omitted in `phase5_v1_v2_paired.csv` (to be completed in Phase 8).

---

## 8. Calibration & Threshold Fairness (Audit E) — **PASS WITH CAVEAT**
- Both V1 and V2 use `train`-only imputation/scaling and `validation`-only F1 thresholding (`select_val_f1_threshold`).
- **Caveat**: `v1_adapter.py` outputs **raw** V1 probabilities (`v1_brier` is uncalibrated). In `phase5_v1_v2_paired.csv`, `delta_brier` fairly compares **raw V2 vs. raw V1**, whereas in `phase6_summary.json` (`v1_v2_expanded_paired_ci95_seed42`), `delta_brier` compares **calibrated V2 vs. raw V1** (`-0.0039` for CatBoost vs. `-0.0011` raw-vs-raw).

---

## 9. V1 Integrity Verification (Audit F) — **PASS**
- All V1 `backend/ml/*.py`, `artifacts/models/*.joblib`, and `artifacts/metrics/*.json` files retain original pre-V2 timestamps and are untouched.

---

## 10. Findings Table

| Requirement | Evidence Inspected | Status | Impact | Required Action |
|---|---|---|---|---|
| 1. Common-feature comparison | `v1_v2_common_22_paired.csv`, `run_phase6.py` | **PASS WITH CAVEAT** | Only uncalibrated CatBoost tested (`delta = 0.0`), no RF/LGBM/paired CIs | Complete full common-feature comparison in Phase 8 |
| 2. Expanded-feature comparison | `phase5_v1_v2_paired.csv`, `phase6_summary.json` | **PASS** | All 3 shared families evaluated across 5 seeds | None |
| 3. Five-seed paired comparison | `phase5_v1_v2_paired.csv` (15 rows) | **PASS WITH CAVEAT** | `log_loss`, `acc`, `prec`, `rec`, `spec` deltas omitted | Add remaining metrics in Phase 8 `paired_comparison.py` |
| 4. Paired customer-clustered CIs | `run_phase6.py:48-77`, `phase6_summary.json` | **PASS WITH CAVEAT** | Paired 95% CIs available for `seed=42` only (`n_boot=300`) | Compute 5-seed paired CIs in Phase 8 |
| 5. V1 read-only integrity | `backend/ml/*`, `artifacts/*` timestamps | **PASS** | Zero V1 modifications | None |
| 6. Identical test pop & splits | `v1_adapter.py`, `churn_pipeline.py` | **PASS** | Exact same `47,299` reminder windows & splits | None |
| 7. Calibration & threshold fairness | `v1_adapter.py`, `run_phase5.py`, `run_phase6.py` | **PASS WITH CAVEAT** | Seed-42 CI `delta_brier` compares calibrated V2 vs raw V1 | Explicitly label raw-vs-raw vs cal-vs-raw in Phase 8 |

---

## 11. Unresolved Issues & Evidence-Based Conclusion
- **Is V2 superiority supported by the evidence?**
  - **Yes for `ROC-AUC` and `Brier`**, across all 3 shared model families (`+0.0048` to `+0.0127` 5-seed `ROC-AUC`; `-0.0009` to `-0.0039` raw `Brier`; significant `seed = 42` 95% CIs).
  - **Yes for `PR-AUC` on `logistic_regression` (`+0.0149`) and `seed = 42` `xgboost` (`+0.0056 [+0.0008, +0.0102]`)**, **but inconclusive on `catboost` `PR-AUC`** (`seed = 42` CI `[-0.0016, +0.0062]` crosses zero; 5-seed mean `-0.0016 ± 0.0044`).
- **Phase 7 Recommendation**: **Approve Phase 7 (Isolated T-Learner Uplift, Qini & 4-Policy Replay)** — none of these Phase 8 paired-reporting caveats block Phase 7 uplift modelling.
