# ServicePulse AI V2 — Phase 5.1 Independent Model Evaluation Audit (Read-Only)

## 1. Executive Verdict
**PASS WITH ISSUES (Minor Non-Blocking Caveats)** — Phase 5 churn modelling, preprocessing isolation, calibration-split usage, 5-seed reproducibility, cold-start evaluation, oracle isolation, and test-suite verification are sound and trustworthy (`29 passed in 42.22s`). Four minor methodological caveats are documented below (none invalidate the ranking/probability metrics or block Phase 6).

---

## 2. Scope & Read-Only Confirmation
This audit was conducted strictly read-only. Zero Python files, tests, model artifacts, datasets, databases, or V1 files were modified, retrained, or regenerated. Only `v2/PHASE5_1_INDEPENDENT_AUDIT.md` was created.

---

## 3. Files & Artifacts Inspected
- Source code: [v2/models/churn_pipeline.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/models/churn_pipeline.py), [v2/evaluation/metrics.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/evaluation/metrics.py), [v2/evaluation/v1_adapter.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/evaluation/v1_adapter.py), [v2/evaluation/run_phase5.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/evaluation/run_phase5.py), [v2/tests/test_v2_phase5.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/tests/test_v2_phase5.py).
- Artifacts: `v2/artifacts/features/features_v2.csv.gz`, `v2/artifacts/models/churn_bundle_seed42.joblib`, `v2/artifacts/metrics/phase5_summary.json`, `phase5_per_seed.csv`, `phase5_calibration.csv`, `phase5_v1_v2_paired.csv`, `phase5_feature_importance.csv`.
- Baselines: `v2/db/servicepulse_v2.db`, `v2/db/raw/servicepulse_v2_raw.db`, `v2/db/ground_truth_v2.csv.gz`.

---

## 4. Training & Data Isolation Findings (Audit A) — **PASS**
- All 5 approved models (`logistic_regression`, `random_forest`, `xgboost`, `lightgbm`, `catboost`) are trained in `train_five_churn_models` (`churn_pipeline.py:163-294`) strictly on `rem_df` where `(is_mature == 1) & (assigned_action == "reminder")` (`load_reminder_population`, `churn_pipeline.py:86-100`).
- `BANNED_FEATURE_COLS` (`tw_id`, `customer_id`, `vehicle_id`, `assigned_action`, `skip`, `booked`, `attended`, etc.) is verified disjoint from the `59` predictors.
- `_build_sklearn_preprocessor` (`SimpleImputer(strategy="median")` + `StandardScaler` + `OneHotEncoder`) is fitted exclusively on `X_tr` (`churn_pipeline.py:190, 200`).
- `validation` is used only for GBDT early stopping (`30` rounds) and `select_val_f1_threshold`. `test` is never touched during fitting, calibration, or threshold selection.
- `ground_truth_v2.csv.gz` is never imported or read by `v2/models/`.

---

## 5. Calibration Methodology Findings (Audit B) — **PASS WITH CAVEAT**
- `_select_best_calibrator(p_cal_raw, y_cal, seed)` (`churn_pipeline.py:121-159`) uses 5-fold `StratifiedKFold` on the dedicated `calibration` split (`n = 5,219`) to compute out-of-fold Brier scores for `raw`, `sigmoid` (Platt scaling on `logit(p_raw)`), and `isotonic`.
- The best calibrator (`min(cv_brier)`) is selected without touching `test`, then refitted on the full `calibration` split (`n = 5,219`), and evaluated once on `test` (`n = 8,657`).
- Brier, LogLoss, 10-bin ECE (`compute_ece`), calibration intercept/slope, and reliability diagrams are computed accurately in `metrics.py`.
- **Caveat (Threshold–Calibrator Mismatch)**: `select_val_f1_threshold(y_va, p_va_raw)` (`churn_pipeline.py:271`) selects `threshold_val_f1` on **raw** `validation` probabilities, which is then applied to **calibrated** `test` probabilities (`run_phase5.py:161`). For LightGBM (`isotonic` calibration, `thr_val_f1 = 0.37`), all calibrated test probabilities exceed `0.37`, yielding `TN = 0, FP = 2,615`. (Ranking metrics `PR-AUC`, `ROC-AUC`, and calibrated `Brier`/`LogLoss`/`ECE` are unaffected.)

---

## 6. Five-Seed Reproducibility Findings (Audit C) — **PASS**
- `run_phase5.py` executes the full pipeline independently for all 5 approved seeds `[42, 123, 456, 789, 2026]` (`25` rows in `phase5_per_seed.csv`).
- Independent verification script confirms `five_seed_summary` in `phase5_summary.json` matches exact `mean` and `std(ddof=1)` of `phase5_per_seed.csv` across all 5 models.
- `logistic_regression` shows `std = 0.0` on `pr_auc`/`roc_auc`/`raw_brier` because `LogisticRegression(solver="lbfgs")` is deterministic on fixed `X_tr`, while `cal_brier` varies slightly (`std = 0.0001`) due to seeded `StratifiedKFold`.

---

## 7. Metrics & Bootstrap Findings (Audit D) — **PASS WITH CAVEAT**
- `compute_classification_metrics` (`metrics.py:48-84`) and `customer_clustered_bootstrap_ci` (`metrics.py:87-128`) are verified accurate. Resampling is performed at the **`customer_id` cluster level** (`8,307` test customers), retaining all repeated windows per sampled customer.
- **Caveat (`n_boot = 300`)**: `300` customer-clustered bootstrap replicates satisfy `V2_EXPERIMENT_PROTOCOL.md` (which specifies 95% customer-clustered CIs without mandating a replicate count), though `500–1,000` replicates would tighten 2.5%/97.5% quantile stability.

---

## 8. Oracle Benchmark Findings (Audit E) — **PASS WITH CAVEAT**
- `evaluate_latent_oracle` (`metrics.py:131-143`) is evaluation-only, reads `true_p_skip_reminder` from `ground_truth_v2.csv.gz` for `test` (`n = 8,657`), and is clearly labelled as a restricted-information benchmark (`PR-AUC = 0.8757`, `ROC-AUC = 0.7604`, `Brier = 0.1740`).
- **Caveat**: Evaluated on `seed = 42` dataset only (`n = 8,657`), rather than across 5 independent synthetic dataset seeds.

---

## 9. Cold-Start Evaluation Findings (Audit F) — **PASS**
- Independent check confirms `cold_start_split` reminder-only counts are: `train` `26,017` (`12,163` customers), `validation` `7,118` (`3,306` customers), `calibration` `4,662` (`2,217` customers), `test` `9,502` (`4,408` customers), with **0** customer overlap between `train` and `test`.
- **Reconciliation with Phase 4/4.1**: Phase 4 reported `26,916` cold-start test windows across **all 5 treatment arms**; Phase 5's `9,502` is the exact **reminder-only** subset (`9,502 / 26,916 = 35.3%`), not a discrepancy.

---

## 10. Paired V1 vs. V2 Comparison Findings (Audit G) — **PASS WITH CAVEAT**
- `v1_adapter.py` maps V2's 59 features into V1's exact 22-feature schema without touching any V1 file, and evaluates V1 (`logistic_regression`, `xgboost`, `catboost`) and V2 on identical reminder-only V2 splits across all 5 seeds (`phase5_v1_v2_paired.csv`).
- **Full 5-seed Paired Results (`V2 - V1`)**:
  - `logistic_regression`: `ΔPR-AUC = +0.0149 ± 0.0000`, `ΔROC-AUC = +0.0127 ± 0.0000`, `ΔBrier = -0.0039 ± 0.0000`
  - `xgboost`: `ΔPR-AUC = +0.0018 ± 0.0057`, `ΔROC-AUC = +0.0063 ± 0.0016`, `ΔBrier = -0.0012 ± 0.0008`
  - `catboost`: `ΔPR-AUC = -0.0016 ± 0.0044`, `ΔROC-AUC = +0.0048 ± 0.0008`, `ΔBrier = -0.0009 ± 0.0002`
- **Caveats**:
  1. Phase 5's summary reports `mean ± std` of paired deltas across 5 seeds, but **95% paired bootstrap CIs** on `V2 - V1` deltas are not yet included in `phase5_summary.json`.
  2. Only the **Expanded-Feature** comparison (59 vs. 22) was run in Phase 5; the **Common-Feature** comparison (22 vs. 22) is deferred to Phase 8 (`V2_BASELINE_COMPARISON.md`).

---

## 11. Test-Suite & Artifact Integrity (Audit H) — **PASS**
- **Command**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **29 passed in 42.22s** (0 failures, 0 skipped).
- **Hashes Verified Unchanged**:
  - Phase 2 `target_windows` SHA-256: `b6793e0ddcf4857cbc84e58c2a9274a7a3c8cfb8160b7a98ecbb26c06ed1eb4e`
  - Phase 3 Raw DB SHA-256: `65CDB8D8700FD0FEC7D36B17EF94E8365A39E4AF3F7F447CB063CC22A36E89BB`
  - V1 source files and submission ZIP untouched.

---

## 12. Findings Table & Unresolved Issues

| ID | Category | Severity | Evidence | Impact | Recommended Action |
|---|---|---|---|---|---|
| F1 | Calibration / Thresholds | Low | `churn_pipeline.py:271` fits `thr_val_f1` on `p_va_raw`, applied to calibrated `test` probs (`LightGBM TN=0`) | Affects F1/specificity at `thr_val_f1` only; ranking & Brier/ECE unaffected | Optional: fit `thr_val_f1` on calibrated `validation` probs, or rely on Phase 7 net-value policy thresholds |
| F2 | Clustered Bootstrap | Low | `metrics.py:92` uses `n_boot=300` | Slightly wider Monte Carlo noise on 95% CI tails | Optional: increase `n_boot` to `500–1,000` in final Phase 8 reporting |
| F3 | Paired V1 vs V2 | Low | `run_phase5.py:203-210` omits paired 95% CIs & Common-Feature 22-vs-22 mode | Deferred to Phase 8 (`V2_BASELINE_COMPARISON.md`) | Complete both Common-Feature & Expanded-Feature paired 95% CIs in Phase 8 |
| F4 | Oracle | Info | `run_phase5.py:224` evaluates Oracle on `seed=42` test set only | Multi-seed DGP Oracle variance deferred to Phase 8 | Evaluate across 5 DGP seeds if needed in Phase 8 |

---

## 13. Phase 6 Recommendation
**Approve Phase 6 (Comprehensive Evaluation, Ablation & Subgroup Analysis)** — all Phase 5 churn models, probabilities, calibration, and isolation controls are verified sound, and none of the minor caveats block Phase 6 or Phase 7.
