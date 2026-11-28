# ServicePulse AI V2 — Experiment, Maturity & Paired Evaluation Protocol (Revised)

---

## 1. Chronological Splits, Maturity & Customer Overlap

### Primary Deployment Split (Chronological by `due_date`, Mature Windows Only)
- **Simulation Horizon**: `2023-01-01` to `2025-07-31` (31 months).
- **Maturity Filter**: Exclude all target windows where `due_date + 30 days > 2025-07-31` (`due_date > 2025-07-01`).
- **Train**: `2023-04-01` to `2024-06-30` (~55% of mature windows) — fitting & within-train CV
- **Validation**: `2024-07-01` to `2024-10-31` (~15%) — hyperparameter tuning, model & threshold selection
- **Calibration**: `2024-11-01` to `2025-01-31` (~10%) — Raw vs. Sigmoid vs. Isotonic selection
- **Test**: `2025-02-01` to `2025-07-01` (~20%) — **locked** final evaluation

### Customer Overlap Audit & Cold-Start Robustness Split
1. Always report both **unique customer count (`N_customers`)** and **target-window count (`N_windows`)** for every split (`train`, `validation`, `calibration`, `test`).
2. Report exact **customer overlap %** between `train` and `test` in the chronological deployment split.
3. Run a **secondary customer-grouped cold-start robustness split** preserving **strict customer-level grouping** (all sequential target windows of a given `customer_id` are assigned to the same split, so test customers are 100% disjoint from train/val/cal customers).

### Customer-Clustered Bootstrap Confidence Intervals
Because each customer can contribute multiple sequential target windows, all 95% bootstrap confidence intervals (uplift estimates, policy replay, and paired V1 vs. V2 differences) use **customer-clustered bootstrap resampling** (resampling `customer_id` clusters with replacement and retaining all windows of each sampled customer) rather than naive row-level resampling.

---

## 2. Mandatory Paired V1 vs. V2 Comparison Protocol (Seeds `[42, 123, 456, 789, 2026]`)

Original V1 results on the V1 dataset are **historical reference only** and must **not** be used as direct evidence that V2 outperforms V1.

For every seed `s in [42, 123, 456, 789, 2026]`:
1. **Generate V2 dataset once** for seed `s`, producing identical `train`, `validation`, `calibration`, and locked `test` split assignments, identical `observation_date`, identical mature target windows, and identical `skip` outcomes.
2. **Run Frozen V1 Pipeline via Compatibility Adapter (`v2/evaluation/v1_adapter.py`)**:
   - Maps V2's processed pre-`observation_date` tables into V1's exact 22-feature schema without modifying any frozen V1 file.
   - Trains V1's CatBoost, XGBoost, Logistic Regression, and 5-arm T-learner on the exact same V2 splits.
   - Any V1 incompatibility (e.g., if a V1-specific assumption doesn't apply) is reported honestly—never fabricated.
3. **Run Two Paired Comparisons**:
   - **Comparison A (Common-Feature Comparison)**: Both V1 and V2 pipelines use the **same eligible 22-feature common set** on the exact same V2 splits (isolating pipeline/preprocessing/model/tuning gains).
   - **Comparison B (Expanded-Feature Comparison)**: V2 uses its full 6-family feature set on the exact same V2 splits (quantifying the incremental contribution of V2's additional behavioural, vehicle, experience, and dealership-context features).
4. **Statistical Reporting**:
   - Paired per-seed differences (`V2 - V1`) for PR-AUC, ROC-AUC, Brier, F1, Qini, and policy net contribution.
   - Mean, standard deviation, and **95% paired bootstrap confidence intervals** across the 5 seeds.
5. **Phase 8 Deliverable**: Produce `v2/V1_V2_PAIRED_EVALUATION.md`.

---

## 3. Comprehensive Evaluation Matrix & Registry

- **Metrics**: Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, Brier, LogLoss, Confusion Matrix, Calibration/ROC/PR curves.
- **Baselines**: Majority-class, No-skill PR-AUC, Simple rule-based, Frozen V1 (via paired adapter).
- **Subgroup Slices**: By customer segment, by dealership (5), and by test month.
- **Feature Ablation**: Drop each of the 6 feature families one at a time.
- **Experiment Registry**: Every run logs `experiment_id`, `dataset_version`, `seed`, `feature_set_name`, `model_name`, `hyperparameters`, `splits`, `calibration_method`, and `metrics` to `v2/artifacts/experiments/registry.jsonl`.
