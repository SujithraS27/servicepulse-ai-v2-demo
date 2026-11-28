# ServicePulse AI — V1 Historical Reference & Paired Comparison Framework (Revised)

> **Important**: Section 1 records V1's historical results on the V1 dataset for reference only. They **cannot** be compared directly against V2 metrics because the datasets differ. Direct V1-vs-V2 evidence comes exclusively from the **Paired Evaluation** (Section 2) on identical V2 data and splits.

---

## 1. V1 Historical Reference Results (On Original V1 Dataset Only)

### Single-Seed (`seed=42`, Reminder-Arm Test N=1,384)
- **No-skill PR-AUC baseline**: `0.5831`
- **Latent-Type Oracle Benchmark** (`P(skip | latent_type, reminder)`): `PR-AUC = 0.7708`, `ROC-AUC = 0.7452`, `Brier = 0.1955`
- **CatBoost (Raw)**: `PR-AUC = 0.8045`, `ROC-AUC = 0.7510`, `F1 = 0.7488`, `Acc = 0.6994`, `Brier = 0.1974`
- **XGBoost (Isotonic)**: `PR-AUC = 0.7771`, `ROC-AUC = 0.7453`, `F1 = 0.7588`, `Acc = 0.7074`, `Brier = 0.1982`
- **Logistic Regression (Raw)**: `PR-AUC = 0.8020`, `ROC-AUC = 0.7471`, `F1 = 0.7511`, `Acc = 0.7016`, `Brier = 0.1990`

### Five-Seed Summary (`[42, 123, 456, 789, 2026]`, Mean ± Std)
- **Latent-Type Oracle Benchmark**: `PR-AUC = 0.7738 ± 0.0232`, `ROC-AUC = 0.7427 ± 0.0111`, `Brier = 0.1955 ± 0.0059`
- **CatBoost**: `PR-AUC = 0.7858 ± 0.0277`, `ROC-AUC = 0.7379 ± 0.0136`, `F1 = 0.7576 ± 0.0129`, `Acc = 0.7023 ± 0.0094`, `Brier (raw) = 0.1999 ± 0.0069`
- **XGBoost PR-AUC**: `0.7919 ± 0.0266` | **Logistic Regression PR-AUC**: `0.7966 ± 0.0296`
- **Observed Qini AUQC**: `proof_flex_slot = +6.78 ± 7.84`, `discount = +3.81 ± 5.51`, `advisor_call = +0.24 ± 2.50`
- **5-Seed Policy Replay (Inc. Net Contribution vs. `blanket_reminder`)**:
  - `blanket_discount`: `-$18,890.0 ± $1,676.7` (`+221.0 ± 16.7` completions)
  - `risk_targeted`: `+$8,745.4 ± $2,604.8` (`+185.0 ± 19.2` completions)
  - `uplift_targeted`: `+$6,079.0 ± $2,773.9` (`+132.0 ± 17.2` completions)

---

## 2. Mandatory Paired V1 vs. V2 Comparison (On Identical V2 Data & Splits)

Executed in Phase 8 across all 5 seeds `[42, 123, 456, 789, 2026]` via `v2/evaluation/v1_adapter.py` and `v2/evaluation/paired_comparison.py`, and documented in `v2/V1_V2_PAIRED_EVALUATION.md`:

| Comparison Mode | Feature Set | Purpose |
|---|---|---|
| **A. Common-Feature Paired** | Identical 22 eligible V1-equivalent features | Isolates V2 preprocessing, missingness/outlier handling, hyperparameter tuning, and model family (RF/LGBM/CB/XGB) gains over frozen V1. |
| **B. Expanded-Feature Paired** | V2 full 6-family feature set vs. V1 22-feature set | Quantifies the incremental lift from V2's additional behavioural, financial, vehicle, engagement, experience, and dealership-context features. |

Both comparisons report paired per-seed deltas (`V2 - V1`), 5-seed mean ± std, and **95% paired bootstrap confidence intervals** across all 8 evaluation dimensions (predictive performance, generalisation, calibration, missingness robustness, temporal shift, feature stability, uplift Qini, and policy net contribution).
