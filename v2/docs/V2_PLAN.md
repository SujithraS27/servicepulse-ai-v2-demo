# ServicePulse AI V2 — Architecture & Master Plan (Revised)

> **Status**: Phase 1 — Design Only (revised per design review; awaiting approval)
> **V1 Preservation**: V1 under `backend/`, `data/`, `frontend/`, `tests/` remains 100% frozen and untouched. All V2 code, data, models, and artifacts live in `v2/`.

---

## 1. Why V2? Addressing V1 Limitations

| # | V1 Limitation | V2 Solution |
|---|---|---|
| 1 | **Latent-type-first generation**: Additive/monotonic features let `LogisticRegression` (`0.7966`) match `CatBoost` (`0.7858`). | **Event-based 15-entity simulation**: Nonlinear interactions (warranty × mileage × price sensitivity × advisor delay × seasonality × outside garage). |
| 2 | **Clean synthetic records**: Zero missingness, duplicates, or late-arriving logs. | **Raw vs. Processed separation**: Controlled artificial corruption (churn-independent) + natural MNAR missingness (historical-state-driven), audited before/after cleaning. |
| 3 | **Near-collinear recency/interval** (`r = 0.9564`). | **Asynchronous 31-month event histories**: Irregular intervals, missed-then-returned cycles, and strict `event_ts < observation_date AND recorded_ts < observation_date`. |
| 4 | **Single dealership & single observation**. | **5 dealerships & 35 advisors**: Stratified treatment assignment, capacity/utilization context, and explicit customer-overlap + cold-start evaluation. |
| 5 | **3-model comparison**. | **5-model comparison + paired V1 vs. V2 evaluation**: LogReg, RF, XGBoost, LightGBM, CatBoost, plus mandatory paired comparison against frozen V1 on identical V2 data and splits. |

---

## 2. Isolated V2 Directory Structure

```
servicepulse-ai/
├── (V1 FROZEN: backend/, data/, frontend/, tests/, artifacts/, PLAN.md, README.md)
└── v2/
    ├── V2_PLAN.md
    ├── V2_DATA_DICTIONARY.md
    ├── V2_ML_DESIGN.md
    ├── V2_EXPERIMENT_PROTOCOL.md
    ├── V2_BASELINE_COMPARISON.md
    ├── V1_V2_PAIRED_EVALUATION.md    # Planned Phase 8 deliverable
    ├── requirements_v2.txt
    ├── config.py
    ├── data_gen/
    │   ├── simulator.py              # Event-based 15-entity simulator (31-month horizon)
    │   ├── ground_truth.py           # Isolated DGP effects (read ONLY by evaluation/)
    │   └── quality_injector.py       # Artificial corruption + natural MNAR
    ├── preprocessing/
    │   ├── cleaner.py                # Deduplication, standardization, prior-only imputation
    │   └── quality_report.py         # Before/after quality audit
    ├── features/
    │   └── point_in_time.py          # 6 feature families (< observation_date on event_ts & recorded_ts)
    ├── ml/
    │   ├── train_churn.py            # LogReg, RF, XGBoost, LightGBM, CatBoost
    │   ├── calibration.py            # Raw vs Platt/Sigmoid vs Isotonic
    │   ├── uplift.py                 # 5-arm T-learner + observed Qini
    │   └── leakage_tests.py          # Point-in-time, ID-exclusion, maturity & isolation tests
    ├── evaluation/
    │   ├── v1_adapter.py             # Read-only compatibility adapter running frozen V1 on V2 data
    │   ├── paired_comparison.py      # Common-feature & expanded-feature paired V1 vs V2 eval
    │   ├── metrics.py                # Full suite + segment/dealership/temporal slices
    │   ├── uplift_vs_truth.py        # Predicted vs true synthetic uplift
    │   ├── policy_replay.py          # 4-policy replay (Override 3 NV formula)
    │   └── experiment_tracker.py     # Seed, config, metrics registry
    ├── db/
    │   ├── raw/
    │   └── processed/
    ├── artifacts/
    └── tests/
```

---

## 3. Preserved Core Business Rules

- **5 Canonical Actions**: `none`, `reminder`, `proof_flex_slot`, `discount` (\$25 fixed), `advisor_call`.
- **Churn Target**: No qualifying completed service (`repair_orders.status == 'completed'` with `ro_close_ts` in **`[due_date - 7d, due_date + 30d]`**) on mature target windows (`due_date + 30d <= simulation_end_date`), identical across V1 and V2 paired evaluations.
- **Sequential Target-Window Spacing**: Multiple sequential mature target windows per customer with **`due_date_{k+1} - due_date_k >= 45 days`** per vehicle (zero overlap).
- **Prediction Timing**: `observation_date = due_date - 14 days`.
- **Uncertainty & Counts**: Customer-clustered 95% bootstrap CIs and dual reporting of both `N_customers` and `N_windows`.
- **Net-Value Formula (Override 3)**: Preserved identically.
- **Five Evaluation Seeds**: `[42, 123, 456, 789, 2026]`.

---

## 4. Phased V2 Implementation Checklist

- [x] **Phase 1 (Current)**: Design & revise `V2_PLAN.md`, `V2_DATA_DICTIONARY.md`, `V2_ML_DESIGN.md`, `V2_EXPERIMENT_PROTOCOL.md`, `V2_BASELINE_COMPARISON.md` — **awaiting approval**.
- [x] **Phase 2**: Implement event-based 15-entity simulator (`simulator.py` + `ground_truth.py`) with `appt_id` linkage, 31-month horizon, maturity censoring, and stratified treatment assignment — **verified (`7 passed in 6.93s`)**.
- [x] **Phase 3**: Implement `quality_injector.py` (separating artificial corruption from natural MNAR), `cleaner.py`, and before/after quality report — **verified (`Phase 3.1 corrected, 20 passed in 34.38s`)**.
- [x] **Phase 4**: Implement 6-family point-in-time feature pipeline (`point_in_time.py`) and automated leakage tests (ID-exclusion, `recorded_ts < observation_date`, maturity exclusion, ground-truth isolation) — **verified (`24 passed in 36.27s`)**.
- [x] **Phase 5**: Implement 5-model churn pipeline (`LogReg`, `RF`, `XGBoost`, `LightGBM`, `CatBoost`), tuning, calibration comparison, and threshold analysis — **verified (`Phase 5.2 corrected, 30 passed in 77.67s`)**.
- [x] **Phase 6**: Run chronological + customer-grouped + dealership evaluation, 5-seed stability, and feature-family ablation — **verified (`31 passed in 47.40s`)**.
- [x] **Phase 7**: Implement isolated T-learner uplift, Qini, predicted-vs-true, and 4-policy replay in `v2/evaluation/` — **verified (`35 passed in 54.80s`)**.
- [x] **Phase 8**: Run mandatory **paired V1 vs. V2 comparison** (`v1_adapter.py` + `paired_comparison.py`) across all 5 seeds (Common-Feature & Expanded-Feature) and produce `v2/V1_V2_PAIRED_EVALUATION.md` — **verified (`38 passed in 56.26s`)**.
- [x] **Phase 8.2**: Independent Common-22 comparison correction (`common_feature_adapter.py` + `run_phase8_2.py`, reconstructing `historical_late_fraction` and `mean_days_late` PIT-safely and running `churn_pipeline.py` independently against frozen V1) — **verified (`43 passed in 68.74s`)**.
- [x] **Phase 8.3**: Controlled 22-vs-59 feature ablation & 6-family leave-one-family-out contribution analysis (`run_phase8_3.py` across all 5 models & 5 seeds) — **verified (`46 passed in 87.27s`)**.
- [x] **Phase 9**: Isolated V2 FastAPI backend (`v2/backend/`) + 9-module React/TypeScript/Tailwind/Recharts frontend (`v2/frontend/`) — **verified (`52 passed in 86.49s`, `tsc --noEmit` & `vite build` passed, live UI verified)**.
- [x] **Phase 10**: Final integration audit, UI polish, 3-minute `DEMO_SCRIPT.md`, `<20 MB` submission ZIP (`servicepulse-ai-v2-submission.zip`, `14.45 MB`), and fresh-extraction clean-install verification — **verified (`52 passed`, live 9-page clean-extract UI verified)**.

---

## 5. Risks & Limitations

1. **Synthetic realism**: Event-based simulation improves structural realism, but still requires a live dealership pilot for real-world validation.
2. **LightGBM dependency**: Will be added to `v2/requirements_v2.txt` only after Phase 1 approval.
3. **V1 compatibility adapter**: Frozen V1's `dataset.py` expects V1's 22-feature schema; `v1_adapter.py` will map V2's processed tables into V1's exact 22-feature format read-only without altering V1 source code. Any V1 model/feature incompatibility on V2 (if any) will be reported honestly.
