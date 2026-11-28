# ServicePulse AI V2 — Phase 7.1 Independent Uplift & Policy Replay Audit (Read-Only)

**Overall Verdict**: **PASS** — T-Learner isolation, sign convention, Qini/AUQC calculations, exact Override 3 net-value formula (`+13.6` and `+6.8`), 4-policy replay reconciliation, 5-seed reproducibility, customer-clustered 95% paired bootstrap CIs, and ground-truth isolation all pass independent verification (`35 passed in 53.69s`). Zero files or artifacts were modified.

---

## 1. T-Learner Correctness — **PASS**
- **Inspected**: `v2/models/uplift_pipeline.py` (`load_all_arm_mature_windows`, `train_five_arm_t_learner`, `FiveArmTLearner`), `v2/artifacts/models/t_learner_seed42.joblib`.
- **Evidence**:
  - Trains 5 `book_models` (`booked == 1`) and 5 `skip_models` (`skip == 1`) separately per canonical arm (`none`, `reminder`, `proof_flex_slot`, `discount`, `advisor_call`) on `train` with `validation` early stopping (`30` rounds).
  - Sign convention is consistent and unambiguous: `book_uplift[a] = p_book[a] - p_book["reminder"]` (positive = higher booking) and `skip_reduction[a] = p_skip["reminder"] - p_skip[a]` (positive = lower churn).
  - Uses only the `59` Phase 4 predictors (`BANNED_FEATURE_COLS` disjoint); `test` outcomes are never used for training, tuning, or action selection.

---

## 2. Qini & Uplift Evaluation (`proof_flex_slot` Negative Booked AUQC Investigation) — **PASS**
- **Inspected**: `v2/evaluation/uplift_metrics.py` (`compute_qini_curve`, `evaluate_predicted_vs_true_uplift`), `v2/artifacts/phase7/qini_per_seed.csv`.
- **Evidence**:
  - `compute_qini_curve` sorts descending by `uplift_pred`, computes $Q(k) = Y_T(k) - Y_C(k) \cdot \frac{N_T(k)}{N_C(k)}$, and integrates $Q(f) - f \cdot Q(1)$ via `np.trapz`.
  - **Why `proof_flex_slot` has `auqc_booked = -3.00 ± 9.39` despite `+0.0478` average true uplift**:
    1. Not a sign or code bug: `overall_gain_booked = +315.66` on every seed, `seed = 123` (`+8.60`) and `seed = 789` (`+5.59`) are positive while `42` (`-8.09`), `456` (`-11.97`), and `2026` (`-9.14`) are negative, and `auqc_retained` is `+4.76 ± 18.33`.
    2. `proof_flex_slot` has a **narrow true uplift range** (`+0.0387` bottom quintile to `+0.0708` top decile, driven largely by unobserved `convenience_pref`), so ordering noisy binary `booked` outcomes tracks the random diagonal closely (`50.91` vs. `49.86` at `frac=0.16`, `-11.50` fluctuation at `frac=0.79`), yielding `AUQC ≈ 0` within sampling noise (`±9.39`).

---

## 3. Exact Net-Value Formula & Mandatory Sanity Check — **PASS**
- **Inspected**: `backend/services/net_value.py`, `v2/evaluation/uplift_metrics.py` (`compute_net_value`, `ACTION_COSTS`).
- **Independent Recalculation**:
  - `proof_flex_slot`: `0.52 * 0.80 * 100.0 - 0.35 * 0.80 * 100.0 - 0.0 = 41.6 - 28.0 = +13.6000` (exact).
  - `discount`: `0.58 * 0.80 * (100.0 - 25.0) - 0.35 * 0.80 * 100.0 - 0.0 = 34.8 - 28.0 = +6.8000` (exact).
  - Discount cost (`$25`) is deducted only on completed `discount` bookings; contact costs (`$2` `proof_flex_slot`, `$8` `advisor_call`, `$0` `reminder`/`discount`) are applied identically.

---

## 4. Four-Policy Comparison Reconciliation — **PASS**
- **Inspected**: `v2/evaluation/uplift_metrics.py` (`replay_four_policies`), `v2/artifacts/phase7/phase7_summary.json`.
- **Independent Replay Reconciliation (`seed = 42`, `n = 24,737` windows, `21,996` unique customers)**:
  - `blanket_reminder`: `$0.00` (baseline)
  - `blanket_discount`: `-$79,112.05` (`targeted = 23,629`, `gt_discount_cost = $229,751.57`, `contact_cost = $0.00`)
  - `risk_targeted`: `+$22,774.47` (`targeted = 16,020`, `gt_discount_cost = $115,250.94`, `contact_cost = $3,032.00`)
  - `uplift_targeted`: `+$82,795.07` (`targeted = 18,589`, `gt_discount_cost = $34,396.20`, `contact_cost = $25,104.00`)
- **Is the `+$60,022.86` (`95% CI [+$57,841.15, +$61,964.80]`) advantage defensible?**  
  **Yes — statistically and methodologically defensible** under the synthetic DGP: both policies use identical test windows, identical consent rules (`has_digital`, `has_call`), identical `$120` margin, and identical `$2`/`$8`/`$25` costs (`uplift_targeted` actually pays `$22,072` *more* in contact costs than `risk_targeted`, while saving `$80,855` in unnecessary `$25` discounts by routing `12,036` windows to non-monetary `proof_flex_slot`). Minor caveat: `risk_targeted` uses `churn_risk >= 0.65` with `discount`/`advisor_call` (not `proof_flex_slot`) per its churn-risk definition, and `replay_four_policies` does not apply a `20/dealer/day` cap on `risk_targeted`'s `379` advisor calls (~`0.5/day`, non-binding).

---

## 5. Uncertainty & 5-Seed Reproducibility — **PASS**
- All 4 policy 5-seed `mean` and `std(ddof=1)` values in `phase7_summary.json` match `policy_replay_per_seed.csv` (`20` rows across `[42, 123, 456, 789, 2026]`) exactly.
- `replay_four_policies` clusters bootstrap resampling by `customer_id` (`21,996` unique customers across `24,737` windows, `n_boot = 300`), using paired cluster draws (`cl_sums["uplift_targeted"] - cl_sums["risk_targeted"]`).

---

## 6. Ground-Truth Isolation & Test Suite — **PASS**
- `Select-String` across `v2/models/*.py` and `v2/features/*.py` confirms **0** reads or imports of `ground_truth_v2.csv.gz` (only a docstring note in `uplift_pipeline.py:7`).
- `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **35 passed in 53.69s** (0 failures, 0 skipped).
- **Required Corrections Before Phase 8**: **None.** Ready for **Phase 8 (Paired V1 vs. V2 Evaluation & `v2/V1_V2_PAIRED_EVALUATION.md`)**.
