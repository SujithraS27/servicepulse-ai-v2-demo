# ServicePulse AI V2 — Uplift Model Comparison & Diagnostics

## 1. T-Learner vs. X-Learner Challenger (Priority 2.1)
Both models were trained strictly on `train`/`validation` splits using the same 59 Phase 4 predictors and evaluated on the identical held-out `test` split (`n = 24,737`) across 5 seeds (`42, 123, 456, 789, 2025`):

| Model | Arm | Qini AUQC (Mean ± SD) | Pearson r (Mean ± SD) | Top 10% True Uplift |
|---|---|---|---|---|
| `t_learner` (Primary) | `proof_flex_slot` | `-3.00 ± 9.39` | `0.2119 ± 0.0349` | `+7.08 pp` |
| `x_learner` (Challenger) | `proof_flex_slot` | `-0.60 ± 4.77` | `0.2906 ± 0.0332` | `+7.29 pp` |
| `t_learner` (Primary) | `discount` | `22.56 ± 6.66` | `0.2723 ± 0.0278` | `+10.49 pp` |
| `x_learner` (Challenger) | `discount` | `20.67 ± 4.78` | `0.3473 ± 0.0111` | `+8.74 pp` |
| `t_learner` (Primary) | `advisor_call` | `-4.07 ± 2.95` | `0.2986 ± 0.0338` | `-1.77 pp` |
| `x_learner` (Challenger) | `advisor_call` | `7.64 ± 4.59` | `0.4856 ± 0.0180` | `-0.38 pp` |

### Segment & Policy Comparison (Seed 42 Test, n = 24,737)
- **Segment Agreement**: **`80.35%`** identical segment assignments between T-Learner and X-Learner.
- **Seed 42 Replay Net Contribution**: T-Learner = **`$49,271.67`** (`+905.59` inc. completions, `2,892` suppressed `none`), X-Learner = **`$103,235.86`** (`+1,316.55` inc. completions, `535` suppressed `none`).
- **Provisional Primary Model Selection**: Although the X-Learner has a higher simulated replay result in Seed 42 (`$103,235.86` vs. `$49,271.67`), uplift estimates are simulation-based, show cross-seed uncertainty, and achieve only `80.35%` segment agreement (with `Advisor Call` diverging at `+7.64 ± 4.59` vs. `-4.07 ± 2.95` AUQC). **T-Learner remains the provisional primary model pending randomized real-world validation, not because it has proven superior.**

## 2. Investigation of Weak `proof_flex_slot` Uplift (Priority 2.2)
Observed-data Qini AUQC for `proof_flex_slot` is `-3.00 ± 9.39` (Seed 42: `-8.09`) — **statistically indistinguishable from zero**. Inspection of `v2/data_gen/ground_truth.py` and `phase7_summary.json` confirms the exact causes:
1. **Small mean effect & narrow heterogeneity**: Mean true booking uplift is `+4.78 pp` (vs `+7.96 pp` for `discount`), with top-decile (`+7.08 pp`) vs. bottom-quintile (`+3.87 pp`) spread of only `3.21 pp`.
2. **Unobserved driver**: `proof_flex_slot` uplift in `ground_truth.py` depends heavily on `0.85 * latent.convenience_pref` (an unobserved customer trait not in the operational DB).
3. **Finite-sample Bernoulli noise**: Across `~4,947` test observations per arm, the binomial standard error (`~1.0 pp`, or `±50` bookings) exceeds the `3.2 pp` cross-decile heterogeneity spread, making the empirical Qini curve noisy around zero.
- **Conclusion**: Retained honestly without inflating simulator effects; `proof_flex_slot` relies on low `$2.00` contact cost in simulation and requires live A/B validation before prioritizing at scale.

## 3. Segment Uncertainty & Borderline Classification (Priority 2.3)
We compute each customer's exact probability margin to the nearest segment decision boundary (`±1.5 pp` tolerance, reflecting model uplift uncertainty) without inventing arbitrary confidence percentages:
- Customers within `<= 0.015` (`1.5 pp`) of a segment boundary are flagged `segment_borderline = True` with label **`"Borderline — low assignment certainty"`**.
- Both **Customer Segments** (per-segment borderline counts & shares) and **Customer Details / Why This Action?** display the uncertainty label and exact threshold margin.
