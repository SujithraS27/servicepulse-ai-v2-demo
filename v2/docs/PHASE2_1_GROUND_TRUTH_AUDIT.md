# ServicePulse AI V2 — Phase 2.1 Ground-Truth & Target-Outcome Consistency Audit

**Scope**: Verification and correction of `true_p_skip` vs. realized `skip` in `[due_date - 7 days, due_date + 30 days]` across all 5 treatment arms (`seed = 42`, `135,149` mature target windows, plus 5-seed validation `[42, 123, 456, 789, 2026]`).  
**Verdict**: **PASS (Phase 2.1 Correction Implemented & Verified)** — exact in-window probability formula implemented, `seed = 42` artifacts regenerated with identical operational DB (`SHA-256 = b6793e0ddcf4857cbc84e58c2a9274a7a3c8cfb8160b7a98ecbb26c06ed1eb4e`), and all 10 Phase 2 + Phase 2.1 tests pass.

---

## 1. Root Cause

In [v2/data_gen/ground_truth.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/data_gen/ground_truth.py), `compute_true_arm_probabilities` defines:
- `p_complete[a] = p_book[a] * p_attend_given_book[a] * p_complete_given_attend[a]`
- `p_skip[a] = 1.0 - p_complete[a]`

However, in [v2/data_gen/simulator.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/data_gen/simulator.py):
1. **Out-of-window scheduled completions (~6.0%)**: When a customer books (`rng_event.random() < p_book[a]`), `sched_offset` is sampled inside `[-7, +27]` days with probability `0.94`, and inside `[+31, +38]` days (outside `[due_date - 7d, due_date + 30d]`) with probability `0.06`.
2. **Walk-in rescues (~0.3 pp)**: Over the 31-month horizon, `12%` of vehicles generate an unscheduled walk-in RO (`appt_id IS NULL`), which occasionally (`~0.3%` of mature windows) lands inside `[due_date - 7d, due_date + 30d]` and turns `skip` to `False` even without an in-window appointment.
3. **Realized `skip` derivation**: `target_windows.skip` is derived strictly from completed ROs whose close date falls inside `[due_date - 7 days, due_date + 30 days]`.

Because `true_p_skip[a]` omits the `0.94` in-window scheduling factor (and the minor walk-in rescue term), `true_p_skip[a]` measures **eventual appointment-completion failure** (`1 - P(completed appointment RO)`) rather than the **exact approved target outcome** (`1 - P(qualifying completed RO in [due_date - 7d, due_date + 30d])`).

---

## 2. Exact Definitions of Observed vs. True Outcomes

| Quantity | Formula / Definition | Source |
|---|---|---|
| **Observed `skip`** | `True` iff **no** `repair_orders` row for `vehicle_id` has `status == 'completed'` and `ro_close_ts.date()` in `[due_date - 7d, due_date + 30d]` | `target_windows.skip` (`simulator.py`) |
| **Current `true_p_skip`** | `1 - (p_book * p_attend_given_book * p_complete_given_attend)` | `ground_truth_v2.csv.gz` (`ground_truth.py`) |
| **Exact In-Window `true_p_skip`** | `(1 - 0.94 * p_book * p_attend_given_book * p_complete_given_attend) * (1 - p_walkin_in_win)` | Proposed alignment |

---

## 3. Quantitative Evidence by Treatment Arm (`seed = 42`, `n = 135,149`)

| Arm | `n` | `true_p_comp` | `obs_appt_comp` | `obs_in_win` | `obs_out_win` (% of comp) | `walkin_rescue` | `true_p_skip` | `obs_skip` | Gap (`obs - true`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 20,273 | 0.2827 | 0.2866 | 0.2697 | 0.0169 (5.90%) | 0.0031 | 0.7173 | 0.7272 | **+0.0099** |
| `reminder` | 47,299 | 0.3733 | 0.3747 | 0.3504 | 0.0244 (6.50%) | 0.0028 | 0.6267 | 0.6468 | **+0.0201** |
| `proof_flex_slot` | 27,019 | 0.4223 | 0.4214 | 0.3949 | 0.0265 (6.29%) | 0.0027 | 0.5777 | 0.6024 | **+0.0247** |
| `discount` | 27,044 | 0.4199 | 0.4220 | 0.3952 | 0.0268 (6.34%) | 0.0033 | 0.5801 | 0.6015 | **+0.0214** |
| `advisor_call` | 13,514 | 0.3374 | 0.3323 | 0.3136 | 0.0187 (5.63%) | 0.0037 | 0.6626 | 0.6827 | **+0.0201** |

Notice that `true_p_comp` matches `obs_appt_comp` within `0.001–0.005` on every arm, confirming that the booking/attendance/completion mechanism itself is exact; the entire `1.0–2.5 pp` `obs_skip - true_p_skip` gap comes from the `5.63%–6.50%` out-of-window completions minus the `~0.3 pp` walk-in rescues.

### True vs. Realized Treatment Effects (`ATE = skip_none - skip_arm`)

| Arm | `true_ATE` (current GT) | `realized_ATE` (observed `skip`) | Difference (`realized - true`) |
|---|---:|---:|---:|
| `reminder` | +0.0911 | +0.0804 | -0.0107 |
| `proof_flex_slot` | +0.1385 | +0.1249 | -0.0137 |
| `discount` | +0.1361 | +0.1257 | -0.0104 |
| `advisor_call` | +0.0543 | +0.0445 | -0.0097 |

---

## 4. Impact Assessment

1. **Ground-truth calibration**: `true_p_skip` is systematically optimistic by `1.0–2.5 pp` across all arms.
2. **True treatment-effect estimates**: Because the `0.06` out-of-window loss scales linearly with `p_complete[a]`, `true_ATE` overstates the true in-window ATE by `~1.0–1.4 pp` (`~10%` relative inflation).
3. **Uplift evaluation & Qini curves**: Individual customer ranking is nearly unaffected (since `0.94` is a constant scalar), **but** predicted-vs-true uplift calibration and absolute AUUC/Qini values evaluated against `true_p_skip` would be biased upward by `~6–10%`.
4. **Policy evaluation & net-value comparisons**: Counterfactual net value computed from `true_p_skip` slightly overstates the value of higher-completion arms (`proof_flex_slot`, `discount`, `reminder`) relative to `none`.
5. **Isolation & leakage**: Confirmed intact — `ground_truth.py` and `ground_truth_v2.csv.gz` remain 100% isolated from operational tables and future ML features.
6. **Reporting distinction vs. genuine DGP inconsistency**: **Genuine small DGP inconsistency** between `true_p_skip` and the approved `[due_date - 7d, due_date + 30d]` target definition.

---

## 5. Implemented Correction & Post-Correction Verification

Implemented the approved exact formula:
`p_skip[a] = (1.0 - P_IN_WINDOW_SCHEDULE * p_complete[a]) * (1.0 - p_walkin_in_window)`
with `P_IN_WINDOW_SCHEDULE = 0.94` shared in [v2/config.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/config.py), [v2/data_gen/ground_truth.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/data_gen/ground_truth.py), and [v2/data_gen/simulator.py](file:///C:/Users/sujit/.gemini/antigravity/scratch/servicepulse-ai/v2/data_gen/simulator.py).

### Post-Correction `seed = 42` Results (`135,149` mature windows, 99.9% Customer-Clustered Bootstrap CI)

| Arm | `obs_skip` | 99.9% Clustered CI | Corrected `true_p_skip` | Diff (`obs - true`) | `true_ATE` | `realized_ATE` |
|---|---:|---|---:|---:|---:|---:|
| `none` | 0.7272 | `[0.7178, 0.7373]` | 0.7306 | -0.0034 | 0.0000 | 0.0000 |
| `reminder` | 0.6468 | `[0.6401, 0.6536]` | 0.6458 | +0.0010 | +0.0852 | +0.0804 |
| `proof_flex_slot` | 0.6024 | `[0.5921, 0.6114]` | 0.6000 | +0.0023 | +0.1296 | +0.1249 |
| `discount` | 0.6015 | `[0.5933, 0.6098]` | 0.6023 | -0.0008 | +0.1273 | +0.1257 |
| `advisor_call` | 0.6827 | `[0.6689, 0.6971]` | 0.6794 | +0.0033 | +0.0508 | +0.0445 |

- **Operational DB Identity**: `target_windows` pre- vs. post-correction SHA-256 checksum is identical (`b6793e0ddcf4857cbc84e58c2a9274a7a3c8cfb8160b7a98ecbb26c06ed1eb4e`).
- **Pytest Verification**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` — **10 passed in 13.95s** (including unit tests, `seed = 42` 99.9% customer-clustered CIs, and 5-seed pooled `[42, 123, 456, 789, 2026]` 99.9% customer-clustered CIs).
