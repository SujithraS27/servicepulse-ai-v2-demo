# ServicePulse AI V2 — Phase 7 Isolated T-Learner Uplift, Qini & Four-Policy Replay Report

*(All results below are from controlled synthetic experiments using `v2/artifacts/features/features_v2.csv.gz` and isolated evaluation-only `v2/db/ground_truth_v2.csv.gz`; they do not represent validated real-world causal effects.)*

**Test Evaluation Population**: All `24,737` mature `test` windows across all 5 randomized treatment arms (`none`, `reminder`, `proof_flex_slot`, `discount`, `advisor_call`).  
**Evaluation Seeds**: `[42, 123, 456, 789, 2026]` | **Runtime**: `225.87s` | **Pytest**: `35 passed in 54.80s`  

---

## 1. Executive Summary
- **Mandatory Net-Value Sanity Check**: `proof_flex_slot = +13.60`, `discount = +6.80` (exact match).
- **Uplift Identification**: Across 5 seeds, the isolated 5-arm CatBoost T-Learner achieves `r = 0.2723` (`discount`), `r = 0.2119` (`proof_flex_slot`), and `r = 0.2986` (`advisor_call`) against true synthetic booking uplift, with strong top-decile separation (`+0.1049` vs. `+0.0442` bottom quintile for `discount`; `+0.0708` vs. `+0.0387` for `proof_flex_slot`).
- **Four-Policy Replay (`n = 24,737`, 5-seed mean ± std vs. `blanket_reminder`)**:
  - `blanket_discount`: **`-$79,112.05 ± $0.00`** (`95% CI [-$82,300.20, -$75,829.82]`) — destroys value by subsidizing customers who would have booked anyway.
  - `risk_targeted`: **`+$22,774.47 ± $0.00`** (`95% CI [+$21,174.57, +$24,516.75]`).
  - `uplift_targeted`: **`+$82,786.62 ± $1,856.19`** (`seed = 42`: `+$82,795.07`, `95% CI [+$80,947.85, +$84,466.72]`), outperforming `risk_targeted` by **`+$60,022.86`** (`95% CI [+$57,841.15, +$61,964.80]`).

---

## 2. Canonical Treatment Arms & T-Learner Architecture

- **Arms**: `none` (`15%`), `reminder` (`35%`, baseline), `proof_flex_slot` (`20%`, `$2` contact cost), `discount` (`20%`, `$25` discount on completion), `advisor_call` (`10%`, `$8` contact cost, capped at `20` calls/dealership/day).
- **T-Learner (`v2/models/uplift_pipeline.py`)**: Trains 5 arm-specific `CatBoostClassifier` models for `P(booked=1 | X, a)` and 5 for `P(skip=1 | X, a)` on `train` (with `validation` early stopping) using **only the 59 Phase 4 predictors**. Sign convention: `book_uplift[a] = P(book | a) - P(book | reminder) > 0` and `skip_reduction[a] = P(skip | reminder) - P(skip | a) > 0`.
- **Ground-Truth Isolation**: `ground_truth_v2.csv.gz` is read exclusively in `v2/evaluation/uplift_metrics.py` and `v2/evaluation/run_phase7.py` after predictions are generated (verified by AST test).

---

## 3. Uplift Evaluation: Qini & Predicted vs. True Synthetic Uplift (5-Seed Mean ± Std)

| Arm (vs. `reminder`) | Qini AUQC (Booked) | Qini AUQC (Retained) | Pred Uplift | True Uplift | Pearson `r` | RMSE | Top Decile True | Bottom Quintile True |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `discount` | **+22.56 ± 6.66** | +5.90 ± 3.88 | +0.0835 ± 0.0056 | +0.0796 | 0.2723 ± 0.0278 | 0.0962 | **+0.1049** | +0.0442 |
| `proof_flex_slot` | -3.00 ± 9.39 | +4.76 ± 18.33 | +0.0563 ± 0.0042 | +0.0478 | 0.2119 ± 0.0349 | 0.0754 | **+0.0708** | +0.0387 |
| `advisor_call` | -4.07 ± 2.95 | -2.18 ± 4.52 | -0.0478 ± 0.0036 | -0.0451 | **0.2986 ± 0.0338** | 0.0760 | -0.0177 | -0.0688 |

- **Interpretation**: `discount` has the strongest heterogeneous booking uplift (`AUQC = +22.56`, top decile `+10.5 pp` vs. bottom quintile `+4.4 pp`). `proof_flex_slot` has positive uplift across most segments (`+4.8 pp` overall, `+7.1 pp` top decile), making its Qini curve flatter relative to random while still delivering high net value because it avoids the `$25` discount cost. `advisor_call` has negative average uplift (`-4.5 pp`), so blanket calling is harmful and must be restricted to narrow high-need windows.

---

## 4. Segment Uplift Breakdown (`seed = 42`, Eval-Only Ground Truth)

- **Out-of-Warranty (`warranty_active=0`, `n = 17,134`)**: `discount` true uplift `+0.1011` (pred `+0.1233`); `proof_flex_slot` `+0.0542` (pred `+0.0733`).
- **In-Warranty (`warranty_active=1`, `n = 7,603`)**: `discount` true uplift drops to `+0.0311` (pred `+0.0060`) — the T-Learner correctly avoids wasting `$25` discounts on in-warranty vehicles.

---

## 5. Exact Net-Value Formula & Four-Policy Replay (`n = 24,737`, `seed = 42` & 5-Seed)

$$\text{NV}(a \text{ vs reminder}) = P(\text{book} \mid a)\,P(\text{attend} \mid \text{book})\,(\text{margin} - \text{discount}) - P(\text{book} \mid \text{reminder})\,P(\text{attend} \mid \text{book})\,\text{margin} - \text{extra\_contact\_cost}$$

| Policy (`seed = 42`) | Targeted | Action Mix (`rem / flex / disc / call`) | GT Inc. Completions | GT Discount Cost | Contact Cost | GT Inc. Net Contribution | Net / Eligible | 95% Clustered CI |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `blanket_reminder` | 0 | `24,737 / 0 / 0 / 0` | 0.0 | $0.00 | $0.00 | **$0.00** | $0.00 | `[$0, $0]` |
| `blanket_discount` | 23,629 | `1,108 / 0 / 23,629 / 0` | +1,255.3 | $229,751.57 | $0.00 | **-$79,112.05** | -$3.20 | `[$-82,300, $-75,830]` |
| `risk_targeted` | 16,020 | `8,717 / 0 / 15,641 / 379` | +1,175.5 | $115,250.94 | $3,032.00 | **+$22,774.47** | +$0.92 | `[+$21,175, +$24,517]` |
| `uplift_targeted` | 18,589 | `6,148 / 12,036 / 6,424 / 129` | +1,185.8 | $34,396.20 | $25,104.00 | **+$82,795.07** | **+$3.35** | **`[+$80,948, +$84,467]`** |

- **5-Seed `uplift_targeted` Stability**: **`+$82,786.62 ± $1,856.19`** (`gt_inc_completed_services = +1,168.14 ± 28.46`), outperforming `risk_targeted` by **`+$60,022.86`** (`95% CI [+$57,841.15, +$61,964.80]`).

---

## 6. Limitations, Artifacts & Verification
- **Limitations**: Synthetic DGP; replay uses `DEFAULT_MARGIN = $120` and `DEFAULT_ATTEND_RATE = 0.80` for policy scoring while evaluating realized ground truth with per-arm `true_p_attend_{a}`; T-Learner uses CatBoost only (no doubly-robust/causal-forest learner yet).
- **Artifacts**: `v2/artifacts/models/t_learner_seed42.joblib`, `v2/artifacts/phase7/phase7_summary.json`, `qini_per_seed.csv`, `pred_vs_true_per_seed.csv`, `policy_replay_per_seed.csv`, `segment_uplift.csv`, and 4 plots in `v2/artifacts/phase7/plots/`.
- **Pytest**: `.\.venv\Scripts\python.exe -m pytest v2/tests/ -v` → **35 passed in 54.80s** (0 failures, 0 skipped).
