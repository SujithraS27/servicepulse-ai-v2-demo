"""Uplift evaluation (Qini, predicted-vs-true) and 4-policy net-value replay for V2."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from v2.config import ACTIONS, DEFAULT_SEED, DEFAULT_V2_GT_PATH, FIXED_DISCOUNT_AMOUNT

DEFAULT_MARGIN: float = 120.0
DEFAULT_ATTEND_RATE: float = 0.80
ADVISOR_DAILY_CAPACITY: int = 20

ACTION_COSTS: Dict[str, Tuple[float, float]] = {
    "none": (0.0, 0.0),
    "reminder": (0.0, 0.0),
    "proof_flex_slot": (0.0, 2.0),
    "discount": (FIXED_DISCOUNT_AMOUNT, 0.0),
    "advisor_call": (0.0, 8.0),
}


def compute_net_value(
    p_book_action: float,
    p_book_reminder: float,
    attend_rate: float = DEFAULT_ATTEND_RATE,
    margin: float = DEFAULT_MARGIN,
    discount_cost: float = 0.0,
    extra_contact_cost: float = 0.0,
) -> float:
    """Exact approved incremental net-value formula vs. reminder-only baseline (Override 3).

    Net Value(a vs reminder) =
        P(book|a) * P(attend|book) * (margin - discount_cost)
      - P(book|reminder) * P(attend|book) * margin
      - extra_contact_cost
    """
    return float(
        p_book_action * attend_rate * (margin - discount_cost)
        - p_book_reminder * attend_rate * margin
        - extra_contact_cost
    )


def compute_qini_curve(
    y_outcome: np.ndarray,
    is_treated: np.ndarray,
    uplift_pred: np.ndarray,
    n_bins: int = 20,
) -> Dict[str, Any]:
    """Compute observed-data Qini curve and AUQC (Area Under Qini Curve over random)."""
    order = np.argsort(-uplift_pred, kind="mergesort")
    y_s = np.asarray(y_outcome, dtype=float)[order]
    t_s = np.asarray(is_treated, dtype=int)[order]

    n_tot = len(y_s)
    n_t_tot = int(t_s.sum())
    n_c_tot = n_tot - n_t_tot
    if n_t_tot == 0 or n_c_tot == 0:
        return {"fractions": [0.0, 1.0], "qini_values": [0.0, 0.0], "auqc": 0.0, "overall_gain": 0.0}

    cum_t = np.cumsum(t_s)
    cum_c = np.cumsum(1 - t_s)
    cum_y_t = np.cumsum(y_s * t_s)
    cum_y_c = np.cumsum(y_s * (1 - t_s))

    with np.errstate(divide="ignore", invalid="ignore"):
        qini_all = np.where(cum_c > 0, cum_y_t - cum_y_c * (cum_t / cum_c), 0.0)

    overall_gain = float(qini_all[-1])
    sample_idx = np.unique(np.linspace(0, n_tot - 1, n_bins, dtype=int))
    fractions = [0.0] + [float((i + 1) / n_tot) for i in sample_idx]
    qini_vals = [0.0] + [float(qini_all[i]) for i in sample_idx]
    rand_vals = [f * overall_gain for f in fractions]

    auqc = float(np.trapz(np.asarray(qini_vals) - np.asarray(rand_vals), fractions))
    return {
        "fractions": fractions,
        "qini_values": qini_vals,
        "random_values": rand_vals,
        "auqc": auqc,
        "overall_gain": overall_gain,
    }


def evaluate_predicted_vs_true_uplift(
    test_tw_ids: np.ndarray,
    pred_book_uplift: Dict[str, np.ndarray],
    gt_path: Path | str = DEFAULT_V2_GT_PATH,
) -> Dict[str, Any]:
    """Evaluation-only comparison of predicted booking uplift vs. isolated ground truth."""
    with gzip.open(gt_path, "rt", encoding="utf-8") as gz:
        gt = pd.read_csv(gz)
    gt_idx = gt.set_index("tw_id").loc[test_tw_ids]

    out: Dict[str, Any] = {}
    for a in ["proof_flex_slot", "discount", "advisor_call"]:
        true_tau = (gt_idx[f"true_p_book_{a}"] - gt_idx["true_p_book_reminder"]).to_numpy(dtype=float)
        pred_tau = np.asarray(pred_book_uplift[a], dtype=float)
        pearson_r = float(np.corrcoef(pred_tau, true_tau)[0, 1]) if np.std(pred_tau) > 0 else 0.0
        rmse = float(np.sqrt(np.mean((pred_tau - true_tau) ** 2)))

        order = np.argsort(-pred_tau)
        n = len(order)
        top10 = float(true_tau[order[: max(1, n // 10)]].mean())
        top20 = float(true_tau[order[: max(1, n // 5)]].mean())
        bot20 = float(true_tau[order[-max(1, n // 5) :]].mean())

        out[a] = {
            "mean_pred_uplift": round(float(pred_tau.mean()), 4),
            "mean_true_uplift": round(float(true_tau.mean()), 4),
            "pearson_r": round(pearson_r, 4),
            "rmse": round(rmse, 4),
            "top_decile_true_uplift": round(top10, 4),
            "top_quintile_true_uplift": round(top20, 4),
            "bottom_quintile_true_uplift": round(bot20, 4),
        }
    return out


def replay_four_policies(
    test_df: pd.DataFrame,
    pred_p_book: Dict[str, np.ndarray],
    churn_risk_p_skip: np.ndarray,
    *,
    gt_path: Path | str = DEFAULT_V2_GT_PATH,
    margin: float = DEFAULT_MARGIN,
    attend_rate: float = DEFAULT_ATTEND_RATE,
    advisor_daily_cap: int = ADVISOR_DAILY_CAPACITY,
    n_boot: int = 300,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Evaluate 4 retention policies on mature test windows with consent, Sleeping-Dog suppression & capacity rules."""
    import sqlite3
    from v2.config import V2_ROOT

    with gzip.open(gt_path, "rt", encoding="utf-8") as gz:
        gt = pd.read_csv(gz).set_index("tw_id").loc[test_df["tw_id"].to_numpy()]

    n = len(test_df)
    if "opted_out" in test_df.columns:
        opted_out = (test_df["opted_out"].fillna(0).to_numpy() == 1)
    else:
        clean_db = V2_ROOT / "db" / "processed" / "servicepulse_v2_clean.db"
        if clean_db.exists():
            conn = sqlite3.connect(f"file:{clean_db.as_posix()}?mode=ro", uri=True)
            try:
                opt_df = pd.read_sql_query(
                    "SELECT customer_id, MAX(opted_out) AS opted_out FROM contact_preference_events GROUP BY customer_id",
                    conn,
                )
            finally:
                conn.close()
            opt_map = dict(zip(opt_df["customer_id"].astype(int), opt_df["opted_out"].astype(int)))
            opted_out = np.array([opt_map.get(int(cid), 0) == 1 for cid in test_df["customer_id"].to_numpy()], dtype=bool)
        else:
            opted_out = (
                (test_df["sms_consent"] == 0)
                & (test_df["email_consent"] == 0)
                & (test_df["call_consent"] == 0)
            ).to_numpy()

    has_digital = ((test_df["sms_consent"] == 1) | (test_df["email_consent"] == 1)).to_numpy() & (~opted_out)
    has_call = (test_df["call_consent"] == 1).to_numpy() & (~opted_out)
    dealer_obs_keys = list(zip(test_df["dealership_id"].to_numpy(), test_df["observation_date"].to_numpy()))

    # Predicted Sleeping Dogs from 5-arm T-learner booking uplift vs. reminder
    p_rem = np.asarray(pred_p_book["reminder"], dtype=float)
    uplift_mat = np.vstack([np.asarray(pred_p_book[a], dtype=float) - p_rem for a in ("proof_flex_slot", "discount", "advisor_call")])
    min_up = np.min(uplift_mat, axis=0)
    max_up = np.max(uplift_mat, axis=0)
    sleeping_dog = (min_up <= -0.02) & (max_up <= 0.01)

    # Compute model-estimated NV(a vs reminder) for every action
    est_nv: Dict[str, np.ndarray] = {}
    for a in ACTIONS:
        d_cost, c_cost = ACTION_COSTS[a]
        est_nv[a] = np.array([
            compute_net_value(pred_p_book[a][i], pred_p_book["reminder"][i], attend_rate, margin, d_cost, c_cost)
            for i in range(n)
        ])

    policies: Dict[str, np.ndarray] = {}
    # 1. Blanket reminder (baseline comparator)
    policies["blanket_reminder"] = np.full(n, "reminder", dtype=object)

    # 2. Blanket discount (consent-gated; opted-out suppressed to none)
    policies["blanket_discount"] = np.where(opted_out, "none", np.where(has_digital, "discount", "reminder"))

    # 3. Risk-targeted (uses churn risk P(skip | reminder) >= 0.65; opted-out suppressed to none)
    risk_act = np.full(n, "reminder", dtype=object)
    high_risk = churn_risk_p_skip >= 0.65
    risk_act[high_risk & has_digital] = "discount"
    risk_act[high_risk & (~has_digital) & has_call] = "advisor_call"
    risk_act[opted_out] = "none"
    policies["risk_targeted"] = risk_act

    # 4. Uplift-targeted: suppress all contact ('none') for opted-out & predicted Sleeping Dogs;
    # for NV <= 0 keep standard service reminder ('reminder'); else argmax positive-NV subject to consent + capacity
    uplift_act = np.full(n, "reminder", dtype=object)
    best_a_per_row = []
    best_nv_per_row = np.zeros(n, dtype=float)
    for i in range(n):
        if opted_out[i] or sleeping_dog[i]:
            best_a_per_row.append("none")
            best_nv_per_row[i] = -1e9
            continue
        candidates = ["reminder"]
        if has_digital[i]:
            candidates.extend(["proof_flex_slot", "discount"])
        if has_call[i]:
            candidates.append("advisor_call")
        best_c = max(candidates, key=lambda c: est_nv[c][i])
        if est_nv[best_c][i] <= 0.0:
            best_c = "reminder"
        best_a_per_row.append(best_c)
        best_nv_per_row[i] = est_nv[best_c][i]

    order_nv = np.argsort(-best_nv_per_row)
    advisor_counts: Dict[Tuple[Any, Any], int] = {}
    for i in order_nv:
        chosen = best_a_per_row[i]
        if chosen == "advisor_call":
            k = dealer_obs_keys[i]
            used = advisor_counts.get(k, 0)
            if used >= advisor_daily_cap:
                cands = ["reminder"] + (["proof_flex_slot", "discount"] if has_digital[i] else [])
                chosen = max(cands, key=lambda c: est_nv[c][i])
                if est_nv[chosen][i] <= 0.0:
                    chosen = "reminder"
            else:
                advisor_counts[k] = used + 1
        uplift_act[i] = chosen
    policies["uplift_targeted"] = uplift_act

    # Evaluate each policy under BOTH model estimates and isolated ground-truth outcomes
    gt_p_book = {a: gt[f"true_p_book_{a}"].to_numpy(dtype=float) for a in ACTIONS}
    gt_p_attend = {a: gt[f"true_p_attend_{a}"].to_numpy(dtype=float) for a in ACTIONS}

    policy_reports: Dict[str, Any] = {}
    row_net_contrib_gt: Dict[str, np.ndarray] = {}

    for pol_name, acts in policies.items():
        inc_nv_gt = np.zeros(n, dtype=float)
        inc_nv_model = np.zeros(n, dtype=float)
        pred_books = np.zeros(n, dtype=float)
        pred_attends = np.zeros(n, dtype=float)
        disc_costs = np.zeros(n, dtype=float)
        cont_costs = np.zeros(n, dtype=float)
        gt_comp_delta = np.zeros(n, dtype=float)

        for i in range(n):
            a = acts[i]
            d_cost, c_cost = ACTION_COSTS[a]
            disc_costs[i] = d_cost * gt_p_book[a][i] * gt_p_attend[a][i]
            cont_costs[i] = c_cost
            pred_books[i] = pred_p_book[a][i]
            pred_attends[i] = pred_p_book[a][i] * attend_rate
            inc_nv_model[i] = est_nv[a][i]

            # Ground-truth incremental completed services & net value vs blanket_reminder
            comp_a = gt_p_book[a][i] * gt_p_attend[a][i]
            comp_rem = gt_p_book["reminder"][i] * gt_p_attend["reminder"][i]
            gt_comp_delta[i] = comp_a - comp_rem
            inc_nv_gt[i] = comp_a * (margin - d_cost) - comp_rem * margin - c_cost

        row_net_contrib_gt[pol_name] = inc_nv_gt
        action_dist = {a: int(np.sum(acts == a)) for a in ACTIONS}
        n_targeted = int(np.sum(np.isin(acts, ["proof_flex_slot", "discount", "advisor_call"])))

        policy_reports[pol_name] = {
            "eligible_windows": n,
            "targeted_non_reminder": n_targeted,
            "action_distribution": action_dist,
            "model_expected_bookings": round(float(pred_books.sum()), 1),
            "model_expected_attendance": round(float(pred_attends.sum()), 1),
            "model_inc_net_contribution": round(float(inc_nv_model.sum()), 2),
            "gt_inc_completed_services": round(float(gt_comp_delta.sum()), 2),
            "gt_gross_inc_revenue": round(float(gt_comp_delta.sum() * margin), 2),
            "gt_discount_cost": round(float(disc_costs.sum()), 2),
            "contact_cost": round(float(cont_costs.sum()), 2),
            "gt_inc_net_contribution": round(float(inc_nv_gt.sum()), 2),
            "gt_net_per_eligible": round(float(inc_nv_gt.mean()), 4),
            "gt_net_per_targeted": round(float(inc_nv_gt.sum() / n_targeted), 4) if n_targeted > 0 else 0.0,
        }

    # Customer-clustered 95% bootstrap CIs on gt_inc_net_contribution & paired uplift_vs_risk
    cids = test_df["customer_id"].to_numpy()
    _, inv = np.unique(cids, return_inverse=True)
    n_cl = int(inv.max()) + 1
    cl_sums = {
        pol: np.bincount(inv, weights=row_net_contrib_gt[pol], minlength=n_cl)
        for pol in policies
    }
    diff_up_risk = cl_sums["uplift_targeted"] - cl_sums["risk_targeted"]

    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, n_cl, size=(n_boot, n_cl))
    clustered_ci: Dict[str, Any] = {}
    for pol in policies:
        b_tot = cl_sums[pol][idx_b].sum(axis=1)
        clustered_ci[pol] = {
            "mean": round(float(b_tot.mean()), 2),
            "ci_low": round(float(np.quantile(b_tot, 0.025)), 2),
            "ci_high": round(float(np.quantile(b_tot, 0.975)), 2),
        }
    b_diff = diff_up_risk[idx_b].sum(axis=1)
    clustered_ci["uplift_minus_risk"] = {
        "mean": round(float(b_diff.mean()), 2),
        "ci_low": round(float(np.quantile(b_diff, 0.025)), 2),
        "ci_high": round(float(np.quantile(b_diff, 0.975)), 2),
    }

    return {"policies": policy_reports, "clustered_ci_95": clustered_ci}
