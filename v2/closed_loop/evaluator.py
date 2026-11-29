"""Monthly holdout vs policy evaluation, customer-clustered CIs, and IPW Qini."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def evaluate_monthly_holdout(
    month_logs_df: pd.DataFrame,
    *,
    seed: int = 42,
    n_boot: int = 200,
) -> Dict[str, Any]:
    """Compare 90% policy group vs 10% holdout group with customer-clustered 95% CIs."""
    pol = month_logs_df[month_logs_df["group"] == "policy"]
    hold = month_logs_df[month_logs_df["group"] == "holdout"]

    n_pol = int(len(pol))
    n_hold = int(len(hold))

    pol_comp = float(pol["realized_completed"].mean()) if n_pol > 0 else 0.0
    hold_comp = float(hold["realized_completed"].mean()) if n_hold > 0 else 0.0
    lift = pol_comp - hold_comp
    inc_comp = lift * n_pol

    pol_nv = float(pol["realized_net_value"].mean()) if n_pol > 0 else 0.0
    hold_nv = float(hold["realized_net_value"].mean()) if n_hold > 0 else 0.0
    inc_nv = (pol_nv - hold_nv) * n_pol
    exp_cost = float(pol["exploration_cost"].sum()) if n_pol > 0 else 0.0

    # Customer-clustered bootstrap 95% CIs
    rng = np.random.default_rng(seed)
    pol_cids = pol["customer_id"].to_numpy()
    hold_cids = hold["customer_id"].to_numpy()

    _, pol_inv = np.unique(pol_cids, return_inverse=True)
    _, hold_inv = np.unique(hold_cids, return_inverse=True)

    n_pol_cl = int(pol_inv.max()) + 1 if n_pol > 0 else 0
    n_hold_cl = int(hold_inv.max()) + 1 if n_hold > 0 else 0

    pol_comp_arr = pol["realized_completed"].to_numpy(dtype=float)
    pol_nv_arr = pol["realized_net_value"].to_numpy(dtype=float)
    hold_comp_arr = hold["realized_completed"].to_numpy(dtype=float)
    hold_nv_arr = hold["realized_net_value"].to_numpy(dtype=float)

    pol_cl_rows = [np.where(pol_inv == c)[0] for c in range(n_pol_cl)]
    hold_cl_rows = [np.where(hold_inv == c)[0] for c in range(n_hold_cl)]

    boot_lift: List[float] = []
    boot_inc_comp: List[float] = []
    boot_inc_nv: List[float] = []

    if n_pol_cl > 0 and n_hold_cl > 0:
        for _ in range(n_boot):
            p_sample = np.concatenate([pol_cl_rows[c] for c in rng.integers(0, n_pol_cl, size=n_pol_cl)])
            h_sample = np.concatenate([hold_cl_rows[c] for c in rng.integers(0, n_hold_cl, size=n_hold_cl)])
            p_c = float(pol_comp_arr[p_sample].mean())
            h_c = float(hold_comp_arr[h_sample].mean())
            b_lift = p_c - h_c
            boot_lift.append(b_lift)
            boot_inc_comp.append(b_lift * len(p_sample))
            boot_inc_nv.append((float(pol_nv_arr[p_sample].mean()) - float(hold_nv_arr[h_sample].mean())) * len(p_sample))

    def _ci(arr: List[float], point: float) -> Dict[str, float]:
        if not arr:
            return {"point": round(point, 4), "ci_low": round(point, 4), "ci_high": round(point, 4)}
        lo, hi = np.quantile(np.asarray(arr, dtype=float), [0.025, 0.975])
        return {"point": round(point, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}

    return {
        "policy_size": n_pol,
        "holdout_size": n_hold,
        "policy_completion_rate": round(pol_comp, 4),
        "holdout_completion_rate": round(hold_comp, 4),
        "completion_rate_lift": _ci(boot_lift, lift),
        "incremental_completions": _ci(boot_inc_comp, inc_comp),
        "exploration_cost": round(exp_cost, 2),
        "policy_mean_net_value": round(pol_nv, 2),
        "holdout_mean_net_value": round(hold_nv, 2),
        "incremental_net_value": _ci(boot_inc_nv, inc_nv),
        "explored_count": int(pol["is_explored"].sum()) if n_pol > 0 else 0,
        "guardrail_blocked_count": int(pol["guardrail_blocked"].sum()) if n_pol > 0 else 0,
    }


def evaluate_heldout_ipw_qini(
    eval_df: pd.DataFrame,
    pred_uplift_score: np.ndarray,
    *,
    min_samples: int = 200,
) -> Dict[str, Any]:
    """Compute held-out IPW Qini / AUQC on logged policy observations with overlap."""
    if len(eval_df) < min_samples:
        return {"available": False, "reason": f"insufficient_samples({len(eval_df)}<{min_samples})"}

    treated = (eval_df["chosen_action"] != "reminder") & (eval_df["chosen_action"] != "none")
    control = eval_df["chosen_action"] == "reminder"
    valid = (treated | control) & (eval_df["propensity"] > 0.0)
    sub = eval_df[valid].copy()
    if len(sub) < min_samples or int(treated[valid].sum()) < 30 or int(control[valid].sum()) < 30:
        return {"available": False, "reason": "insufficient_treatment_control_overlap"}

    scores = np.asarray(pred_uplift_score, dtype=float)[valid.to_numpy()]
    t_ind = (sub["chosen_action"] != "reminder").to_numpy(dtype=float)
    y_obs = sub["realized_completed"].to_numpy(dtype=float)
    w_ipw = 1.0 / np.clip(sub["propensity"].to_numpy(dtype=float), 1e-4, 1.0)

    order = np.argsort(-scores)
    t_ord = t_ind[order]
    y_ord = y_obs[order]
    w_ord = w_ipw[order]

    cum_wt_t = np.cumsum(w_ord * t_ord)
    cum_wt_c = np.cumsum(w_ord * (1.0 - t_ord))
    cum_y_t = np.cumsum(w_ord * t_ord * y_ord)
    cum_y_c = np.cumsum(w_ord * (1.0 - t_ord) * y_ord)

    n = len(order)
    gains = np.zeros(n, dtype=float)
    for i in range(n):
        if cum_wt_t[i] > 0 and cum_wt_c[i] > 0:
            gains[i] = (cum_y_t[i] / cum_wt_t[i] - cum_y_c[i] / cum_wt_c[i]) * (i + 1)

    total_gain = float(gains[-1])
    x = np.linspace(0.0, 1.0, n)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    auqc = float(trapz_fn(gains / max(1.0, n), x))
    random_auqc = 0.5 * (total_gain / max(1.0, n))
    qini_coeff = float(auqc - random_auqc)

    return {
        "available": True,
        "n_eval": int(len(sub)),
        "n_treated": int((sub["chosen_action"] != "reminder").sum()),
        "n_control": int((sub["chosen_action"] == "reminder").sum()),
        "ipw_auqc": round(auqc, 5),
        "ipw_qini_coeff": round(qini_coeff, 5),
    }
