"""End-to-end Phase 7 orchestrator: 5-seed T-Learner uplift, Qini, predicted-vs-true & 4-policy replay."""

from __future__ import annotations

import gzip
import json
import time as time_mod
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v2.config import DEFAULT_SEED, DEFAULT_V2_GT_PATH, EVAL_SEEDS, V2_ROOT
from v2.evaluation.uplift_metrics import (
    compute_net_value,
    compute_qini_curve,
    evaluate_predicted_vs_true_uplift,
    replay_four_policies,
)
from v2.models.churn_pipeline import MODELS_ARTIFACT_DIR as CHURN_MODELS_DIR
from v2.models.uplift_pipeline import (
    MODELS_ARTIFACT_DIR,
    UPLIFT_ARMS,
    load_all_arm_mature_windows,
    save_t_learner,
    train_five_arm_t_learner,
)

PHASE7_DIR = V2_ROOT / "artifacts" / "phase7"
PLOTS_DIR = PHASE7_DIR / "plots"


def run_phase7_pipeline() -> Dict[str, Any]:
    t0 = time_mod.perf_counter()
    PHASE7_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Mandatory sanity check on net-value formula
    nv_flex_check = compute_net_value(0.52, 0.35, attend_rate=0.80, margin=100.0, discount_cost=0.0, extra_contact_cost=0.0)
    nv_disc_check = compute_net_value(0.58, 0.35, attend_rate=0.80, margin=100.0, discount_cost=25.0, extra_contact_cost=0.0)
    assert abs(nv_flex_check - 13.6) < 1e-9, f"Sanity check failed: {nv_flex_check}"
    assert abs(nv_disc_check - 6.8) < 1e-9, f"Sanity check failed: {nv_disc_check}"

    df, predictors = load_all_arm_mature_windows()
    te_df = df[df["split"] == "test"].copy()
    te_df.reset_index(drop=True, inplace=True)
    X_te = te_df[predictors]
    te_tw_ids = te_df["tw_id"].to_numpy()

    # Load Phase 5 calibrated churn risk for risk_targeted policy baseline
    churn_bundle = joblib.load(CHURN_MODELS_DIR / "churn_bundle_seed42.joblib")
    churn_risk_te = churn_bundle["catboost"]["wrapper"].predict_calibrated_proba(X_te)

    qini_rows: List[Dict[str, Any]] = []
    pvt_rows: List[Dict[str, Any]] = []
    policy_rows: List[Dict[str, Any]] = []
    seed42_qini: Dict[str, Any] = {}
    seed42_preds: Dict[str, Any] = {}
    seed42_replay: Dict[str, Any] = {}

    for seed in EVAL_SEEDS:
        tl = train_five_arm_t_learner(df, predictors, split_col="split", seed=seed)
        if seed == DEFAULT_SEED:
            save_t_learner(tl, MODELS_ARTIFACT_DIR / "t_learner_seed42.joblib")

        up_out = tl.predict_uplift_vs_reminder(X_te)
        p_book = up_out["p_book"]
        book_uplift = up_out["book_uplift"]

        # Qini on observed booking outcomes (arm vs reminder)
        for arm in UPLIFT_ARMS:
            sub_m = te_df["assigned_action"].isin([arm, "reminder"]).to_numpy()
            y_b = te_df.loc[sub_m, "booked"].to_numpy(dtype=int)
            y_ret = (1 - te_df.loc[sub_m, "skip"].to_numpy(dtype=int))
            is_tr = (te_df.loc[sub_m, "assigned_action"] == arm).to_numpy(dtype=int)
            tau_b = book_uplift[arm][sub_m]

            q_book = compute_qini_curve(y_b, is_tr, tau_b)
            q_ret = compute_qini_curve(y_ret, is_tr, up_out["skip_reduction"][arm][sub_m])
            qini_rows.append({
                "seed": seed,
                "arm": arm,
                "auqc_booked": round(q_book["auqc"], 2),
                "overall_gain_booked": round(q_book["overall_gain"], 2),
                "auqc_retained": round(q_ret["auqc"], 2),
                "overall_gain_retained": round(q_ret["overall_gain"], 2),
            })
            if seed == DEFAULT_SEED:
                seed42_qini[arm] = q_book

        # Predicted vs true synthetic uplift
        pvt = evaluate_predicted_vs_true_uplift(te_tw_ids, book_uplift)
        for arm in UPLIFT_ARMS:
            pvt_rows.append({"seed": seed, "arm": arm, **pvt[arm]})

        # 4-policy replay
        rep = replay_four_policies(te_df, p_book, churn_risk_te, seed=seed)
        for pol_name, p_met in rep["policies"].items():
            policy_rows.append({
                "seed": seed,
                "policy": pol_name,
                "eligible_windows": p_met["eligible_windows"],
                "targeted_non_reminder": p_met["targeted_non_reminder"],
                "gt_inc_completed_services": p_met["gt_inc_completed_services"],
                "gt_gross_inc_revenue": p_met["gt_gross_inc_revenue"],
                "gt_discount_cost": p_met["gt_discount_cost"],
                "contact_cost": p_met["contact_cost"],
                "gt_inc_net_contribution": p_met["gt_inc_net_contribution"],
                "gt_net_per_eligible": p_met["gt_net_per_eligible"],
                "gt_net_per_targeted": p_met["gt_net_per_targeted"],
            })

        if seed == DEFAULT_SEED:
            seed42_preds = up_out
            seed42_replay = rep

    qini_df = pd.DataFrame(qini_rows)
    pvt_df = pd.DataFrame(pvt_rows)
    pol_df = pd.DataFrame(policy_rows)
    qini_df.to_csv(PHASE7_DIR / "qini_per_seed.csv", index=False)
    pvt_df.to_csv(PHASE7_DIR / "pred_vs_true_per_seed.csv", index=False)
    pol_df.to_csv(PHASE7_DIR / "policy_replay_per_seed.csv", index=False)

    # 5-seed summaries
    qini_summary = {
        arm: {
            col: {"mean": round(float(qini_df[qini_df["arm"] == arm][col].mean()), 2), "std": round(float(qini_df[qini_df["arm"] == arm][col].std(ddof=1)), 2)}
            for col in ["auqc_booked", "overall_gain_booked", "auqc_retained"]
        }
        for arm in UPLIFT_ARMS
    }
    pvt_summary = {
        arm: {
            col: {"mean": round(float(pvt_df[pvt_df["arm"] == arm][col].mean()), 4), "std": round(float(pvt_df[pvt_df["arm"] == arm][col].std(ddof=1)), 4)}
            for col in ["mean_pred_uplift", "mean_true_uplift", "pearson_r", "rmse", "top_decile_true_uplift", "top_quintile_true_uplift", "bottom_quintile_true_uplift"]
        }
        for arm in UPLIFT_ARMS
    }
    pol_summary = {
        pol: {
            col: {"mean": round(float(pol_df[pol_df["policy"] == pol][col].mean()), 2), "std": round(float(pol_df[pol_df["policy"] == pol][col].std(ddof=1)), 2)}
            for col in ["targeted_non_reminder", "gt_inc_completed_services", "gt_discount_cost", "contact_cost", "gt_inc_net_contribution"]
        }
        for pol in ["blanket_reminder", "blanket_discount", "risk_targeted", "uplift_targeted"]
    }

    # Segment uplift breakdown (seed 42, evaluation-only ground truth)
    with gzip.open(DEFAULT_V2_GT_PATH, "rt", encoding="utf-8") as gz:
        gt = pd.read_csv(gz).set_index("tw_id").loc[te_tw_ids]
    seg_df = te_df[["tw_id", "warranty_active_flag", "dealership_id"]].copy()
    seg_df["history_group"] = np.where(te_df["days_since_last_service"].isna(), "no_prior_ro", "has_prior_ro")
    for arm in UPLIFT_ARMS:
        seg_df[f"pred_{arm}"] = seed42_preds["book_uplift"][arm]
        seg_df[f"true_{arm}"] = (gt[f"true_p_book_{arm}"] - gt["true_p_book_reminder"]).to_numpy(dtype=float)

    seg_rows: List[Dict[str, Any]] = []
    for dim in ["warranty_active_flag", "history_group", "dealership_id"]:
        for val, grp in seg_df.groupby(dim):
            r = {"dimension": dim, "segment": str(val), "n": int(len(grp))}
            for arm in UPLIFT_ARMS:
                r[f"pred_{arm}"] = round(float(grp[f"pred_{arm}"].mean()), 4)
                r[f"true_{arm}"] = round(float(grp[f"true_{arm}"].mean()), 4)
            seg_rows.append(r)
    pd.DataFrame(seg_rows).to_csv(PHASE7_DIR / "segment_uplift.csv", index=False)

    # Plots
    # 1. Qini curves
    plt.figure(figsize=(7.5, 5))
    for arm in UPLIFT_ARMS:
        qc = seed42_qini[arm]
        plt.plot(qc["fractions"], qc["qini_values"], marker="o", markersize=3, label=f"{arm} (AUQC={qc['auqc']:.1f})")
    plt.plot([0, 1], [0, seed42_qini["proof_flex_slot"]["overall_gain"]], "k--", alpha=0.5, label="Random (flex ref)")
    plt.xlabel("Targeted Population Fraction")
    plt.ylabel("Cumulative Incremental Bookings")
    plt.title("Observed-Data Qini Curves by Arm vs. Reminder (Seed 42 Test)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "qini_curves.png", dpi=150)
    plt.close()

    # 2. Predicted vs True Uplift scatter (2,500 sample)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    sample_idx = np.linspace(0, len(te_df) - 1, 2000, dtype=int)
    for ax, arm in zip(axes, UPLIFT_ARMS):
        xp = seed42_preds["book_uplift"][arm][sample_idx]
        yt = (gt[f"true_p_book_{arm}"] - gt["true_p_book_reminder"]).to_numpy(dtype=float)[sample_idx]
        ax.scatter(xp, yt, s=6, alpha=0.35)
        lims = [min(xp.min(), yt.min()), max(xp.max(), yt.max())]
        ax.plot(lims, lims, "r--", linewidth=1)
        ax.set_xlabel("Predicted Booking Uplift")
        ax.set_ylabel("True Synthetic Uplift")
        ax.set_title(f"{arm} (r={pvt_summary[arm]['pearson_r']['mean']:.3f})")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "pred_vs_true_uplift.png", dpi=150)
    plt.close()

    # 3. Decile uplift chart
    plt.figure(figsize=(8, 4.5))
    for arm in UPLIFT_ARMS:
        xp = seed42_preds["book_uplift"][arm]
        yt = (gt[f"true_p_book_{arm}"] - gt["true_p_book_reminder"]).to_numpy(dtype=float)
        df_d = pd.DataFrame({"pred": xp, "true": yt})
        df_d["decile"] = pd.qcut(-df_d["pred"], q=10, labels=range(1, 11))
        means = df_d.groupby("decile", observed=False)["true"].mean()
        plt.plot(range(1, 11), means.values, marker="o", label=arm)
    plt.axhline(0.0, color="k", linestyle="--", alpha=0.5)
    plt.xlabel("Predicted Uplift Decile (1 = Highest)")
    plt.ylabel("Mean True Booking Uplift")
    plt.title("True Synthetic Uplift by Predicted Uplift Decile (Seed 42 Test)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "decile_uplift.png", dpi=150)
    plt.close()

    # 4. Policy Net Contribution
    plt.figure(figsize=(8, 4.5))
    pol_names = ["blanket_reminder", "blanket_discount", "risk_targeted", "uplift_targeted"]
    means_p = [pol_summary[p]["gt_inc_net_contribution"]["mean"] for p in pol_names]
    stds_p = [pol_summary[p]["gt_inc_net_contribution"]["std"] for p in pol_names]
    colors = ["gray", "crimson", "darkorange", "seagreen"]
    plt.bar(pol_names, means_p, yerr=stds_p, capsize=5, color=colors)
    plt.axhline(0.0, color="k", linewidth=0.8)
    plt.ylabel("Incremental Net Contribution ($ vs. Blanket Reminder)")
    plt.title("Four-Policy Net-Value Replay (5-Seed Mean ± Std, Synthetic Ground Truth)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "policy_net_value.png", dpi=150)
    plt.close()

    elapsed = round(time_mod.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "sanity_check": {"proof_flex_slot": round(nv_flex_check, 2), "discount": round(nv_disc_check, 2)},
        "test_windows": int(len(te_df)),
        "qini_5seed_summary": qini_summary,
        "pred_vs_true_5seed_summary": pvt_summary,
        "policy_replay_5seed_summary": pol_summary,
        "seed42_policy_replay": seed42_replay,
        "seed42_qini_curves": seed42_qini,
    }
    (PHASE7_DIR / "phase7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_phase7_pipeline()
    print(json.dumps(res, indent=2))
