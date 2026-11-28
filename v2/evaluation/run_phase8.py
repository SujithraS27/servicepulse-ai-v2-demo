"""Phase 8 orchestrator: complete 5-seed paired V1 vs V2 evaluation (common-22, expanded-59, cold-start)."""

from __future__ import annotations

import json
import time as time_mod
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from v2.config import DEFAULT_SEED, EVAL_SEEDS, V2_ROOT
from v2.evaluation.paired_comparison import (
    SHARED_MODEL_FAMILIES,
    fit_and_predict_v1_fair,
    fit_and_predict_v2_fair,
    paired_clustered_bootstrap_deltas,
)
from v2.models.churn_pipeline import load_reminder_population

PHASE8_DIR = V2_ROOT / "artifacts" / "phase8"
PLOTS_DIR = PHASE8_DIR / "plots"


def _row_from_pair(seed: int, m_name: str, v1_r: Dict[str, Any], v2_r: Dict[str, Any]) -> Dict[str, Any]:
    m1_raw, m1_cal = v1_r["raw_metrics"], v1_r["cal_metrics"]
    m2_raw, m2_cal = v2_r["raw_metrics"], v2_r["cal_metrics"]
    return {
        "seed": seed,
        "model": m_name,
        "v1_calibrator": v1_r["best_calibrator"],
        "v2_calibrator": v2_r["best_calibrator"],
        "v1_thr": v1_r["threshold_val_f1"],
        "v2_thr": v2_r["threshold_val_f1"],
        "v1_pr_auc": m1_cal["pr_auc"],
        "v2_pr_auc": m2_cal["pr_auc"],
        "delta_pr_auc": m2_cal["pr_auc"] - m1_cal["pr_auc"],
        "v1_roc_auc": m1_cal["roc_auc"],
        "v2_roc_auc": m2_cal["roc_auc"],
        "delta_roc_auc": m2_cal["roc_auc"] - m1_cal["roc_auc"],
        "v1_raw_brier": m1_raw["brier"],
        "v2_raw_brier": m2_raw["brier"],
        "delta_raw_brier": m2_raw["brier"] - m1_raw["brier"],
        "v1_cal_brier": m1_cal["brier"],
        "v2_cal_brier": m2_cal["brier"],
        "delta_cal_brier": m2_cal["brier"] - m1_cal["brier"],
        "v1_cal_logloss": m1_cal["log_loss"],
        "v2_cal_logloss": m2_cal["log_loss"],
        "delta_cal_logloss": m2_cal["log_loss"] - m1_cal["log_loss"],
        "v1_cal_ece": m1_cal["ece_10bin"],
        "v2_cal_ece": m2_cal["ece_10bin"],
        "delta_cal_ece": m2_cal["ece_10bin"] - m1_cal["ece_10bin"],
        "v1_acc": m1_cal["accuracy"],
        "v2_acc": m2_cal["accuracy"],
        "delta_acc": m2_cal["accuracy"] - m1_cal["accuracy"],
        "v1_prec": m1_cal["precision"],
        "v2_prec": m2_cal["precision"],
        "v1_rec": m1_cal["recall"],
        "v2_rec": m2_cal["recall"],
        "v1_spec": m1_cal["specificity"],
        "v2_spec": m2_cal["specificity"],
        "v1_f1": m1_cal["f1"],
        "v2_f1": m2_cal["f1"],
        "delta_f1": m2_cal["f1"] - m1_cal["f1"],
    }


def _aggregate_5seed(df: pd.DataFrame) -> Dict[str, Any]:
    cols = [
        "v1_pr_auc", "v2_pr_auc", "delta_pr_auc",
        "v1_roc_auc", "v2_roc_auc", "delta_roc_auc",
        "v1_raw_brier", "v2_raw_brier", "delta_raw_brier",
        "v1_cal_brier", "v2_cal_brier", "delta_cal_brier",
        "v1_cal_logloss", "v2_cal_logloss", "delta_cal_logloss",
        "v1_cal_ece", "v2_cal_ece", "delta_cal_ece",
        "v1_acc", "v2_acc", "delta_acc",
        "v1_f1", "v2_f1", "delta_f1",
    ]
    out: Dict[str, Any] = {}
    for m_name in SHARED_MODEL_FAMILIES:
        sub = df[df["model"] == m_name]
        out[m_name] = {
            c: {"mean": round(float(sub[c].mean()), 4), "std": round(float(sub[c].std(ddof=1)), 4)}
            for c in cols
        }
    return out


def run_phase8_pipeline() -> Dict[str, Any]:
    t0 = time_mod.perf_counter()
    PHASE8_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    rem_df, predictors_59 = load_reminder_population()

    # Dynamic population verification
    split_counts = {}
    for s in ["train", "validation", "calibration", "test"]:
        sub = rem_df[rem_df["split"] == s]
        split_counts[s] = {
            "windows": int(len(sub)),
            "unique_customers": int(sub["customer_id"].nunique()),
            "prevalence": round(float(sub["skip"].mean()), 4),
        }

    te_long = rem_df[rem_df["split"] == "test"]
    y_te_long = te_long["skip"].to_numpy(dtype=int)
    cids_long = te_long["customer_id"].to_numpy()

    te_cs = rem_df[rem_df["cold_start_split"] == "test"]
    y_te_cs = te_cs["skip"].to_numpy(dtype=int)
    cids_cs = te_cs["customer_id"].to_numpy()

    common_rows: List[Dict[str, Any]] = []
    expanded_rows: List[Dict[str, Any]] = []
    cs_rows: List[Dict[str, Any]] = []

    # Collect 5-seed pooled predictions for 5-seed paired customer-clustered CIs
    pooled_long_v1: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_long_v2_exp: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_long_v2_com: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_long_y: List[np.ndarray] = []
    pooled_long_cids: List[np.ndarray] = []

    pooled_cs_v1: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_cs_v2_exp: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_cs_y: List[np.ndarray] = []
    pooled_cs_cids: List[np.ndarray] = []

    seed42_probs: Dict[str, Any] = {}

    for seed in EVAL_SEEDS:
        # 1. Longitudinal V1 (22 features)
        v1_long = fit_and_predict_v1_fair(rem_df, split_col="split", seed=seed)
        # 2. Longitudinal V2 Common-22 (same 22 features & V2 preprocessing/cal)
        v2_com = fit_and_predict_v1_fair(rem_df, split_col="split", seed=seed)
        # 3. Longitudinal V2 Expanded-59
        v2_exp = fit_and_predict_v2_fair(rem_df, predictors_59, split_col="split", seed=seed)

        # 4. Cold-Start V1 (22) vs V2 Expanded (59)
        v1_cs = fit_and_predict_v1_fair(rem_df, split_col="cold_start_split", seed=seed)
        v2_cs = fit_and_predict_v2_fair(rem_df, predictors_59, split_col="cold_start_split", seed=seed)

        pooled_long_y.append(y_te_long)
        pooled_long_cids.append(np.array([f"{seed}_{c}" for c in cids_long]))
        pooled_cs_y.append(y_te_cs)
        pooled_cs_cids.append(np.array([f"{seed}_{c}" for c in cids_cs]))

        for m_name in SHARED_MODEL_FAMILIES:
            common_rows.append(_row_from_pair(seed, m_name, v1_long[m_name], v2_com[m_name]))
            expanded_rows.append(_row_from_pair(seed, m_name, v1_long[m_name], v2_exp[m_name]))
            cs_rows.append(_row_from_pair(seed, m_name, v1_cs[m_name], v2_cs[m_name]))

            pooled_long_v1[m_name].append(v1_long[m_name]["p_te_cal"])
            pooled_long_v2_com[m_name].append(v2_com[m_name]["p_te_cal"])
            pooled_long_v2_exp[m_name].append(v2_exp[m_name]["p_te_cal"])
            pooled_cs_v1[m_name].append(v1_cs[m_name]["p_te_cal"])
            pooled_cs_v2_exp[m_name].append(v2_cs[m_name]["p_te_cal"])

        if seed == DEFAULT_SEED:
            seed42_probs = {"v1_long": v1_long, "v2_exp": v2_exp, "v1_cs": v1_cs, "v2_cs": v2_cs}

    com_df = pd.DataFrame(common_rows)
    exp_df = pd.DataFrame(expanded_rows)
    cs_df = pd.DataFrame(cs_rows)
    com_df.to_csv(PHASE8_DIR / "common_22_per_seed.csv", index=False)
    exp_df.to_csv(PHASE8_DIR / "expanded_59_per_seed.csv", index=False)
    cs_df.to_csv(PHASE8_DIR / "cold_start_paired_per_seed.csv", index=False)

    # 5-seed Customer-Clustered Paired Bootstrap 95% CIs
    all_long_y = np.concatenate(pooled_long_y)
    all_long_cids = np.concatenate(pooled_long_cids)
    all_cs_y = np.concatenate(pooled_cs_y)
    all_cs_cids = np.concatenate(pooled_cs_cids)

    paired_ci_expanded_5seed = {
        m: paired_clustered_bootstrap_deltas(
            all_long_cids,
            all_long_y,
            np.concatenate(pooled_long_v1[m]),
            np.concatenate(pooled_long_v2_exp[m]),
            thr_v1=float(exp_df[exp_df["model"] == m]["v1_thr"].mean()),
            thr_v2=float(exp_df[exp_df["model"] == m]["v2_thr"].mean()),
            n_boot=300,
            seed=42,
        )
        for m in SHARED_MODEL_FAMILIES
    }
    paired_ci_cs_5seed = {
        m: paired_clustered_bootstrap_deltas(
            all_cs_cids,
            all_cs_y,
            np.concatenate(pooled_cs_v1[m]),
            np.concatenate(pooled_cs_v2_exp[m]),
            thr_v1=float(cs_df[cs_df["model"] == m]["v1_thr"].mean()),
            thr_v2=float(cs_df[cs_df["model"] == m]["v2_thr"].mean()),
            n_boot=300,
            seed=42,
        )
        for m in SHARED_MODEL_FAMILIES
    }

    # Plots
    # 1. Common vs Expanded ROC-AUC & PR-AUC
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(SHARED_MODEL_FAMILIES))
    w = 0.25
    v1_roc = [exp_df[exp_df["model"] == m]["v1_roc_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2c_roc = [com_df[com_df["model"] == m]["v2_roc_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2e_roc = [exp_df[exp_df["model"] == m]["v2_roc_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    axes[0].bar(x - w, v1_roc, width=w, label="V1 (22 features)")
    axes[0].bar(x, v2c_roc, width=w, label="V2 Common (22)")
    axes[0].bar(x + w, v2e_roc, width=w, label="V2 Expanded (59)")
    axes[0].set_xticks(x, SHARED_MODEL_FAMILIES)
    axes[0].set_ylim(0.66, 0.74)
    axes[0].set_ylabel("5-Seed Mean Test ROC-AUC")
    axes[0].set_title("Paired ROC-AUC Comparison")
    axes[0].legend(fontsize=8)

    v1_pr = [exp_df[exp_df["model"] == m]["v1_pr_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2c_pr = [com_df[com_df["model"] == m]["v2_pr_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2e_pr = [exp_df[exp_df["model"] == m]["v2_pr_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    axes[1].bar(x - w, v1_pr, width=w, label="V1 (22 features)")
    axes[1].bar(x, v2c_pr, width=w, label="V2 Common (22)")
    axes[1].bar(x + w, v2e_pr, width=w, label="V2 Expanded (59)")
    axes[1].set_xticks(x, SHARED_MODEL_FAMILIES)
    axes[1].set_ylim(0.80, 0.86)
    axes[1].set_ylabel("5-Seed Mean Test PR-AUC")
    axes[1].set_title("Paired PR-AUC Comparison")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "common_vs_expanded_roc_pr.png", dpi=150)
    plt.close()

    # 2. Paired 5-Seed 95% CIs (Expanded - V1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, met, title in zip(axes, ["delta_pr_auc", "delta_roc_auc", "delta_brier"], ["Δ PR-AUC (V2-V1)", "Δ ROC-AUC (V2-V1)", "Δ Brier (V2-V1, <0 better)"]):
        means = [paired_ci_expanded_5seed[m][met]["mean"] for m in SHARED_MODEL_FAMILIES]
        errs_lo = [means[i] - paired_ci_expanded_5seed[m][met]["ci_low"] for i, m in enumerate(SHARED_MODEL_FAMILIES)]
        errs_hi = [paired_ci_expanded_5seed[m][met]["ci_high"] - means[i] for i, m in enumerate(SHARED_MODEL_FAMILIES)]
        ax.errorbar(SHARED_MODEL_FAMILIES, means, yerr=[errs_lo, errs_hi], fmt="o", capsize=5)
        ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "paired_deltas_ci.png", dpi=150)
    plt.close()

    # 3. Calibration V1 vs V2 (seed 42 CatBoost)
    plt.figure(figsize=(7, 5))
    for label, p_arr in [
        ("V1 Raw", seed42_probs["v1_long"]["catboost"]["p_te_raw"]),
        ("V1 Calibrated", seed42_probs["v1_long"]["catboost"]["p_te_cal"]),
        ("V2 Expanded Raw", seed42_probs["v2_exp"]["catboost"]["p_te_raw"]),
        ("V2 Expanded Calibrated", seed42_probs["v2_exp"]["catboost"]["p_te_cal"]),
    ]:
        pt, pp = calibration_curve(y_te_long, p_arr, n_bins=10)
        plt.plot(pp, pt, marker="o", label=label)
    plt.plot([0, 1], [0, 1], "k--", label="Perfect")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Skip Fraction")
    plt.title("Calibration Comparison: V1 vs. V2 CatBoost (Seed 42 Test)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "calibration_v1_vs_v2.png", dpi=150)
    plt.close()

    # 4. Cold-Start V1 vs V2
    plt.figure(figsize=(7.5, 4.5))
    v1_cs_r = [cs_df[cs_df["model"] == m]["v1_roc_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2_cs_r = [cs_df[cs_df["model"] == m]["v2_roc_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    plt.bar(x - 0.18, v1_cs_r, width=0.35, label="V1 (22 features)")
    plt.bar(x + 0.18, v2_cs_r, width=0.35, label="V2 Expanded (59 features)")
    plt.xticks(x, SHARED_MODEL_FAMILIES)
    plt.ylim(0.65, 0.73)
    plt.ylabel("5-Seed Mean Cold-Start ROC-AUC")
    plt.title("Cold-Start (0% Overlap) V1 vs. V2 ROC-AUC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cold_start_v1_vs_v2.png", dpi=150)
    plt.close()

    elapsed = round(time_mod.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "reminder_split_counts": split_counts,
        "shared_models_evaluated": SHARED_MODEL_FAMILIES,
        "unavailable_v1_models": {
            "random_forest": "No V1 implementation exists (V1 only implements LogReg, XGBoost, CatBoost).",
            "lightgbm": "No V1 implementation exists (V1 only implements LogReg, XGBoost, CatBoost).",
        },
        "common_22_5seed_summary": _aggregate_5seed(com_df),
        "expanded_59_5seed_summary": _aggregate_5seed(exp_df),
        "cold_start_5seed_summary": _aggregate_5seed(cs_df),
        "paired_ci95_expanded_5seed": paired_ci_expanded_5seed,
        "paired_ci95_cold_start_5seed": paired_ci_cs_5seed,
    }
    (PHASE8_DIR / "phase8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_phase8_pipeline()
    print(json.dumps(res, indent=2))
