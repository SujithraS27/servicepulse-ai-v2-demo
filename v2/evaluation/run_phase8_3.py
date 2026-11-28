"""Phase 8.3 orchestrator: Controlled 22-vs-59 Feature Ablation & 6-Family Contribution Analysis.

Compares V2 (`v2/models/churn_pipeline.train_five_churn_models`) across all 5 model families
and 5 seeds `[42, 123, 456, 789, 2026]` under:
  - Condition A: Corrected Common-22 features (`common_feature_adapter.build_common_22_matrix`)
  - Condition B: Expanded-59 features (`features_v2.csv.gz` / `feature_dictionary.json`)
  - Leave-One-Family-Out Ablation across all 6 approved feature families.

Leaves V1, Phase 2-7, Phase 8, and Phase 8.2 artifacts completely untouched.
"""

from __future__ import annotations

import json
import time as time_mod
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v2.config import DEFAULT_SEED, EVAL_SEEDS, V2_ROOT
from v2.evaluation.common_feature_adapter import build_common_22_matrix
from v2.evaluation.metrics import compute_classification_metrics
from v2.evaluation.run_phase8_2 import paired_clustered_bootstrap_deltas_full
from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS
from v2.features.point_in_time import DEFAULT_FEATURE_DICT_PATH
from v2.models.churn_pipeline import (
    MODEL_NAMES,
    load_reminder_population,
    train_five_churn_models,
)

PHASE8_3_DIR = V2_ROOT / "artifacts" / "phase8_3"
PREDS_DIR = PHASE8_3_DIR / "predictions"
PLOTS_DIR = PHASE8_3_DIR / "plots"

FEATURE_FAMILIES = [
    "customer_behaviour",
    "financial_behaviour",
    "vehicle_behaviour",
    "engagement",
    "service_experience",
    "dealership_temporal_context",
]


def _eval_trained_models(
    trained: Dict[str, Dict[str, Any]],
    X_te: pd.DataFrame,
    y_te: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for m_name in MODEL_NAMES:
        w = trained[m_name]["wrapper"]
        p_raw = w.predict_raw_proba(X_te)
        p_cal = w.predict_calibrated_proba(X_te)
        out[m_name] = {
            "best_calibrator": w.calibrator_type,
            "threshold_val_f1": w.threshold_val_f1,
            "p_te_raw": p_raw.copy(),
            "p_te_cal": p_cal.copy(),
            "raw_metrics": compute_classification_metrics(y_te, p_raw, threshold=0.50),
            "cal_metrics": compute_classification_metrics(y_te, p_cal, threshold=w.threshold_val_f1),
            "feature_importance": trained[m_name]["feature_importance"],
        }
    return out


def _pair_row_22_vs_59(seed: int, m_name: str, r22: Dict[str, Any], r59: Dict[str, Any]) -> Dict[str, Any]:
    m22_raw, m22_cal = r22["raw_metrics"], r22["cal_metrics"]
    m59_raw, m59_cal = r59["raw_metrics"], r59["cal_metrics"]
    return {
        "seed": seed,
        "model": m_name,
        "cal_22": r22["best_calibrator"],
        "cal_59": r59["best_calibrator"],
        "thr_22": r22["threshold_val_f1"],
        "thr_59": r59["threshold_val_f1"],
        "pr_auc_22": m22_cal["pr_auc"],
        "pr_auc_59": m59_cal["pr_auc"],
        "delta_pr_auc": m59_cal["pr_auc"] - m22_cal["pr_auc"],
        "roc_auc_22": m22_cal["roc_auc"],
        "roc_auc_59": m59_cal["roc_auc"],
        "delta_roc_auc": m59_cal["roc_auc"] - m22_cal["roc_auc"],
        "acc_22": m22_cal["accuracy"],
        "acc_59": m59_cal["accuracy"],
        "delta_acc": m59_cal["accuracy"] - m22_cal["accuracy"],
        "prec_22": m22_cal["precision"],
        "prec_59": m59_cal["precision"],
        "delta_prec": m59_cal["precision"] - m22_cal["precision"],
        "rec_22": m22_cal["recall"],
        "rec_59": m59_cal["recall"],
        "delta_rec": m59_cal["recall"] - m22_cal["recall"],
        "spec_22": m22_cal["specificity"],
        "spec_59": m59_cal["specificity"],
        "delta_spec": m59_cal["specificity"] - m22_cal["specificity"],
        "f1_22": m22_cal["f1"],
        "f1_59": m59_cal["f1"],
        "delta_f1": m59_cal["f1"] - m22_cal["f1"],
        "logloss_22": m22_cal["log_loss"],
        "logloss_59": m59_cal["log_loss"],
        "delta_logloss": m59_cal["log_loss"] - m22_cal["log_loss"],
        "raw_brier_22": m22_raw["brier"],
        "raw_brier_59": m59_raw["brier"],
        "delta_raw_brier": m59_raw["brier"] - m22_raw["brier"],
        "cal_brier_22": m22_cal["brier"],
        "cal_brier_59": m59_cal["brier"],
        "delta_cal_brier": m59_cal["brier"] - m22_cal["brier"],
        "ece_22": m22_cal["ece_10bin"],
        "ece_59": m59_cal["ece_10bin"],
        "delta_ece": m59_cal["ece_10bin"] - m22_cal["ece_10bin"],
    }


def _aggregate_22_vs_59(df: pd.DataFrame) -> Dict[str, Any]:
    cols = [c for c in df.columns if c not in ("seed", "model", "cal_22", "cal_59", "thr_22", "thr_59")]
    out: Dict[str, Any] = {}
    for m_name in MODEL_NAMES:
        sub = df[df["model"] == m_name]
        out[m_name] = {
            c: {"mean": round(float(sub[c].mean()), 4), "std": round(float(sub[c].std(ddof=1)), 4)}
            for c in cols
        }
    return out


def run_phase8_3_pipeline() -> Dict[str, Any]:
    t0 = time_mod.perf_counter()
    PHASE8_3_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    rem_df, predictors_59 = load_reminder_population()
    fdict = json.loads(Path(DEFAULT_FEATURE_DICT_PATH).read_text(encoding="utf-8"))
    family_map: Dict[str, List[str]] = {fam: [] for fam in FEATURE_FAMILIES}
    for entry in fdict:
        family_map[entry["family"]].append(entry["name"])

    # Condition A: Corrected Common-22 (with PIT-reconstructed customer lateness)
    X_22 = build_common_22_matrix(rem_df, use_reconstructed_lateness=True)
    work_22_df = rem_df[["tw_id", "customer_id", "split", "skip"]].copy()
    for col in V1_FEATURE_COLUMNS:
        work_22_df[col] = X_22[col].to_numpy()

    # Condition B: Expanded-59
    work_59_df = rem_df[["tw_id", "customer_id", "split", "skip"] + predictors_59].copy()

    # Strict alignment checks
    assert np.array_equal(work_22_df["tw_id"].to_numpy(), work_59_df["tw_id"].to_numpy())
    assert np.array_equal(work_22_df["skip"].to_numpy(), work_59_df["skip"].to_numpy())
    assert (work_22_df["split"] == work_59_df["split"]).all()

    te_mask = (work_59_df["split"] == "test").to_numpy()
    X_te_22 = work_22_df.loc[te_mask, V1_FEATURE_COLUMNS]
    X_te_59 = work_59_df.loc[te_mask, predictors_59]
    y_te = work_59_df.loc[te_mask, "skip"].to_numpy(dtype=int)
    cids_te = work_59_df.loc[te_mask, "customer_id"].to_numpy()
    tw_te = work_59_df.loc[te_mask, "tw_id"].to_numpy()

    rows_22_59: List[Dict[str, Any]] = []
    npz_payload: Dict[str, np.ndarray] = {
        "y_test": y_te,
        "customer_id_test": cids_te,
        "tw_id_test": tw_te,
    }

    pooled_22_raw: Dict[str, List[np.ndarray]] = {m: [] for m in MODEL_NAMES}
    pooled_59_raw: Dict[str, List[np.ndarray]] = {m: [] for m in MODEL_NAMES}
    pooled_22_cal: Dict[str, List[np.ndarray]] = {m: [] for m in MODEL_NAMES}
    pooled_59_cal: Dict[str, List[np.ndarray]] = {m: [] for m in MODEL_NAMES}
    pooled_y: List[np.ndarray] = []
    pooled_cids: List[np.ndarray] = []

    # Store per-seed 59-feature results for paired family ablation comparisons
    res_59_by_seed: Dict[int, Dict[str, Dict[str, Any]]] = {}
    imp_rows: List[Dict[str, Any]] = []

    for seed in EVAL_SEEDS:
        tr_22 = train_five_churn_models(work_22_df, V1_FEATURE_COLUMNS, split_col="split", seed=seed)
        tr_59 = train_five_churn_models(work_59_df, predictors_59, split_col="split", seed=seed)

        eval_22 = _eval_trained_models(tr_22, X_te_22, y_te)
        eval_59 = _eval_trained_models(tr_59, X_te_59, y_te)
        res_59_by_seed[seed] = eval_59

        pooled_y.append(y_te)
        pooled_cids.append(np.array([f"{seed}_{c}" for c in cids_te]))

        for m_name in MODEL_NAMES:
            r22, r59 = eval_22[m_name], eval_59[m_name]
            assert not np.shares_memory(r22["p_te_cal"], r59["p_te_cal"])
            rows_22_59.append(_pair_row_22_vs_59(seed, m_name, r22, r59))

            npz_payload[f"s{seed}_{m_name}_22_raw"] = r22["p_te_raw"]
            npz_payload[f"s{seed}_{m_name}_59_raw"] = r59["p_te_raw"]
            npz_payload[f"s{seed}_{m_name}_22_cal"] = r22["p_te_cal"]
            npz_payload[f"s{seed}_{m_name}_59_cal"] = r59["p_te_cal"]

            pooled_22_raw[m_name].append(r22["p_te_raw"])
            pooled_59_raw[m_name].append(r59["p_te_raw"])
            pooled_22_cal[m_name].append(r22["p_te_cal"])
            pooled_59_cal[m_name].append(r59["p_te_cal"])

            # Record normalized feature importances
            for cond_label, fi_list in [("22_common", r22["feature_importance"]), ("59_expanded", r59["feature_importance"])]:
                tot = sum(abs(v) for _, v in fi_list) or 1.0
                for fname, fval in fi_list:
                    clean_name = fname.replace("num__", "").replace("cat__", "")
                    imp_rows.append({
                        "condition": cond_label,
                        "seed": seed,
                        "model": m_name,
                        "feature": clean_name,
                        "importance_norm": float(abs(fval) / tot),
                    })

    np.savez_compressed(PREDS_DIR / "predictions_22_vs_59.npz", **npz_payload)
    df_22_59 = pd.DataFrame(rows_22_59)
    df_22_59.to_csv(PHASE8_3_DIR / "controlled_22_vs_59_per_seed.csv", index=False)

    imp_df = (
        pd.DataFrame(imp_rows)
        .groupby(["condition", "model", "feature"], as_index=False)["importance_norm"]
        .mean()
        .sort_values(["condition", "model", "importance_norm"], ascending=[True, True, False])
    )
    imp_df.to_csv(PHASE8_3_DIR / "feature_importance_comparison.csv", index=False)

    all_y = np.concatenate(pooled_y)
    all_cids = np.concatenate(pooled_cids)
    paired_ci_22_vs_59 = {
        m: paired_clustered_bootstrap_deltas_full(
            all_cids,
            all_y,
            np.concatenate(pooled_22_raw[m]),
            np.concatenate(pooled_59_raw[m]),
            np.concatenate(pooled_22_cal[m]),
            np.concatenate(pooled_59_cal[m]),
            thr_v1=float(df_22_59[df_22_59["model"] == m]["thr_22"].mean()),
            thr_v2=float(df_22_59[df_22_59["model"] == m]["thr_59"].mean()),
            n_boot=300,
            seed=42,
        )
        for m in MODEL_NAMES
    }

    # --- 6-Family Leave-One-Family-Out Ablation (5 seeds x 5 models) ---
    ablation_rows: List[Dict[str, Any]] = []
    ablation_ci: Dict[str, Dict[str, Any]] = {}

    for fam in FEATURE_FAMILIES:
        fam_cols = set(family_map[fam])
        keep_cols = [c for c in predictors_59 if c not in fam_cols]
        X_te_abl = work_59_df.loc[te_mask, keep_cols]

        abl_raw_p: Dict[str, List[np.ndarray]] = {m: [] for m in MODEL_NAMES}
        abl_cal_p: Dict[str, List[np.ndarray]] = {m: [] for m in MODEL_NAMES}
        abl_thrs: Dict[str, List[float]] = {m: [] for m in MODEL_NAMES}

        for seed in EVAL_SEEDS:
            tr_abl = train_five_churn_models(work_59_df, keep_cols, split_col="split", seed=seed)
            eval_abl = _eval_trained_models(tr_abl, X_te_abl, y_te)
            for m_name in MODEL_NAMES:
                ra = eval_abl[m_name]
                rf = res_59_by_seed[seed][m_name]
                ma, mf = ra["cal_metrics"], rf["cal_metrics"]
                # delta = ablated - full_59 (negative PR/ROC delta => removing family hurt model)
                ablation_rows.append({
                    "removed_family": fam,
                    "n_removed_features": len(fam_cols),
                    "n_remaining_features": len(keep_cols),
                    "seed": seed,
                    "model": m_name,
                    "full59_pr_auc": mf["pr_auc"],
                    "ablated_pr_auc": ma["pr_auc"],
                    "delta_pr_auc": ma["pr_auc"] - mf["pr_auc"],
                    "full59_roc_auc": mf["roc_auc"],
                    "ablated_roc_auc": ma["roc_auc"],
                    "delta_roc_auc": ma["roc_auc"] - mf["roc_auc"],
                    "full59_cal_brier": mf["brier"],
                    "ablated_cal_brier": ma["brier"],
                    "delta_cal_brier": ma["brier"] - mf["brier"],
                    "full59_logloss": mf["log_loss"],
                    "ablated_logloss": ma["log_loss"],
                    "delta_logloss": ma["log_loss"] - mf["log_loss"],
                    "full59_ece": mf["ece_10bin"],
                    "ablated_ece": ma["ece_10bin"],
                    "delta_ece": ma["ece_10bin"] - mf["ece_10bin"],
                })
                abl_raw_p[m_name].append(ra["p_te_raw"])
                abl_cal_p[m_name].append(ra["p_te_cal"])
                abl_thrs[m_name].append(ra["threshold_val_f1"])

        ablation_ci[fam] = {
            m: paired_clustered_bootstrap_deltas_full(
                all_cids,
                all_y,
                np.concatenate(pooled_59_raw[m]),
                np.concatenate(abl_raw_p[m]),
                np.concatenate(pooled_59_cal[m]),
                np.concatenate(abl_cal_p[m]),
                thr_v1=float(df_22_59[df_22_59["model"] == m]["thr_59"].mean()),
                thr_v2=float(np.mean(abl_thrs[m])),
                n_boot=300,
                seed=42,
            )
            for m in MODEL_NAMES
        }

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(PHASE8_3_DIR / "family_ablation_per_seed.csv", index=False)

    ablation_summary: Dict[str, Any] = {}
    for fam in FEATURE_FAMILIES:
        ablation_summary[fam] = {}
        for m_name in MODEL_NAMES:
            sub = abl_df[(abl_df["removed_family"] == fam) & (abl_df["model"] == m_name)]
            ablation_summary[fam][m_name] = {
                c: {"mean": round(float(sub[c].mean()), 4), "std": round(float(sub[c].std(ddof=1)), 4)}
                for c in ["delta_pr_auc", "delta_roc_auc", "delta_cal_brier", "delta_logloss", "delta_ece"]
            }

    # --- Plots ---
    # 1. 22 vs 59 ROC-AUC & PR-AUC across all 5 models
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(MODEL_NAMES))
    w = 0.35
    roc22 = [df_22_59[df_22_59["model"] == m]["roc_auc_22"].mean() for m in MODEL_NAMES]
    roc59 = [df_22_59[df_22_59["model"] == m]["roc_auc_59"].mean() for m in MODEL_NAMES]
    axes[0].bar(x - w / 2, roc22, width=w, label="V2 Common (22)")
    axes[0].bar(x + w / 2, roc59, width=w, label="V2 Expanded (59)")
    axes[0].set_xticks(x, MODEL_NAMES, rotation=15)
    axes[0].set_ylim(0.67, 0.74)
    axes[0].set_ylabel("5-Seed Mean Test ROC-AUC")
    axes[0].set_title("Controlled 22 vs. 59 ROC-AUC (Same V2 Pipeline)")
    axes[0].legend()

    pr22 = [df_22_59[df_22_59["model"] == m]["pr_auc_22"].mean() for m in MODEL_NAMES]
    pr59 = [df_22_59[df_22_59["model"] == m]["pr_auc_59"].mean() for m in MODEL_NAMES]
    axes[1].bar(x - w / 2, pr22, width=w, label="V2 Common (22)")
    axes[1].bar(x + w / 2, pr59, width=w, label="V2 Expanded (59)")
    axes[1].set_xticks(x, MODEL_NAMES, rotation=15)
    axes[1].set_ylim(0.80, 0.865)
    axes[1].set_ylabel("5-Seed Mean Test PR-AUC")
    axes[1].set_title("Controlled 22 vs. 59 PR-AUC (Same V2 Pipeline)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "controlled_22_vs_59_roc_pr.png", dpi=150)
    plt.close()

    # 2. 5-Seed Paired Clustered 95% CIs (Metric_59 - Metric_22)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, met, title in zip(
        axes,
        ["delta_pr_auc", "delta_roc_auc", "delta_cal_brier", "delta_log_loss"],
        ["Δ PR-AUC (59-22)", "Δ ROC-AUC (59-22)", "Δ Cal Brier (<0 better)", "Δ LogLoss (<0 better)"],
    ):
        means = [paired_ci_22_vs_59[m][met]["mean"] for m in MODEL_NAMES]
        errs_lo = [means[i] - paired_ci_22_vs_59[m][met]["ci_low"] for i, m in enumerate(MODEL_NAMES)]
        errs_hi = [paired_ci_22_vs_59[m][met]["ci_high"] - means[i] for i, m in enumerate(MODEL_NAMES)]
        ax.errorbar(MODEL_NAMES, means, yerr=[errs_lo, errs_hi], fmt="o", capsize=5)
        ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "controlled_22_vs_59_deltas_ci.png", dpi=150)
    plt.close()

    # 3. 6-Family Leave-One-Family-Out Ablation Impact (CatBoost & LogReg)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    xf = np.arange(len(FEATURE_FAMILIES))
    cb_drop = [ablation_summary[f]["catboost"]["delta_roc_auc"]["mean"] for f in FEATURE_FAMILIES]
    lr_drop = [ablation_summary[f]["logistic_regression"]["delta_roc_auc"]["mean"] for f in FEATURE_FAMILIES]
    ax.bar(xf - 0.18, cb_drop, width=0.35, label="CatBoost ΔROC-AUC")
    ax.bar(xf + 0.18, lr_drop, width=0.35, label="LogReg ΔROC-AUC")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(xf, FEATURE_FAMILIES, rotation=20, ha="right")
    ax.set_ylabel("Δ ROC-AUC (Ablated - Full 59; <0 = Family Helps)")
    ax.set_title("Leave-One-Family-Out Ablation Impact (5-Seed Mean)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "family_ablation_impact.png", dpi=150)
    plt.close()

    # 4. Top 15 59-Feature CatBoost Importances
    top15 = imp_df[(imp_df["condition"] == "59_expanded") & (imp_df["model"] == "catboost")].head(15).iloc[::-1]
    plt.figure(figsize=(8.5, 5.5))
    plt.barh(top15["feature"], top15["importance_norm"])
    plt.xlabel("5-Seed Mean Normalized Importance")
    plt.title("Top 15 Predictors — V2 59-Feature CatBoost")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "top_features_59_catboost.png", dpi=150)
    plt.close()

    elapsed = round(time_mod.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "seeds": EVAL_SEEDS,
        "models_evaluated": MODEL_NAMES,
        "n_common_features": len(V1_FEATURE_COLUMNS),
        "n_expanded_features": len(predictors_59),
        "feature_families": family_map,
        "controlled_22_vs_59_5seed_summary": _aggregate_22_vs_59(df_22_59),
        "controlled_22_vs_59_paired_ci95_5seed": paired_ci_22_vs_59,
        "family_ablation_5seed_summary": ablation_summary,
        "family_ablation_paired_ci95_5seed": ablation_ci,
    }
    (PHASE8_3_DIR / "phase8_3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_phase8_3_pipeline()
    print(json.dumps(res["controlled_22_vs_59_paired_ci95_5seed"], indent=2))
