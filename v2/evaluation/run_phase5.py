"""End-to-end Phase 5 orchestrator: 5-model churn training, calibration, 5-seed & cold-start evaluation, oracle & V1 paired comparison."""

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
from sklearn.metrics import precision_recall_curve, roc_curve

from v2.config import DEFAULT_SEED, EVAL_SEEDS, V2_ROOT
from v2.evaluation.metrics import (
    compute_classification_metrics,
    customer_clustered_bootstrap_ci,
    evaluate_latent_oracle,
)
from v2.evaluation.v1_adapter import run_v1_churn_on_v2_splits
from v2.models.churn_pipeline import (
    MODEL_NAMES,
    MODELS_ARTIFACT_DIR,
    load_reminder_population,
    save_churn_bundle,
    train_five_churn_models,
)

METRICS_ARTIFACT_DIR = V2_ROOT / "artifacts" / "metrics"


def _save_plots(
    y_test: np.ndarray,
    preds_by_model: Dict[str, np.ndarray],
    best_imp: List[tuple[str, float]],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC Curves
    plt.figure(figsize=(7, 5))
    for m, p in preds_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        plt.plot(fpr, tpr, label=m)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("V2 Reminder-Arm Test ROC Curves (Seed 42)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves.png", dpi=150)
    plt.close()

    # 2. PR Curves
    plt.figure(figsize=(7, 5))
    prev = float(y_test.mean())
    for m, p in preds_by_model.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        plt.plot(rec, prec, label=m)
    plt.axhline(prev, color="k", linestyle="--", alpha=0.5, label=f"no-skill ({prev:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("V2 Reminder-Arm Test Precision-Recall Curves (Seed 42)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curves.png", dpi=150)
    plt.close()

    # 3. Reliability / Calibration Curves
    plt.figure(figsize=(7, 5))
    for m, p in preds_by_model.items():
        prob_true, prob_pred = calibration_curve(y_test, p, n_bins=10, strategy="uniform")
        plt.plot(prob_pred, prob_true, marker="o", label=m)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives (Skip)")
    plt.title("V2 Reminder-Arm Test Calibration Curves (Seed 42)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "calibration_curves.png", dpi=150)
    plt.close()

    # 4. Top 15 Feature Importances (best GBDT)
    imp_df = pd.DataFrame(best_imp, columns=["feature", "importance"]).sort_values("importance", ascending=False).head(15)
    plt.figure(figsize=(8, 5))
    plt.barh(imp_df["feature"][::-1], imp_df["importance"][::-1])
    plt.xlabel("Importance")
    plt.title("Top 15 Predictors (Seed 42)")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close()


def run_phase5_pipeline(out_dir: Path | str = METRICS_ARTIFACT_DIR) -> Dict[str, Any]:
    t0 = time_mod.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rem_df, predictors = load_reminder_population()

    # Population summary by chronological split
    pop_summary: Dict[str, Any] = {}
    for s in ["train", "validation", "calibration", "test"]:
        sub = rem_df[rem_df["split"] == s]
        pos = int(sub["skip"].sum())
        neg = int(len(sub) - pos)
        pop_summary[s] = {
            "windows": int(len(sub)),
            "unique_customers": int(sub["customer_id"].nunique()),
            "positive_skip": pos,
            "negative_retained": neg,
            "prevalence": round(float(sub["skip"].mean()), 4),
        }

    te_df = rem_df[rem_df["split"] == "test"].copy()
    X_te = te_df[predictors]
    y_te = te_df["skip"].to_numpy(dtype=int)
    te_cids = te_df["customer_id"].to_numpy()

    per_seed_rows: List[Dict[str, Any]] = []
    cal_rows: List[Dict[str, Any]] = []
    v1_v2_rows: List[Dict[str, Any]] = []
    seed42_preds: Dict[str, np.ndarray] = {}
    seed42_clustered_ci: Dict[str, Any] = {}
    seed42_bundle: Dict[str, Any] = {}

    for seed in EVAL_SEEDS:
        models_res = train_five_churn_models(rem_df, predictors, split_col="split", seed=seed)
        v1_res = run_v1_churn_on_v2_splits(rem_df, split_col="split", seed=seed)

        if seed == DEFAULT_SEED:
            seed42_bundle = models_res
            save_churn_bundle(models_res, MODELS_ARTIFACT_DIR / "churn_bundle_seed42.joblib")

        for m_name in MODEL_NAMES:
            res = models_res[m_name]
            wrapper = res["wrapper"]
            best_cal = res["best_calibrator"]
            thr_f1 = res["threshold_val_f1"]
            thr_f1_raw = res["threshold_val_f1_raw"]

            # Evaluate raw, sigmoid, isotonic on test
            p_raw = wrapper.predict_raw_proba(X_te)
            met_raw_05 = compute_classification_metrics(y_te, p_raw, threshold=0.50)
            met_raw_f1 = compute_classification_metrics(y_te, p_raw, threshold=thr_f1_raw)
            for cal_t in ["raw", "sigmoid", "isotonic"]:
                cal_obj = res["all_calibrators"][cal_t]
                if cal_t == "raw":
                    p_c = p_raw
                elif cal_t == "sigmoid":
                    from v2.models.churn_pipeline import _clip_probs, _logit
                    p_c = _clip_probs(cal_obj.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1])
                else:
                    from v2.models.churn_pipeline import _clip_probs
                    p_c = _clip_probs(cal_obj.predict(p_raw))

                met_05 = compute_classification_metrics(y_te, p_c, threshold=0.50)
                met_f1 = compute_classification_metrics(y_te, p_c, threshold=thr_f1)
                cal_rows.append({
                    "seed": seed,
                    "model": m_name,
                    "calibrator": cal_t,
                    "is_selected": int(cal_t == best_cal),
                    "cal_cv_brier": res["cal_cv_brier"][cal_t],
                    "test_brier": met_05["brier"],
                    "test_log_loss": met_05["log_loss"],
                    "test_ece": met_05["ece_10bin"],
                    "cal_intercept": met_05["calibration_intercept"],
                    "cal_slope": met_05["calibration_slope"],
                })

                if cal_t == best_cal:
                    row_entry = {
                        "seed": seed,
                        "model": m_name,
                        "best_calibrator": best_cal,
                        "thr_val_f1_raw": thr_f1_raw,
                        "thr_val_f1": thr_f1,
                        "pr_auc": met_05["pr_auc"],
                        "roc_auc": met_05["roc_auc"],
                        "raw_brier": met_raw_05["brier"],
                        "raw_f1_val_f1": met_raw_f1["f1"],
                        "cal_brier": met_05["brier"],
                        "cal_log_loss": met_05["log_loss"],
                        "cal_ece": met_05["ece_10bin"],
                        "acc_05": met_05["accuracy"],
                        "f1_05": met_05["f1"],
                        "prec_05": met_05["precision"],
                        "rec_05": met_05["recall"],
                        "spec_05": met_05["specificity"],
                        "acc_val_f1": met_f1["accuracy"],
                        "f1_val_f1": met_f1["f1"],
                        "prec_val_f1": met_f1["precision"],
                        "rec_val_f1": met_f1["recall"],
                        "spec_val_f1": met_f1["specificity"],
                        "tp_val_f1": met_f1["tp"],
                        "fp_val_f1": met_f1["fp"],
                        "tn_val_f1": met_f1["tn"],
                        "fn_val_f1": met_f1["fn"],
                    }
                    per_seed_rows.append(row_entry)

                    if seed == DEFAULT_SEED:
                        seed42_preds[m_name] = p_c
                        seed42_clustered_ci[m_name] = customer_clustered_bootstrap_ci(
                            te_cids, y_te, p_c, threshold=thr_f1, n_boot=300, alpha=0.05, seed=DEFAULT_SEED
                        )

        # Paired V1 vs V2 comparison for shared model families
        for base_m in ["logistic_regression", "xgboost", "catboost"]:
            v1_m = v1_res[f"v1_{base_m}"]
            v2_m = [r for r in per_seed_rows if r["seed"] == seed and r["model"] == base_m][0]
            v1_v2_rows.append({
                "seed": seed,
                "model": base_m,
                "v1_pr_auc": v1_m["pr_auc"],
                "v2_pr_auc": v2_m["pr_auc"],
                "delta_pr_auc": v2_m["pr_auc"] - v1_m["pr_auc"],
                "v1_roc_auc": v1_m["roc_auc"],
                "v2_roc_auc": v2_m["roc_auc"],
                "delta_roc_auc": v2_m["roc_auc"] - v1_m["roc_auc"],
                "v1_brier": v1_m["brier"],
                "v2_brier": v2_m["raw_brier"],
                "delta_brier": v2_m["raw_brier"] - v1_m["brier"],
                "v1_f1": v1_m["f1"],
                "v2_f1": v2_m["f1_val_f1"],
                "delta_f1": v2_m["f1_val_f1"] - v1_m["f1"],
            })

    per_seed_df = pd.DataFrame(per_seed_rows)
    cal_df = pd.DataFrame(cal_rows)
    paired_df = pd.DataFrame(v1_v2_rows)

    per_seed_df.to_csv(out_dir / "phase5_per_seed.csv", index=False)
    cal_df.to_csv(out_dir / "phase5_calibration.csv", index=False)
    paired_df.to_csv(out_dir / "phase5_v1_v2_paired.csv", index=False)

    # 5-seed Mean +- Std summary
    agg_cols = ["pr_auc", "roc_auc", "raw_brier", "cal_brier", "cal_log_loss", "cal_ece", "f1_05", "f1_val_f1", "acc_val_f1"]
    five_seed_summary: Dict[str, Any] = {}
    for m_name in MODEL_NAMES:
        sub = per_seed_df[per_seed_df["model"] == m_name]
        five_seed_summary[m_name] = {
            col: {"mean": round(float(sub[col].mean()), 4), "std": round(float(sub[col].std(ddof=1)), 4)}
            for col in agg_cols
        }

    # Paired V1 vs V2 summary
    paired_summary: Dict[str, Any] = {}
    for base_m in ["logistic_regression", "xgboost", "catboost"]:
        sub = paired_df[paired_df["model"] == base_m]
        paired_summary[base_m] = {
            col: {"mean": round(float(sub[col].mean()), 4), "std": round(float(sub[col].std(ddof=1)), 4)}
            for col in ["v1_pr_auc", "v2_pr_auc", "delta_pr_auc", "v1_roc_auc", "v2_roc_auc", "delta_roc_auc", "v1_brier", "v2_brier", "delta_brier"]
        }

    # Cold-start evaluation (seed = 42, zero customer overlap)
    cs_models = train_five_churn_models(rem_df, predictors, split_col="cold_start_split", seed=DEFAULT_SEED)
    cs_te_df = rem_df[rem_df["cold_start_split"] == "test"]
    X_cs_te, y_cs_te = cs_te_df[predictors], cs_te_df["skip"].to_numpy(dtype=int)
    cold_start_summary: Dict[str, Any] = {}
    for m_name in MODEL_NAMES:
        w = cs_models[m_name]["wrapper"]
        p_cs = w.predict_calibrated_proba(X_cs_te)
        cold_start_summary[m_name] = compute_classification_metrics(y_cs_te, p_cs, threshold=w.threshold_val_f1)

    # Latent-type oracle benchmark (evaluation-only!)
    oracle_res = evaluate_latent_oracle(te_df["tw_id"].to_numpy(), y_te)

    # Feature importance & plots (seed 42 best model = catboost or highest PR-AUC)
    best_m = max(MODEL_NAMES, key=lambda m: [r for r in per_seed_rows if r["seed"] == 42 and r["model"] == m][0]["pr_auc"])
    best_imp = seed42_bundle[best_m]["feature_importance"]
    pd.DataFrame(best_imp, columns=["feature", "importance"]).sort_values("importance", ascending=False).to_csv(
        out_dir / "phase5_feature_importance.csv", index=False
    )
    _save_plots(y_te, seed42_preds, best_imp, out_dir)

    elapsed = round(time_mod.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "total_mature_windows": int(len(pd.read_csv(V2_ROOT / "artifacts" / "features" / "features_v2.csv.gz", usecols=["tw_id"]))),
        "reminder_population_by_split": pop_summary,
        "no_skill_pr_auc_test": round(float(y_te.mean()), 4),
        "best_seed42_model": best_m,
        "five_seed_summary": five_seed_summary,
        "seed42_clustered_ci_95": seed42_clustered_ci,
        "cold_start_seed42": cold_start_summary,
        "latent_oracle_test": oracle_res,
        "v1_v2_paired_summary": paired_summary,
    }
    (out_dir / "phase5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_phase5_pipeline()
    print(json.dumps(res, indent=2))
