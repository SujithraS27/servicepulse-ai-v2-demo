"""Phase 6 Comprehensive Evaluation, 6-Family Ablation, Subgroup & V1/V2 Paired Analysis."""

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
from catboost import CatBoostClassifier
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from v2.config import DEFAULT_SEED, DEFAULT_V2_GT_PATH, EVAL_SEEDS, V2_ROOT
from v2.evaluation.metrics import compute_classification_metrics
from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS, map_v2_to_v1_features, run_v1_churn_on_v2_splits
from v2.features.point_in_time import DEFAULT_FEATURE_DICT_PATH
from v2.models.churn_pipeline import (
    MODEL_NAMES,
    MODELS_ARTIFACT_DIR,
    load_reminder_population,
    select_val_f1_threshold,
    train_five_churn_models,
)

PHASE6_DIR = V2_ROOT / "artifacts" / "phase6"
PLOTS_DIR = PHASE6_DIR / "plots"


def _paired_clustered_bootstrap_ci(
    customer_ids: np.ndarray,
    y_true: np.ndarray,
    p_v1: np.ndarray,
    p_v2: np.ndarray,
    *,
    n_boot: int = 300,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, float]]:
    _, inv = np.unique(customer_ids, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    cl_rows: List[np.ndarray] = [[] for _ in range(n_clusters)]
    for idx_r, cl_i in enumerate(inv):
        cl_rows[int(cl_i)].append(idx_r)
    cl_arrs = [np.asarray(r, dtype=int) for r in cl_rows]

    rng = np.random.default_rng(seed)
    deltas = {"delta_pr_auc": [], "delta_roc_auc": [], "delta_brier": []}
    for _ in range(n_boot):
        s_cl = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([cl_arrs[c] for c in s_cl])
        yb = y_true[idx]
        p1, p2 = p_v1[idx], p_v2[idx]
        deltas["delta_pr_auc"].append(float(average_precision_score(yb, p2) - average_precision_score(yb, p1)))
        deltas["delta_roc_auc"].append(float(roc_auc_score(yb, p2) - roc_auc_score(yb, p1)))
        deltas["delta_brier"].append(float(brier_score_loss(yb, p2) - brier_score_loss(yb, p1)))

    return {
        k: {
            "mean": float(np.mean(v)),
            "ci_low": float(np.quantile(v, 0.025)),
            "ci_high": float(np.quantile(v, 0.975)),
        }
        for k, v in deltas.items()
    }


def _train_catboost_subset(
    rem_df: pd.DataFrame,
    cols: List[str],
    seed: int,
) -> Dict[str, float]:
    tr = rem_df[rem_df["split"] == "train"]
    va = rem_df[rem_df["split"] == "validation"]
    te = rem_df[rem_df["split"] == "test"]
    X_tr, y_tr = tr[cols].copy(), tr["skip"].to_numpy(dtype=int)
    X_va, y_va = va[cols].copy(), va["skip"].to_numpy(dtype=int)
    X_te, y_te = te[cols].copy(), te["skip"].to_numpy(dtype=int)

    cat_cols = ["dealership_id"] if "dealership_id" in cols else []
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(int)
        X_va[c] = X_va[c].astype(int)
        X_te[c] = X_te[c].astype(int)

    cb = CatBoostClassifier(
        iterations=400,
        learning_rate=0.05,
        depth=6,
        random_seed=seed,
        verbose=0,
        allow_writing_files=False,
    )
    cb.fit(X_tr, y_tr, cat_features=cat_cols or None, eval_set=(X_va, y_va), early_stopping_rounds=30, verbose=False)
    p_va = cb.predict_proba(X_va)[:, 1]
    p_te = cb.predict_proba(X_te)[:, 1]
    thr = select_val_f1_threshold(y_va, p_va)
    m = compute_classification_metrics(y_te, p_te, threshold=thr)
    return {
        "pr_auc": m["pr_auc"],
        "roc_auc": m["roc_auc"],
        "brier": m["brier"],
        "accuracy": m["accuracy"],
        "f1": m["f1"],
    }


def run_phase6_pipeline() -> Dict[str, Any]:
    t0 = time_mod.perf_counter()
    PHASE6_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    rem_df, predictors = load_reminder_population()
    fdict = json.loads(DEFAULT_FEATURE_DICT_PATH.read_text(encoding="utf-8"))
    families = sorted({f["family"] for f in fdict})
    fam_cols = {fam: [f["name"] for f in fdict if f["family"] == fam] for fam in families}

    bundle42 = joblib.load(MODELS_ARTIFACT_DIR / "churn_bundle_seed42.joblib")
    phase5_per_seed = pd.read_csv(V2_ROOT / "artifacts" / "metrics" / "phase5_per_seed.csv")

    tr_df = rem_df[rem_df["split"] == "train"].copy()
    va_df = rem_df[rem_df["split"] == "validation"].copy()
    te_df = rem_df[rem_df["split"] == "test"].copy()
    X_va, y_va = va_df[predictors], va_df["skip"].to_numpy(dtype=int)
    X_te, y_te = te_df[predictors], te_df["skip"].to_numpy(dtype=int)
    te_cids = te_df["customer_id"].to_numpy()

    # ------------------------------------------------------------------
    # Eval A: Baselines & 5-model 5-seed summary
    # ------------------------------------------------------------------
    prev = float(y_te.mean())
    maj_acc = prev
    maj_f1 = float(2 * prev / (1 + prev))
    min_acc = 1.0 - prev
    rule_pred = ((te_df["warranty_active_flag"] == 0) | (te_df["days_since_last_service"].fillna(999) > 240)).astype(int).to_numpy()
    rule_acc = float(accuracy_score(y_te, rule_pred))

    baselines = {
        "majority_always_skip": {"accuracy": round(maj_acc, 4), "f1": round(maj_f1, 4), "pr_auc": round(prev, 4), "roc_auc": 0.5000},
        "minority_always_return": {"accuracy": round(min_acc, 4), "f1": 0.0000, "pr_auc": round(prev, 4), "roc_auc": 0.5000},
        "simple_rule_expired_or_stale": {"accuracy": round(rule_acc, 4)},
    }

    # ------------------------------------------------------------------
    # Eval B: Moderate ROC-AUC & Probability Overlap (seed 42)
    # ------------------------------------------------------------------
    seed42_cal_preds: Dict[str, np.ndarray] = {}
    prob_sep: Dict[str, Any] = {}
    for m_name in MODEL_NAMES:
        w = bundle42[m_name]["wrapper"]
        p_te = w.predict_calibrated_proba(X_te)
        seed42_cal_preds[m_name] = p_te
        p_pos = p_te[y_te == 1]
        p_neg = p_te[y_te == 0]
        prob_sep[m_name] = {
            "mean_skip": round(float(p_pos.mean()), 4),
            "std_skip": round(float(p_pos.std()), 4),
            "mean_return": round(float(p_neg.mean()), 4),
            "std_return": round(float(p_neg.std()), 4),
            "mean_separation": round(float(p_pos.mean() - p_neg.mean()), 4),
        }

    # ------------------------------------------------------------------
    # Eval C: Error Analysis (seed 42 CatBoost at frozen val-F1 threshold)
    # ------------------------------------------------------------------
    cb_w = bundle42["catboost"]["wrapper"]
    p_cb = seed42_cal_preds["catboost"]
    yhat_cb = (p_cb >= cb_w.threshold_val_f1).astype(int)
    err_df = te_df.copy()
    err_df["y_hat"] = yhat_cb
    err_df["quadrant"] = np.where(
        (err_df["skip"] == 1) & (err_df["y_hat"] == 1), "TP",
        np.where((err_df["skip"] == 0) & (err_df["y_hat"] == 0), "TN",
        np.where((err_df["skip"] == 0) & (err_df["y_hat"] == 1), "FP", "FN")),
    )
    error_profile = {}
    for q in ["TP", "TN", "FP", "FN"]:
        sub = err_df[err_df["quadrant"] == q]
        error_profile[q] = {
            "count": int(len(sub)),
            "warranty_active_pct": round(float(sub["warranty_active_flag"].mean() * 100), 2),
            "missing_ro_history_pct": round(float(sub["days_since_last_service"].isna().mean() * 100), 2),
            "mean_vehicle_age": round(float(sub["vehicle_age"].mean()), 2),
            "mean_days_to_warranty_expiry": round(float(sub["days_to_warranty_expiry"].mean()), 1),
            "mean_service_freq_12m": round(float(sub["service_frequency_12m"].mean()), 2),
        }

    # ------------------------------------------------------------------
    # Eval D: Threshold Sensitivity on Validation Only (seed 42 CatBoost)
    # ------------------------------------------------------------------
    p_va_cb = cb_w.predict_calibrated_proba(X_va)
    thr_sens_rows: List[Dict[str, Any]] = []
    for thr in [0.20, 0.30, 0.40, 0.42, 0.50, 0.60, 0.70, 0.80]:
        m_v = compute_classification_metrics(y_va, p_va_cb, threshold=thr)
        thr_sens_rows.append({
            "threshold": thr,
            "precision": round(m_v["precision"], 4),
            "recall": round(m_v["recall"], 4),
            "specificity": round(m_v["specificity"], 4),
            "f1": round(m_v["f1"], 4),
            "fpr": round(1.0 - m_v["specificity"], 4),
            "fnr": round(1.0 - m_v["recall"], 4),
            "accuracy": round(m_v["accuracy"], 4),
        })
    pd.DataFrame(thr_sens_rows).to_csv(PHASE6_DIR / "threshold_sensitivity_val.csv", index=False)

    # ------------------------------------------------------------------
    # Eval E: Six-Family Feature Ablation (5 seeds, CatBoost)
    # ------------------------------------------------------------------
    ablation_rows: List[Dict[str, Any]] = []
    configs = [("full_59", predictors)] + [(f"drop_{fam}", [c for c in predictors if c not in fam_cols[fam]]) for fam in families]
    for cfg_name, cols in configs:
        for seed in EVAL_SEEDS:
            m = _train_catboost_subset(rem_df, cols, seed=seed)
            ablation_rows.append({"config": cfg_name, "n_features": len(cols), "seed": seed, **m})
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(PHASE6_DIR / "ablation_per_seed.csv", index=False)

    ablation_summary: Dict[str, Any] = {}
    full_pr = ablation_df[ablation_df["config"] == "full_59"]["pr_auc"].mean()
    full_roc = ablation_df[ablation_df["config"] == "full_59"]["roc_auc"].mean()
    for cfg_name, _ in configs:
        sub = ablation_df[ablation_df["config"] == cfg_name]
        ablation_summary[cfg_name] = {
            "n_features": int(sub["n_features"].iloc[0]),
            "pr_auc_mean": round(float(sub["pr_auc"].mean()), 4),
            "pr_auc_std": round(float(sub["pr_auc"].std(ddof=1)), 4),
            "delta_pr_auc": round(float(sub["pr_auc"].mean() - full_pr), 4),
            "roc_auc_mean": round(float(sub["roc_auc"].mean()), 4),
            "roc_auc_std": round(float(sub["roc_auc"].std(ddof=1)), 4),
            "delta_roc_auc": round(float(sub["roc_auc"].mean() - full_roc), 4),
            "brier_mean": round(float(sub["brier"].mean()), 4),
            "accuracy_mean": round(float(sub["accuracy"].mean()), 4),
            "f1_mean": round(float(sub["f1"].mean()), 4),
        }

    # ------------------------------------------------------------------
    # Eval F: Subgroup Analysis (seed 42 CatBoost on test)
    # ------------------------------------------------------------------
    with gzip.open(DEFAULT_V2_GT_PATH, "rt", encoding="utf-8") as gz:
        gt_df = pd.read_csv(gz, usecols=["tw_id", "true_p_skip_reminder"])
    sub_df = err_df.merge(gt_df, on="tw_id")
    sub_df["test_month"] = sub_df["due_date"].str.slice(0, 7)
    sub_df["history_group"] = np.where(sub_df["days_since_last_service"].isna(), "no_prior_ro", "has_prior_ro")
    sub_df["latent_risk_tercile"] = pd.qcut(sub_df["true_p_skip_reminder"], q=3, labels=["low_risk", "mid_risk", "high_risk"])

    subgroup_rows: List[Dict[str, Any]] = []
    for dim in ["dealership_id", "test_month", "warranty_active_flag", "history_group", "latent_risk_tercile"]:
        for val, grp in sub_df.groupby(dim, observed=False):
            if len(grp) < 50:
                continue
            yt = grp["skip"].to_numpy(dtype=int)
            pt = p_cb[grp.index] if dim != "latent_risk_tercile" else grp.index.to_numpy()
            # Use position in sub_df
            pos_idx = sub_df.index.get_indexer(grp.index)
            pt = p_cb[pos_idx]
            yt = sub_df.iloc[pos_idx]["skip"].to_numpy(dtype=int)
            m = compute_classification_metrics(yt, pt, threshold=cb_w.threshold_val_f1)
            subgroup_rows.append({
                "dimension": dim,
                "subgroup": str(val),
                "n": int(len(grp)),
                "prevalence": round(m["prevalence"], 4),
                "pr_auc": round(m["pr_auc"], 4),
                "roc_auc": round(m["roc_auc"], 4),
                "brier": round(m["brier"], 4),
                "ece": round(m["ece_10bin"], 4),
                "fpr": round(1.0 - m["specificity"], 4),
                "fnr": round(1.0 - m["recall"], 4),
            })
    subgroup_df = pd.DataFrame(subgroup_rows)
    subgroup_df.to_csv(PHASE6_DIR / "subgroup_analysis.csv", index=False)

    # ------------------------------------------------------------------
    # Eval G: Cold-Start 5-Seed Generalization
    # ------------------------------------------------------------------
    cs_te_df = rem_df[rem_df["cold_start_split"] == "test"]
    X_cs_te, y_cs_te = cs_te_df[predictors], cs_te_df["skip"].to_numpy(dtype=int)
    cs_rows: List[Dict[str, Any]] = []
    for seed in EVAL_SEEDS:
        cs_res = train_five_churn_models(rem_df, predictors, split_col="cold_start_split", seed=seed)
        for m_name in MODEL_NAMES:
            w = cs_res[m_name]["wrapper"]
            p_cs = w.predict_calibrated_proba(X_cs_te)
            m = compute_classification_metrics(y_cs_te, p_cs, threshold=w.threshold_val_f1)
            cs_rows.append({"seed": seed, "model": m_name, **m})
    cs_df = pd.DataFrame(cs_rows)
    cs_df.to_csv(PHASE6_DIR / "cold_start_per_seed.csv", index=False)
    cold_start_5seed = {
        m_name: {
            col: {"mean": round(float(cs_df[cs_df["model"] == m_name][col].mean()), 4), "std": round(float(cs_df[cs_df["model"] == m_name][col].std(ddof=1)), 4)}
            for col in ["pr_auc", "roc_auc", "brier", "log_loss", "ece_10bin", "accuracy", "f1", "precision", "recall", "specificity"]
        }
        for m_name in MODEL_NAMES
    }

    # ------------------------------------------------------------------
    # Eval H: Paired V1 vs V2 (Common-Feature 22-vs-22 + Expanded 59-vs-22 + 95% CIs)
    # ------------------------------------------------------------------
    X_v1_all = map_v2_to_v1_features(rem_df)
    tr_m = (rem_df["split"] == "train").to_numpy()
    va_m = (rem_df["split"] == "validation").to_numpy()
    te_m = (rem_df["split"] == "test").to_numpy()
    X_v1_tr, y_v1_tr = X_v1_all[tr_m], rem_df.loc[tr_m, "skip"].to_numpy(dtype=int)
    X_v1_va, y_v1_va = X_v1_all[va_m], rem_df.loc[va_m, "skip"].to_numpy(dtype=int)
    X_v1_te, y_v1_te = X_v1_all[te_m], rem_df.loc[te_m, "skip"].to_numpy(dtype=int)

    common_paired_rows: List[Dict[str, Any]] = []
    seed42_v1_probs: Dict[str, np.ndarray] = {}
    for seed in EVAL_SEEDS:
        v1_res = run_v1_churn_on_v2_splits(rem_df, split_col="split", seed=seed)
        # V2 CatBoost restricted to exact V1 22-feature schema (with V2 training-only calibration)
        cb_common = CatBoostClassifier(iterations=400, learning_rate=0.05, depth=6, random_seed=seed, verbose=0, allow_writing_files=False)
        cb_common.fit(X_v1_tr, y_v1_tr, eval_set=(X_v1_va, y_v1_va), early_stopping_rounds=25, verbose=False)
        p_te_cb_common = cb_common.predict_proba(X_v1_te)[:, 1]
        thr_cb_c = select_val_f1_threshold(y_v1_va, cb_common.predict_proba(X_v1_va)[:, 1])
        m_cb_c = compute_classification_metrics(y_v1_te, p_te_cb_common, threshold=thr_cb_c)

        v1_cb = v1_res["v1_catboost"]
        common_paired_rows.append({
            "seed": seed,
            "model": "catboost_common_22",
            "v1_pr_auc": v1_cb["pr_auc"],
            "v2_common_pr_auc": m_cb_c["pr_auc"],
            "delta_pr_auc": m_cb_c["pr_auc"] - v1_cb["pr_auc"],
            "v1_roc_auc": v1_cb["roc_auc"],
            "v2_common_roc_auc": m_cb_c["roc_auc"],
            "delta_roc_auc": m_cb_c["roc_auc"] - v1_cb["roc_auc"],
            "v1_brier": v1_cb["brier"],
            "v2_common_brier": m_cb_c["brier"],
            "delta_brier": m_cb_c["brier"] - v1_cb["brier"],
        })
        if seed == DEFAULT_SEED:
            cb_v1 = CatBoostClassifier(iterations=400, learning_rate=0.05, depth=6, random_seed=42, verbose=0, allow_writing_files=False)
            cb_v1.fit(X_v1_tr, y_v1_tr, eval_set=(X_v1_va, y_v1_va), early_stopping_rounds=25, verbose=False)
            seed42_v1_probs["catboost"] = cb_v1.predict_proba(X_v1_te)[:, 1]

            lr_v1 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))])
            lr_v1.fit(X_v1_tr, y_v1_tr)
            seed42_v1_probs["logistic_regression"] = lr_v1.predict_proba(X_v1_te)[:, 1]

            xgb_v1 = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.85, colsample_bytree=0.85, early_stopping_rounds=25, eval_metric="logloss", random_state=42, n_jobs=-1)
            xgb_v1.fit(X_v1_tr, y_v1_tr, eval_set=[(X_v1_va, y_v1_va)], verbose=False)
            seed42_v1_probs["xgboost"] = xgb_v1.predict_proba(X_v1_te)[:, 1]

    paired_ci_expanded = {
        m: _paired_clustered_bootstrap_ci(te_cids, y_te, seed42_v1_probs[m], seed42_cal_preds[m], n_boot=300, seed=42)
        for m in ["logistic_regression", "xgboost", "catboost"]
    }
    pd.DataFrame(common_paired_rows).to_csv(PHASE6_DIR / "v1_v2_common_22_paired.csv", index=False)

    # ------------------------------------------------------------------
    # Generate 10 Required Plots
    # ------------------------------------------------------------------
    # 1. Accuracy vs baselines
    plt.figure(figsize=(8, 4.5))
    accs = [phase5_per_seed[phase5_per_seed["model"] == m]["acc_val_f1"].mean() for m in MODEL_NAMES]
    plt.bar(MODEL_NAMES, accs, color="steelblue", label="V2 Models (Val-F1)")
    plt.axhline(maj_acc, color="crimson", linestyle="--", label=f"Majority Baseline ({maj_acc:.4f})")
    plt.axhline(rule_acc, color="darkorange", linestyle=":", label=f"Simple Rule ({rule_acc:.4f})")
    plt.ylim(0.55, 0.76)
    plt.xticks(rotation=20)
    plt.ylabel("Test Accuracy")
    plt.title("V2 5-Seed Mean Test Accuracy vs. Baselines (Reminder Arm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_accuracy_vs_baselines.png", dpi=150)
    plt.close()

    # 2. PR Curves
    plt.figure(figsize=(7, 5))
    for m, p in seed42_cal_preds.items():
        pr, rc, _ = precision_recall_curve(y_te, p)
        plt.plot(rc, pr, label=m)
    plt.axhline(prev, color="k", linestyle="--", label=f"No-skill ({prev:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test Precision-Recall Curves (Seed 42, Chronological)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_pr_curves.png", dpi=150)
    plt.close()

    # 3. ROC Curves
    plt.figure(figsize=(7, 5))
    for m, p in seed42_cal_preds.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        plt.plot(fpr, tpr, label=f"{m} ({roc_auc_score(y_te, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Test ROC Curves (Seed 42, Chronological)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_roc_curves.png", dpi=150)
    plt.close()

    # 4. Confusion Matrices (Seed 42 CatBoost & RandomForest)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, m in zip(axes, ["catboost", "random_forest"]):
        r = phase5_per_seed[(phase5_per_seed["seed"] == 42) & (phase5_per_seed["model"] == m)].iloc[0]
        cm = np.array([[r["tn_val_f1"], r["fp_val_f1"]], [r["fn_val_f1"], r["tp_val_f1"]]])
        ax.imshow(cm, cmap="Blues")
        for (ii, jj), val in np.ndenumerate(cm):
            ax.text(jj, ii, f"{int(val)}", ha="center", va="center", color="black", fontsize=11)
        ax.set_xticks([0, 1], ["Pred Return", "Pred Skip"])
        ax.set_yticks([0, 1], ["True Return", "True Skip"])
        ax.set_title(f"{m} (thr={r['thr_val_f1']:.2f})")
    fig.suptitle("Test Confusion Matrices (Seed 42)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_confusion_matrices.png", dpi=150)
    plt.close()

    # 5. Threshold Sensitivity (Validation)
    ts_df = pd.DataFrame(thr_sens_rows)
    plt.figure(figsize=(7, 5))
    plt.plot(ts_df["threshold"], ts_df["precision"], marker="o", label="Precision")
    plt.plot(ts_df["threshold"], ts_df["recall"], marker="s", label="Recall")
    plt.plot(ts_df["threshold"], ts_df["specificity"], marker="^", label="Specificity")
    plt.plot(ts_df["threshold"], ts_df["f1"], marker="d", label="F1")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Validation Threshold Sensitivity (Seed 42 CatBoost)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_threshold_sensitivity.png", dpi=150)
    plt.close()

    # 6. Calibration Reliability
    plt.figure(figsize=(7, 5))
    for m, p in seed42_cal_preds.items():
        pt_c, pp_c = calibration_curve(y_te, p, n_bins=10)
        plt.plot(pp_c, pt_c, marker="o", label=m)
    plt.plot([0, 1], [0, 1], "k--", label="Perfect")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Skip Fraction")
    plt.title("Test Calibration / Reliability Diagram (Seed 42)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "06_calibration_reliability.png", dpi=150)
    plt.close()

    # 7. Feature Ablation
    plt.figure(figsize=(9, 4.5))
    ab_names = [c[0] for c in configs]
    ab_rocs = [ablation_summary[c]["roc_auc_mean"] for c in ab_names]
    plt.barh(ab_names[::-1], ab_rocs[::-1], color="teal")
    plt.xlim(min(ab_rocs) - 0.015, max(ab_rocs) + 0.005)
    plt.xlabel("5-Seed Mean Test ROC-AUC")
    plt.title("Six-Family Leave-One-Out Feature Ablation (CatBoost)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "07_feature_ablation.png", dpi=150)
    plt.close()

    # 8. Subgroup Performance (Dealership & Warranty)
    sub_dw = subgroup_df[subgroup_df["dimension"].isin(["dealership_id", "warranty_active_flag"])]
    plt.figure(figsize=(8, 4.5))
    labels_s = [f"{r['dimension']}={r['subgroup']}" for _, r in sub_dw.iterrows()]
    plt.barh(labels_s[::-1], sub_dw["roc_auc"].tolist()[::-1], color="slateblue")
    plt.xlim(0.55, 0.80)
    plt.xlabel("Test ROC-AUC")
    plt.title("Subgroup Discrimination by Dealership & Warranty Status (Seed 42 CatBoost)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "08_subgroup_performance.png", dpi=150)
    plt.close()

    # 9. Longitudinal vs Cold-Start
    plt.figure(figsize=(8, 4.5))
    x = np.arange(len(MODEL_NAMES))
    long_roc = [phase5_per_seed[phase5_per_seed["model"] == m]["roc_auc"].mean() for m in MODEL_NAMES]
    cs_roc = [cold_start_5seed[m]["roc_auc"]["mean"] for m in MODEL_NAMES]
    plt.bar(x - 0.18, long_roc, width=0.35, label="Longitudinal (5-seed)")
    plt.bar(x + 0.18, cs_roc, width=0.35, label="Cold-Start 0% Overlap (5-seed)")
    plt.xticks(x, MODEL_NAMES, rotation=20)
    plt.ylim(0.65, 0.75)
    plt.ylabel("Mean Test ROC-AUC")
    plt.title("Longitudinal vs. Cold-Start Generalization")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "09_longitudinal_vs_cold_start.png", dpi=150)
    plt.close()

    # 10. V1 vs V2 Paired Comparison
    paired_csv = pd.read_csv(V2_ROOT / "artifacts" / "metrics" / "phase5_v1_v2_paired.csv")
    plt.figure(figsize=(7.5, 4.5))
    ms_v = ["logistic_regression", "xgboost", "catboost"]
    x3 = np.arange(len(ms_v))
    v1_r = [paired_csv[paired_csv["model"] == m]["v1_roc_auc"].mean() for m in ms_v]
    v2_r = [paired_csv[paired_csv["model"] == m]["v2_roc_auc"].mean() for m in ms_v]
    plt.bar(x3 - 0.18, v1_r, width=0.35, label="Frozen V1 (22 features)")
    plt.bar(x3 + 0.18, v2_r, width=0.35, label="V2 Expanded (59 features)")
    plt.xticks(x3, ms_v)
    plt.ylim(0.65, 0.74)
    plt.ylabel("5-Seed Mean Test ROC-AUC")
    plt.title("Paired V1 vs. V2 Test ROC-AUC on Identical V2 Splits")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "10_v1_vs_v2_paired.png", dpi=150)
    plt.close()

    elapsed = round(time_mod.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "baselines_test": baselines,
        "probability_separation_seed42": prob_sep,
        "error_profile_catboost_seed42": error_profile,
        "threshold_sensitivity_val": thr_sens_rows,
        "ablation_5seed_summary": ablation_summary,
        "cold_start_5seed_summary": cold_start_5seed,
        "v1_v2_common_22_paired_mean": {
            "v1_pr_auc": round(float(pd.DataFrame(common_paired_rows)["v1_pr_auc"].mean()), 4),
            "v2_common_pr_auc": round(float(pd.DataFrame(common_paired_rows)["v2_common_pr_auc"].mean()), 4),
            "delta_pr_auc": round(float(pd.DataFrame(common_paired_rows)["delta_pr_auc"].mean()), 4),
            "v1_roc_auc": round(float(pd.DataFrame(common_paired_rows)["v1_roc_auc"].mean()), 4),
            "v2_common_roc_auc": round(float(pd.DataFrame(common_paired_rows)["v2_common_roc_auc"].mean()), 4),
            "delta_roc_auc": round(float(pd.DataFrame(common_paired_rows)["delta_roc_auc"].mean()), 4),
        },
        "v1_v2_expanded_paired_ci95_seed42": paired_ci_expanded,
    }
    (PHASE6_DIR / "phase6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_phase6_pipeline()
    print(json.dumps(res, indent=2))
