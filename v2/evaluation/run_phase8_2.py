"""Phase 8.2 orchestrator: Independent Common-22 V1-vs-V2 comparison correction.

Fixes Phase 8.1 Audit A & Audit C:
1. Executes frozen V1 (backend/ml/train.py architecture & hyperparameters) and
   actual V2 (`v2/models/churn_pipeline.py`) completely independently on the exact
   same 22-feature schema, rows, splits, calibration, and validation thresholding.
2. Evaluates both the PIT-reconstructed customer-lateness 22-feature matrix
   (`common_feature_adapter.py`) and the original Phase 8 proxy 22-feature matrix
   (`v1_adapter.py`) across all 5 seeds `[42, 123, 456, 789, 2026]`.
3. Saves raw/calibrated prediction arrays and unrounded prediction-difference proofs
   under `v2/artifacts/phase8_2/` without touching V1 or original Phase 8 artifacts.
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
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from v2.config import DEFAULT_SEED, EVAL_SEEDS, V2_ROOT
from v2.evaluation.common_feature_adapter import (
    FEATURE_MAPPING_AUDIT,
    build_common_22_matrix,
)
from v2.evaluation.metrics import compute_classification_metrics, compute_ece
from v2.evaluation.paired_comparison import SHARED_MODEL_FAMILIES, _apply_calibrator
from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS
from v2.models.churn_pipeline import (
    _clip_probs,
    _select_best_calibrator,
    load_reminder_population,
    select_val_f1_threshold,
    train_five_churn_models,
)

PHASE8_DIR = V2_ROOT / "artifacts" / "phase8"
PHASE8_2_DIR = V2_ROOT / "artifacts" / "phase8_2"
PREDS_DIR = PHASE8_2_DIR / "predictions"
PLOTS_DIR = PHASE8_2_DIR / "plots"


def fit_and_predict_v1_independent(
    X_common: pd.DataFrame,
    rem_df: pd.DataFrame,
    *,
    split_col: str = "split",
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """Train frozen V1's exact 3 models (`backend/ml/train.py` settings) on `X_common`."""
    assert list(X_common.columns) == V1_FEATURE_COLUMNS
    tr_m = (rem_df[split_col] == "train").to_numpy()
    va_m = (rem_df[split_col] == "validation").to_numpy()
    ca_m = (rem_df[split_col] == "calibration").to_numpy()
    te_m = (rem_df[split_col] == "test").to_numpy()

    X_tr, y_tr = X_common[tr_m], rem_df.loc[tr_m, "skip"].to_numpy(dtype=int)
    X_va, y_va = X_common[va_m], rem_df.loc[va_m, "skip"].to_numpy(dtype=int)
    X_ca, y_ca = X_common[ca_m], rem_df.loc[ca_m, "skip"].to_numpy(dtype=int)
    X_te, y_te = X_common[te_m], rem_df.loc[te_m, "skip"].to_numpy(dtype=int)

    # Exact hyperparameters from backend/ml/train.py
    estimators = {
        "logistic_regression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ]),
        "xgboost": XGBClassifier(
            n_estimators=500,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=seed,
            eval_metric="logloss",
            early_stopping_rounds=40,
            n_jobs=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=600,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=5.0,
            random_seed=seed,
            eval_metric="Logloss",
            verbose=0,
            allow_writing_files=False,
        ),
    }

    out: Dict[str, Dict[str, Any]] = {}
    for m_name, est in estimators.items():
        if m_name == "logistic_regression":
            est.fit(X_tr, y_tr)
        elif m_name == "xgboost":
            est.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            est.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)

        p_va_raw = _clip_probs(est.predict_proba(X_va)[:, 1])
        p_ca_raw = _clip_probs(est.predict_proba(X_ca)[:, 1])
        p_te_raw = _clip_probs(est.predict_proba(X_te)[:, 1])

        best_cal, fitted_cals, _ = _select_best_calibrator(p_ca_raw, y_ca, seed=seed)
        p_va_cal = _apply_calibrator(p_va_raw, best_cal, fitted_cals[best_cal])
        p_te_cal = _apply_calibrator(p_te_raw, best_cal, fitted_cals[best_cal])

        thr_cal = select_val_f1_threshold(y_va, p_va_cal)
        raw_m = compute_classification_metrics(y_te, p_te_raw, threshold=0.50)
        cal_m = compute_classification_metrics(y_te, p_te_cal, threshold=thr_cal)

        out[m_name] = {
            "best_calibrator": best_cal,
            "threshold_val_f1": thr_cal,
            "p_te_raw": p_te_raw.copy(),
            "p_te_cal": p_te_cal.copy(),
            "raw_metrics": raw_m,
            "cal_metrics": cal_m,
        }
    return out


def fit_and_predict_v2_common_independent(
    X_common: pd.DataFrame,
    rem_df: pd.DataFrame,
    *,
    split_col: str = "split",
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """Train actual V2 `churn_pipeline.train_five_churn_models` restricted to `V1_FEATURE_COLUMNS`."""
    assert list(X_common.columns) == V1_FEATURE_COLUMNS
    # Build a clean DataFrame containing metadata splits/target + the 22 common features
    work_df = rem_df[["customer_id", split_col, "skip"]].copy()
    for col in V1_FEATURE_COLUMNS:
        work_df[col] = X_common[col].to_numpy()

    te_df = work_df[work_df[split_col] == "test"]
    X_te, y_te = te_df[V1_FEATURE_COLUMNS], te_df["skip"].to_numpy(dtype=int)

    res = train_five_churn_models(work_df, V1_FEATURE_COLUMNS, split_col=split_col, seed=seed)
    out: Dict[str, Dict[str, Any]] = {}
    for m_name, item in res.items():
        w = item["wrapper"]
        p_te_raw = w.predict_raw_proba(X_te)
        p_te_cal = w.predict_calibrated_proba(X_te)
        raw_m = compute_classification_metrics(y_te, p_te_raw, threshold=0.50)
        cal_m = compute_classification_metrics(y_te, p_te_cal, threshold=w.threshold_val_f1)
        out[m_name] = {
            "best_calibrator": w.calibrator_type,
            "threshold_val_f1": w.threshold_val_f1,
            "p_te_raw": p_te_raw.copy(),
            "p_te_cal": p_te_cal.copy(),
            "raw_metrics": raw_m,
            "cal_metrics": cal_m,
        }
    return out


def paired_clustered_bootstrap_deltas_full(
    customer_ids: np.ndarray,
    y_true: np.ndarray,
    p_v1_raw: np.ndarray,
    p_v2_raw: np.ndarray,
    p_v1_cal: np.ndarray,
    p_v2_cal: np.ndarray,
    *,
    thr_v1: float = 0.50,
    thr_v2: float = 0.50,
    n_boot: int = 300,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, float]]:
    """Customer-clustered paired bootstrap 95% CIs for delta = V2 - V1 across all 11 metrics."""
    cids = np.asarray(customer_ids)
    y_true = np.asarray(y_true, dtype=int)
    _, inv = np.unique(cids, return_inverse=True)
    n_cl = int(inv.max()) + 1
    cl_rows: List[List[int]] = [[] for _ in range(n_cl)]
    for i, c in enumerate(inv):
        cl_rows[int(c)].append(i)
    cl_arrs = [np.asarray(r, dtype=int) for r in cl_rows]

    rng = np.random.default_rng(seed)
    keys = [
        "delta_pr_auc",
        "delta_roc_auc",
        "delta_accuracy",
        "delta_precision",
        "delta_recall",
        "delta_specificity",
        "delta_f1",
        "delta_log_loss",
        "delta_raw_brier",
        "delta_cal_brier",
        "delta_ece",
    ]
    vals: Dict[str, List[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        s_cl = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_arrs[c] for c in s_cl])
        yb = y_true[idx]
        p1r, p2r = p_v1_raw[idx], p_v2_raw[idx]
        p1c, p2c = p_v1_cal[idx], p_v2_cal[idx]
        yh1 = (p1c >= thr_v1).astype(int)
        yh2 = (p2c >= thr_v2).astype(int)

        tn1, fp1, _, _ = confusion_matrix(yb, yh1, labels=[0, 1]).ravel()
        tn2, fp2, _, _ = confusion_matrix(yb, yh2, labels=[0, 1]).ravel()
        spec1 = tn1 / max(1, tn1 + fp1)
        spec2 = tn2 / max(1, tn2 + fp2)

        vals["delta_pr_auc"].append(float(average_precision_score(yb, p2c) - average_precision_score(yb, p1c)))
        vals["delta_roc_auc"].append(float(roc_auc_score(yb, p2c) - roc_auc_score(yb, p1c)))
        vals["delta_accuracy"].append(float(accuracy_score(yb, yh2) - accuracy_score(yb, yh1)))
        vals["delta_precision"].append(float(precision_score(yb, yh2, zero_division=0) - precision_score(yb, yh1, zero_division=0)))
        vals["delta_recall"].append(float(recall_score(yb, yh2, zero_division=0) - recall_score(yb, yh1, zero_division=0)))
        vals["delta_specificity"].append(float(spec2 - spec1))
        vals["delta_f1"].append(float(f1_score(yb, yh2, zero_division=0) - f1_score(yb, yh1, zero_division=0)))
        vals["delta_log_loss"].append(float(log_loss(yb, p2c, labels=[0, 1]) - log_loss(yb, p1c, labels=[0, 1])))
        vals["delta_raw_brier"].append(float(brier_score_loss(yb, p2r) - brier_score_loss(yb, p1r)))
        vals["delta_cal_brier"].append(float(brier_score_loss(yb, p2c) - brier_score_loss(yb, p1c)))
        vals["delta_ece"].append(float(compute_ece(yb, p2c, 10) - compute_ece(yb, p1c, 10)))

    return {
        k: {
            "mean": round(float(np.mean(v)), 4),
            "ci_low": round(float(np.quantile(v, 0.025)), 4),
            "ci_high": round(float(np.quantile(v, 0.975)), 4),
        }
        for k, v in vals.items()
    }


def _pair_row(seed: int, mode: str, m_name: str, v1_r: Dict[str, Any], v2_r: Dict[str, Any]) -> Dict[str, Any]:
    m1_raw, m1_cal = v1_r["raw_metrics"], v1_r["cal_metrics"]
    m2_raw, m2_cal = v2_r["raw_metrics"], v2_r["cal_metrics"]
    return {
        "mode": mode,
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
        "v1_acc": m1_cal["accuracy"],
        "v2_acc": m2_cal["accuracy"],
        "delta_acc": m2_cal["accuracy"] - m1_cal["accuracy"],
        "v1_prec": m1_cal["precision"],
        "v2_prec": m2_cal["precision"],
        "delta_prec": m2_cal["precision"] - m1_cal["precision"],
        "v1_rec": m1_cal["recall"],
        "v2_rec": m2_cal["recall"],
        "delta_rec": m2_cal["recall"] - m1_cal["recall"],
        "v1_spec": m1_cal["specificity"],
        "v2_spec": m2_cal["specificity"],
        "delta_spec": m2_cal["specificity"] - m1_cal["specificity"],
        "v1_f1": m1_cal["f1"],
        "v2_f1": m2_cal["f1"],
        "delta_f1": m2_cal["f1"] - m1_cal["f1"],
        "v1_cal_logloss": m1_cal["log_loss"],
        "v2_cal_logloss": m2_cal["log_loss"],
        "delta_cal_logloss": m2_cal["log_loss"] - m1_cal["log_loss"],
        "v1_raw_brier": m1_raw["brier"],
        "v2_raw_brier": m2_raw["brier"],
        "delta_raw_brier": m2_raw["brier"] - m1_raw["brier"],
        "v1_cal_brier": m1_cal["brier"],
        "v2_cal_brier": m2_cal["brier"],
        "delta_cal_brier": m2_cal["brier"] - m1_cal["brier"],
        "v1_cal_ece": m1_cal["ece_10bin"],
        "v2_cal_ece": m2_cal["ece_10bin"],
        "delta_cal_ece": m2_cal["ece_10bin"] - m1_cal["ece_10bin"],
    }


def _aggregate_5seed(df: pd.DataFrame) -> Dict[str, Any]:
    metric_cols = [
        "v1_pr_auc", "v2_pr_auc", "delta_pr_auc",
        "v1_roc_auc", "v2_roc_auc", "delta_roc_auc",
        "v1_acc", "v2_acc", "delta_acc",
        "v1_prec", "v2_prec", "delta_prec",
        "v1_rec", "v2_rec", "delta_rec",
        "v1_spec", "v2_spec", "delta_spec",
        "v1_f1", "v2_f1", "delta_f1",
        "v1_cal_logloss", "v2_cal_logloss", "delta_cal_logloss",
        "v1_raw_brier", "v2_raw_brier", "delta_raw_brier",
        "v1_cal_brier", "v2_cal_brier", "delta_cal_brier",
        "v1_cal_ece", "v2_cal_ece", "delta_cal_ece",
    ]
    out: Dict[str, Any] = {}
    for m_name in SHARED_MODEL_FAMILIES:
        sub = df[df["model"] == m_name]
        out[m_name] = {
            c: {"mean": round(float(sub[c].mean()), 4), "std": round(float(sub[c].std(ddof=1)), 4)}
            for c in metric_cols
        }
    return out


def _evaluate_mode(
    mode_name: str,
    X_common: pd.DataFrame,
    rem_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    te_long = rem_df[rem_df["split"] == "test"]
    y_te = te_long["skip"].to_numpy(dtype=int)
    cids_te = te_long["customer_id"].to_numpy()

    rows: List[Dict[str, Any]] = []
    ind_rows: List[Dict[str, Any]] = []
    v2_extra_rows: List[Dict[str, Any]] = []
    npz_payload: Dict[str, np.ndarray] = {"y_test": y_te, "customer_id_test": cids_te}

    pooled_v1_raw: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_v2_raw: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_v1_cal: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_v2_cal: Dict[str, List[np.ndarray]] = {m: [] for m in SHARED_MODEL_FAMILIES}
    pooled_y: List[np.ndarray] = []
    pooled_cids: List[np.ndarray] = []
    seed42_preds: Dict[str, Any] = {}

    for seed in EVAL_SEEDS:
        v1_res = fit_and_predict_v1_independent(X_common, rem_df, split_col="split", seed=seed)
        v2_res = fit_and_predict_v2_common_independent(X_common, rem_df, split_col="split", seed=seed)

        pooled_y.append(y_te)
        pooled_cids.append(np.array([f"{seed}_{c}" for c in cids_te]))

        for m_name in SHARED_MODEL_FAMILIES:
            rows.append(_pair_row(seed, mode_name, m_name, v1_res[m_name], v2_res[m_name]))

            p1r, p2r = v1_res[m_name]["p_te_raw"], v2_res[m_name]["p_te_raw"]
            p1c, p2c = v1_res[m_name]["p_te_cal"], v2_res[m_name]["p_te_cal"]
            assert not np.shares_memory(p1c, p2c), "Prediction arrays must not share memory!"

            diff_raw = p2r - p1r
            diff_cal = p2c - p1c
            corr_cal = float(np.corrcoef(p1c, p2c)[0, 1]) if np.std(p1c) > 0 and np.std(p2c) > 0 else 1.0
            ind_rows.append({
                "mode": mode_name,
                "seed": seed,
                "model": m_name,
                "n_test": int(len(y_te)),
                "shares_memory": bool(np.shares_memory(p1c, p2c)),
                "exact_equal_raw": bool(np.array_equal(p1r, p2r)),
                "exact_equal_cal": bool(np.array_equal(p1c, p2c)),
                "max_abs_diff_raw": float(np.max(np.abs(diff_raw))),
                "mean_abs_diff_raw": float(np.mean(np.abs(diff_raw))),
                "max_abs_diff_cal": float(np.max(np.abs(diff_cal))),
                "mean_abs_diff_cal": float(np.mean(np.abs(diff_cal))),
                "rmse_diff_cal": float(np.sqrt(np.mean(diff_cal ** 2))),
                "pearson_r_cal": corr_cal,
            })

            npz_payload[f"s{seed}_{m_name}_v1_raw"] = p1r
            npz_payload[f"s{seed}_{m_name}_v2_raw"] = p2r
            npz_payload[f"s{seed}_{m_name}_v1_cal"] = p1c
            npz_payload[f"s{seed}_{m_name}_v2_cal"] = p2c

            pooled_v1_raw[m_name].append(p1r)
            pooled_v2_raw[m_name].append(p2r)
            pooled_v1_cal[m_name].append(p1c)
            pooled_v2_cal[m_name].append(p2c)

        for m_extra in ["random_forest", "lightgbm"]:
            cal_m = v2_res[m_extra]["cal_metrics"]
            v2_extra_rows.append({
                "mode": mode_name,
                "seed": seed,
                "model": m_extra,
                "pr_auc": cal_m["pr_auc"],
                "roc_auc": cal_m["roc_auc"],
                "brier": cal_m["brier"],
                "log_loss": cal_m["log_loss"],
                "ece_10bin": cal_m["ece_10bin"],
                "f1": cal_m["f1"],
            })

        if seed == DEFAULT_SEED:
            seed42_preds = {"v1": v1_res, "v2": v2_res}

    np.savez_compressed(PREDS_DIR / f"predictions_{mode_name}.npz", **npz_payload)

    df = pd.DataFrame(rows)
    ind_df = pd.DataFrame(ind_rows)
    extra_df = pd.DataFrame(v2_extra_rows)

    all_y = np.concatenate(pooled_y)
    all_cids = np.concatenate(pooled_cids)
    paired_ci = {
        m: paired_clustered_bootstrap_deltas_full(
            all_cids,
            all_y,
            np.concatenate(pooled_v1_raw[m]),
            np.concatenate(pooled_v2_raw[m]),
            np.concatenate(pooled_v1_cal[m]),
            np.concatenate(pooled_v2_cal[m]),
            thr_v1=float(df[df["model"] == m]["v1_thr"].mean()),
            thr_v2=float(df[df["model"] == m]["v2_thr"].mean()),
            n_boot=300,
            seed=42,
        )
        for m in SHARED_MODEL_FAMILIES
    }

    v2_extra_summary = {
        m: {
            c: round(float(extra_df[extra_df["model"] == m][c].mean()), 4)
            for c in ["pr_auc", "roc_auc", "brier", "log_loss", "ece_10bin", "f1"]
        }
        for m in ["random_forest", "lightgbm"]
    }

    return df, ind_df, paired_ci, v2_extra_summary, seed42_preds


def run_phase8_2_pipeline() -> Dict[str, Any]:
    t0 = time_mod.perf_counter()
    PHASE8_2_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    rem_df, predictors_59 = load_reminder_population()
    assert len(predictors_59) == 59

    # Build both common-22 matrices (reconstructed vs Phase 8 proxy)
    X_corrected = build_common_22_matrix(rem_df, use_reconstructed_lateness=True)
    X_proxy = build_common_22_matrix(rem_df, use_reconstructed_lateness=False)

    df_corr, ind_corr, ci_corr, extra_corr, s42_corr = _evaluate_mode("reconstructed_lateness", X_corrected, rem_df)
    df_prox, ind_prox, ci_prox, extra_prox, _ = _evaluate_mode("proxy_lateness", X_proxy, rem_df)

    df_corr.to_csv(PHASE8_2_DIR / "common_22_corrected_per_seed.csv", index=False)
    df_prox.to_csv(PHASE8_2_DIR / "common_22_proxy_per_seed.csv", index=False)
    ind_all = pd.concat([ind_corr, ind_prox], ignore_index=True)
    ind_all.to_csv(PHASE8_2_DIR / "prediction_independence_audit.csv", index=False)

    # Load original Phase 8 expanded-59 summary read-only for reference plots
    orig_exp_df = pd.read_csv(PHASE8_DIR / "expanded_59_per_seed.csv")

    # Plot 1: ROC-AUC & PR-AUC across V1 Corrected-22, V2 Corrected-22, and Original V2 Expanded-59
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    x = np.arange(len(SHARED_MODEL_FAMILIES))
    w = 0.25
    v1_roc = [df_corr[df_corr["model"] == m]["v1_roc_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2c_roc = [df_corr[df_corr["model"] == m]["v2_roc_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2e_roc = [orig_exp_df[orig_exp_df["model"] == m]["v2_roc_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    axes[0].bar(x - w, v1_roc, width=w, label="V1 (Corrected 22)")
    axes[0].bar(x, v2c_roc, width=w, label="V2 (Corrected 22)")
    axes[0].bar(x + w, v2e_roc, width=w, label="V2 Expanded (59, Phase 8)")
    axes[0].set_xticks(x, SHARED_MODEL_FAMILIES)
    axes[0].set_ylim(0.66, 0.74)
    axes[0].set_ylabel("5-Seed Mean Test ROC-AUC")
    axes[0].set_title("Independent Common-22 vs. Expanded-59 ROC-AUC")
    axes[0].legend(fontsize=8)

    v1_pr = [df_corr[df_corr["model"] == m]["v1_pr_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2c_pr = [df_corr[df_corr["model"] == m]["v2_pr_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    v2e_pr = [orig_exp_df[orig_exp_df["model"] == m]["v2_pr_auc"].mean() for m in SHARED_MODEL_FAMILIES]
    axes[1].bar(x - w, v1_pr, width=w, label="V1 (Corrected 22)")
    axes[1].bar(x, v2c_pr, width=w, label="V2 (Corrected 22)")
    axes[1].bar(x + w, v2e_pr, width=w, label="V2 Expanded (59, Phase 8)")
    axes[1].set_xticks(x, SHARED_MODEL_FAMILIES)
    axes[1].set_ylim(0.80, 0.86)
    axes[1].set_ylabel("5-Seed Mean Test PR-AUC")
    axes[1].set_title("Independent Common-22 vs. Expanded-59 PR-AUC")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "common22_independent_roc_pr.png", dpi=150)
    plt.close()

    # Plot 2: 5-seed paired customer-clustered 95% CIs (V2 Common-22 - V1 Common-22)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, met, title in zip(
        axes,
        ["delta_pr_auc", "delta_roc_auc", "delta_cal_brier", "delta_log_loss"],
        ["Δ PR-AUC", "Δ ROC-AUC", "Δ Cal Brier (<0 better)", "Δ LogLoss (<0 better)"],
    ):
        means = [ci_corr[m][met]["mean"] for m in SHARED_MODEL_FAMILIES]
        errs_lo = [means[i] - ci_corr[m][met]["ci_low"] for i, m in enumerate(SHARED_MODEL_FAMILIES)]
        errs_hi = [ci_corr[m][met]["ci_high"] - means[i] for i, m in enumerate(SHARED_MODEL_FAMILIES)]
        ax.errorbar(SHARED_MODEL_FAMILIES, means, yerr=[errs_lo, errs_hi], fmt="o", capsize=5)
        ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "common22_paired_deltas_ci.png", dpi=150)
    plt.close()

    # Plot 3: Seed 42 V1 vs V2 calibrated probability scatter (proof of independent execution)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, m in zip(axes, SHARED_MODEL_FAMILIES):
        p1 = s42_corr["v1"][m]["p_te_cal"]
        p2 = s42_corr["v2"][m]["p_te_cal"]
        ax.scatter(p1, p2, s=4, alpha=0.25)
        ax.plot([0, 1], [0, 1], "r--", linewidth=1)
        mad = float(np.mean(np.abs(p2 - p1)))
        ax.set_title(f"{m} (MAD={mad:.4f})")
        ax.set_xlabel("V1 Calibrated P(skip)")
        ax.set_ylabel("V2 Common-22 Calibrated P(skip)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "common22_prediction_scatter_seed42.png", dpi=150)
    plt.close()

    elapsed = round(time_mod.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "seeds": EVAL_SEEDS,
        "common_feature_columns": V1_FEATURE_COLUMNS,
        "shared_models_evaluated": SHARED_MODEL_FAMILIES,
        "unavailable_v1_models": {
            "random_forest": "No V1 implementation exists (V1 only implements LogReg, XGBoost, CatBoost).",
            "lightgbm": "No V1 implementation exists (V1 only implements LogReg, XGBoost, CatBoost).",
        },
        "v2_only_common_22_5seed_means": {
            "reconstructed_lateness": extra_corr,
            "proxy_lateness": extra_prox,
        },
        "feature_mapping_audit": FEATURE_MAPPING_AUDIT,
        "reconstructed_lateness_5seed_summary": _aggregate_5seed(df_corr),
        "reconstructed_lateness_paired_ci95_5seed": ci_corr,
        "proxy_lateness_5seed_summary": _aggregate_5seed(df_prox),
        "proxy_lateness_paired_ci95_5seed": ci_prox,
        "independence_verification": {
            "all_pairs_distinct_memory": bool((~ind_all["shares_memory"]).all()),
            "max_abs_diff_cal_across_all": float(ind_all["max_abs_diff_cal"].max()),
            "min_max_abs_diff_cal": float(ind_all["max_abs_diff_cal"].min()),
        },
    }
    (PHASE8_2_DIR / "phase8_2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_phase8_2_pipeline()
    print(json.dumps(res["reconstructed_lateness_paired_ci95_5seed"], indent=2))
    print(json.dumps(res["independence_verification"], indent=2))
