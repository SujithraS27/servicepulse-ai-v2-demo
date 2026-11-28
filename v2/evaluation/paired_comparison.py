"""Paired V1 vs. V2 churn evaluation engine (Common-Feature 22-vs-22 & Expanded-Feature 59-vs-22).

Evaluates frozen V1's 3 model families (`logistic_regression`, `xgboost`, `catboost`)
against V2 on identical mature reminder-only windows, identical splits, identical
5-fold calibration-split selection, and identical Phase 5.2 calibrated-validation
F1 thresholding across all 5 seeds `[42, 123, 456, 789, 2026]`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from v2.config import DEFAULT_SEED
from v2.evaluation.metrics import compute_classification_metrics
from v2.evaluation.v1_adapter import V1_FEATURE_COLUMNS, map_v2_to_v1_features
from v2.models.churn_pipeline import (
    _clip_probs,
    _logit,
    _select_best_calibrator,
    select_val_f1_threshold,
    train_five_churn_models,
)

SHARED_MODEL_FAMILIES = ["logistic_regression", "xgboost", "catboost"]


def _apply_calibrator(p_raw: np.ndarray, cal_type: str, cal_obj: Any) -> np.ndarray:
    if cal_type == "raw" or cal_obj is None:
        return _clip_probs(p_raw)
    if cal_type == "sigmoid":
        return _clip_probs(cal_obj.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1])
    if cal_type == "isotonic":
        return _clip_probs(cal_obj.predict(p_raw))
    raise ValueError(f"Unknown calibrator: {cal_type}")


def fit_and_predict_v1_fair(
    rem_df: pd.DataFrame,
    *,
    split_col: str = "split",
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """Train V1's 3 churn models on V2's 22-feature projection with identical calibration & val-F1 rules."""
    X_all = map_v2_to_v1_features(rem_df)
    tr_m = (rem_df[split_col] == "train").to_numpy()
    va_m = (rem_df[split_col] == "validation").to_numpy()
    ca_m = (rem_df[split_col] == "calibration").to_numpy()
    te_m = (rem_df[split_col] == "test").to_numpy()

    X_tr, y_tr = X_all[tr_m], rem_df.loc[tr_m, "skip"].to_numpy(dtype=int)
    X_va, y_va = X_all[va_m], rem_df.loc[va_m, "skip"].to_numpy(dtype=int)
    X_ca, y_ca = X_all[ca_m], rem_df.loc[ca_m, "skip"].to_numpy(dtype=int)
    X_te, y_te = X_all[te_m], rem_df.loc[te_m, "skip"].to_numpy(dtype=int)

    estimators = {
        "logistic_regression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]),
        "xgboost": XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            early_stopping_rounds=30,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            random_seed=seed,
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
            est.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=30, verbose=False)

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
            "p_te_raw": p_te_raw,
            "p_te_cal": p_te_cal,
            "raw_metrics": raw_m,
            "cal_metrics": cal_m,
        }
    return out


def fit_and_predict_v2_fair(
    rem_df: pd.DataFrame,
    predictors: List[str],
    *,
    split_col: str = "split",
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """Train V2's 3 shared model families on `predictors` (59 expanded) with Phase 5.2 rules."""
    te_df = rem_df[rem_df[split_col] == "test"]
    X_te, y_te = te_df[predictors], te_df["skip"].to_numpy(dtype=int)

    res = train_five_churn_models(rem_df, predictors, split_col=split_col, seed=seed)
    out: Dict[str, Dict[str, Any]] = {}
    for m_name in SHARED_MODEL_FAMILIES:
        w = res[m_name]["wrapper"]
        p_te_raw = w.predict_raw_proba(X_te)
        p_te_cal = w.predict_calibrated_proba(X_te)
        raw_m = compute_classification_metrics(y_te, p_te_raw, threshold=0.50)
        cal_m = compute_classification_metrics(y_te, p_te_cal, threshold=w.threshold_val_f1)
        out[m_name] = {
            "best_calibrator": w.calibrator_type,
            "threshold_val_f1": w.threshold_val_f1,
            "p_te_raw": p_te_raw,
            "p_te_cal": p_te_cal,
            "raw_metrics": raw_m,
            "cal_metrics": cal_m,
        }
    return out


def paired_clustered_bootstrap_deltas(
    customer_ids: np.ndarray,
    y_true: np.ndarray,
    p_v1: np.ndarray,
    p_v2: np.ndarray,
    *,
    thr_v1: float = 0.50,
    thr_v2: float = 0.50,
    n_boot: int = 300,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, float]]:
    """Customer-clustered paired bootstrap 95% CIs for delta = V2 - V1."""
    cids = np.asarray(customer_ids)
    y_true = np.asarray(y_true, dtype=int)
    _, inv = np.unique(cids, return_inverse=True)
    n_cl = int(inv.max()) + 1
    cl_rows: List[np.ndarray] = [[] for _ in range(n_cl)]
    for i, c in enumerate(inv):
        cl_rows[int(c)].append(i)
    cl_arrs = [np.asarray(r, dtype=int) for r in cl_rows]

    rng = np.random.default_rng(seed)
    keys = ["delta_pr_auc", "delta_roc_auc", "delta_brier", "delta_log_loss", "delta_accuracy", "delta_f1"]
    vals: Dict[str, List[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        s_cl = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_arrs[c] for c in s_cl])
        yb = y_true[idx]
        p1, p2 = p_v1[idx], p_v2[idx]
        yh1 = (p1 >= thr_v1).astype(int)
        yh2 = (p2 >= thr_v2).astype(int)

        vals["delta_pr_auc"].append(float(average_precision_score(yb, p2) - average_precision_score(yb, p1)))
        vals["delta_roc_auc"].append(float(roc_auc_score(yb, p2) - roc_auc_score(yb, p1)))
        vals["delta_brier"].append(float(brier_score_loss(yb, p2) - brier_score_loss(yb, p1)))
        vals["delta_log_loss"].append(float(log_loss(yb, p2, labels=[0, 1]) - log_loss(yb, p1, labels=[0, 1])))
        vals["delta_accuracy"].append(float(accuracy_score(yb, yh2) - accuracy_score(yb, yh1)))
        vals["delta_f1"].append(float(f1_score(yb, yh2, zero_division=0) - f1_score(yb, yh1, zero_division=0)))

    return {
        k: {
            "mean": round(float(np.mean(v)), 4),
            "ci_low": round(float(np.quantile(v, 0.025)), 4),
            "ci_high": round(float(np.quantile(v, 0.975)), 4),
        }
        for k, v in vals.items()
    }
