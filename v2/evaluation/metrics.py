"""Evaluation metrics, customer-clustered bootstrap CIs, and isolated oracle benchmark."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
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

from v2.config import DEFAULT_SEED, DEFAULT_V2_GT_PATH


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def compute_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (p_pred >= lo) & (p_pred <= hi)
        else:
            mask = (p_pred >= lo) & (p_pred < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p_pred[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def compute_calibration_intercept_slope(y_true: np.ndarray, p_pred: np.ndarray) -> tuple[float, float]:
    lp = _logit(p_pred).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, solver="lbfgs")
    lr.fit(lp, y_true)
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def compute_classification_metrics(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    p_pred = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    y_hat = (p_pred >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    cal_int, cal_slope = compute_calibration_intercept_slope(y_true, p_pred)

    return {
        "n": int(len(y_true)),
        "prevalence": float(y_true.mean()),
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, p_pred)),
        "roc_auc": float(roc_auc_score(y_true, p_pred)),
        "brier": float(brier_score_loss(y_true, p_pred)),
        "log_loss": float(log_loss(y_true, p_pred, labels=[0, 1])),
        "ece_10bin": compute_ece(y_true, p_pred, n_bins=10),
        "calibration_intercept": cal_int,
        "calibration_slope": cal_slope,
        "accuracy": float(accuracy_score(y_true, y_hat)),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "specificity": spec,
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def customer_clustered_bootstrap_ci(
    customer_ids: np.ndarray,
    y_true: np.ndarray,
    p_pred: np.ndarray,
    *,
    threshold: float = 0.50,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, float]]:
    """Resample `customer_id` clusters with replacement and compute 95% percentile CIs."""
    cids = np.asarray(customer_ids)
    y_true = np.asarray(y_true, dtype=int)
    p_pred = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)

    _, inv = np.unique(cids, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    cluster_rows: List[np.ndarray] = [[] for _ in range(n_clusters)]
    for row_i, cl_i in enumerate(inv):
        cluster_rows[int(cl_i)].append(row_i)
    cluster_arrays = [np.asarray(r, dtype=int) for r in cluster_rows]

    rng = np.random.default_rng(seed)
    metrics_keys = ["pr_auc", "roc_auc", "brier", "log_loss", "f1", "accuracy"]
    boot_vals: Dict[str, List[float]] = {k: [] for k in metrics_keys}

    for _ in range(n_boot):
        sampled_clusters = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([cluster_arrays[c] for c in sampled_clusters])
        yb = y_true[idx]
        pb = p_pred[idx]
        yhat = (pb >= threshold).astype(int)
        boot_vals["pr_auc"].append(float(average_precision_score(yb, pb)))
        boot_vals["roc_auc"].append(float(roc_auc_score(yb, pb)))
        boot_vals["brier"].append(float(brier_score_loss(yb, pb)))
        boot_vals["log_loss"].append(float(log_loss(yb, pb, labels=[0, 1])))
        boot_vals["f1"].append(float(f1_score(yb, yhat, zero_division=0)))
        boot_vals["accuracy"].append(float(accuracy_score(yb, yhat)))

    out: Dict[str, Dict[str, float]] = {}
    for k in metrics_keys:
        arr = np.asarray(boot_vals[k], dtype=float)
        lo, hi = np.quantile(arr, [alpha / 2.0, 1.0 - alpha / 2.0])
        out[k] = {
            "mean": float(arr.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
        }
    return out


def evaluate_latent_oracle(
    test_tw_ids: np.ndarray,
    y_test: np.ndarray,
    gt_path: Path | str = DEFAULT_V2_GT_PATH,
) -> Dict[str, Any]:
    """Evaluation-only benchmark using true counterfactual P(skip | reminder) from ground_truth_v2.csv.gz.

    Must NEVER be called by training or feature-engineering code.
    """
    with gzip.open(gt_path, "rt", encoding="utf-8") as gz:
        gt_df = pd.read_csv(gz, usecols=["tw_id", "true_p_skip_reminder"])
    gt_map = dict(zip(gt_df["tw_id"].to_numpy(), gt_df["true_p_skip_reminder"].to_numpy(dtype=float)))
    p_oracle = np.asarray([gt_map[int(tw)] for tw in test_tw_ids], dtype=float)
    res = compute_classification_metrics(y_test, p_oracle, threshold=0.50)
    res["benchmark"] = "latent_type_oracle_reminder"
    return res
