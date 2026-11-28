"""Frozen V1 compatibility adapter for paired V1-vs-V2 churn evaluation on identical V2 splits.

Maps V2's 59 point-in-time predictors (`features_v2.csv.gz`) into V1's exact 22-feature schema
(`FEATURE_COLUMNS` from `backend/ml/dataset.py`) without modifying any V1 files, and trains
V1's 3-model architecture (`logistic_regression`, `xgboost`, `catboost`) on the exact same
reminder-only V2 splits (`train`, `validation`, `calibration`, `test`).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from v2.config import DEFAULT_SEED
from v2.evaluation.metrics import compute_classification_metrics
from v2.models.churn_pipeline import select_val_f1_threshold

V1_FEATURE_COLUMNS: List[str] = [
    "days_since_last_service",
    "mean_service_interval",
    "historical_late_fraction",
    "mean_days_late",
    "num_past_services",
    "cancellation_rate",
    "decline_rate",
    "reminder_response_rate",
    "reminder_response_lag_mean",
    "price_sensitivity",
    "price_surprise_rate",
    "delay_rate",
    "wallet_gap_score",
    "gap_oil_filters",
    "gap_brakes",
    "gap_tyres",
    "gap_battery",
    "gap_ac_service",
    "gap_belts_hoses",
    "vehicle_age",
    "odometer",
    "avg_ro_value",
]


def map_v2_to_v1_features(v2_df: pd.DataFrame) -> pd.DataFrame:
    """Project V2 point-in-time predictors into V1's exact 22-feature schema."""
    out = pd.DataFrame(index=v2_df.index)
    out["days_since_last_service"] = v2_df["days_since_last_service"]
    out["mean_service_interval"] = v2_df["mean_service_interval"]
    # V1 historical_late_fraction / mean_days_late approximate via RO delay rate & dealership delay
    out["historical_late_fraction"] = v2_df["ro_delay_rate"]
    out["mean_days_late"] = v2_df["dealership_avg_delay_14d"]
    out["num_past_services"] = v2_df["service_frequency_12m"]
    out["cancellation_rate"] = v2_df["cancellation_rate"]
    out["decline_rate"] = v2_df["price_sensitivity_proxy"]
    out["reminder_response_rate"] = v2_df["reminder_open_rate"]
    out["reminder_response_lag_mean"] = v2_df["mean_response_delay_days"]
    out["price_sensitivity"] = v2_df["discount_dependency_rate"]
    out["price_surprise_rate"] = v2_df["completed_line_price_surprise_rate"]
    out["delay_rate"] = v2_df["ro_delay_rate"]
    out["wallet_gap_score"] = v2_df["due_categories_count"] / 6.0
    out["gap_oil_filters"] = v2_df["cat_gap_oil_filters"]
    out["gap_brakes"] = v2_df["cat_gap_brakes"]
    out["gap_tyres"] = v2_df["cat_gap_tyres"]
    out["gap_battery"] = v2_df["cat_gap_battery"]
    out["gap_ac_service"] = v2_df["cat_gap_ac_service"]
    out["gap_belts_hoses"] = v2_df["cat_gap_belts_hoses"]
    out["vehicle_age"] = v2_df["vehicle_age"]
    out["odometer"] = v2_df["odometer_imputed"]
    out["avg_ro_value"] = v2_df["avg_invoice_value"]
    return out[V1_FEATURE_COLUMNS]


def run_v1_churn_on_v2_splits(
    rem_df: pd.DataFrame,
    *,
    split_col: str = "split",
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """Train V1's 3 churn models on identical V2 reminder-only splits and evaluate on test."""
    X_all = map_v2_to_v1_features(rem_df)
    tr_m = (rem_df[split_col] == "train").to_numpy()
    va_m = (rem_df[split_col] == "validation").to_numpy()
    te_m = (rem_df[split_col] == "test").to_numpy()

    X_tr, y_tr = X_all[tr_m], rem_df.loc[tr_m, "skip"].to_numpy(dtype=int)
    X_va, y_va = X_all[va_m], rem_df.loc[va_m, "skip"].to_numpy(dtype=int)
    X_te, y_te = X_all[te_m], rem_df.loc[te_m, "skip"].to_numpy(dtype=int)

    out: Dict[str, Dict[str, Any]] = {}

    # 1. V1 Logistic Regression (train-fitted median imputer + scaler)
    lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
    ])
    lr.fit(X_tr, y_tr)
    p_va_lr = lr.predict_proba(X_va)[:, 1]
    p_te_lr = lr.predict_proba(X_te)[:, 1]
    thr_lr = select_val_f1_threshold(y_va, p_va_lr)
    out["v1_logistic_regression"] = compute_classification_metrics(y_te, p_te_lr, threshold=thr_lr)

    # 2. V1 XGBoost
    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        early_stopping_rounds=25,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    p_va_xgb = xgb.predict_proba(X_va)[:, 1]
    p_te_xgb = xgb.predict_proba(X_te)[:, 1]
    thr_xgb = select_val_f1_threshold(y_va, p_va_xgb)
    out["v1_xgboost"] = compute_classification_metrics(y_te, p_te_xgb, threshold=thr_xgb)

    # 3. V1 CatBoost
    cb = CatBoostClassifier(
        iterations=400,
        learning_rate=0.05,
        depth=6,
        random_seed=seed,
        verbose=0,
        allow_writing_files=False,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=25, verbose=False)
    p_va_cb = cb.predict_proba(X_va)[:, 1]
    p_te_cb = cb.predict_proba(X_te)[:, 1]
    thr_cb = select_val_f1_threshold(y_va, p_va_cb)
    out["v1_catboost"] = compute_classification_metrics(y_te, p_te_cb, threshold=thr_cb)

    return out
