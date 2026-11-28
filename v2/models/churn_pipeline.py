"""Five-model churn prediction, calibration, and threshold selection for V2.

Trains Logistic Regression, Random Forest, XGBoost, LightGBM, and CatBoost
strictly on the reminder-only treatment population (`assigned_action == 'reminder'`)
using the 59 Phase 4 point-in-time predictors.

Preprocessing (including `vehicle_age` median imputation) is fitted ONLY on `train`.
Hyperparameter early stopping / threshold selection uses ONLY `validation`.
Probability calibration (Raw vs. Sigmoid vs. Isotonic) uses ONLY `calibration`.
Ground-truth files and latent variables are NEVER imported or read here.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from v2.config import DEFAULT_SEED, V2_ROOT
from v2.features.point_in_time import (
    BANNED_FEATURE_COLS,
    DEFAULT_FEATURE_DICT_PATH,
    DEFAULT_FEATURES_PATH,
    FEATURE_NAMES,
)

MODELS_ARTIFACT_DIR = V2_ROOT / "artifacts" / "models"
MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"]


def _clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = _clip_probs(p)
    return np.log(p_c / (1.0 - p_c))


@dataclass
class CalibratedWrapper:
    """Wraps a fitted base model + training-only preprocessor + calibration mapping."""

    model_name: str
    feature_names: List[str]
    base_estimator: Any
    preprocessor: Optional[ColumnTransformer]
    calibrator_type: str  # "raw", "sigmoid", "isotonic"
    calibrator: Any
    threshold_default: float
    threshold_val_f1: float
    threshold_val_f1_raw: float = 0.50

    def predict_raw_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        X_use = X_df[self.feature_names].copy()
        if self.preprocessor is not None:
            X_mat = self.preprocessor.transform(X_use)
            return _clip_probs(self.base_estimator.predict_proba(X_mat)[:, 1])
        if "dealership_id" in self.feature_names:
            if self.model_name in ("xgboost", "lightgbm"):
                X_use["dealership_id"] = X_use["dealership_id"].astype("category")
            elif self.model_name == "catboost":
                X_use["dealership_id"] = X_use["dealership_id"].astype(int)
        return _clip_probs(self.base_estimator.predict_proba(X_use)[:, 1])

    def predict_calibrated_proba(self, X_df: pd.DataFrame, cal_type: Optional[str] = None) -> np.ndarray:
        raw_p = self.predict_raw_proba(X_df)
        ctype = cal_type or self.calibrator_type
        if ctype == "raw" or self.calibrator is None:
            return raw_p
        if ctype == "sigmoid":
            return _clip_probs(self.calibrator.predict_proba(_logit(raw_p).reshape(-1, 1))[:, 1])
        if ctype == "isotonic":
            return _clip_probs(self.calibrator.predict(raw_p))
        raise ValueError(f"Unknown calibrator type: {ctype}")


def load_reminder_population(
    features_path: Path | str = DEFAULT_FEATURES_PATH,
    dict_path: Path | str = DEFAULT_FEATURE_DICT_PATH,
    split_col: str = "split",
) -> Tuple[pd.DataFrame, List[str]]:
    """Load mature reminder-only rows (`assigned_action == 'reminder'`) and approved predictor names."""
    fdict = json.loads(Path(dict_path).read_text(encoding="utf-8"))
    predictors = [f["name"] for f in fdict]
    assert BANNED_FEATURE_COLS.isdisjoint(set(predictors)), "Banned column found in predictor list!"

    with gzip.open(features_path, "rt", encoding="utf-8") as gz:
        df = pd.read_csv(gz)

    rem_df = df[(df["is_mature"] == 1) & (df["assigned_action"] == "reminder")].copy()
    rem_df.reset_index(drop=True, inplace=True)
    assert split_col in rem_df.columns
    return rem_df, predictors


def _build_sklearn_preprocessor(predictors: List[str], scale_numeric: bool) -> ColumnTransformer:
    cat_cols = ["dealership_id"] if "dealership_id" in predictors else []
    num_cols = [c for c in predictors if c not in cat_cols]
    if scale_numeric:
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    else:
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    transformers: List[Tuple[str, Any, List[str]]] = [("num", num_pipe, num_cols)]
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def _select_best_calibrator(
    p_cal_raw: np.ndarray,
    y_cal: np.ndarray,
    seed: int,
) -> Tuple[str, Any, Dict[str, float]]:
    """Compare raw, sigmoid, and isotonic calibration via 5-fold CV on calibration split only."""
    from sklearn.metrics import brier_score_loss

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_preds = {
        "raw": p_cal_raw.copy(),
        "sigmoid": np.zeros_like(p_cal_raw),
        "isotonic": np.zeros_like(p_cal_raw),
    }

    for tr_idx, va_idx in skf.split(p_cal_raw, y_cal):
        p_tr, y_tr = p_cal_raw[tr_idx], y_cal[tr_idx]
        p_va = p_cal_raw[va_idx]

        sig = LogisticRegression(C=1e6, solver="lbfgs")
        sig.fit(_logit(p_tr).reshape(-1, 1), y_tr)
        cv_preds["sigmoid"][va_idx] = _clip_probs(sig.predict_proba(_logit(p_va).reshape(-1, 1))[:, 1])

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_tr, y_tr)
        cv_preds["isotonic"][va_idx] = _clip_probs(iso.predict(p_va))

    cv_brier = {k: float(brier_score_loss(y_cal, v)) for k, v in cv_preds.items()}
    best_type = min(cv_brier, key=cv_brier.get)

    # Fit final calibrator on full calibration split
    fitted_cal: Dict[str, Any] = {"raw": None}
    sig_full = LogisticRegression(C=1e6, solver="lbfgs")
    sig_full.fit(_logit(p_cal_raw).reshape(-1, 1), y_cal)
    fitted_cal["sigmoid"] = sig_full

    iso_full = IsotonicRegression(out_of_bounds="clip")
    iso_full.fit(p_cal_raw, y_cal)
    fitted_cal["isotonic"] = iso_full

    return best_type, fitted_cal, cv_brier


def select_val_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select F1-maximizing threshold exclusively on validation data."""
    from sklearn.metrics import f1_score

    best_thr = 0.50
    best_f1 = -1.0
    for thr in np.linspace(0.15, 0.85, 71):
        preds = (p_val >= thr).astype(int)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(float(thr), 2))
    return best_thr


def train_five_churn_models(
    rem_df: pd.DataFrame,
    predictors: List[str],
    *,
    split_col: str = "split",
    seed: int = DEFAULT_SEED,
) -> Dict[str, Dict[str, Any]]:
    """Train all 5 churn models, fit calibrators on calibration, and freeze thresholds on validation."""
    tr_df = rem_df[rem_df[split_col] == "train"].copy()
    va_df = rem_df[rem_df[split_col] == "validation"].copy()
    ca_df = rem_df[rem_df[split_col] == "calibration"].copy()

    X_tr, y_tr = tr_df[predictors], tr_df["skip"].to_numpy(dtype=int)
    X_va, y_va = va_df[predictors], va_df["skip"].to_numpy(dtype=int)
    X_ca, y_ca = ca_df[predictors], ca_df["skip"].to_numpy(dtype=int)

    results: Dict[str, Dict[str, Any]] = {}

    for model_name in MODEL_NAMES:
        preproc: Optional[ColumnTransformer] = None
        if model_name == "logistic_regression":
            preproc = _build_sklearn_preprocessor(predictors, scale_numeric=True)
            X_tr_m = preproc.fit_transform(X_tr)
            est = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
            est.fit(X_tr_m, y_tr)
            feat_out = list(preproc.get_feature_names_out())
            imp_vals = np.abs(est.coef_[0])

        elif model_name == "random_forest":
            preproc = _build_sklearn_preprocessor(predictors, scale_numeric=False)
            X_tr_m = preproc.fit_transform(X_tr)
            est = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=20,
                n_jobs=-1,
                random_state=seed,
            )
            est.fit(X_tr_m, y_tr)
            feat_out = list(preproc.get_feature_names_out())
            imp_vals = est.feature_importances_

        elif model_name == "xgboost":
            has_dealer = "dealership_id" in predictors
            X_tr_c = X_tr.copy()
            X_va_c = X_va.copy()
            if has_dealer:
                X_tr_c["dealership_id"] = X_tr_c["dealership_id"].astype("category")
                X_va_c["dealership_id"] = X_va_c["dealership_id"].astype("category")
            est = XGBClassifier(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.85,
                colsample_bytree=0.85,
                early_stopping_rounds=30,
                eval_metric="logloss",
                enable_categorical=has_dealer,
                random_state=seed,
                n_jobs=-1,
            )
            est.fit(X_tr_c, y_tr, eval_set=[(X_va_c, y_va)], verbose=False)
            feat_out = list(predictors)
            imp_vals = est.feature_importances_

        elif model_name == "lightgbm":
            has_dealer = "dealership_id" in predictors
            X_tr_c = X_tr.copy()
            X_va_c = X_va.copy()
            if has_dealer:
                X_tr_c["dealership_id"] = X_tr_c["dealership_id"].astype("category")
                X_va_c["dealership_id"] = X_va_c["dealership_id"].astype("category")
            est = LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            est.fit(
                X_tr_c,
                y_tr,
                eval_set=[(X_va_c, y_va)],
                callbacks=[lgb_early_stopping(30, verbose=False)],
            )
            feat_out = list(predictors)
            imp_vals = est.feature_importances_.astype(float)

        elif model_name == "catboost":
            has_dealer = "dealership_id" in predictors
            X_tr_c = X_tr.copy()
            X_va_c = X_va.copy()
            if has_dealer:
                X_tr_c["dealership_id"] = X_tr_c["dealership_id"].astype(int)
                X_va_c["dealership_id"] = X_va_c["dealership_id"].astype(int)
            est = CatBoostClassifier(
                iterations=500,
                learning_rate=0.05,
                depth=6,
                random_seed=seed,
                verbose=0,
                allow_writing_files=False,
            )
            fit_kw: Dict[str, Any] = {
                "eval_set": (X_va_c, y_va),
                "early_stopping_rounds": 30,
                "verbose": False,
            }
            if has_dealer:
                fit_kw["cat_features"] = ["dealership_id"]
            est.fit(X_tr_c, y_tr, **fit_kw)
            feat_out = list(predictors)
            imp_vals = np.asarray(est.get_feature_importance(), dtype=float)

        else:
            raise ValueError(f"Unsupported model: {model_name}")

        wrapper_tmp = CalibratedWrapper(
            model_name=model_name,
            feature_names=predictors,
            base_estimator=est,
            preprocessor=preproc,
            calibrator_type="raw",
            calibrator=None,
            threshold_default=0.50,
            threshold_val_f1=0.50,
        )

        p_va_raw = wrapper_tmp.predict_raw_proba(X_va)
        p_ca_raw = wrapper_tmp.predict_raw_proba(X_ca)

        best_cal_type, fitted_cals, cal_cv_brier = _select_best_calibrator(p_ca_raw, y_ca, seed=seed)
        thr_val_f1_raw = select_val_f1_threshold(y_va, p_va_raw)

        wrapper = CalibratedWrapper(
            model_name=model_name,
            feature_names=predictors,
            base_estimator=est,
            preprocessor=preproc,
            calibrator_type=best_cal_type,
            calibrator=fitted_cals[best_cal_type],
            threshold_default=0.50,
            threshold_val_f1=0.50,
            threshold_val_f1_raw=thr_val_f1_raw,
        )
        p_va_cal = wrapper.predict_calibrated_proba(X_va)
        thr_val_f1_cal = select_val_f1_threshold(y_va, p_va_cal)
        wrapper.threshold_val_f1 = thr_val_f1_cal

        results[model_name] = {
            "wrapper": wrapper,
            "all_calibrators": fitted_cals,
            "cal_cv_brier": cal_cv_brier,
            "best_calibrator": best_cal_type,
            "threshold_val_f1": thr_val_f1_cal,
            "threshold_val_f1_raw": thr_val_f1_raw,
            "feature_importance": list(zip(feat_out, [float(v) for v in imp_vals])),
        }

    return results


def save_churn_bundle(results: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(results, out_path)
