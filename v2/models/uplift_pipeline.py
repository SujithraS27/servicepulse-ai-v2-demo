"""Isolated 5-arm T-Learner uplift pipeline for ServicePulse AI V2.

Trains separate booking-propensity and skip-reduction outcome estimators per
canonical treatment arm (`none`, `reminder`, `proof_flex_slot`, `discount`,
`advisor_call`) using ONLY the 59 Phase 4 point-in-time predictors.

Ground-truth files (`ground_truth_v2.csv.gz`) and latent variables are NEVER
imported, loaded, or referenced here.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from v2.config import ACTIONS, DEFAULT_SEED, V2_ROOT
from v2.features.point_in_time import (
    BANNED_FEATURE_COLS,
    DEFAULT_FEATURE_DICT_PATH,
    DEFAULT_FEATURES_PATH,
)

UPLIFT_ARMS = ["proof_flex_slot", "discount", "advisor_call"]
MODELS_ARTIFACT_DIR = V2_ROOT / "artifacts" / "models"


@dataclass
class FiveArmTLearner:
    """Five-arm T-Learner estimating P(book | X, a) and uplift vs. reminder."""

    feature_names: List[str]
    book_models: Dict[str, CatBoostClassifier]
    skip_models: Dict[str, CatBoostClassifier]

    def _prep_X(self, X_df: pd.DataFrame) -> pd.DataFrame:
        X_use = X_df[self.feature_names].copy()
        X_use["dealership_id"] = X_use["dealership_id"].astype(int)
        return X_use

    def predict_arm_book_probs(self, X_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        X_use = self._prep_X(X_df)
        return {
            a: np.clip(self.book_models[a].predict_proba(X_use)[:, 1], 1e-6, 1.0 - 1e-6)
            for a in ACTIONS
        }

    def predict_arm_skip_probs(self, X_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        X_use = self._prep_X(X_df)
        return {
            a: np.clip(self.skip_models[a].predict_proba(X_use)[:, 1], 1e-6, 1.0 - 1e-6)
            for a in ACTIONS
        }

    def predict_uplift_vs_reminder(self, X_df: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
        """Return positive-is-beneficial uplift vs. reminder for booking and skip reduction."""
        p_book = self.predict_arm_book_probs(X_df)
        p_skip = self.predict_arm_skip_probs(X_df)
        book_uplift = {a: p_book[a] - p_book["reminder"] for a in ACTIONS}
        # Skip reduction: P(skip | reminder) - P(skip | a) > 0 means action reduces churn
        skip_reduction = {a: p_skip["reminder"] - p_skip[a] for a in ACTIONS}
        return {
            "p_book": p_book,
            "p_skip": p_skip,
            "book_uplift": book_uplift,
            "skip_reduction": skip_reduction,
        }


def load_all_arm_mature_windows(
    features_path: Path | str = DEFAULT_FEATURES_PATH,
    dict_path: Path | str = DEFAULT_FEATURE_DICT_PATH,
) -> Tuple[pd.DataFrame, List[str]]:
    """Load all mature target windows across all 5 randomized treatment arms."""
    fdict = json.loads(Path(dict_path).read_text(encoding="utf-8"))
    predictors = [f["name"] for f in fdict]
    assert BANNED_FEATURE_COLS.isdisjoint(set(predictors)), "Banned column in predictors!"

    with gzip.open(features_path, "rt", encoding="utf-8") as gz:
        df = pd.read_csv(gz)
    df = df[df["is_mature"] == 1].copy()
    df.reset_index(drop=True, inplace=True)
    return df, predictors


def train_five_arm_t_learner(
    df: pd.DataFrame,
    predictors: List[str],
    *,
    split_col: str = "split",
    seed: int = DEFAULT_SEED,
) -> FiveArmTLearner:
    """Train 5-arm CatBoost T-Learner on `train` (with `validation` early stopping per arm)."""
    tr_df = df[df[split_col] == "train"]
    va_df = df[df[split_col] == "validation"]

    book_models: Dict[str, CatBoostClassifier] = {}
    skip_models: Dict[str, CatBoostClassifier] = {}

    for idx_a, action in enumerate(ACTIONS):
        tr_a = tr_df[tr_df["assigned_action"] == action]
        va_a = va_df[va_df["assigned_action"] == action]

        X_tr = tr_a[predictors].copy()
        X_va = va_a[predictors].copy()
        X_tr["dealership_id"] = X_tr["dealership_id"].astype(int)
        X_va["dealership_id"] = X_va["dealership_id"].astype(int)

        y_tr_book = tr_a["booked"].to_numpy(dtype=int)
        y_va_book = va_a["booked"].to_numpy(dtype=int)
        cb_book = CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            random_seed=seed * 10 + idx_a,
            verbose=0,
            allow_writing_files=False,
        )
        cb_book.fit(
            X_tr,
            y_tr_book,
            cat_features=["dealership_id"],
            eval_set=(X_va, y_va_book),
            early_stopping_rounds=30,
            verbose=False,
        )
        book_models[action] = cb_book

        y_tr_skip = tr_a["skip"].to_numpy(dtype=int)
        y_va_skip = va_a["skip"].to_numpy(dtype=int)
        cb_skip = CatBoostClassifier(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            random_seed=seed * 10 + idx_a + 5,
            verbose=0,
            allow_writing_files=False,
        )
        cb_skip.fit(
            X_tr,
            y_tr_skip,
            cat_features=["dealership_id"],
            eval_set=(X_va, y_va_skip),
            early_stopping_rounds=30,
            verbose=False,
        )
        skip_models[action] = cb_skip

    return FiveArmTLearner(feature_names=predictors, book_models=book_models, skip_models=skip_models)


def save_t_learner(model: FiveArmTLearner, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)


@dataclass
class FiveArmXLearner:
    """Challenger X-Learner (Kunzel et al. 2019) for booking uplift vs. reminder."""

    feature_names: List[str]
    p_book_reminder_model: CatBoostClassifier
    tau_treated_models: Dict[str, CatBoostRegressor]
    tau_control_models: Dict[str, CatBoostRegressor]
    propensity_weight: float = 0.50

    def _prep_X(self, X_df: pd.DataFrame) -> pd.DataFrame:
        X_use = X_df[self.feature_names].copy()
        X_use["dealership_id"] = X_use["dealership_id"].astype(int)
        return X_use

    def predict_uplift_vs_reminder(self, X_df: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
        X_use = self._prep_X(X_df)
        p_rem = np.clip(self.p_book_reminder_model.predict_proba(X_use)[:, 1], 1e-6, 1.0 - 1e-6)
        book_uplift: Dict[str, np.ndarray] = {"none": np.zeros(len(X_use)), "reminder": np.zeros(len(X_use))}
        p_book: Dict[str, np.ndarray] = {"none": p_rem, "reminder": p_rem}
        g = self.propensity_weight
        for a in UPLIFT_ARMS:
            t1 = np.asarray(self.tau_treated_models[a].predict(X_use), dtype=float)
            t0 = np.asarray(self.tau_control_models[a].predict(X_use), dtype=float)
            tau = g * t0 + (1.0 - g) * t1
            book_uplift[a] = tau
            p_book[a] = np.clip(p_rem + tau, 1e-6, 1.0 - 1e-6)
        return {"p_book": p_book, "book_uplift": book_uplift}


def train_five_arm_x_learner(
    df: pd.DataFrame,
    predictors: List[str],
    t_learner: FiveArmTLearner,
    *,
    split_col: str = "split",
    seed: int = DEFAULT_SEED,
) -> FiveArmXLearner:
    """Train challenger X-Learner reusing Stage-1 T-learner outcome models on train/validation only."""
    tr_df = df[df[split_col] == "train"].reset_index(drop=True)
    va_df = df[df[split_col] == "validation"].reset_index(drop=True)

    tau_treated: Dict[str, CatBoostRegressor] = {}
    tau_control: Dict[str, CatBoostRegressor] = {}

    for idx_a, action in enumerate(UPLIFT_ARMS):
        tr_a = tr_df[tr_df["assigned_action"] == action].reset_index(drop=True)
        va_a = va_df[va_df["assigned_action"] == action].reset_index(drop=True)
        tr_c = tr_df[tr_df["assigned_action"] == "reminder"].reset_index(drop=True)
        va_c = va_df[va_df["assigned_action"] == "reminder"].reset_index(drop=True)

        X_tr_a = t_learner._prep_X(tr_a)
        X_va_a = t_learner._prep_X(va_a)
        X_tr_c = t_learner._prep_X(tr_c)
        X_va_c = t_learner._prep_X(va_c)

        mu0_tr_a = t_learner.book_models["reminder"].predict_proba(X_tr_a)[:, 1]
        mu0_va_a = t_learner.book_models["reminder"].predict_proba(X_va_a)[:, 1]
        d1_tr = tr_a["booked"].to_numpy(dtype=float) - mu0_tr_a
        d1_va = va_a["booked"].to_numpy(dtype=float) - mu0_va_a

        mu1_tr_c = t_learner.book_models[action].predict_proba(X_tr_c)[:, 1]
        mu1_va_c = t_learner.book_models[action].predict_proba(X_va_c)[:, 1]
        d0_tr = mu1_tr_c - tr_c["booked"].to_numpy(dtype=float)
        d0_va = mu1_va_c - va_c["booked"].to_numpy(dtype=float)

        reg1 = CatBoostRegressor(
            iterations=350, learning_rate=0.05, depth=5, random_seed=seed * 10 + idx_a + 20, verbose=0, allow_writing_files=False
        )
        reg1.fit(X_tr_a, d1_tr, cat_features=["dealership_id"], eval_set=(X_va_a, d1_va), early_stopping_rounds=25, verbose=False)

        reg0 = CatBoostRegressor(
            iterations=350, learning_rate=0.05, depth=5, random_seed=seed * 10 + idx_a + 30, verbose=0, allow_writing_files=False
        )
        reg0.fit(X_tr_c, d0_tr, cat_features=["dealership_id"], eval_set=(X_va_c, d0_va), early_stopping_rounds=25, verbose=False)

        tau_treated[action] = reg1
        tau_control[action] = reg0

    return FiveArmXLearner(
        feature_names=predictors,
        p_book_reminder_model=t_learner.book_models["reminder"],
        tau_treated_models=tau_treated,
        tau_control_models=tau_control,
    )
