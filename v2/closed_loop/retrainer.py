"""Monthly challenger retraining, leakage checks, and promotion gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from v2.closed_loop.config import ClosedLoopConfig
from v2.evaluation.metrics import compute_classification_metrics
from v2.features.point_in_time import BANNED_FEATURE_COLS
from v2.models.churn_pipeline import (
    CalibratedWrapper,
    _build_sklearn_preprocessor,
    _select_best_calibrator,
    select_val_f1_threshold,
)

FORBIDDEN_OUTCOME_AND_GT_PREFIXES = ("true_p_",)
FORBIDDEN_OUTCOME_COLS = {
    "booked",
    "attended",
    "skip",
    "booking_ts",
    "completion_ts",
    "realized_booked",
    "realized_attended",
    "realized_skip",
    "realized_net_value",
}


@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reason: str
    checks: Dict[str, Any]


def verify_no_leakage(
    df: pd.DataFrame,
    cycle_date: pd.Timestamp,
    predictor_cols: List[str],
    mature_col: str = "outcome_mature_date",
) -> None:
    """Raise AssertionError if any future/unmatured row or banned/GT column is present."""
    if len(df) > 0:
        max_mature = pd.to_datetime(df[mature_col]).max()
        if max_mature > pd.to_datetime(cycle_date):
            raise AssertionError(
                f"Temporal leakage detected: max {mature_col}={max_mature.date()} > cycle_date={pd.to_datetime(cycle_date).date()}"
            )

    bad_banned = set(predictor_cols) & (set(BANNED_FEATURE_COLS) | FORBIDDEN_OUTCOME_COLS)
    if bad_banned:
        raise AssertionError(f"Banned or outcome columns in predictors: {sorted(bad_banned)}")

    bad_gt = [c for c in predictor_cols if c.startswith(FORBIDDEN_OUTCOME_AND_GT_PREFIXES)]
    if bad_gt:
        raise AssertionError(f"Ground-truth columns in predictors: {bad_gt}")


def run_data_quality_checks(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    predictor_cols: List[str],
    config: ClosedLoopConfig,
) -> Tuple[bool, List[str]]:
    """Verify training/validation splits meet basic schema and size requirements."""
    issues: List[str] = []
    if len(train_df) < 1000:
        issues.append(f"insufficient_train_rows:{len(train_df)}")
    if len(val_df) < config.min_val_rows:
        issues.append(f"insufficient_val_rows:{len(val_df)}<{config.min_val_rows}")
    missing_cols = [c for c in predictor_cols if c not in train_df.columns or c not in val_df.columns]
    if missing_cols:
        issues.append(f"missing_predictor_cols:{len(missing_cols)}")
    all_nan = [c for c in predictor_cols if c in train_df.columns and train_df[c].isna().all()]
    if all_nan:
        issues.append(f"all_nan_predictors:{all_nan}")
    return (len(issues) == 0), issues


def evaluate_promotion_gate(
    *,
    incumbent_metrics: Dict[str, Any],
    challenger_metrics: Dict[str, Any],
    val_rows: int,
    ess_by_arm: Dict[str, float],
    dq_ok: bool,
    dq_issues: List[str],
    config: ClosedLoopConfig,
) -> PromotionDecision:
    """Enforce strict non-degradation, sample size, and ESS promotion criteria."""
    min_arm_ess = min(ess_by_arm.values()) if ess_by_arm else 0.0
    pr_auc_delta = float(challenger_metrics["pr_auc"]) - float(incumbent_metrics["pr_auc"])
    brier_delta = float(challenger_metrics["brier"]) - float(incumbent_metrics["brier"])

    checks = {
        "data_quality_ok": bool(dq_ok),
        "data_quality_issues": list(dq_issues),
        "val_rows": int(val_rows),
        "val_rows_ok": int(val_rows) >= int(config.min_val_rows),
        "min_arm_ess": float(min_arm_ess),
        "ess_ok": float(min_arm_ess) >= float(config.min_eff_sample_per_arm),
        "pr_auc_delta": round(pr_auc_delta, 6),
        "pr_auc_ok": pr_auc_delta >= -float(config.max_pr_auc_drop),
        "brier_delta": round(brier_delta, 6),
        "brier_ok": brier_delta <= float(config.max_brier_increase),
    }

    fail_reasons: List[str] = []
    if not checks["data_quality_ok"]:
        fail_reasons.append(f"data_quality_failed({','.join(dq_issues)})")
    if not checks["val_rows_ok"]:
        fail_reasons.append(f"val_rows_below_min({val_rows}<{config.min_val_rows})")
    if not checks["ess_ok"]:
        fail_reasons.append(
            f"insufficient_effective_sample_size(min_arm_ess={min_arm_ess:.1f}<{config.min_eff_sample_per_arm:.1f})"
        )
    if not checks["pr_auc_ok"]:
        fail_reasons.append(
            f"pr_auc_regression(delta={pr_auc_delta:+.4f}<-{config.max_pr_auc_drop:.4f})"
        )
    if not checks["brier_ok"]:
        fail_reasons.append(
            f"brier_regression(delta={brier_delta:+.4f}>+{config.max_brier_increase:.4f})"
        )

    if fail_reasons:
        return PromotionDecision(promoted=False, reason="; ".join(fail_reasons), checks=checks)
    return PromotionDecision(promoted=True, reason="all_gates_passed", checks=checks)


def train_monthly_challenger(
    *,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    predictor_cols: List[str],
    incumbent_wrapper: CalibratedWrapper,
    ess_by_arm: Dict[str, float],
    cycle_date: pd.Timestamp,
    config: ClosedLoopConfig,
    seed: int,
) -> Dict[str, Any]:
    """Train a calibrated challenger on matured expanding window and run promotion gate."""
    verify_no_leakage(train_df, cycle_date, predictor_cols)
    verify_no_leakage(val_df, cycle_date, predictor_cols)
    verify_no_leakage(cal_df, cycle_date, predictor_cols)

    dq_ok, dq_issues = run_data_quality_checks(train_df, val_df, predictor_cols, config)

    X_tr = train_df[predictor_cols]
    y_tr = train_df["skip"].to_numpy(dtype=int)
    X_va = val_df[predictor_cols]
    y_va = val_df["skip"].to_numpy(dtype=int)
    X_ca = cal_df[predictor_cols]
    y_ca = cal_df["skip"].to_numpy(dtype=int)

    pre = _build_sklearn_preprocessor(predictor_cols, scale_numeric=False)
    X_tr_mat = pre.fit_transform(X_tr)
    X_ca_mat = pre.transform(X_ca)

    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=6,
        learning_rate=0.06,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=seed,
    )
    clf.fit(X_tr_mat, y_tr)

    p_ca_raw = clf.predict_proba(X_ca_mat)[:, 1]
    best_cal_type, fitted_cal, _ = _select_best_calibrator(p_ca_raw, y_ca, seed=seed)

    temp_wrapper = CalibratedWrapper(
        model_name="closed_loop_challenger_hgb",
        feature_names=list(predictor_cols),
        base_estimator=clf,
        preprocessor=pre,
        calibrator_type=best_cal_type,
        calibrator=fitted_cal[best_cal_type],
        threshold_default=0.50,
        threshold_val_f1=0.50,
    )
    p_va_cal = temp_wrapper.predict_calibrated_proba(X_va)
    thr_va = select_val_f1_threshold(y_va, p_va_cal)

    challenger_wrapper = CalibratedWrapper(
        model_name="closed_loop_challenger_hgb",
        feature_names=list(predictor_cols),
        base_estimator=clf,
        preprocessor=pre,
        calibrator_type=best_cal_type,
        calibrator=fitted_cal[best_cal_type],
        threshold_default=0.50,
        threshold_val_f1=thr_va,
    )

    p_inc_va = incumbent_wrapper.predict_calibrated_proba(X_va)
    inc_metrics = compute_classification_metrics(y_va, p_inc_va, threshold=incumbent_wrapper.threshold_val_f1)
    chal_metrics = compute_classification_metrics(y_va, p_va_cal, threshold=thr_va)

    decision = evaluate_promotion_gate(
        incumbent_metrics=inc_metrics,
        challenger_metrics=chal_metrics,
        val_rows=len(val_df),
        ess_by_arm=ess_by_arm,
        dq_ok=dq_ok,
        dq_issues=dq_issues,
        config=config,
    )

    return {
        "challenger_wrapper": challenger_wrapper,
        "incumbent_metrics": inc_metrics,
        "challenger_metrics": chal_metrics,
        "decision": decision,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
    }
