"""Configuration for the simulated closed-loop feedback cycle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from v2.config import EVAL_SEEDS, V2_ROOT
from v2.evaluation.uplift_metrics import (
    ADVISOR_DAILY_CAPACITY,
    DEFAULT_ATTEND_RATE,
    DEFAULT_MARGIN,
)

DEFAULT_CLOSED_LOOP_ARTIFACT_DIR = V2_ROOT.parent / "artifacts" / "closed_loop"

CLOSED_LOOP_DISCLOSURE = (
    "Simulated feedback cycle on synthetic data; outcomes are drawn from the "
    "simulator, not observed customers."
)


@dataclass(frozen=True)
class ClosedLoopConfig:
    """Immutable configuration for the 5-seed closed-loop simulation."""

    epsilon: float = 0.05
    holdout_rate: float = 0.10
    max_pr_auc_drop: float = 0.005
    max_brier_increase: float = 0.002
    min_val_rows: int = 2000
    min_eff_sample_per_arm: float = 30.0
    advisor_daily_capacity: int = ADVISOR_DAILY_CAPACITY
    service_margin: float = DEFAULT_MARGIN
    attend_rate: float = DEFAULT_ATTEND_RATE
    seeds: tuple[int, ...] = tuple(EVAL_SEEDS)
    n_bootstrap: int = 200
    sleeping_dog_uplift_threshold: float = -0.005
    artifact_dir: Path = DEFAULT_CLOSED_LOOP_ARTIFACT_DIR

    def __post_init__(self) -> None:
        if not (0.05 <= self.epsilon <= 0.10):
            raise ValueError(f"epsilon must be in [0.05, 0.10], got {self.epsilon}")
        if not (0.01 <= self.holdout_rate <= 0.50):
            raise ValueError(f"holdout_rate must be in [0.01, 0.50], got {self.holdout_rate}")
        if self.min_val_rows < 1:
            raise ValueError("min_val_rows must be positive")
        if self.min_eff_sample_per_arm < 1:
            raise ValueError("min_eff_sample_per_arm must be positive")
