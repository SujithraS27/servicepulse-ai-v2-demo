"""IPW-weighted epsilon-greedy contextual bandit with V2 policy guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from v2.config import ACTIONS
from v2.evaluation.uplift_metrics import ACTION_COSTS


def determine_eligible_actions(
    *,
    sms_consent: float,
    email_consent: float,
    call_consent: float,
    min_uplift_vs_reminder: float,
    max_uplift_vs_reminder: float,
    advisor_cap_remaining: int,
) -> Tuple[List[str], bool, bool]:
    """Return (eligible_actions, consent_ok, is_sleeping_dog) enforcing V2 guardrails."""
    digital_ok = (float(sms_consent) > 0.0) or (float(email_consent) > 0.0)
    call_ok = float(call_consent) > 0.0
    consent_ok = digital_ok or call_ok
    is_sleeping_dog = (float(min_uplift_vs_reminder) <= -0.02) and (float(max_uplift_vs_reminder) <= 0.01)

    if not consent_ok or is_sleeping_dog:
        return ["none"], consent_ok, is_sleeping_dog

    eligible: List[str] = ["none"]
    if digital_ok:
        eligible.extend(["reminder", "proof_flex_slot", "discount"])
    if call_ok and int(advisor_cap_remaining) > 0:
        eligible.append("advisor_call")
    return eligible, True, False


@dataclass
class BanditArmStats:
    count: int = 0
    sum_w: float = 0.0
    sum_w2: float = 0.0
    sum_w_val: float = 0.0

    def update(self, value: float, propensity: float) -> None:
        p = max(float(propensity), 1e-4)
        w = 1.0 / p
        self.count += 1
        self.sum_w += w
        self.sum_w2 += w * w
        self.sum_w_val += w * float(value)

    @property
    def ess(self) -> float:
        if self.sum_w2 <= 0.0:
            return 0.0
        return float((self.sum_w ** 2) / self.sum_w2)

    @property
    def ipw_mean_value(self) -> Optional[float]:
        if self.sum_w <= 0.0:
            return None
        return float(self.sum_w_val / self.sum_w)


@dataclass
class EpsilonGreedyBandit:
    """IPW-weighted epsilon-greedy bandit over canonical V2 actions."""

    epsilon: float = 0.05
    arms: Dict[str, BanditArmStats] = field(
        default_factory=lambda: {a: BanditArmStats() for a in ACTIONS}
    )

    def update_matured(self, matured_records: List[Dict[str, float | str]]) -> int:
        """Update per-arm IPW value estimates strictly from matured outcomes."""
        n_updated = 0
        for rec in matured_records:
            action = str(rec["chosen_action"])
            if action not in self.arms:
                continue
            propensity = float(rec["propensity"])
            net_value = float(rec["realized_net_value"])
            self.arms[action].update(value=net_value, propensity=propensity)
            n_updated += 1
        return n_updated

    def effective_sample_sizes(self) -> Dict[str, float]:
        return {a: round(self.arms[a].ess, 2) for a in ACTIONS}

    def arm_estimates(self) -> Dict[str, Optional[float]]:
        return {
            a: (round(v, 4) if (v := self.arms[a].ipw_mean_value) is not None else None)
            for a in ACTIONS
        }

    def select_action(
        self,
        *,
        model_net_values: Dict[str, float],
        model_abs_values: Optional[Dict[str, float]] = None,
        eligible_actions: List[str],
        consent_ok: bool,
        is_sleeping_dog: bool,
        rng: np.random.Generator,
    ) -> Dict[str, object]:
        """Choose an action with guardrails and exact propensity logging."""
        if (not consent_ok) or is_sleeping_dog or len(eligible_actions) <= 1:
            return {
                "action": "none",
                "base_action": "none",
                "propensity": 1.0,
                "is_explored": False,
                "guardrail_blocked": True,
                "exploration_cost": 0.0,
            }

        # Blend model expected absolute net value with matured IPW bandit estimate (same scale)
        abs_map = model_abs_values if model_abs_values is not None else model_net_values
        blended_abs: Dict[str, float] = {}
        for a in eligible_actions:
            m_abs = float(abs_map.get(a, 0.0))
            b_nv = self.arms[a].ipw_mean_value
            ess = self.arms[a].ess
            if b_nv is not None and ess > 0.0:
                w_bandit = min(0.35, ess / (ess + 200.0))
                blended_abs[a] = (1.0 - w_bandit) * m_abs + w_bandit * b_nv
            else:
                blended_abs[a] = m_abs

        # Exploitation choice with incremental NV <= 0 -> reminder (or none if reminder ineligible)
        active_candidates = [a for a in eligible_actions if a != "none"]
        best_action = max(active_candidates, key=lambda a: blended_abs[a]) if active_candidates else "none"
        if float(model_net_values.get(best_action, 0.0)) <= 0.0 and blended_abs.get(best_action, 0.0) <= blended_abs.get("reminder", 0.0):
            best_action = "reminder" if "reminder" in eligible_actions else "none"

        # Explore uniformly among active eligible actions (never force none if active treatments exist)
        explore_pool = active_candidates if active_candidates else eligible_actions
        k = len(explore_pool)
        u = float(rng.random())
        if u < self.epsilon and k > 1:
            chosen = str(explore_pool[int(rng.integers(0, k))])
            is_explored = chosen != best_action
        else:
            chosen = best_action
            is_explored = False

        if chosen == best_action:
            propensity = (1.0 - self.epsilon) + (self.epsilon / k if chosen in explore_pool else 0.0)
        else:
            propensity = self.epsilon / k

        exploration_cost = (
            max(0.0, float(sum(ACTION_COSTS[chosen])) - float(sum(ACTION_COSTS[best_action])))
            if is_explored
            else 0.0
        )

        return {
            "action": chosen,
            "base_action": best_action,
            "propensity": float(propensity),
            "is_explored": bool(is_explored),
            "guardrail_blocked": False,
            "exploration_cost": float(exploration_cost),
        }
