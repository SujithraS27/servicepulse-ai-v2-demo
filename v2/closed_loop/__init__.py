"""Isolated simulated closed-loop feedback cycle for ServicePulse AI V2.

Demonstrates the architectural feedback loop:
Score -> Decide -> Contact (simulated) -> Outcome Logged ->
Monthly Retraining -> Promotion Gate -> Next Month's Decisions.

All outcomes are drawn from the synthetic ground-truth simulator; no real
customer data or production systems are used, and frozen V2 artifacts are
never modified.
"""

from v2.closed_loop.config import ClosedLoopConfig, DEFAULT_CLOSED_LOOP_ARTIFACT_DIR

__all__ = ["ClosedLoopConfig", "DEFAULT_CLOSED_LOOP_ARTIFACT_DIR"]
