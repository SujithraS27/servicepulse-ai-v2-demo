"""Read-only loader for precomputed closed-loop simulation artifacts."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

from v2.closed_loop.config import CLOSED_LOOP_DISCLOSURE, DEFAULT_CLOSED_LOOP_ARTIFACT_DIR


@lru_cache(maxsize=1)
def get_closed_loop_summary(artifact_dir: Path | None = None) -> Dict[str, Any]:
    """Load precomputed 5-seed closed-loop summary JSON without fitting during requests."""
    target_dir = artifact_dir or DEFAULT_CLOSED_LOOP_ARTIFACT_DIR
    summary_path = target_dir / "closed_loop_summary.json"
    if not summary_path.exists():
        return {
            "available": False,
            "disclosure": CLOSED_LOOP_DISCLOSURE,
            "monthly_summary": [],
            "aggregate": {},
        }
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    data["available"] = True
    return data
