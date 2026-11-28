"""Environment-backed configuration for ServicePulse AI V2 FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from v2.config import V2_ROOT

DB_PATH = Path(os.getenv("SP_V2_DB_PATH", str(V2_ROOT / "db" / "processed" / "servicepulse_v2_clean.db")))
FEATURES_PATH = Path(os.getenv("SP_V2_FEATURES_PATH", str(V2_ROOT / "artifacts" / "features" / "features_v2.csv.gz")))
FEATURE_DICT_PATH = Path(os.getenv("SP_V2_FEATURE_DICT_PATH", str(V2_ROOT / "artifacts" / "features" / "feature_dictionary.json")))
CHURN_BUNDLE_PATH = Path(os.getenv("SP_V2_CHURN_BUNDLE_PATH", str(V2_ROOT / "artifacts" / "models" / "churn_bundle_seed42.joblib")))
TLEARNER_PATH = Path(os.getenv("SP_V2_TLEARNER_PATH", str(V2_ROOT / "artifacts" / "models" / "t_learner_seed42.joblib")))
ARTIFACTS_DIR = Path(os.getenv("SP_V2_ARTIFACTS_DIR", str(V2_ROOT / "artifacts")))

CORS_ORIGINS: List[str] = [
    o.strip()
    for o in os.getenv(
        "SP_V2_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174",
    ).split(",")
    if o.strip()
]

DEFAULT_SERVICE_MARGIN = float(os.getenv("SP_V2_DEFAULT_MARGIN", "120.0"))
DEFAULT_ATTEND_RATE = float(os.getenv("SP_V2_DEFAULT_ATTEND_RATE", "0.80"))
ADVISOR_DAILY_CAPACITY = int(os.getenv("SP_V2_ADVISOR_CAPACITY", "20"))
