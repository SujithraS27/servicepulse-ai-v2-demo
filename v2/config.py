"""Configuration and constants for ServicePulse AI V2."""

from datetime import date
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parent
DB_DIR = V2_ROOT / "db"
RAW_DB_DIR = DB_DIR / "raw"
PROCESSED_DB_DIR = DB_DIR / "processed"
DEFAULT_V2_DB_PATH = DB_DIR / "servicepulse_v2.db"
DEFAULT_V2_GT_PATH = DB_DIR / "ground_truth_v2.csv.gz"
DEFAULT_V2_META_PATH = DB_DIR / "generation_meta.json"

DATASET_VERSION = "v2.0"
DEFAULT_SEED = 42
EVAL_SEEDS = [42, 123, 456, 789, 2026]

N_CUSTOMERS = 25_000
N_DEALERSHIPS = 5
N_ADVISORS = 35  # 7 per dealership

SIM_START_DATE = date(2023, 1, 1)
SIM_END_DATE = date(2025, 7, 31)
MATURE_DUE_CUTOFF = date(2025, 7, 1)  # due_date + 30d <= 2025-07-31

MIN_DUE_GAP_DAYS = 45
OBSERVATION_OFFSET_DAYS = 14
QUALIFYING_EARLY_DAYS = 7
QUALIFYING_LATE_DAYS = 30
P_IN_WINDOW_SCHEDULE = 0.94
WALKIN_VEHICLE_PROB = 0.12
WALKIN_OFFSET_MIN = 20
WALKIN_OFFSET_MAX = 880

ACTIONS = [
    "none",
    "reminder",
    "proof_flex_slot",
    "discount",
    "advisor_call",
]

ACTION_PROBS = {
    "none": 0.15,
    "reminder": 0.35,
    "proof_flex_slot": 0.20,
    "discount": 0.20,
    "advisor_call": 0.10,
}

FIXED_DISCOUNT_AMOUNT = 25.0

SERVICE_CATEGORIES = [
    "oil_filters",
    "brakes",
    "tyres",
    "battery",
    "ac_service",
    "belts_hoses",
]

# Chronological split ranges for mature target windows (due_date <= 2025-07-01)
SPLIT_RANGES = {
    "train": (date(2023, 4, 1), date(2024, 6, 30)),
    "validation": (date(2024, 7, 1), date(2024, 10, 31)),
    "calibration": (date(2024, 11, 1), date(2025, 1, 31)),
    "test": (date(2025, 2, 1), date(2025, 7, 1)),
}
