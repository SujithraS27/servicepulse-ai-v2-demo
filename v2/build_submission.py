"""Build reproducible <20 MB ServicePulse AI V2 submission ZIP (`servicepulse-ai-v2-submission.zip`).

Resolves all paths relative to its own location, stages a serving-compacted copy of the
cleaned V2 database (VACUUMed after dropping non-serving research tables) and latest-window
feature matrix (25,000 rows) without modifying any original files, retains all runtime source
code, data_gen, data_quality, db/schema.py, production model bundles, evaluation JSONs/CSVs,
frontend src/dist, and tests, and enforces a strict < 20,000,000-byte limit.
"""

from __future__ import annotations

import gzip
import shutil
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from typing import List

import pandas as pd

V2_DIR = Path(__file__).resolve().parent
REPO_ROOT = V2_DIR.parent
OUTPUT_ZIP = REPO_ROOT / "servicepulse-ai-v2-submission.zip"
MAX_ZIP_BYTES = 20_000_000  # Strictly below 20,000,000 bytes

PROHIBITED_PARTS = {
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "raw",
}
PROHIBITED_FILENAMES = {
    "ground_truth_v2.csv.gz",
    "servicepulse_v2.db",
    "predictions_22_vs_59.npz",
    "predictions_reconstructed_lateness.npz",
    "predictions_proxy_lateness.npz",
}


def _should_skip(rel_path: Path) -> bool:
    if any(part in PROHIBITED_PARTS for part in rel_path.parts):
        return True
    if rel_path.name in PROHIBITED_FILENAMES:
        return True
    if rel_path.suffix in {".pyc", ".pyo", ".log", ".tmp", ".npz", ".png"}:
        return True
    return False


def _stage_serving_features(src_gz: Path, dst_gz: Path) -> None:
    """Write latest mature target window per customer (25,000 serving rows) without touching src."""
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src_gz, "rt", encoding="utf-8") as gz:
        df = pd.read_csv(gz)
    df = df[df["is_mature"] == 1].copy()
    df["due_date_dt"] = pd.to_datetime(df["due_date"])
    latest = (
        df.sort_values(["customer_id", "due_date_dt", "tw_id"])
        .groupby("customer_id", as_index=False)
        .tail(1)
        .drop(columns=["due_date_dt"])
        .reset_index(drop=True)
    )
    with gzip.open(dst_gz, "wt", encoding="utf-8") as gz_out:
        latest.to_csv(gz_out, index=False)


def _stage_serving_db(src_db: Path, dst_db: Path) -> None:
    """Create a VACUUMed serving copy of the cleaned DB (retaining all runtime tables) without touching src."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_db, dst_db)
    conn = sqlite3.connect(str(dst_db))
    try:
        for tbl in [
            "target_windows",
            "reminders",
            "reminder_responses",
            "appointments",
            "cancellations_no_shows",
            "feedback_complaints",
            "quarantined_records",
        ]:
            conn.execute(f"DROP TABLE IF EXISTS {tbl}")
        conn.commit()
        conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()


def build_submission_zip() -> Path:
    files_to_pack: List[tuple[Path, str]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)

        # 1. Stage compacted serving DB & latest-window features (original files untouched)
        staged_db = tmp_root / "servicepulse_v2_clean.db"
        _stage_serving_db(V2_DIR / "db" / "processed" / "servicepulse_v2_clean.db", staged_db)
        files_to_pack.append((staged_db, "v2/db/processed/servicepulse_v2_clean.db"))
        files_to_pack.append((V2_DIR / "db" / "processed" / "quality_metrics.json", "v2/db/processed/quality_metrics.json"))

        staged_feat = tmp_root / "features_v2.csv.gz"
        _stage_serving_features(V2_DIR / "artifacts" / "features" / "features_v2.csv.gz", staged_feat)
        files_to_pack.append((staged_feat, "v2/artifacts/features/features_v2.csv.gz"))
        files_to_pack.append((V2_DIR / "artifacts" / "features" / "feature_dictionary.json", "v2/artifacts/features/feature_dictionary.json"))
        files_to_pack.append((V2_DIR / "artifacts" / "features" / "feature_meta.json", "v2/artifacts/features/feature_meta.json"))

        # 2. Explicit inclusion of V2 runtime code, data_gen, data_quality, models, evaluation summaries, frontend, tests & docs
        include_dirs = [
            V2_DIR / "backend",
            V2_DIR / "data_gen",
            V2_DIR / "data_quality",
            V2_DIR / "evaluation",
            V2_DIR / "features",
            V2_DIR / "models",
            V2_DIR / "tests",
            V2_DIR / "artifacts" / "models",
            V2_DIR / "frontend" / "src",
            V2_DIR / "frontend" / "dist",
        ]
        for d in include_dirs:
            for p in sorted(d.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(REPO_ROOT)
                    if not _should_skip(rel):
                        files_to_pack.append((p, rel.as_posix()))

        # Evaluation JSONs & CSVs (excluding large plots/npz)
        for pdir in ["metrics", "phase6", "phase7", "phase8", "phase8_2", "phase8_3"]:
            for p in sorted((V2_DIR / "artifacts" / pdir).glob("*")):
                if p.is_file():
                    rel = p.relative_to(REPO_ROOT)
                    if not _should_skip(rel):
                        files_to_pack.append((p, rel.as_posix()))

        # Root, db source package, markdown reports, & frontend config/manifest/docs files
        explicit_files = [
            V2_DIR / "__init__.py",
            V2_DIR / "config.py",
            V2_DIR / "db" / "__init__.py",
            V2_DIR / "db" / "schema.py",
            V2_DIR / "db" / "generation_meta.json",
            V2_DIR / "requirements_v2.txt",
            V2_DIR / ".env.example",
            V2_DIR / "build_submission.py",
            V2_DIR / "frontend" / "index.html",
            V2_DIR / "frontend" / "package.json",
            V2_DIR / "frontend" / "package-lock.json",
            V2_DIR / "frontend" / "tsconfig.json",
            V2_DIR / "frontend" / "vite.config.ts",
            V2_DIR / "frontend" / "tailwind.config.js",
            V2_DIR / "frontend" / "postcss.config.js",
            V2_DIR / "frontend" / "README.md",
        ] + sorted(V2_DIR.glob("*.md")) + sorted((V2_DIR / "docs").glob("*.md"))
        for f in explicit_files:
            if f.exists():
                files_to_pack.append((f, f.relative_to(REPO_ROOT).as_posix()))

        # Deduplicate & sort deterministically
        seen = set()
        unique_pack: List[tuple[Path, str]] = []
        for src, arc in sorted(files_to_pack, key=lambda x: x[1]):
            if arc not in seen:
                seen.add(arc)
                unique_pack.append((src, arc))

        if OUTPUT_ZIP.exists():
            OUTPUT_ZIP.unlink()

        with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for src, arc in unique_pack:
                zinfo = zipfile.ZipInfo(arc, date_time=(2026, 11, 28, 0, 0, 0))
                zinfo.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zinfo, src.read_bytes())

    size_bytes = OUTPUT_ZIP.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(f"Created: {OUTPUT_ZIP}")
    print(f"File count: {len(unique_pack)}")
    print(f"Final ZIP size: {size_mb:.2f} MB ({size_bytes:,} bytes)")
    if size_bytes >= MAX_ZIP_BYTES:
        raise RuntimeError(f"ZIP exceeds 20,000,000-byte limit: {size_bytes:,} bytes ({size_mb:.2f} MB)")
    return OUTPUT_ZIP


if __name__ == "__main__":
    build_submission_zip()
