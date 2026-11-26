"""Central project configuration.

DATA_PATH points to ``diabetes_large_dataset.csv`` at the project root.
If the CSV is absent, ``load_csv`` (in ``diabetes_project.data.load_data``)
extracts it automatically from ``ZIP_PATH`` (``diabetes_dataset.zip``).
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── Dataset location ──────────────────────────────────────────────────────────
DATA_PATH = PROJECT_ROOT / "diabetes_large_dataset.csv"
ZIP_PATH = PROJECT_ROOT / "diabetes_dataset.zip"

# ── Output directories ────────────────────────────────────────────────────────
REPORT_TABLES = PROJECT_ROOT / "reports" / "tables"
REPORT_FIGURES = PROJECT_ROOT / "reports" / "figures"
MODELS = PROJECT_ROOT / "models"

# ── Experiment constants ──────────────────────────────────────────────────────
TARGET = "diabetes_status"
RANDOM_STATE = 42

for _directory in (REPORT_TABLES, REPORT_FIGURES, MODELS):
    _directory.mkdir(parents=True, exist_ok=True)
