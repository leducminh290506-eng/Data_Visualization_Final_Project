"""Central project configuration.

DATA_PATH points to ``diabetes_large_dataset.csv`` at the project root.
The file is extracted automatically from ``diabetes_dataset.zip`` if it is
absent (the zip must be present in the same directory).
"""
from pathlib import Path
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── Dataset location ──────────────────────────────────────────────────────────
# Primary CSV lives at the project root (extracted from diabetes_dataset.zip).
DATA_PATH = PROJECT_ROOT / "diabetes_large_dataset.csv"
_ZIP_PATH = PROJECT_ROOT / "diabetes_dataset.zip"

if not DATA_PATH.exists() and _ZIP_PATH.exists():
    with zipfile.ZipFile(_ZIP_PATH, "r") as zf:
        # Extract only CSV files; rename to canonical DATA_PATH if needed.
        csv_members = [m for m in zf.namelist() if m.endswith(".csv")]
        if csv_members:
            zf.extract(csv_members[0], PROJECT_ROOT)
            extracted = PROJECT_ROOT / csv_members[0]
            if extracted != DATA_PATH:
                extracted.rename(DATA_PATH)

# ── Output directories ────────────────────────────────────────────────────────
REPORT_TABLES = PROJECT_ROOT / "reports" / "tables"
REPORT_FIGURES = PROJECT_ROOT / "reports" / "figures"
MODELS = PROJECT_ROOT / "models"

# ── Experiment constants ──────────────────────────────────────────────────────
TARGET = "diabetes_status"
RANDOM_STATE = 42

for _directory in (REPORT_TABLES, REPORT_FIGURES, MODELS):
    _directory.mkdir(parents=True, exist_ok=True)
