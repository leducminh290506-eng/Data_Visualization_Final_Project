from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "diabetes_large_dataset.csv"
REPORT_TABLES = PROJECT_ROOT / "reports" / "tables"
REPORT_FIGURES = PROJECT_ROOT / "reports" / "figures"
MODELS = PROJECT_ROOT / "models"
TARGET = "diabetes_status"
RANDOM_STATE = 42

for directory in (REPORT_TABLES, REPORT_FIGURES, MODELS):
    directory.mkdir(parents=True, exist_ok=True)
