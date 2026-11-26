"""Dataset loading utilities with automatic zip extraction fallback."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pandas as pd

from diabetes_project.config import DATA_PATH, ZIP_PATH


def ensure_dataset_extracted(
    csv_path: Path,
    zip_path: Path | None = None,
) -> Path:
    """Ensure ``csv_path`` exists, extracting it from a sibling zip if needed.

    Parameters
    ----------
    csv_path : Target CSV path.
    zip_path : Optional path to the zip archive. Defaults to
               ``csv_path.with_name('diabetes_dataset.zip')``, falling back to
               ``config.ZIP_PATH`` when ``csv_path == config.DATA_PATH``.
    """
    if csv_path.exists():
        return csv_path

    candidate_zips: list[Path] = []
    if zip_path is not None:
        candidate_zips.append(zip_path)
    sibling_zip = csv_path.with_name("diabetes_dataset.zip")
    if sibling_zip not in candidate_zips:
        candidate_zips.append(sibling_zip)
    if csv_path == DATA_PATH and ZIP_PATH not in candidate_zips:
        candidate_zips.append(ZIP_PATH)

    found_zip = next((z for z in candidate_zips if z.exists()), None)
    if found_zip is None:
        raise FileNotFoundError(
            f"Dataset not found at {csv_path} and no zip archive found at "
            f"{[str(z) for z in candidate_zips]}."
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(found_zip, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv") and not m.startswith("__MACOSX/")]
        if not csv_members:
            raise FileNotFoundError(f"No CSV file found inside archive: {found_zip}")
        # Prefer exact filename match if multiple CSVs exist
        preferred = next(
            (m for m in csv_members if Path(m).name == csv_path.name),
            csv_members[0],
        )
        with zf.open(preferred) as src, open(csv_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    return csv_path


def load_csv(path: Path = DATA_PATH, zip_path: Path | None = None) -> pd.DataFrame:
    """Load the supplied CSV without silently changing missing values.

    Automatically extracts the CSV from ``diabetes_dataset.zip`` if the CSV is
    missing on disk and the archive is present.
    """
    resolved = ensure_dataset_extracted(Path(path), zip_path=zip_path)
    return pd.read_csv(resolved, low_memory=False)
