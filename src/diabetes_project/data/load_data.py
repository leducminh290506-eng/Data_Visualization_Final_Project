from pathlib import Path
import pandas as pd


def load_csv(path: Path) -> pd.DataFrame:
    """Load the supplied CSV without silently changing missing values."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path, low_memory=False)
