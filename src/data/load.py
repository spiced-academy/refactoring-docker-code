# src/data/load.py
from pathlib import Path
import pandas as pd
from ..config import RAW_DIR, DEFAULT_DATE_COL

def load_csv(path: str | Path = None) -> pd.DataFrame:
    """
    Load the raw King County csv. If path is None it loads from data/raw/kc_house_data.csv
    """
    if path is None:
        path = RAW_DIR / "King_County_House_prices_dataset.csv"
    path = Path(path)
    df = pd.read_csv(path)
    return df
