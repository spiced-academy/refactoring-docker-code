from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"

# ensure dirs exist
for p in (RAW_DIR, PROCESSED_DIR, MODELS_DIR):
    os.makedirs(p, exist_ok=True)

RANDOM_STATE = 42

# sensible defaults derived from the notebook
TARGET = "price"
DEFAULT_DATE_COL = "date"

# common numeric columns (you can override from notebook)
NUMERIC_DEFAULTS = [
    "bedrooms","bathrooms","sqft_living","sqft_lot",
    "floors","waterfront","view","condition","grade",
    "sqft_above","sqft_basement","yr_built","yr_renovated",
    "lat","long"
]
