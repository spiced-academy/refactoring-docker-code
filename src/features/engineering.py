# src/features/engineering.py
import pandas as pd
import numpy as np
from typing import List

def add_date_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df["sale_year"] = df[date_col].dt.year
        df["sale_month"] = df[date_col].dt.month
        df["sale_dayofweek"] = df[date_col].dt.dayofweek
    return df

def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if {"sqft_living", "sqft_lot"}.issubset(df.columns):
        df["living_to_lot_ratio"] = df["sqft_living"] / (df["sqft_lot"] + 1)
    if {"bedrooms", "bathrooms"}.issubset(df.columns):
        df["beds_per_bath"] = df["bedrooms"] / (df["bathrooms"] + 0.5)
    return df

def log_transform(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            # only log positive values
            df[f"{c}_log"] = np.log1p(df[c].clip(lower=0))
    return df

def select_model_features(df: pd.DataFrame, features: List[str] | None = None) -> pd.DataFrame:
    if features is None:
        # default selection used in the notebook adapt as needed
        features = [
            "bedrooms","bathrooms","sqft_living","sqft_lot","floors",
            "waterfront","view","condition","grade","lat","long",
            "sale_year","sale_month","living_to_lot_ratio"
        ]
    return df.loc[:, [c for c in features if c in df.columns]].copy()
