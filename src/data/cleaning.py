# src/data/cleaning.py
import pandas as pd
import numpy as np
from typing import List

def basic_clean(df: pd.DataFrame, drop_cols: List[str] | None = None) -> pd.DataFrame:
    """
    Basic cleaning pipeline:
      - drop id/date if requested
      - remove non-positive values for key numeric features
      - convert zipcode to str
      - convert yr_renovated 0 -> NaN
      - naive fill for numeric nulls with median
    """
    df = df.copy()
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Remove houses with non-positive price or sqft
    if "price" in df.columns:
        df = df[df["price"] > 0]

    for col in ["sqft_living", "sqft_lot", "bedrooms", "bathrooms"]:
        if col in df.columns:
            df = df[df[col] > 0]

    # year renovated: 0 -> NaN
    if "yr_renovated" in df.columns:
        df["yr_renovated"] = df["yr_renovated"].replace(0, np.nan)

    # zipcode to str
    if "zipcode" in df.columns:
        df["zipcode"] = df["zipcode"].astype(str).str.split("-").str[0]

    # Fill numeric missing with median baseline
    num_cols = df.select_dtypes(include="number").columns
    for c in num_cols:
        if df[c].isna().sum() > 0:
            df[c] = df[c].fillna(df[c].median())

    return df

def remove_outliers_iqr(df: pd.DataFrame, cols: List[str], k: float = 1.5) -> pd.DataFrame:
    """
    Remove rows outside IQR fences for listed columns.
    """
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df
