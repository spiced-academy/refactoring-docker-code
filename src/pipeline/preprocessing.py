# src/pipelines/preprocessing.py
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class DFSelector(BaseEstimator, TransformerMixin):
    """
    Small transformer to select columns from a DataFrame inside an sklearn Pipeline.
    """
    def __init__(self, columns):
        self.columns = columns
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X.loc[:, self.columns]

def build_preprocessing_pipeline(numeric_cols, categorical_cols):
    """
    Build a ColumnTransformer with:
      - median impute + standard scale for numeric columns
      - most_frequent impute + one-hot for categorical columns
    Returns a sklearn Pipeline (with a single 'preprocessor' step).
    """
    num_pipeline = Pipeline([
        ("selector", DFSelector(numeric_cols)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("selector", DFSelector(categorical_cols)),
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_pipeline, numeric_cols),
        ("cat", cat_pipeline, categorical_cols)
    ], remainder="drop")

    pipeline = Pipeline([("preprocessor", preprocessor)])
    return pipeline
