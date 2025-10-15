# src/models/train.py
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
import numpy as np
from pathlib import Path
from ..utils import save_obj
from ..config import MODELS_DIR, RANDOM_STATE

def train_test_split_df(X, y, test_size=0.2, random_state=RANDOM_STATE):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def fit_basic_linear(preprocessor_pipeline, X_train, y_train):
    """
    preprocessor_pipeline: sklearn pipeline that transforms X (e.g. build_preprocessing_pipeline)
    returns a full pipeline: preprocessor + LinearRegression fitted.
    """
    model = Pipeline([
        ("preprocessor", preprocessor_pipeline),
        ("model", LinearRegression())
    ])
    model.fit(X_train, y_train)
    return model

def fit_ridge_with_cv(preprocessor_pipeline, X_train, y_train, param_grid=None, cv=5):
    if param_grid is None:
        param_grid = {"model__alpha": [0.1, 1.0, 10.0, 50.0]}
    pipe = Pipeline([
        ("preprocessor", preprocessor_pipeline),
        ("model", Ridge(random_state=RANDOM_STATE))
    ])
    gs = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="r2", n_jobs=-1)
    gs.fit(X_train, y_train)
    return gs

def evaluate_model(model_pipeline, X_test, y_test):
    preds = model_pipeline.predict(X_test)
    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return {"r2": r2, "rmse": rmse}

def save_model(model_pipeline, name="kc_model.joblib"):
    path = Path(MODELS_DIR) / name
    save_obj(model_pipeline, path)
    return path
