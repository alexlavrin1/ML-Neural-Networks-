"""Preprocessing: signed log on heavy-tailed columns, then standardisation.

All statistics are estimated on the data passed to `fit` (training data only)
and applied unchanged by `transform` (validation / test data).
"""
import numpy as np
import pandas as pd

# Heavy-tailed columns with thousands of distinct values (from the EDA)
LOG_COLS = ["X01", "X02", "X08", "X09", "X10", "X11", "X12",
            "X14", "X18", "X19", "X20", "X21", "X23"]


def signed_log(x):
    """sign(x) * log(1 + |x|): compresses large values, keeps sign and order."""
    return np.sign(x) * np.log1p(np.abs(x))


def fit(X: pd.DataFrame, log_cols=LOG_COLS) -> dict:
    """Learn the preprocessing parameters on training data."""
    Z = X.copy().astype(float)
    Z[log_cols] = signed_log(Z[log_cols])
    mean = Z.mean()
    std = Z.std().replace(0, 1.0)   # guard against constant columns
    return {"log_cols": log_cols, "columns": list(X.columns),
            "mean": mean, "std": std}


def transform(X: pd.DataFrame, params: dict) -> np.ndarray:
    """Apply the learned parameters. Returns a float numpy array for the network."""
    assert list(X.columns) == params["columns"], "columns differ from fit data"
    Z = X.copy().astype(float)
    Z[params["log_cols"]] = signed_log(Z[params["log_cols"]])
    Z = (Z - params["mean"]) / params["std"]
    return Z.to_numpy()