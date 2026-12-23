"""Cleaning and normalisation.

Every transformer here is fitted inside a scikit-learn ``Pipeline`` on the
training folds only.  That is the whole anti-leakage story: no statistic from
the validation or test data ever touches the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import WINSOR_LOWER_PCT, WINSOR_UPPER_PCT


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to the [lower, upper] percentile seen in training.

    UCI HAR contains a handful of extreme windows (dropped phone, sensor
    spikes).  Clipping instead of deleting keeps every window and keeps the
    distance-based methods (KNN, K-means) from being dominated by one axis.
    """

    def __init__(self, lower_pct: float = WINSOR_LOWER_PCT,
                 upper_pct: float = WINSOR_UPPER_PCT):
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.percentile(X, self.lower_pct, axis=0)
        self.upper_ = np.percentile(X, self.upper_pct, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)


def cleaning_report(X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict:
    """Audit the raw matrices before any modelling and return the findings.

    All decisions taken from this report (which columns to drop) are computed on
    the training split only and then applied to both splits.
    """
    constant_cols = [c for c in X_train.columns if X_train[c].nunique(dropna=False) <= 1]
    duplicate_cols = []
    seen: dict[bytes, str] = {}
    for col in X_train.columns:
        if col in constant_cols:
            continue
        key = np.ascontiguousarray(X_train[col].to_numpy(dtype=np.float64)).tobytes()
        if key in seen:
            duplicate_cols.append(col)
        else:
            seen[key] = col

    q1 = X_train.quantile(0.25)
    q3 = X_train.quantile(0.75)
    iqr = q3 - q1
    outlier_mask = ((X_train < q1 - 3 * iqr) | (X_train > q3 + 3 * iqr))
    per_column_outliers = outlier_mask.sum(axis=0)
    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "nan_train": int(X_train.isna().sum().sum()),
        "nan_test": int(X_test.isna().sum().sum()),
        "inf_train": int(np.isinf(X_train.to_numpy(dtype=float)).sum()),
        "constant_columns": constant_cols,
        "duplicate_columns": duplicate_cols,
        "columns_with_outliers": int((per_column_outliers > 0).sum()),
        "outlier_values_pct": round(
            100 * float(per_column_outliers.sum()) / float(X_train.size), 3
        ),
    }


def drop_uninformative(X_train: pd.DataFrame, X_test: pd.DataFrame, report: dict):
    """Drop constant and duplicated training columns from both splits."""
    drop = list(dict.fromkeys(report["constant_columns"] + report["duplicate_columns"]))
    if not drop:
        return X_train, X_test, drop
    return X_train.drop(columns=drop), X_test.drop(columns=drop), drop
