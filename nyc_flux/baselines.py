"""Reference forecasters used as baselines in the CV."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class HistoricalMean(BaseEstimator, RegressorMixin):
    """Mean of the training target for each (zone, day of week, hour) cell.

    This is the "historical mean" model of the brief: it captures each zone's
    typical weekly profile but ignores everything that happened recently.
    The mean is taken on the log1p scale, i.e. it is the forecast that
    minimises squared error of the target for that cell. Unseen cells fall back
    to the zone mean, then to the global mean.

    ``keys`` can be changed, e.g. ("zone_id", "hour") for a coarser profile.
    """

    def __init__(self, keys=("zone_id", "dow", "hour")):
        self.keys = keys

    def fit(self, X: pd.DataFrame, y):
        keys = list(self.keys)
        d = X[keys].copy()
        d["_y"] = np.asarray(y, dtype="float64")
        self.table_ = d.groupby(keys, observed=True)["_y"].mean().rename("_pred")
        self.zone_mean_ = d.groupby(keys[0], observed=True)["_y"].mean().rename("_zone")
        self.global_mean_ = float(d["_y"].mean())
        return self

    def predict(self, X: pd.DataFrame):
        keys = list(self.keys)
        d = X[keys].join(self.table_, on=keys).join(self.zone_mean_, on=keys[0])
        return d["_pred"].fillna(d["_zone"]).fillna(self.global_mean_).to_numpy()


class SeasonalNaive(BaseEstimator, RegressorMixin):
    """Predict the value of the same hour one week earlier (column ``lag_168``).

    It needs no fitting and is the denominator of the MASE metric.
    """

    def __init__(self, col: str = "lag_168"):
        self.col = col

    def fit(self, X, y):
        return self

    def predict(self, X: pd.DataFrame):
        return X[self.col].to_numpy(dtype="float64")


class LastValue(BaseEstimator, RegressorMixin):
    """Persistence forecast: next hour equals the last observed hour (``lag_1``).

    Right after a data gap ``lag_1`` is NaN; then the 4-week same-hour mean is used.
    """

    def __init__(self, col: str = "lag_1", fallback: str = "same_hour_4wk_mean"):
        self.col = col
        self.fallback = fallback

    def fit(self, X, y):
        return self

    def predict(self, X: pd.DataFrame):
        return X[self.col].fillna(X[self.fallback]).to_numpy(dtype="float64")
