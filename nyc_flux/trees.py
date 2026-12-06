"""Random forest and XGBoost forecasters for next-hour demand.

Both models are sklearn-style estimators (``fit(X, y)`` / ``predict(X)``) so
they plug into :func:`nyc_flux.cv.evaluate` unchanged.

Residual target
---------------
Trees predict a piecewise-constant function of the features, so they cannot
extrapolate beyond the target range seen in training: if 2024 demand is 7-8%
above 2023 (yellow), an absolute-target forest stays at 2023 levels. By default
both models therefore learn the *residual*

    r = y - same_hour_8wk_mean

(log1p scale) and predict ``same_hour_8wk_mean + f(X)``. The baseline moves
with the data, the trees only learn the (bounded) deviations from it.
``residual=False`` fits the absolute target instead (CV comparison).

The baseline column must be present in ``X``. ``drop_features`` removes
columns from the tree inputs while keeping them available as the baseline,
which is how the feature-group ablation drops the ``rolling`` group.

Encodings
---------
Trees are invariant to monotone transforms and need no scaling. XGBoost uses
its native categorical splits for ``zone_id``, ``borough`` and
``weather_type`` (partition splits, no one-hot). scikit-learn's forest has no
categorical support, so those columns enter as integer codes; with deep trees
and ``same_hour_8wk_mean`` carrying the zone level this costs little. Missing
values (``anom_3h``, ``zone_rel_speed`` in sparse hours) are handled natively
by both libraries.

XGBoost early stopping
----------------------
Up to ``n_estimators`` (2000) rounds. The last ``es_hours`` (two weeks) of the
training window are held out, in time order, and boosting stops when the
holdout RMSE has not improved for ``early_stopping_rounds`` rounds. With
``refit=True`` the model is then refit on the full training window with the
best number of rounds, so the most recent two weeks are not wasted.
``ts`` must be passed as a column of ``X`` for the split (it is never a
feature).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

BASE_COL = "same_hour_8wk_mean"
TREE_CATEGORICAL = ("zone_id", "borough", "weather_type")
TS_COL = "ts"


def _split_features(X: pd.DataFrame, drop) -> list[str]:
    return [c for c in X.columns if c != TS_COL and c not in set(drop)]


class _ResidualMixin:
    def _offset(self, X: pd.DataFrame) -> np.ndarray:
        if not self.residual:
            return np.zeros(len(X))
        return X[self.base_col].to_numpy(dtype="float64")


class XGBFlux(_ResidualMixin, BaseEstimator, RegressorMixin):
    """XGBoost (``tree_method="hist"``) with residual target and early stopping."""

    def __init__(self, residual: bool = True, base_col: str = BASE_COL, drop_features=(),
                 learning_rate: float = 0.1, max_depth: int = 8, min_child_weight: float = 1.0,
                 subsample: float = 0.8, colsample_bytree: float = 0.8, reg_lambda: float = 1.0,
                 reg_alpha: float = 0.0, gamma: float = 0.0, max_bin: int = 256,
                 n_estimators: int = 2000, early_stopping_rounds: int = 50, es_hours: int = 336,
                 refit: bool = True, n_rounds: int | None = None, n_jobs: int = -1,
                 random_state: int = 0, categorical=TREE_CATEGORICAL):
        self.residual = residual
        self.base_col = base_col
        self.drop_features = drop_features
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma
        self.max_bin = max_bin
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.es_hours = es_hours
        self.refit = refit
        self.n_rounds = n_rounds
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.categorical = categorical

    # -- helpers ------------------------------------------------------------
    def _params(self) -> dict:
        return {
            "objective": "reg:squarederror", "tree_method": "hist", "eval_metric": "rmse",
            "learning_rate": self.learning_rate, "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight, "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree, "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha, "gamma": self.gamma, "max_bin": self.max_bin,
            "max_cat_to_onehot": 1, "nthread": self.n_jobs, "seed": self.random_state,
        }

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        F = X[self.features_].copy()
        for c, cats in self.categories_.items():
            v = X[c]
            if not isinstance(v.dtype, pd.CategoricalDtype):
                v = v.astype("Int64")
            F[c] = pd.Categorical(v, categories=cats)
        return F

    def _dmatrix(self, X: pd.DataFrame, label=None):
        import xgboost as xgb
        return xgb.DMatrix(self._frame(X), label=label, enable_categorical=True, nthread=self.n_jobs)

    # -- API ----------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y):
        import xgboost as xgb
        self.features_ = _split_features(X, self.drop_features)
        self.categories_ = {}
        for c in self.categorical:
            if c in self.features_:
                v = X[c]
                if isinstance(v.dtype, pd.CategoricalDtype):
                    cats = v.cat.categories
                else:  # integer-coded column (zone_id, borough): integer categories
                    cats = np.unique(v.dropna()).astype("int64")
                self.categories_[c] = cats
        r = np.asarray(y, dtype="float64") - self._offset(X)
        params = self._params()

        self.holdout_curve_ = None
        if self.n_rounds is not None:          # fixed number of rounds, no early stopping
            self.best_n_ = int(self.n_rounds)
        else:
            if TS_COL not in X:
                raise KeyError("XGBFlux early stopping needs a 'ts' column in X")
            ts = pd.to_datetime(X[TS_COL]).to_numpy()
            cut = ts.max() - np.timedelta64(self.es_hours - 1, "h")
            ho = ts >= cut
            d_fit = self._dmatrix(X.loc[~ho], r[~ho])
            d_ho = self._dmatrix(X.loc[ho], r[ho])
            ev: dict = {}
            b = xgb.train(params, d_fit, self.n_estimators, evals=[(d_ho, "holdout")],
                          early_stopping_rounds=self.early_stopping_rounds, evals_result=ev,
                          verbose_eval=False)
            self.best_n_ = int(b.best_iteration) + 1
            self.holdout_curve_ = np.asarray(ev["holdout"]["rmse"], dtype="float32")
            self.holdout_rmse_ = float(b.best_score)
            if not self.refit:
                self.booster_ = b
                self.hit_cap_ = self.best_n_ >= self.n_estimators - self.early_stopping_rounds
                return self
        self.hit_cap_ = self.best_n_ >= self.n_estimators - self.early_stopping_rounds
        self.booster_ = xgb.train(params, self._dmatrix(X, r), self.best_n_, verbose_eval=False)
        return self

    def predict(self, X: pd.DataFrame):
        it = (0, self.best_n_)
        f = self.booster_.predict(self._dmatrix(X), iteration_range=it)
        return self._offset(X) + f

    def importance(self, kind: str = "total_gain") -> pd.Series:
        s = pd.Series(self.booster_.get_score(importance_type=kind), dtype="float64")
        return s.reindex(self.features_).fillna(0.0).sort_values(ascending=False)


class RFFlux(_ResidualMixin, BaseEstimator, RegressorMixin):
    """scikit-learn random forest on the residual (or absolute) target."""

    def __init__(self, residual: bool = True, base_col: str = BASE_COL, drop_features=(),
                 n_estimators: int = 300, max_features: float | str | None = 0.33,
                 min_samples_leaf: int = 10, max_samples: float | None = 0.3,
                 n_jobs: int = -1, random_state: int = 0):
        self.residual = residual
        self.base_col = base_col
        self.drop_features = drop_features
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.max_samples = max_samples
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.features_:
            v = X[c]
            if isinstance(v.dtype, pd.CategoricalDtype):
                v = v.cat.codes.replace(-1, np.nan)
            cols.append(np.asarray(v, dtype="float32"))
        return np.column_stack(cols)

    def fit(self, X: pd.DataFrame, y):
        from sklearn.ensemble import RandomForestRegressor
        self.features_ = _split_features(X, self.drop_features)
        r = np.asarray(y, dtype="float64") - self._offset(X)
        self.forest_ = RandomForestRegressor(
            n_estimators=self.n_estimators, max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf, max_samples=self.max_samples,
            bootstrap=True, n_jobs=self.n_jobs, random_state=self.random_state)
        self.forest_.fit(self._matrix(X), r)
        return self

    def predict(self, X: pd.DataFrame):
        return self._offset(X) + self.forest_.predict(self._matrix(X))

    def predict_staged(self, X: pd.DataFrame, ks) -> dict[int, np.ndarray]:
        """Predictions using only the first k trees, for each k in ``ks``
        (one pass over the trees; used for the n_estimators plateau curve)."""
        M = self._matrix(X)
        off = self._offset(X)
        ks = sorted(int(k) for k in ks)
        out, acc = {}, np.zeros(len(X))
        for i, est in enumerate(self.forest_.estimators_, 1):
            acc += est.predict(M)
            if i in ks:
                out[i] = off + acc / i
        return out

    def importance(self) -> pd.Series:
        return pd.Series(self.forest_.feature_importances_, index=self.features_).sort_values(ascending=False)


def stratified_subsample(df: pd.DataFrame, frac: float = 0.2, seed: int = 0,
                         keys=("zone_id", "month")) -> np.ndarray:
    """Boolean mask selecting ``frac`` of the rows of every (zone, month) cell.

    Fixed seed, so every model and every hyperparameter configuration is tuned
    on exactly the same rows. Used for search and learning curves only; final
    CV and final training use all rows.
    """
    rng = np.random.default_rng(seed)
    u = rng.random(len(df))
    # rank of u within each cell, as a fraction -> keep the lowest ``frac``
    g = df[list(keys)].astype("int64")
    rank = pd.Series(u).groupby([g[k].to_numpy() for k in keys]).rank(pct=True).to_numpy()
    return rank <= frac


def permutation_importance(model, X: pd.DataFrame, y, groups: dict[str, list[str]],
                           mask=None, seed: int = 0) -> pd.Series:
    """Increase in RMSE when the columns of each group are jointly shuffled
    (rows permuted together, so within-group relations are kept).

    ``mask`` restricts scoring rows (e.g. excluding the empty zones). For the
    residual model the baseline column is shuffled as a *feature* only: the
    offset itself is kept intact, so the score measures what the trees use.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype="float64")
    m = np.ones(len(y), bool) if mask is None else np.asarray(mask, bool)
    base = float(np.sqrt(np.mean((model.predict(X)[m] - y[m]) ** 2)))
    out = {}
    off = model._offset(X)
    for name, cols in groups.items():
        cols = [c for c in cols if c in model.features_]
        if not cols:
            continue
        Xp = X.copy()
        perm = rng.permutation(len(X))
        for c in cols:
            Xp[c] = X[c].to_numpy()[perm] if not isinstance(X[c].dtype, pd.CategoricalDtype) \
                else pd.Categorical.from_codes(X[c].cat.codes.to_numpy()[perm], X[c].cat.categories)
        pred = model.predict(Xp) - model._offset(Xp) + off
        out[name] = float(np.sqrt(np.mean((pred[m] - y[m]) ** 2))) - base
    return pd.Series(out).sort_values(ascending=False)
