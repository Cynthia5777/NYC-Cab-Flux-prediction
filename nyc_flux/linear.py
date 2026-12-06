"""Linear models (Ridge, Lasso) solved through the Gram matrix.

Why a custom solver
-------------------
After one-hot encoding (263 zones, 24 hours, 7 days, ...) the design matrix has
about 2 million rows but only ~330 columns. Every quantity a ridge or lasso fit
needs can be computed from three small objects:

    G = Xc' Xc / n   (p x p),   c = Xc' yc / n   (p),   n,

where ``Xc`` and ``yc`` are centred by their training means (so the intercept is
never penalised). Building them is a single pass over the data (dense block
with BLAS, one-hot block with sparse products); after that

* Ridge is the closed-form solution of ``(G + alpha/n I) w = c``. One Cholesky
  factorisation per alpha, or one eigendecomposition ``G = V diag(l) V'`` that
  gives the whole alpha path at ``O(p^2)`` per alpha.
* Lasso is solved by coordinate descent on ``G``: each coordinate update costs
  ``O(p)`` instead of ``O(n)``, and warm starts along a decreasing alpha path
  make each further alpha cheap.

So the expensive pass over the data is done once per CV fold and reused for
every alpha. The objectives are scaled exactly like scikit-learn's ``Ridge``
(``||y - Xw - b||^2 + alpha ||w||^2``) and ``Lasso``
(``||y - Xw - b||^2 / (2n) + alpha ||w||_1``), so alphas are comparable and the
fits can be checked against scikit-learn.

Design matrix for linear models
-------------------------------
The shared feature set (``feature_columns()``, "feature v1") is written for any
model. Some columns are exact linear combinations of others once the
categoricals are one-hot encoded, which makes ``X'X`` singular and coefficients
meaningless. :func:`linear_design` removes these *encodings* (no information is
lost) before a linear fit:

* ``hour_sin``/``hour_cos`` lie in the span of the 24 hour dummies;
  ``dow_sin``/``dow_cos`` and ``is_weekend`` in the span of the 7 day dummies;
* ``borough`` is a function of ``zone_id``;
* ``trend_3_24`` equals ``roll_mean_3 - roll_mean_24``;
* ``month`` is dropped: with expanding monthly folds the validation month never
  occurs in training, so its dummy can't be learnt (slow seasonality is carried
  by ``roll_mean_24`` and ``same_hour_8wk_mean``).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from sklearn.base import BaseEstimator, RegressorMixin, clone

from .features import CATEGORICAL, make_preprocessor

# Encodings that duplicate information already in other columns (see module doc).
REDUNDANT_FOR_LINEAR = ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend",
                        "borough", "trend_3_24", "month")


def linear_design(cols: list[str], dedup: bool = True) -> tuple[list[str], list[str]]:
    """Split feature columns into (numeric, categorical) for a linear model.

    With ``dedup`` the exactly redundant encodings in :data:`REDUNDANT_FOR_LINEAR`
    are removed.
    """
    cols = [c for c in cols if not (dedup and c in REDUNDANT_FOR_LINEAR)]
    cat = [c for c in cols if c in CATEGORICAL]
    num = [c for c in cols if c not in CATEGORICAL]
    return num, cat


# ---------------------------------------------------------------------------
# Sufficient statistics
# ---------------------------------------------------------------------------

def gram_stats(X, y, chunk: int = 200_000) -> dict:
    """Centred Gram matrix and cross-product of ``X`` (dense or sparse) and ``y``.

    Returns ``G = Xc'Xc/n``, ``c = Xc'yc/n``, column means ``x_mean``, ``y_mean``,
    ``yy = yc'yc/n`` and ``n``, accumulated in float64.

    For sparse input the columns are split into a dense block ``D`` (mostly
    non-zero: the standardised numerics) and a sparse block ``S`` (one-hot
    dummies). ``D'D`` is a BLAS product over row chunks, ``S'S`` and ``S'D`` are
    sparse products whose cost scales with the number of non-zeros, so the pass
    never densifies the one-hot block.
    """
    y = np.asarray(y, dtype="float64")
    n, p = X.shape
    if sparse.issparse(X):
        X = sparse.csc_matrix(X, dtype="float64")
        nnz = np.diff(X.indptr)
        dense_idx = np.flatnonzero(nnz > 0.5 * n)
        sparse_idx = np.flatnonzero(nnz <= 0.5 * n)
        D = X[:, dense_idx].toarray()
        S = X[:, sparse_idx].tocsr()
        xtx = np.zeros((p, p))
        xtx[np.ix_(dense_idx, dense_idx)] = D.T @ D
        sd = np.asarray((S.T @ D))
        xtx[np.ix_(sparse_idx, dense_idx)] = sd
        xtx[np.ix_(dense_idx, sparse_idx)] = sd.T
        xtx[np.ix_(sparse_idx, sparse_idx)] = (S.T @ S).toarray()
        xty = np.asarray(X.T @ y).ravel()
        xsum = np.asarray(X.sum(axis=0)).ravel()
    else:
        X = np.asarray(X)
        xtx = np.zeros((p, p))
        xty = np.zeros(p)
        xsum = np.zeros(p)
        for s in range(0, n, chunk):
            b = X[s:s + chunk].astype("float64", copy=False)
            xtx += b.T @ b
            xty += b.T @ y[s:s + chunk]
            xsum += b.sum(axis=0)
    x_mean = xsum / n
    y_mean = float(y.mean())
    G = xtx / n - np.outer(x_mean, x_mean)
    c = xty / n - x_mean * y_mean
    yy = float(np.mean((y - y_mean) ** 2))
    return {"G": G, "c": c, "x_mean": x_mean, "y_mean": y_mean, "yy": yy, "n": n}


# ---------------------------------------------------------------------------
# Solvers on the Gram matrix
# ---------------------------------------------------------------------------

def ridge_cholesky(st: dict, alpha: float) -> np.ndarray:
    """Ridge coefficients for one alpha: Cholesky solve of (G + alpha/n I) w = c."""
    A = st["G"] + (alpha / st["n"]) * np.eye(len(st["c"]))
    return linalg.cho_solve(linalg.cho_factor(A, lower=True, check_finite=False), st["c"],
                            check_finite=False)


def ridge_path(st: dict, alphas) -> np.ndarray:
    """Ridge coefficients for many alphas from one eigendecomposition of G.

    ``w(alpha) = V diag(1 / (l + alpha/n)) V' c``; returns array (len(alphas), p).
    """
    lam, V = linalg.eigh(st["G"], check_finite=False)
    lam = np.clip(lam, 0.0, None)  # G is PSD; remove tiny negative round-off
    vc = V.T @ st["c"]
    return np.stack([V @ (vc / (lam + a / st["n"])) for a in alphas])


def lasso_cd(st: dict, alpha: float, w0: np.ndarray | None = None, tol: float = 1e-7,
             max_sweeps: int = 5000) -> tuple[np.ndarray, int]:
    """Lasso by cyclic coordinate descent on the Gram matrix, with an active set.

    Minimises ``w'Gw/2 - c'w + alpha ||w||_1`` (= sklearn's Lasso objective on
    centred data up to a constant). After each full sweep, only non-zero
    coordinates are cycled until they settle; then a full sweep checks whether
    any zero coordinate wants to enter. Stops when the largest coordinate change,
    measured on the scale of the column (``|dw_j| * sqrt(G_jj)``), is below ``tol``.
    Returns (w, number of coordinate sweeps).
    """
    G, c = st["G"], st["c"]
    p = len(c)
    diag = np.diag(G).copy()
    scale = np.sqrt(np.clip(diag, 0.0, None))
    w = np.zeros(p) if w0 is None else w0.astype("float64").copy()
    g = G @ w  # running G w
    usable = np.flatnonzero(diag > 1e-12)  # constant columns stay at zero
    sweeps = 0

    def sweep(idx) -> float:
        nonlocal g
        max_d = 0.0
        for j in idx:
            wj = w[j]
            rho = c[j] - g[j] + diag[j] * wj
            new = np.sign(rho) * max(abs(rho) - alpha, 0.0) / diag[j]
            d = new - wj
            if d != 0.0:
                w[j] = new
                g += G[:, j] * d
                max_d = max(max_d, abs(d) * scale[j])
        return max_d

    while sweeps < max_sweeps:
        sweeps += 1
        if sweep(usable) < tol:
            break
        while sweeps < max_sweeps:  # inner loop on the active set
            active = usable[w[usable] != 0.0]
            sweeps += 1
            if sweep(active) < tol:
                break
    return w, sweeps


def lasso_alpha_max(st: dict) -> float:
    """Smallest alpha for which every lasso coefficient is zero."""
    return float(np.max(np.abs(st["c"])))


def lasso_path(st: dict, alphas, tol: float = 1e-7) -> tuple[np.ndarray, list[int]]:
    """Warm-started lasso path; ``alphas`` are processed from largest to smallest."""
    order = np.argsort(alphas)[::-1]
    W = np.zeros((len(alphas), len(st["c"])))
    sweeps = [0] * len(alphas)
    w = None
    for i in order:
        w, sweeps[i] = lasso_cd(st, alphas[i], w0=w, tol=tol)
        W[i] = w
    return W, sweeps


# ---------------------------------------------------------------------------
# sklearn-compatible estimators (usable in nyc_flux.cv.evaluate)
# ---------------------------------------------------------------------------

class _GramLinear(BaseEstimator, RegressorMixin):
    """Preprocess (impute, standardise, one-hot; fit on the training rows only),
    accumulate Gram statistics, solve. Subclasses implement ``_solve``."""

    def __init__(self, numeric, categorical, alpha: float = 1.0):
        self.numeric = numeric
        self.categorical = categorical
        self.alpha = alpha

    def _prep(self):
        return make_preprocessor(list(self.numeric), list(self.categorical))

    def fit(self, X: pd.DataFrame, y):
        t0 = time.perf_counter()
        self.prep_ = self._prep().fit(X)
        Z = self.prep_.transform(X)
        t1 = time.perf_counter()
        st = gram_stats(Z, y)
        t2 = time.perf_counter()
        self.coef_ = self._solve(st)
        self.intercept_ = st["y_mean"] - st["x_mean"] @ self.coef_
        self.timing_ = {"preprocess_s": t1 - t0, "gram_s": t2 - t1,
                        "solve_s": time.perf_counter() - t2}
        return self

    def predict(self, X: pd.DataFrame):
        return np.asarray(self.prep_.transform(X) @ self.coef_).ravel() + self.intercept_

    def feature_names(self) -> np.ndarray:
        return self.prep_.get_feature_names_out()


class GramRidge(_GramLinear):
    """Ridge (unpenalised intercept) via closed-form normal equations + Cholesky."""

    def _solve(self, st):
        return ridge_cholesky(st, self.alpha)


class GramLasso(_GramLinear):
    """Lasso (unpenalised intercept) via coordinate descent on the Gram matrix."""

    def __init__(self, numeric, categorical, alpha: float = 1e-3, tol: float = 1e-7):
        super().__init__(numeric, categorical, alpha)
        self.tol = tol

    def _solve(self, st):
        w, self.n_sweeps_ = lasso_cd(st, self.alpha, tol=self.tol)
        return w


# ---------------------------------------------------------------------------
# Alpha selection over the CV folds (one Gram pass per fold, all alphas)
# ---------------------------------------------------------------------------

def cv_alpha_path(kind: str, df: pd.DataFrame, cols: list[str], alphas, folds=None,
                  dedup: bool = True, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Validation scores of ridge or lasso for every alpha on every fold.

    Uses the same rows, folds and zone scopes as :func:`nyc_flux.cv.evaluate`.
    Returns a long table (fold, alpha, rmse, mae, rmse_excl_empty, ...,
    n_nonzero) and a dict of per-fold coefficient paths (for selection
    stability), keyed by fold name, with the encoded feature names under
    ``"names"``.
    """
    from .cv import (SEASONAL_COL, TARGET, _mae, _rmse, busy_zones, make_folds, scope_masks,
                     split_masks)

    folds = folds if folds is not None else make_folds()
    num, cat = linear_design(cols, dedup=dedup)
    alphas = np.asarray(alphas, dtype="float64")
    ok = (df[SEASONAL_COL].notna() & df[TARGET].notna()).to_numpy()
    if "is_dst_anomaly" in df:
        ok = ok & ~df["is_dst_anomaly"].to_numpy(dtype=bool)
    busy = busy_zones(df)
    rows, coefs = [], {}
    for fold in folds:
        tr, va = split_masks(df, fold)
        tr, va = tr & ok, va & ok
        t0 = time.perf_counter()
        prep = make_preprocessor(num, cat).fit(df.loc[tr, num + cat])
        st = gram_stats(prep.transform(df.loc[tr, num + cat]), df.loc[tr, TARGET].to_numpy())
        t_gram = time.perf_counter() - t0
        t0 = time.perf_counter()
        if kind == "ridge":
            W, sweeps = ridge_path(st, alphas), [0] * len(alphas)
        elif kind == "lasso":
            W, sweeps = lasso_path(st, alphas)
        else:
            raise ValueError(kind)
        t_path = time.perf_counter() - t0
        b = st["y_mean"] - W @ st["x_mean"]
        Z_va = prep.transform(df.loc[va, num + cat])
        P = np.asarray(Z_va @ W.T) + b  # (n_val, n_alphas)
        y_va = df.loc[va, TARGET].to_numpy()
        masks = scope_masks(df.loc[va, "zone_id"], busy)
        for i, a in enumerate(alphas):
            r = {"fold": fold.name, "alpha": a, "n_nonzero": int(np.sum(W[i] != 0)),
                 "sweeps": sweeps[i], "gram_s": t_gram, "path_s": t_path}
            for scope, m in masks.items():
                sfx = "" if scope == "all" else f"_{scope}"
                r[f"rmse{sfx}"] = _rmse(y_va[m], P[m, i])
                r[f"mae{sfx}"] = _mae(y_va[m], P[m, i])
            rows.append(r)
        coefs[fold.name] = W
        coefs["names"] = prep.get_feature_names_out()
        if verbose:
            best = min(rows[-len(alphas):], key=lambda r: r["rmse_excl_empty"])
            print(f"[{kind}] {fold.name}: Gram {t_gram:.1f}s, path of {len(alphas)} alphas "
                  f"{t_path:.2f}s, best alpha {best['alpha']:.3g} -> "
                  f"RMSE excl. empty {best['rmse_excl_empty']:.4f}")
    return pd.DataFrame(rows), coefs


def best_alpha(path: pd.DataFrame, metric: str = "rmse_excl_empty", one_se: bool = False) -> float:
    """Alpha with the lowest mean validation ``metric`` over folds.

    With ``one_se`` the largest alpha (most regularised) whose mean score is
    within one standard error of the best is returned instead.
    """
    g = path.groupby("alpha")[metric]
    mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
    a = mean.idxmin()
    if not one_se:
        return float(a)
    return float(mean.index[mean <= mean[a] + se[a]].max())


def vif(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Variance inflation factor of each numeric column: diag of the inverse correlation matrix."""
    X = df[cols].astype("float64")
    keep = [c for c in cols if X[c].std() > 0]  # constant columns have no VIF (NaN)
    R = X[keep].corr().to_numpy()
    lam = np.linalg.eigvalsh(R)
    if lam.min() < 1e-10 * lam.max():  # exact collinearity: VIF is infinite for the columns involved
        out = {}
        for c in keep:
            others = [k for k in keep if k != c]
            Ro = X[others].corr().to_numpy()
            r = X[others].corrwith(X[c]).to_numpy()
            r2 = float(r @ np.linalg.lstsq(Ro, r, rcond=None)[0])
            out[c] = np.inf if r2 > 1 - 1e-9 else 1 / (1 - r2)
        v = pd.Series(out)
    else:
        v = pd.Series(np.diag(np.linalg.inv(R)), index=keep)
    return v.reindex(cols).sort_values(ascending=False)


def sklearn_pipeline(estimator, numeric, categorical):
    """The scikit-learn reference: same preprocessor, sklearn solver."""
    from sklearn.pipeline import Pipeline
    return Pipeline([("prep", make_preprocessor(list(numeric), list(categorical))),
                     ("model", clone(estimator))])
