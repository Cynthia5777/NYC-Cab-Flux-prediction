"""Baselines, Ridge and Lasso on the 2023 CV folds (feature set v1), for yellow and FHVHV.

Writes tables to results/linear/ and figures to results/linear/figures/:

* baselines and tuned Ridge / Lasso, mean over the 5 folds, three zone scopes;
* alpha paths (validation RMSE vs alpha) for Ridge and Lasso, plus two Ridge
  variants: without removing redundant encodings, and the brief's minimal
  "one-hot zone, time, weather" design (no lags);
* collinearity diagnostics: VIF of the numeric features, condition numbers;
* Lasso selection stability across folds;
* solver benchmark against scikit-learn's solvers on the largest fold;
* error breakdowns (borough, hour, demand level, busy periods) of the best linear model.

The 2024 test year is never touched. Usage:

    python scripts/run_linear_models.py [--services yellow fhvhv] [--skip-benchmark]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv  # noqa: E402
from nyc_flux.baselines import HistoricalMean, LastValue, SeasonalNaive  # noqa: E402
from nyc_flux.features import build_features, feature_columns, make_preprocessor  # noqa: E402
from nyc_flux.linear import (GramLasso, GramRidge, best_alpha, cv_alpha_path, gram_stats,  # noqa: E402
                             linear_design, sklearn_pipeline, vif)

OUT = ROOT / "results" / "linear"
FIG = OUT / "figures"
RIDGE_ALPHAS = np.logspace(-3, 7, 31)
LASSO_ALPHAS = np.logspace(-8, -1.5, 27)
# The brief's suggested linear design: one-hot zone, time and weather only.
BRIEF_COLS = ["zone_id", "hour", "dow", "holiday_federal", "holiday_partial_closure", "holiday_eve_period",
              "temp_c", "precip_mm", "precip_3h_mm", "snowfall_cm", "is_snow", "wind_kmh", "humidity",
              "weather_type"]
COLORS = {"ridge": "#257de0", "lasso": "#f47230", "ridge_full": "#00b894", "ridge_brief": "#6a4ce2"}


def summary_row(res: cv.CVResult, **extra) -> dict:
    s = res.summary()
    keep = ["rmse_excl_empty", "mae_excl_empty", "mae_trips_excl_empty", "rmse", "mae", "rmse_busy",
            "mae_busy", "mase", "rel_mae_seasonal", "train_rmse", "fit_s_total", "predict_s_total",
            "fit_peak_mb"]
    return {"model": res.model_name, **{k: s[k] for k in keep if k in s}, **extra}


def run_service(service: str, args) -> dict:
    df = build_features(service)
    df = df[df["ts"] < pd.Timestamp("2024-01-01")].reset_index(drop=True)  # never load 2024 here
    cols = feature_columns()
    num, cat = linear_design(cols)
    folds = cv.make_folds()
    out: dict = {}

    # ---- baselines -----------------------------------------------------------
    results = []
    for name, model, c in [
        ("seasonal_naive_lag168", SeasonalNaive("lag_168"), ["lag_168"]),
        ("same_hour_8wk_mean", SeasonalNaive("same_hour_8wk_mean"), ["same_hour_8wk_mean"]),
        ("last_value_lag1", LastValue(), ["lag_1", "same_hour_8wk_mean"]),
        ("historical_mean", HistoricalMean(), ["zone_id", "dow", "hour"]),
    ]:
        results.append(cv.evaluate(model, df, c, folds, name=name, verbose=False))
        print(f"[{service}] {name}: RMSE excl. empty {results[-1].summary()['rmse_excl_empty']:.4f}")

    # ---- alpha paths ---------------------------------------------------------
    paths = {}
    paths["ridge"], ridge_coefs = cv_alpha_path("ridge", df, cols, RIDGE_ALPHAS, folds)
    paths["lasso"], lasso_coefs = cv_alpha_path("lasso", df, cols, LASSO_ALPHAS, folds)
    paths["ridge_full"], _ = cv_alpha_path("ridge", df, cols, RIDGE_ALPHAS, folds, dedup=False)
    paths["ridge_brief"], _ = cv_alpha_path("ridge", df, BRIEF_COLS, RIDGE_ALPHAS, folds)
    for k, p in paths.items():
        p.insert(0, "variant", k)
    pd.concat(paths.values()).to_csv(OUT / f"{service}_alpha_paths.csv", index=False)

    alphas = {k: best_alpha(p) for k, p in paths.items()}
    alphas["lasso_1se"] = best_alpha(paths["lasso"], one_se=True)
    out["best_alpha"] = alphas
    print(f"[{service}] best alphas: {alphas}")

    # ---- tuned models through the standard CV driver (timing + memory) -------
    ridge = cv.evaluate(GramRidge(num, cat, alpha=alphas["ridge"]), df, num + cat, folds,
                        name="ridge", track_memory=True, keep_models=True)
    lasso = cv.evaluate(GramLasso(num, cat, alpha=alphas["lasso"]), df, num + cat, folds,
                        name="lasso", track_memory=True, keep_models=True)
    # Lasso at the 1-SE alpha: the sparsest model within one standard error of the best.
    lasso_1se = cv.evaluate(GramLasso(num, cat, alpha=alphas["lasso_1se"]), df, num + cat, folds,
                            name="lasso_1se", verbose=False)
    results += [ridge, lasso, lasso_1se]
    nb, cb = linear_design(BRIEF_COLS)
    results.append(cv.evaluate(GramRidge(nb, cb, alpha=alphas["ridge_brief"]), df, nb + cb, folds,
                               name="ridge_brief_onehot_only", verbose=False))
    tab = pd.DataFrame([summary_row(r) for r in results])
    tab.to_csv(OUT / f"{service}_cv_summary.csv", index=False)
    pd.concat([r.folds.assign(model=r.model_name) for r in results]).to_csv(
        OUT / f"{service}_cv_folds.csv", index=False)
    out["summary"] = tab

    # ---- Lasso selection stability --------------------------------------------
    names = lasso_coefs["names"]
    ia = int(np.argmin(np.abs(LASSO_ALPHAS - alphas["lasso"])))
    sel = pd.DataFrame({f: lasso_coefs[f.name][ia] for f in folds}, index=names)
    sel_1se = pd.DataFrame({f: lasso_coefs[f.name][int(np.argmin(np.abs(LASSO_ALPHAS - alphas["lasso_1se"])))]
                            for f in folds}, index=names)
    num_names = [n for n in names if n.startswith("num__")]
    stab = pd.DataFrame({
        "coef_fold5_best": sel.loc[num_names].iloc[:, -1],
        "n_folds_selected_best": (sel.loc[num_names] != 0).sum(axis=1),
        "coef_fold5_1se": sel_1se.loc[num_names].iloc[:, -1],
        "n_folds_selected_1se": (sel_1se.loc[num_names] != 0).sum(axis=1),
    })
    stab.index = [n.removeprefix("num__") for n in stab.index]
    stab.to_csv(OUT / f"{service}_lasso_selection.csv")
    cat_names = [n for n in names if n.startswith("cat__")]
    out["lasso_onehot_zero"] = {"best": int((sel.loc[cat_names].iloc[:, -1] == 0).sum()),
                                "1se": int((sel_1se.loc[cat_names].iloc[:, -1] == 0).sum()),
                                "total": len(cat_names)}
    # Ridge coefficients (fold 5) of the numeric features, standardised scale.
    rm = ridge.fitted[-1]
    rc = pd.Series(rm.coef_, index=rm.feature_names())
    rc = rc[[n.startswith("num__") for n in rc.index]]
    rc.index = [n.removeprefix("num__") for n in rc.index]
    rc.rename("ridge_coef_fold5").to_csv(OUT / f"{service}_ridge_coefs.csv")

    # ---- error breakdown of the best linear model ------------------------------
    best = min([ridge, lasso], key=lambda r: r.summary()["rmse_excl_empty"])
    p = best.predictions[~best.predictions["zone_id"].isin(cv.EMPTY_ZONES)]
    for k, t in cv.breakdown(p).items():
        t.to_csv(OUT / f"{service}_{best.model_name}_breakdown_{k}.csv")
    naive = cv.breakdown(results[0].predictions[~results[0].predictions["zone_id"].isin(cv.EMPTY_ZONES)])
    for k in ("borough", "demand_level", "busy"):
        naive[k].to_csv(OUT / f"{service}_seasonal_naive_breakdown_{k}.csv")

    # ---- collinearity diagnostics ----------------------------------------------
    fold5 = folds[-1]
    tr, _ = cv.split_masks(df, fold5)
    tr = tr & (df["lag_168"].notna() & df["y"].notna()).to_numpy()
    dtr = df.loc[tr]
    all_num = [c for c in cols if c not in ("zone_id", "borough", "hour", "dow", "month", "weather_type")]
    v_full = vif(dtr, all_num).rename("vif_all_numeric")
    v_dedup = vif(dtr, num).rename("vif_linear_design")
    pd.concat([v_full, v_dedup], axis=1).to_csv(OUT / f"{service}_vif.csv")
    dtr[num].astype("float64").corr().to_csv(OUT / f"{service}_corr.csv")
    cond = {}
    for label, (n_, c_) in {"linear_design": (num, cat),
                            "all_columns": linear_design(cols, dedup=False)}.items():
        sub = dtr.sample(200_000, random_state=0)
        prep = make_preprocessor(n_, c_).fit(sub[n_ + c_])
        st = gram_stats(prep.transform(sub[n_ + c_]), sub["y"].to_numpy())
        lam = np.linalg.eigvalsh(st["G"])
        cond[label] = {"p": int(len(lam)), "n_zero_eig": int(np.sum(lam < 1e-10 * lam.max())),
                       "cond_nonzero": float(lam.max() / lam[lam > 1e-10 * lam.max()].min())}
    out["condition"] = cond
    out["paths"] = paths
    out["coef_paths"] = {"ridge": (RIDGE_ALPHAS, ridge_coefs), "lasso": (LASSO_ALPHAS, lasso_coefs)}
    return out


def benchmark(service: str, alphas: dict) -> pd.DataFrame:
    """Fit time and accuracy of our Gram solvers vs scikit-learn on the largest fold (fold 5)."""
    from sklearn.linear_model import Lasso, Ridge

    df = build_features(service)
    df = df[df["ts"] < pd.Timestamp("2024-01-01")]
    num, cat = linear_design(feature_columns())
    fold = cv.make_folds()[-1]
    tr, va = cv.split_masks(df, fold)
    ok = (df["lag_168"].notna() & df["y"].notna() & ~df["is_dst_anomaly"]).to_numpy()
    Xtr, ytr = df.loc[tr & ok, num + cat], df.loc[tr & ok, "y"].to_numpy()
    Xva, yva = df.loc[va & ok, num + cat], df.loc[va & ok, "y"].to_numpy()
    prep = make_preprocessor(num, cat).fit(Xtr)
    Ztr, Zva = prep.transform(Xtr), prep.transform(Xva)
    excl = ~np.isin(df.loc[va & ok, "zone_id"], cv.EMPTY_ZONES)

    def objective_ridge(w, b, a):
        r = ytr - (Ztr @ w + b)
        return float(r @ r + a * w @ w)

    def objective_lasso(w, b, a):
        r = ytr - (Ztr @ w + b)
        return float(r @ r / (2 * len(ytr)) + a * np.abs(w).sum())

    rows = []

    def add(model, kind, solver, fit_s, w, b, a, note=""):
        yhat = np.asarray(Zva @ w).ravel() + b
        obj = objective_ridge(w, b, a) if kind == "ridge" else objective_lasso(w, b, a)
        rows.append({"model": kind, "solver": solver, "alpha": a, "fit_s": fit_s, "objective": obj,
                     "val_rmse_excl_empty": cv._rmse(yva[excl], yhat[excl]), "note": note})
        print(f"[bench] {kind:5s} {solver:32s} fit {fit_s:8.2f}s  obj {obj:.6g}  "
              f"RMSE {rows[-1]['val_rmse_excl_empty']:.4f} {note}")

    a = alphas["ridge"]
    t0 = time.perf_counter()
    st = gram_stats(Ztr, ytr)
    t_gram = time.perf_counter() - t0
    from nyc_flux.linear import lasso_cd, ridge_cholesky, ridge_path
    t0 = time.perf_counter()
    w = ridge_cholesky(st, a)
    t_sol = time.perf_counter() - t0
    add(None, "ridge", "gram + cholesky (ours)", t_gram + t_sol, w, st["y_mean"] - st["x_mean"] @ w, a,
        f"Gram {t_gram:.1f}s + solve {t_sol * 1e3:.1f}ms")
    t0 = time.perf_counter()
    ridge_path(st, RIDGE_ALPHAS)
    rows[-1]["note"] += f"; {len(RIDGE_ALPHAS)}-alpha path {1e3 * (time.perf_counter() - t0):.1f}ms after Gram"
    # saga / cholesky / svd do not support an intercept on sparse input in scikit-learn.
    for solver in ["auto", "lsqr", "sparse_cg", "sag"]:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            m = Ridge(alpha=a, solver=solver, random_state=0).fit(Ztr, ytr)
            fit_s = time.perf_counter() - t0
        note = "; ".join({str(x.message)[:80] for x in wlist})
        add(m, "ridge", f"sklearn Ridge solver={solver}", fit_s, m.coef_, m.intercept_, a, note)

    a = alphas["lasso"]
    t0 = time.perf_counter()
    w, sw = lasso_cd(st, a)
    t_sol = time.perf_counter() - t0
    add(None, "lasso", "gram + coordinate descent (ours)", t_gram + t_sol, w,
        st["y_mean"] - st["x_mean"] @ w, a, f"Gram {t_gram:.1f}s + CD {t_sol:.2f}s ({sw} sweeps)")
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        m = Lasso(alpha=a).fit(Ztr, ytr)
        fit_s = time.perf_counter() - t0
    note = f"n_iter={m.n_iter_}; " + "; ".join({str(x.message)[:90] for x in wlist})
    add(m, "lasso", "sklearn Lasso (default cd, max_iter=1000)", fit_s, m.coef_, m.intercept_, a, note)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / f"{service}_solver_benchmark.csv", index=False)
    return tab


def plot_paths(service: str, paths: dict, alphas: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"ridge": "Ridge (linear design, v1)", "ridge_full": "Ridge (all encodings, no dedup)",
              "ridge_brief": "Ridge (one-hot zone/time/weather only)", "lasso": "Lasso (linear design, v1)"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for ax, keys, xl in [(axes[0], ["ridge", "ridge_full"], "Ridge alpha"),
                         (axes[1], ["lasso"], "Lasso alpha")]:
        for k in keys:
            g = paths[k].groupby("alpha")["rmse_excl_empty"]
            m, s = g.mean(), g.std()
            ax.plot(m.index, m.values, color=COLORS[k], lw=2, label=labels[k])
            ax.fill_between(m.index, m - s, m + s, color=COLORS[k], alpha=0.15, lw=0)
            ax.axvline(alphas[k], color=COLORS[k], lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("validation RMSE (log1p), excl. empty zones")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    if "lasso" in paths:
        ax2 = axes[1].twinx()
        nz = paths["lasso"].groupby("alpha")["n_nonzero"].mean()
        ax2.plot(nz.index, nz.values, color="#666666", lw=1, ls=":")
        ax2.set_ylabel("non-zero coefficients (dotted)", color="#666666")
        ax2.spines[["top"]].set_visible(False)
    fig.suptitle(f"{service}: effect of the regularisation parameter (mean ± sd over 5 folds)")
    fig.tight_layout()
    fig.savefig(FIG / f"{service}_alpha_paths.png")
    plt.close(fig)


def plot_coef_paths(service: str, coef_paths: dict, alphas: dict) -> None:
    """Coefficients of the numeric features vs alpha (fold 5, standardised scale)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = ["lag_1", "lag_2", "lag_24", "lag_168", "roll_mean_3", "roll_mean_24", "same_hour_8wk_mean",
            "anom_3h", "nbr_lag_1", "drop_lag_1", "zone_rel_speed", "precip_mm"]
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
               "#191919", "#666666", "#9c9c9c", "#8a5a00"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150, sharey=False)
    for ax, kind in zip(axes, ["ridge", "lasso"]):
        a, co = coef_paths[kind]
        names = [n.removeprefix("num__") for n in co["names"]]
        W = co["fold5"]
        for f, col in zip(show, palette):
            if f in names:
                ax.plot(a, W[:, names.index(f)], color=col, lw=1.6, label=f)
        ax.axvline(alphas[kind], color="#666666", lw=1, ls="--")
        if kind == "lasso":
            ax.axvline(alphas["lasso_1se"], color="#666666", lw=1, ls=":")
        ax.axhline(0, color="#cccccc", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel(f"{kind.capitalize()} alpha")
        ax.set_ylabel("coefficient (per 1 sd of feature)")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle(f"{service}: coefficient paths, fold 5 (dashed: CV-best alpha; dotted: Lasso 1-SE alpha)")
    fig.tight_layout()
    fig.savefig(FIG / f"{service}_coef_paths.png")
    plt.close(fig)


def plot_corr(service: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = pd.read_csv(OUT / f"{service}_corr.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 8), dpi=150)
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(c)), c.index, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Pearson correlation")
    ax.set_title(f"{service}: correlation of numeric features (fold 5 training rows)")
    fig.tight_layout()
    fig.savefig(FIG / f"{service}_feature_correlation.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--services", nargs="+", default=["yellow", "fhvhv"])
    ap.add_argument("--skip-benchmark", action="store_true")
    ap.add_argument("--benchmark-only", action="store_true",
                    help="only the solver benchmark, alphas read from results/linear/yellow_alpha_paths.csv")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if args.benchmark_only:
        p = pd.read_csv(OUT / "yellow_alpha_paths.csv")
        benchmark("yellow", {k: best_alpha(p[p["variant"] == k]) for k in ("ridge", "lasso")})
        return
    meta_path = OUT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for s in args.services:
        r = run_service(s, args)
        plot_paths(s, r["paths"], r["best_alpha"])
        plot_corr(s)
        plot_coef_paths(s, r["coef_paths"], r["best_alpha"])
        meta[s] = {"best_alpha": r["best_alpha"], "condition": r["condition"],
                   "lasso_onehot_zero": r["lasso_onehot_zero"]}
        meta_path.write_text(json.dumps(meta, indent=2))
        if not args.skip_benchmark and s == "yellow":
            benchmark(s, r["best_alpha"])


if __name__ == "__main__":
    main()
