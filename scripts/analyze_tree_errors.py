"""Where do the tree models beat (or lose to) Ridge? Error slices on the 2023 CV folds.

Uses the out-of-fold CV predictions of the main (absolute-target) models written
by ``run_tree_models.py --stage cv`` (results/trees/predictions/{service}_{xgb,rf}_abs_cv.parquet),
or with ``--source test2024`` the 2024 predictions of the final stage, and refits Ridge
(tuned alpha from results/linear/meta.json) and the same-hour baseline on the
same folds. All slices exclude the six empty zones. Slices target the places
where the linear model is weakest:

* day type x hour block: federal holiday / partial closure / holiday-eve
  period / normal day, crossed with night, morning peak, midday, evening peak,
  late evening;
* demand level (including zero-pickup hours);
* borough (Staten Island is sparse and noisy);
* unusually busy hours: city-wide top 5% hours and zone-level surges.

Writes results/trees/{service}_error_slices.csv and
results/trees/figures/{service}_error_slices.png (``*_test2024`` for the test year).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv  # noqa: E402
from nyc_flux.baselines import SeasonalNaive  # noqa: E402
from nyc_flux.features import build_features, feature_columns  # noqa: E402
from nyc_flux.linear import GramRidge, linear_design  # noqa: E402

OUT = ROOT / "results" / "trees"
FIG = OUT / "figures"
HOUR_BLOCKS = [(0, 6, "00-05 night"), (6, 10, "06-09 am peak"), (10, 16, "10-15 midday"),
               (16, 20, "16-19 pm peak"), (20, 24, "20-23 evening")]
MODEL_COLORS = {"same_hour_8wk_mean": "#9aa0a6", "ridge": "#6a4ce2", "rf": "#2e9e44", "xgb": "#257de0"}


def day_type(df: pd.DataFrame) -> pd.Series:
    t = np.select([df["holiday_federal"] > 0, df["holiday_partial_closure"] > 0, df["holiday_eve_period"] > 0],
                  ["federal holiday", "partial closure", "holiday eve period"], "normal day")
    return pd.Series(t, index=df.index)


def hour_block(h: pd.Series) -> pd.Series:
    out = pd.Series("", index=h.index)
    for lo, hi, name in HOUR_BLOCKS:
        out[(h >= lo) & (h < hi)] = name
    return out


def predictions(service: str, source: str = "cv") -> pd.DataFrame:
    df = build_features(service)
    if source == "test2024":
        # 2024 predictions of every model, written once by run_tree_models.py --stage final
        P = pd.read_parquet(OUT / "predictions" / f"{service}_test2024.parquet")
        P = P[P["model"].isin(["same_hour_8wk_mean", "ridge", "rf_abs", "xgb_abs"])]
        P["model"] = P["model"].str.replace("_abs", "", regex=False)
        P = P.merge(df[["ts", "zone_id", "borough"]], on=["ts", "zone_id"], how="left")
        return _annotate(P, df)
    df = df[df["ts"] < pd.Timestamp("2024-01-01")].reset_index(drop=True)
    cols = feature_columns()
    num, cat = linear_design(cols)
    alpha = json.loads((ROOT / "results" / "linear" / "meta.json").read_text())[service]["best_alpha"]["ridge"]
    frames = []
    for name, m, c in [("same_hour_8wk_mean", SeasonalNaive("same_hour_8wk_mean"), ["same_hour_8wk_mean"]),
                       ("ridge", GramRidge(num, cat, alpha=alpha), num + cat)]:
        r = cv.evaluate(m, df, c, name=name, verbose=False, score_train=False)
        frames.append(r.predictions.assign(model=name))
    for name in ("xgb", "rf"):   # main models: absolute target
        p = OUT / "predictions" / f"{service}_{name}_abs_cv.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p).assign(model=name))
    P = pd.concat(frames, ignore_index=True)
    return _annotate(P, df)


def _annotate(P: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    keys = df[["ts", "zone_id", "holiday_federal", "holiday_partial_closure", "holiday_eve_period"]]
    P = P.merge(keys, on=["ts", "zone_id"], how="left")
    P = P[~P["zone_id"].isin(cv.EMPTY_ZONES)].copy()
    P["day_type"] = day_type(P)
    P["hour_block"] = hour_block(P["ts"].dt.hour)
    P["demand_level"] = pd.cut(P["pickups"], cv.DEMAND_BINS, labels=cv.DEMAND_LABELS).astype(str)
    # busy masks computed once on the evaluation rows of one model (identical rows for all models)
    one = P[P["model"] == "ridge"]
    masks = cv.busy_masks(one.reset_index(drop=True))
    busy = one[["ts", "zone_id"]].reset_index(drop=True)
    busy["busy"] = np.where(masks["zone_busy"], "zone surge (>q95 of zone)",
                            np.where(masks["city_busy"], "city top-5% hour", "other hours"))
    return P.merge(busy, on=["ts", "zone_id"], how="left")


def slices(P: pd.DataFrame) -> pd.DataFrame:
    P = P.assign(err=P["yhat"] - P["y"])
    out = []
    specs = {"day_type x hour": ["day_type", "hour_block"], "demand_level": ["demand_level"],
             "borough": ["borough"], "busy": ["busy"], "all": []}
    for kind, keys in specs.items():
        g = P.groupby(keys + ["model"], observed=True)["err"] if keys else P.groupby("model")["err"]
        t = g.agg(n="size", rmse=lambda e: float(np.sqrt(np.mean(e ** 2))), bias="mean").reset_index()
        t["slice"] = t[keys].astype(str).agg(" | ".join, axis=1) if keys else "all"
        t["slice_type"] = kind
        out.append(t[["slice_type", "slice", "model", "n", "rmse", "bias"]])
    return pd.concat(out, ignore_index=True)


def figure(service: str, S: pd.DataFrame, source: str = "cv") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    W = S.pivot_table(index=["slice_type", "slice"], columns="model", values="rmse")
    models = [m for m in ("xgb", "rf") if m in W]
    kinds = ["day_type x hour", "demand_level", "borough", "busy"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(19, 6.5),
                             gridspec_kw={"width_ratios": [2.2, 1, 1, 1]})
    for ax, kind in zip(axes, kinds):
        w = W.loc[kind]
        if kind == "demand_level":
            w = w.reindex([d for d in cv.DEMAND_LABELS if d in w.index])
        y = np.arange(len(w))
        for k, m in enumerate(models):
            ax.barh(y + (k - 0.5) * 0.38, (w[m] - w["ridge"]) * 1000, height=0.36,
                    color=MODEL_COLORS[m], label=m)
        ax.set_yticks(y)
        ax.set_yticklabels(w.index, fontsize=8)
        ax.axvline(0, color="#9aa0a6", lw=1)
        ax.set_title(kind, fontsize=11)
        ax.set_xlabel("RMSE − Ridge RMSE (×10⁻³)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.invert_yaxis()
    axes[0].legend(frameon=False)
    period = "CV Jul–Nov 2023" if source == "cv" else "test 2024"
    fig.suptitle(f"{service}: tree models vs Ridge by slice ({period}, excl. empty zones; < 0 = tree better)")
    fig.tight_layout()
    fig.savefig(FIG / f"{service}_error_slices{'' if source == 'cv' else '_test2024'}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--services", nargs="+", default=["yellow", "fhvhv"])
    ap.add_argument("--source", choices=["cv", "test2024"], default="cv")
    args = ap.parse_args()
    for s in args.services:
        S = slices(predictions(s, args.source))
        suffix = "" if args.source == "cv" else "_test2024"
        S.to_csv(OUT / f"{s}_error_slices{suffix}.csv", index=False)
        figure(s, S, args.source)
        print(S[S["slice_type"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
