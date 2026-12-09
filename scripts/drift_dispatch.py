"""Does correcting the 2024 drift lower dispatch regret?

Feeds the drift-corrected 2024 predictions (scripts/drift_correction.py) into
the dispatch LP of scripts/run_dispatch.py (PR 17), on the same 208 hours,
scenarios, supply rule and network. Only the forecasts change.

Policies per service: for xgb_abs and ridge, the four variants (static,
static_bc, rolling, rolling_bc), plus Oracle and NoReposition. Regret is
realized cost minus the Oracle cost in the same hour and scenario.
Differences between policies come with 95% intervals from resampling the
52 sampled days (4 hours each) with replacement.

Usage:

    python scripts/drift_dispatch.py --services yellow fhvhv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nyc_flux import cv  # noqa: E402
from nyc_flux.features import build_features  # noqa: E402
import run_dispatch as rd  # noqa: E402

OUT = ROOT / "results" / "drift_correction"
PRED = OUT / "predictions"
MODELS = ("xgb_abs", "ridge")
VARIANTS = ("static", "static_bc", "rolling", "rolling_bc")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_table(service: str, hours: list) -> tuple[pd.DataFrame, list[str]]:
    frames = []
    names = []
    for model in MODELS:
        p = pd.read_parquet(PRED / f"{service}_{model}_2024_variants.parquet")
        p = p[p["ts"].isin(hours)].set_index(["ts", "zone_id"])
        for v in VARIANTS:
            name = f"{model}:{v}"
            frames.append(p[v].rename(name))
            names.append(name)
        actual = p["pickups"]
    table = pd.concat(frames, axis=1).join(actual)
    frame = build_features(service)
    history = frame.loc[frame["ts"].isin(hours), ["ts", "zone_id", "roll_mean_24", "drop_lag_1"]]
    table = table.join(history.set_index(["ts", "zone_id"]))
    assert len(table) == 208 * 263
    assert np.isfinite(table.to_numpy()).all()
    return table, names


def run(service: str) -> pd.DataFrame:
    zones = pd.read_csv(ROOT / "data" / "processed" / "zones.csv").sort_values("zone_id")
    ids = zones["zone_id"].to_numpy()
    allowed = ~np.isin(ids, cv.EMPTY_ZONES)
    hours = rd.selected_hours()
    table, names = load_table(service, hours)
    distance = rd.distance_matrix(zones)
    rows = []
    for scenario, ratio, penalty, rate, threshold in rd.SCENARIOS:
        net = rd.network(distance, ids, allowed, rate)
        for ts in hours:
            sub = table.loc[ts].reindex(ids)
            observed = sub["pickups"].to_numpy() * allowed
            supply = rd.supply_from_history(np.expm1(sub["roll_mean_24"].to_numpy()),
                                            np.expm1(sub["drop_lag_1"].to_numpy()), allowed, ratio)
            for policy in list(names) + ["Oracle", "NoReposition"]:
                if policy == "NoReposition":
                    plan = dict(available=supply.copy(), move_cost=0.0, moved=0)
                elif policy == "Oracle":
                    plan = rd.solve(observed, supply, net, penalty)
                else:
                    forecast = np.maximum(0, np.expm1(sub[policy].to_numpy())) * allowed
                    demand = np.where(forecast < threshold, 0, forecast)
                    plan = rd.solve(demand, supply, net, penalty)
                unmet = np.maximum(0, observed - plan["available"] * allowed).sum()
                rows.append(dict(service=service, scenario=scenario, ts=ts, policy=policy,
                                 realized_cost=plan["move_cost"] + penalty * unmet,
                                 move_cost=plan["move_cost"], unmet=float(unmet),
                                 actual_demand=float(observed.sum())))
        log(f"[{service}] dispatch {scenario} done")
    d = pd.DataFrame(rows)
    oracle = d[d["policy"] == "Oracle"].set_index(["scenario", "ts"])["realized_cost"]
    d["regret"] = d["realized_cost"].to_numpy() - oracle.reindex(pd.MultiIndex.from_frame(d[["scenario", "ts"]])).to_numpy()
    assert (d["regret"] >= -1e-5).all()
    return d


def day_bootstrap(d: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean regret difference b - a per hour, resampling the 52 sampled days."""
    x = d[d["policy"] == a].set_index("ts")["regret"]
    y = d[d["policy"] == b].set_index("ts")["regret"].reindex(x.index)
    diff = (y - x).groupby(x.index.normalize()).sum()
    n_hours = x.groupby(x.index.normalize()).size()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff.to_numpy()[idx].sum(1) / n_hours.to_numpy()[idx].sum(1)
    return {"d_regret": float(diff.sum() / n_hours.sum()), "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)), "share_hours_b_worse": float((y > x + 1e-9).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--services", nargs="+", default=["yellow", "fhvhv"])
    args = ap.parse_args()
    summary = []
    boots = []
    for service in args.services:
        d = run(service)
        d.to_parquet(PRED / f"{service}_dispatch_hourly.parquet", index=False)
        s = d.groupby(["service", "scenario", "policy"]).agg(
            hours=("ts", "size"), regret=("regret", "mean"), unmet=("unmet", "mean"),
            move_cost=("move_cost", "mean")).reset_index()
        summary.append(s)
        for scenario in d["scenario"].unique():
            ds = d[d["scenario"] == scenario]
            for model in MODELS:
                for v in VARIANTS[1:]:
                    boots.append({"service": service, "scenario": scenario, "model": model,
                                  "variant": v, "vs": "static",
                                  **day_bootstrap(ds, f"{model}:static", f"{model}:{v}")})
    pd.concat(summary).to_csv(OUT / "dispatch_regret.csv", index=False)
    pd.DataFrame(boots).to_csv(OUT / "dispatch_regret_bootstrap.csv", index=False)
    log("dispatch done")


if __name__ == "__main__":
    main()
