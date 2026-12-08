"""Matched 208-hour transportation scenarios using the team's 2024 predictions."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv
from nyc_flux.features import build_features

OUT = ROOT / "results/dispatch"
INPUT = ROOT / "results/trees/predictions"
SERVICES = ("yellow", "fhvhv")
MODELS = ("seasonal_naive_lag168", "historical_mean", "ridge", "lasso_1se", "rf_abs", "xgb_abs")
POLICIES = MODELS + ("Oracle", "NoReposition")
SCENARIOS = (("base", .8, 20., 2., .5), ("low_supply", .6, 20., 2., .5),
             ("high_supply", 1., 20., 2., .5), ("low_penalty", .8, 5., 2., .5),
             ("low_move_cost", .8, 20., 1., .5), ("high_move_cost", .8, 20., 4., .5),
             ("threshold_0", .8, 20., 2., 0.), ("threshold_1", .8, 20., 2., 1.))


def selected_hours():
    # Rotate weekdays across 52 calendar weeks without inspecting demand.
    return [pd.Timestamp("2024-01-01") + pd.Timedelta(days=7*w+w%7, hours=h)
            for w in range(52) for h in (2, 8, 14, 20)]


def distance_matrix(zones):
    lat = np.deg2rad(zones.lat.to_numpy())
    lon = np.deg2rad(zones.lon.to_numpy())
    a = np.sin((lat[:, None]-lat[None, :])/2)**2
    a += np.cos(lat[:, None])*np.cos(lat[None, :])*np.sin((lon[:, None]-lon[None, :])/2)**2
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def network(distance, zone_ids, allowed, cost_per_km):
    candidates = set()
    for i in range(len(zone_ids)):
        for j in np.argsort(distance[i])[:12]:
            candidates.add((i, int(j)))
            candidates.add((int(j), i))
    edges = [(i, j) for i, j in sorted(candidates) if allowed[j] and distance[i, j] <= 30]
    origin, destination = np.asarray(edges).T
    cost = cost_per_km*distance[origin, destination]
    cost += 10*((origin != destination) & ((zone_ids[origin] == 1) | (zone_ids[destination] == 1)))
    n, m = len(zone_ids), len(edges)
    rows = np.r_[origin, n+destination, n+np.arange(n)]
    cols = np.r_[np.arange(m), np.arange(m), m+np.arange(n)]
    values = np.r_[np.ones(m), -np.ones(m), -np.ones(n)]
    A = coo_matrix((values, (rows, cols)), shape=(2*n, m+n)).tocsr()
    assert allowed[destination].all()
    return origin, destination, cost, A


def integer_supply(total, weights):
    expected = total*weights/weights.sum()
    result = np.floor(expected).astype(int)
    remaining = total-result.sum()
    result[np.argsort(-(expected-result))[:remaining]] += 1
    assert result.sum() == total
    return result


def supply_from_history(recent_mean, dropoffs, allowed, ratio):
    # These are past observed features, never a compared model's prediction.
    reference = np.maximum(recent_mean, 0)*allowed
    total = max(1, int(round(ratio*reference.sum())))
    drops = (np.maximum(dropoffs, 0)+1)*allowed
    demand_weights = (reference+1)*allowed
    weights = .7*drops/drops.sum()+.3*demand_weights/demand_weights.sum()
    supply = integer_supply(total, weights)
    assert np.all(supply[~allowed] == 0)
    return supply


def solve(demand, supply, net, penalty):
    origin, destination, cost, A = net
    n, m = len(supply), len(cost)
    demand = np.ceil(np.maximum(demand, 0)).astype(int)
    result = linprog(np.r_[cost, np.full(n, penalty)], A_ub=A, b_ub=np.r_[supply, -demand],
                     bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    assert np.max(np.abs(result.x-np.rint(result.x))) < 1e-5
    flow = np.rint(result.x[:m]).astype(int)
    unmet = np.rint(result.x[m:]).astype(int)
    departed = np.bincount(origin, weights=flow, minlength=n)
    arrived = np.bincount(destination, weights=flow, minlength=n)
    assert np.all(departed <= supply) and np.all(arrived+unmet >= demand)
    return dict(available=arrived+supply-departed, move_cost=float(cost@flow),
                moved=int(flow[origin != destination].sum()))


def run(service):
    private = OUT / "private"
    private.mkdir(parents=True, exist_ok=True)
    zones = pd.read_csv(ROOT / "data/processed/zones.csv").sort_values("zone_id")
    ids = zones.zone_id.to_numpy()
    allowed = ~np.isin(ids, cv.EMPTY_ZONES)
    hours = selected_hours()
    assert len(hours) == len(set(hours)) == 208
    pd.DataFrame({"ts": hours, "hour": [h.hour for h in hours],
                  "weekday": [h.dayofweek for h in hours]}).to_csv(OUT / "selected_hours.csv", index=False)
    frame = build_features(service)
    history = frame.loc[frame.ts.isin(hours), ["ts", "zone_id", "roll_mean_24", "drop_lag_1"]].copy()
    busy = cv.busy_zones(frame)
    del frame
    gc.collect()
    yearly = []
    predictions = []
    reference = pd.read_csv(ROOT / f"results/trees/{service}_test2024.csv").set_index("model")
    for model in MODELS:
        p = pd.read_parquet(INPUT / f"{service}_test2024.parquet", filters=[("model", "=", model)])
        assert not p.duplicated(["ts", "zone_id"]).any()
        for scope, mask in cv.scope_masks(p.zone_id, busy).items():
            metrics = cv.point_metrics(p.y[mask], p.yhat[mask])
            assert np.isclose(metrics["rmse"], reference.loc[model, f"rmse_{scope}"], rtol=1e-6)
            yearly.append(dict(service=service, model=model, scope=scope,
                               mean_log_bias=float((p.yhat[mask]-p.y[mask]).mean()), **metrics))
        predictions.append(p[p.ts.isin(hours)].copy())
        del p
        gc.collect()
    pd.DataFrame(yearly).to_csv(OUT / f"{service}_yearly_error.csv", index=False)
    sampled = pd.concat(predictions, ignore_index=True)
    assert len(sampled) == len(MODELS)*208*263
    wide = sampled.pivot(index=["ts", "zone_id"], columns="model", values="yhat")
    actual = sampled[sampled.model == MODELS[0]].set_index(["ts", "zone_id"]).pickups
    for model in MODELS[1:]:
        other = sampled[sampled.model == model].set_index(["ts", "zone_id"]).pickups
        assert other.sort_index().equals(actual.sort_index())
    table = wide.join(actual).join(history.set_index(["ts", "zone_id"]))
    assert np.isfinite(table.to_numpy()).all()
    paths = [INPUT / f"{service}_test2024.parquet", ROOT / "data/processed/zones.csv",
             ROOT / f"data/processed/hourly_{service}.parquet", ROOT / "nyc_flux/features.py", Path(__file__)]
    meta = {"base_commit": "27327ad", "hours": [str(h) for h in hours],
            "scenarios": [list(s) for s in SCENARIOS],
            "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "supply": "Ratio times citywide prior-24-hour mean pickups; 70% previous-hour dropoffs plus 30% prior-24-hour demand shares, with +1 smoothing and excluded-zone masking.",
            "network": "Symmetric union of 12 nearest centroids including self, 30-km cutoff; $10 interzone EWR surcharge is a scenario assumption."}
    provenance = OUT / f"{service}_provenance.json"
    if provenance.exists():
        assert json.loads(provenance.read_text()) == meta, "Changed dispatch inputs/configuration"
    else:
        provenance.write_text(json.dumps(meta, indent=2))
    path = private / f"{service}_hourly.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["scenario"], str(r["ts"]), r["model"]) for r in rows}
    distance = distance_matrix(zones)
    for scenario, ratio, penalty, rate, threshold in SCENARIOS:
        net = network(distance, ids, allowed, rate)
        for timestamp in hours:
            sub = table.loc[timestamp].reindex(ids)
            observed = sub.pickups.to_numpy()*allowed
            supply = supply_from_history(np.expm1(sub.roll_mean_24.to_numpy()),
                                         np.expm1(sub.drop_lag_1.to_numpy()), allowed, ratio)
            signature = hashlib.sha256(supply.astype("int64").tobytes()).hexdigest()
            for model in POLICIES:
                if (scenario, str(timestamp), model) in done:
                    continue
                forecast = observed if model in ("Oracle", "NoReposition") else np.maximum(0, np.expm1(sub[model].to_numpy()))*allowed
                if model == "NoReposition":
                    plan = dict(available=supply.copy(), move_cost=0., moved=0)
                else:
                    demand = forecast if model == "Oracle" else np.where(forecast < threshold, 0, forecast)
                    plan = solve(demand, supply, net, penalty)
                unmet = np.maximum(0, observed-plan["available"]*allowed).sum()
                rows.append(dict(service=service, scenario=scenario, ts=str(timestamp), hour=timestamp.hour,
                                 model=model, supply=int(supply.sum()), supply_sha256=signature,
                                 actual_demand=float(observed.sum()), unmet=float(unmet),
                                 realized_cost=plan["move_cost"]+penalty*unmet, move_cost=plan["move_cost"],
                                 moved=plan["moved"], service_rate=1-unmet/max(1, observed.sum()),
                                 matched_mae=np.nan if model == "NoReposition" else np.abs(observed[allowed]-forecast[allowed]).mean(),
                                 matched_log_bias=np.nan if model in ("Oracle", "NoReposition") else (sub[model].to_numpy()[allowed]-np.log1p(observed[allowed])).mean()))
            if timestamp.hour == 20:
                pd.DataFrame(rows).to_csv(path, index=False)
        print("Dispatch", service, scenario, "complete", flush=True)
    detail = pd.DataFrame(rows)
    assert len(detail) == 208*8*8
    assert detail.groupby(["scenario", "ts"]).supply_sha256.nunique().eq(1).all()
    oracle = detail[detail.model == "Oracle"].set_index(["scenario", "ts"]).realized_cost
    detail["regret"] = [r.realized_cost-oracle.loc[(r.scenario, r.ts)] for r in detail.itertuples()]
    assert detail.regret.ge(-1e-5).all()
    detail.to_csv(path, index=False)
    for grouping, filename in ((["service", "scenario", "model"], "summary"),
                               (["service", "scenario", "hour", "model"], "by_hour_type")):
        summary = detail.groupby(grouping).agg(hours=("ts", "size"), regret=("regret", "mean"),
            realized_cost=("realized_cost", "mean"), service_rate=("service_rate", "mean"),
            unmet=("unmet", "mean"), move_cost=("move_cost", "mean"), matched_mae=("matched_mae", "mean"),
            matched_log_bias=("matched_log_bias", "mean")).reset_index()
        summary.to_csv(OUT / f"{service}_{filename}.csv", index=False)
    print("DISPATCH COMPLETE", service, flush=True)


BOOTSTRAP_PAIRS = (("xgb_abs", "rf_abs"),)
N_BOOT = 1000


def regret_bootstrap():
    """Day-block paired bootstrap of the mean hourly regret difference between two models.

    The 208 hours fall on 52 calendar days (four hours each). Each resample draws 52 days
    with replacement, keeps all hours of a drawn day for both models, and recomputes the
    mean difference over the resampled hours. Seed 0, 1,000 resamples.
    """
    rows = []
    for service in SERVICES:
        detail = pd.read_csv(OUT / "private" / f"{service}_hourly.csv")
        for scenario in [s[0] for s in SCENARIOS]:
            wide = detail[detail.scenario == scenario].pivot(index="ts", columns="model", values="regret")
            day = pd.to_datetime(wide.index).normalize()
            for first, second in BOOTSTRAP_PAIRS:
                diff = wide[first] - wide[second]
                day_sum = diff.groupby(day).sum().to_numpy()
                day_hours = diff.groupby(day).size().to_numpy()
                rng = np.random.default_rng(0)
                draws = rng.integers(0, len(day_sum), size=(N_BOOT, len(day_sum)))
                boot = day_sum[draws].sum(axis=1) / day_hours[draws].sum(axis=1)
                rows.append(dict(service=service, scenario=scenario, model=first, reference=second,
                                 mean_diff=float(diff.mean()), ci_low=float(np.percentile(boot, 2.5)),
                                 ci_high=float(np.percentile(boot, 97.5)),
                                 share_hours_model_higher=float((diff > 0).mean()),
                                 days=len(day_sum), hours=len(diff), n_boot=N_BOOT, seed=0))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "regret_bootstrap.csv", index=False)
    return table


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    summary = pd.concat([pd.read_csv(OUT / f"{s}_summary.csv") for s in SERVICES])
    hourly = pd.concat([pd.read_csv(OUT / f"{s}_by_hour_type.csv") for s in SERVICES])
    error = pd.concat([pd.read_csv(OUT / f"{s}_yearly_error.csv") for s in SERVICES])
    summary.to_csv(OUT / "summary.csv", index=False)
    hourly.to_csv(OUT / "by_hour_type.csv", index=False)
    matched = summary.merge(error[error.scope == "excl_empty"], on=["service", "model"], validate="many_to_one")
    matched.to_csv(OUT / "accuracy_vs_regret.csv", index=False)
    boot = regret_bootstrap()
    print(boot[boot.scenario == "base"].to_string(index=False), flush=True)
    colors = dict(zip(MODELS, plt.get_cmap("tab10").colors[:len(MODELS)]))
    short = dict(zip(MODELS, ("Naive", "Hist", "Ridge", "Lasso", "RF", "XGB")))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    for service in SERVICES:
        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        for ax, scenario in zip(axes.flat, [s[0] for s in SCENARIOS]):
            g = matched[(matched.service == service) & (matched.scenario == scenario)]
            for row in g.itertuples():
                ax.scatter(row.rmse, row.regret, color=colors[row.model])
                ax.annotate(short[row.model], (row.rmse, row.regret), xytext=(3, 3), textcoords="offset points", fontsize=7)
            ax.set(title=scenario, xlabel="Full-2024 log RMSE (excl. six)", ylabel="Mean 208-hour regret ($)")
            ax.margins(x=.2, y=.2)
        fig.suptitle(service.upper()+": frozen prediction errors versus simulated dispatch regret")
        fig.tight_layout()
        fig.savefig(figures / f"{service}_accuracy_vs_regret.png", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, service in zip(axes, SERVICES):
        g = hourly[(hourly.service == service) & (hourly.scenario == "base")]
        for model in MODELS:
            q = g[g.model == model].sort_values("hour")
            ax.plot(q.hour, q.regret, "o-", label=short[model], color=colors[model])
        ax.set(title=service.upper(), xlabel="Local hour", ylabel="Mean base-scenario regret ($)", xticks=[2, 8, 14, 20])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6)
    fig.tight_layout(rect=[0, 0, 1, .9])
    fig.savefig(figures / "base_regret_by_hour_type.png", dpi=180)
    plt.close(fig)
    for service in SERVICES:
        g = matched[(matched.service == service) & (matched.scenario == "base")]
        print(service, "best error", g.loc[g.rmse.idxmin(), "model"],
              "best regret", g.loc[g.regret.idxmin(), "model"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "summarize"))
    parser.add_argument("--service", choices=SERVICES)
    args = parser.parse_args()
    if args.stage == "summarize":
        summarize()
    elif args.service is None:
        parser.error("run requires --service")
    else:
        run(args.service)
