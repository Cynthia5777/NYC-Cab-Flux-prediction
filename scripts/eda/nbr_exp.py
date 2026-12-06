"""CV of neighbour definitions (Ridge, 5 folds, 2023 only).
Usage: python nbr_exp.py <linear-models worktree> <out dir> <service>
Each variant swaps the neighbour sets used by nbr_lag_1 (plain mean), nbr_wlag_1 (inverse-distance
weights, distance clipped at 0.5 km) and nbr_roll_mean_3 (plain mean); every other feature is unchanged."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT, OUT, SERVICE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(ROOT))
from nyc_flux import cv, features as F, linear as L  # noqa: E402

zones = pd.read_csv(ROOT / "data/processed/zones.csv").set_index("zone_id")
nb = pd.read_csv(ROOT / "data/processed/zone_neighbors.csv")
ORIG = F._neighbor_matrices


def dist_matrix(ids):
    xy = zones.loc[ids, ["centroid_x", "centroid_y"]].to_numpy() * 0.3048 / 1000  # feet -> km
    return np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))


def from_support(ids, S):
    """Rows of S (bool, no diagonal) -> (plain mean, IDW) row-normalised; empty rows fall back to the nearest zone."""
    d = dist_matrix(ids)
    np.fill_diagonal(d, np.inf)
    S = S.copy()
    empty = ~S.any(1)
    S[np.flatnonzero(empty), d[empty].argmin(1)] = True
    a = S.astype(float)
    wd = np.where(S, 1 / np.clip(d, 0.5, None), 0.0)
    return a / a.sum(1, keepdims=True), wd / wd.sum(1, keepdims=True), S.sum(1)


def border(ids, _):
    pos = {z: i for i, z in enumerate(ids)}
    t = nb[(nb.shared_border == 1) & nb.zone_id.isin(pos) & nb.neighbor_id.isin(pos)]
    S = np.zeros((len(ids), len(ids)), bool)
    S[t.zone_id.map(pos), t.neighbor_id.map(pos)] = True
    S |= S.T
    return S


def radius(r):
    def f(ids, _):
        d = dist_matrix(ids)
        np.fill_diagonal(d, np.inf)
        return d <= r
    return f


variants = {"current: shared border + 5 nearest": None, "shared border only": border,
            "radius 2 km": radius(2.0), "radius 3 km": radius(3.0), "radius 5 km": radius(5.0)}
folds = cv.make_folds()
rows = []
for name, sup in variants.items():
    t0 = time.time()
    stats = {}
    if sup is None:
        F._neighbor_matrices = ORIG
    else:
        def patched(zone_ids, neighbors, sup=sup):
            a, wd, n = from_support(np.asarray(zone_ids), sup(np.asarray(zone_ids), neighbors))
            stats["n"] = n
            return a, wd
        F._neighbor_matrices = patched
    df = F.build_features(SERVICE, cache=False)
    df = df[df.ts < pd.Timestamp("2024-01-01")].reset_index(drop=True)
    path, _ = L.cv_alpha_path("ridge", df, [c for c in F.feature_columns() if c != "nbr_anom_3h"], np.logspace(-3, 5, 9), folds, verbose=False)
    mean = path.groupby("alpha")[["rmse_excl_empty", "rmse", "rmse_busy"]].mean()
    a = mean.rmse_excl_empty.idxmin()
    pf = path[path.alpha == a].set_index("fold").rmse_excl_empty
    n = stats.get("n")
    rows.append({"service": SERVICE, "variant": name, "alpha": a, **mean.loc[a].to_dict(), **pf.to_dict(),
                 "mean_neighbours": None if n is None else float(n.mean()),
                 "min_neighbours": None if n is None else int(n.min()), "seconds": time.time() - t0})
    print(f"[nbr {SERVICE}] {name}: {mean.loc[a].rmse_excl_empty:.5f} busy {mean.loc[a].rmse_busy:.5f} "
          f"nbrs {rows[-1]['mean_neighbours']} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"nbr_def_{SERVICE}_ridge.csv", index=False)
