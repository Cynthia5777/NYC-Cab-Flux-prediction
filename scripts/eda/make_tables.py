"""Write the LaTeX tables of the report from the CV result CSVs. Usage: make_tables.py <cv dir> <report dir>"""
import sys
from pathlib import Path
import pandas as pd
CV, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FOLDS = [f"fold{i}" for i in range(1, 6)]
SV = {"yellow": "Yellow", "fhvhv": "FHVHV"}


def read(p):
    return pd.read_csv(p) if p.exists() else None


# ---------- targeted checks ----------
rows = []
for svc in SV:
    for kind, f in [("Ridge", f"feature_cv_{svc}_ridge.csv"), ("HGB", f"feature_cv_{svc}_hgb.csv")]:
        d = read(CV / f)
        if d is None:
            continue
        base = d[d.variant == "base"].iloc[0]
        for _, r in d.iterrows():
            better = int((r[FOLDS].values < base[FOLDS].values).sum()) if r.variant != "base" else None
            rows.append((SV[svc], kind, r.variant, r.rmse_excl_empty, r.rmse_excl_empty - base.rmse_excl_empty, better, r.get("alpha")))
        if kind == "HGB" and "+nbr_anom_3h" not in set(d.variant):
            rows.append((SV[svc], kind, "+nbr_anom_3h", None, None, None, None))
lines = [r"\begin{table}[H]\centering\small",
         r"\caption{Targeted feature checks, 5-fold CV, RMSE excluding empty zones. $\Delta$ is against the same model's"
         r" default feature set; ``folds better'' counts folds where the variant beats the default.}",
         r"\label{tab:cv-checks}", r"\begin{tabular}{@{}lllrrc@{}}", r"\toprule",
         r"Service & Model & Variant & RMSE & $\Delta$ & Folds better \\", r"\midrule"]
prev = None
for svc, kind, var, rm, dl, b, a in rows:
    if prev is not None and (svc, kind) != prev:
        lines.append(r"\addlinespace")
    prev = (svc, kind)
    v = {"base": "default features", "hour_of_week instead of hour,dow": "\\code{hour\\_of\\_week} instead of hour, dow"}.get(var, var)
    v = v.replace("+hour_of_week", "+ \\code{hour\\_of\\_week}").replace("+nbr_anom_3h", "+ \\code{nbr\\_anom\\_3h}")
    if rm is None:
        lines.append(f"{svc} & {kind} & {v} & \\multicolumn{{3}}{{c}}{{pending}} \\\\")
    else:
        lines.append(f"{svc} & {kind} & {v} & {rm:.5f} & {'' if var == 'base' else f'{dl:+.5f}'} & {'' if b is None else f'{b}/5'} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_cv_checks.tex").write_text("\n".join(lines) + "\n")

# ---------- ablation ----------
cols = [("yellow", "ridge"), ("yellow", "hgb"), ("fhvhv", "ridge"), ("fhvhv", "hgb")]
data = {c: read(CV / f"ablation_{c[0]}_{c[1]}.csv") for c in cols}
groups = ["zone", "calendar", "holidays", "lags", "rolling", "neighbors", "weather", "dropoffs", "congestion"]
lines = [r"\begin{table}[H]\centering\small",
         r"\caption{Feature-group ablation, 5-fold CV, RMSE excluding empty zones. First row: RMSE with every default"
         r" group. Other rows: change in RMSE when the group is removed (positive = the group helps), and in brackets"
         r" the number of folds (of 5) that got worse.}",
         r"\label{tab:ablation}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Yellow} & \multicolumn{2}{c}{FHVHV} \\ \cmidrule(lr){2-3}\cmidrule(l){4-5}",
         r"Group removed & Ridge & HGB & Ridge & HGB \\", r"\midrule"]
GROUP_NAMES = {"neighbors": "Neighbours", "dropoffs": "Drop-offs"}
def cell(c, g):
    d = data[c]
    if d is None:
        return "pending"
    base = d[d.variant == "all default features"].iloc[0]
    if g is None:
        return f"{base.rmse_excl_empty:.4f}"
    r = d[d.variant == f"without {g}"]
    if r.empty:
        return "pending"
    r = r.iloc[0]
    worse = int((r[FOLDS].values > base[FOLDS].values).sum())
    return f"{r.rmse_excl_empty - base.rmse_excl_empty:+.4f} ({worse})"
lines.append("None (all default groups) & " + " & ".join(cell(c, None) for c in cols) + r" \\ \midrule")
for g in groups:
    lines.append(f"{GROUP_NAMES.get(g, g.capitalize())} & " + " & ".join(cell(c, g) for c in cols) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_ablation.tex").write_text("\n".join(lines) + "\n")
print(open(OUT / "tab_ablation.tex").read())

# ---------- neighbour definitions ----------
lines = [r"\begin{table}[H]\centering\small",
         r"\caption{Neighbour definitions, Ridge, 5-fold CV. $\Delta$ RMSE (excluding empty zones) against the current definition (first row: its absolute RMSE)"
         r", with the number of folds (of 5) that improved. Neighbour counts are means over zones; a zone"
         r" with no neighbour inside the radius falls back to its nearest zone.}",
         r"\label{tab:nbr}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
         r"Definition & Neighbours per zone & Yellow $\Delta$ & FHVHV $\Delta$ \\", r"\midrule"]
dd = {s: read(CV / f"nbr_def_{s}_ridge.csv") for s in SV}
if all(d is not None for d in dd.values()):
    names = {"current: shared border + 5 nearest": "Current: shared border $\\cup$ 5 nearest centroids"}
    for i, var in enumerate(dd["yellow"].variant):
        cells = []
        for s in SV:
            d = dd[s]; b = d.iloc[0]; r = d[d.variant == var].iloc[0]
            cells.append(f"{b.rmse_excl_empty:.5f}" if i == 0 else
                         f"{r.rmse_excl_empty - b.rmse_excl_empty:+.5f} ({int((r[FOLDS].values < b[FOLDS].values).sum())})")
        n = dd["yellow"].iloc[i].mean_neighbours
        lines.append(f"{names.get(var, var.capitalize())} & {'6.2' if i == 0 else f'{n:.1f}'} & {cells[0]} & {cells[1]} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_nbr.tex").write_text("\n".join(lines) + "\n")
