"""KKT check of the Lasso (1-SE) cross-service coefficients on fold 5: a zero coefficient is a true
optimum iff |c_j - (G w)_j| <= alpha (subgradient condition)."""
import json, sys
import numpy as np
from common import CROSS, ROOT, X_COLS, cv, eligible, load
from nyc_flux.features import make_preprocessor
from nyc_flux.linear import gram_stats, lasso_cd, linear_design
s = sys.argv[1]
alpha = json.loads((ROOT / "results/linear/meta.json").read_text())[s]["best_alpha"]["lasso_1se"]
df = load(s); ok = eligible(df)
tr, _ = cv.split_masks(df, cv.make_folds()[-1]); tr = tr & ok
num, cat = linear_design(CROSS)
prep = make_preprocessor(num, cat).fit(df.loc[tr, num + cat])
st = gram_stats(prep.transform(df.loc[tr, num + cat]), df.loc[tr, "y"].to_numpy())
w, sw = lasso_cd(st, alpha)
grad = st["c"] - st["G"] @ w
names = [n.replace("num__", "") for n in prep.get_feature_names_out()]
nz = w != 0
print(f"{s}: alpha={alpha:.4g} sweeps={sw} max|grad| on zero coefs / alpha = {np.abs(grad[~nz]).max()/alpha:.6f}, "
      f"max | |grad|-alpha | on nonzero = {np.abs(np.abs(grad[nz])-alpha).max():.2e}")
for x in X_COLS:
    j = names.index(x); print(f"  {x}: w={w[j]:.5f} |c-Gw|/alpha={abs(grad[j])/alpha:.4f}")
