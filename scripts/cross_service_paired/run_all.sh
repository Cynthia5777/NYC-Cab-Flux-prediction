#!/bin/bash
# Full pipeline in the order it was run. Every step is checkpointed: rerunning skips finished rows.
set -e; cd "$(dirname "$0")"
python correlations.py
for s in yellow fhvhv; do python run_linear.py $s; done
for k in 5 4 3 2 1; do for s in yellow fhvhv; do for f in own cross; do python run_xgb.py $s $f fold$k "${NJOBS:-2}"; done; done; done
for s in yellow fhvhv; do for f in own cross; do python run_xgb.py $s $f test "${NJOBS:-2}"; done; done
python congestion_robustness.py
python summarize.py
python plot_figures.py
