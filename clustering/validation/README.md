# Picking initial structures — IN

The IN clustering analysis, runnable from this repo. Uses the `clustering`
module (`cluster.py`) for all computation and keeps the plots here (CV
histogram, Rg/e2e cluster scatter, Rg KDE comparison).

## Run
```bash
cd clustering/validation
jupyter notebook picking_initial_structures_IN.ipynb
```
The IN reference data is in `IN_data/` beside the notebook; it is loaded
directly (no pipeline layout needed).

## Contents
- `picking_initial_structures_IN.ipynb` — analysis notebook (imports `cluster`).
- `IN_data/IN_af2/`  — AF2 reduced-MSA ensemble (AF2sample.xtc + AF2sample_top.pdb).
- `IN_data/IN_calvados/` — CALVADOS/cg2all ensemble (traj_AA.dcd + top_AA.pdb).

Outputs on run: `selected_structures_all/cc_*.pdb`, `IN_selected_structures.pdf`.

## Knobs (top of the notebook)
`CV_MODE` (threshold|target), `CV_THRESHOLD`, `N_INIT`, `NUM_CLUSTERS`, filters.
Defaults (`threshold`, 0.38, `n_init='auto'`, filters off) reproduce the
original analysis. `n_init='auto'` matches sklearn >= 1.4.
