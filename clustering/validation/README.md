# Picking initial structures — IN

The IN clustering analysis, runnable from this repo. Pools the AF2 reduced-MSA
and CALVADOS/cg2all ensembles, selects CV-filtered CB distances, k-means
clusters, and picks representative initial structures — with the plots
(CV histogram, cluster scatter, Rg / e2e KDE comparisons).

## Run
```bash
# needs mdtraj, scikit-learn, numpy, matplotlib  (the clustering env has these)
cd clustering/validation
jupyter notebook picking_initial_structures_IN.ipynb
```
Paths point at `IN_data/` beside the notebook — no editing needed.

## Contents
- `picking_initial_structures_IN.ipynb` — the analysis notebook.
- `IN_data/IN_af2/`  — AF2 reduced-MSA ensemble (AF2sample.xtc + pred_001.pdb).
- `IN_data/IN_calvados/` — CALVADOS/cg2all ensemble (traj_AA.dcd + top_AA.pdb).

Outputs (created on run): `selected_structures_all/cc_0.pdb` ... and
`IN_selected_structures.pdf`.

## Settings
- feature atoms: CB (CA for glycine)
- CV threshold: 0.38 (fixed)
- features: [Rg, e2e, asphericity] + CV-filtered CB distances
- KMeans: n_clusters=10, random_state=42
- no structural filters

Note: `KMeans(random_state=42)` leaves `n_init` at sklearn's default, so the
selected representative frames depend on the sklearn version (default changed to
`'auto'` at 1.4). The clusters are the same; the specific representative frame
per cluster can differ across versions.
