# Module 2: clustering

Pools the module-1 conformation pool, filters bad structures, builds features,
clusters, and writes representative cluster-center structures for module 3.

**Input:**  `runs/<system>/<run_id>/conformation_pool/`
  (all `AF2_rMSA/<depth>/` ensembles + the CGMD branch `calvados/` or `hps-ss/`)
**Output:** `runs/<system>/<run_id>/clustering/`
  `cc_0.pdb` ... (heavy-atom cluster centers) + `cluster_sources.json`

## What it does
1. **Pool** every AF2 MSA depth + the CGMD ensemble into one set, tracking each
   frame's source.
2. **Filter** (toggle in config, logic ported from tiwarylab/af2rave): steric
   clash, peptide-bond.
3. **Features** (`feature_mode`):
   - `descriptors`: IDP descriptors (Rg, e2e, asphericity) + CV-filtered CB-CB
     distances (CB, CA for glycine).
   - `pca`: PCA on the CV-filtered CB-CB distances.
   CV threshold auto-solves to keep ~`cv_target` features (default 500); short
   IDPs with fewer pairs keep all of them.
4. **Cluster** (`cluster_method`): `kmeans`, `regular_space` (auto-tunes min_dist
   to the target count), or `both` (splits `num_clusters` between the two).
5. **Write** the closest frame to each center as a heavy-atom PDB, plus a JSON
   recording each center's source (which AF2 depth or which CGMD engine).

## Install (one time)
```bash
cd ../shared && cp paths.sh.template paths.sh && $EDITOR paths.sh   # if not already done
cd ../clustering && ./install.sh     # builds tools/env (CPU, no GPU)
```

## Run
Uses the SAME per-sequence run file as module 1 (for system + run_id + cgmd):
```bash
./run_module.sh AAQAA3.yaml                     # run_id = default
./run_module.sh AAQAA3.yaml --run-id test_calvados2
./run_module.sh AAQAA3.yaml --force             # replace existing clustering/ output
```
Module 1 must have produced `conformation_pool/` for that (system, run_id) first.

## Config (`config/clustering.yaml`)
`feature_mode`, `pca_components`, `cv_target`, `cluster_method`, `num_clusters`,
`random_seed`, and per-filter `enabled` + cutoffs (nm). All user-tunable.

A notebook (`clustering.ipynb`) is included for interactive exploration/plots.
