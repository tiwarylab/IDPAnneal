# Module 2: clustering

Pools the module-1 conformation pool, builds features, clusters, and writes
representative cluster-center structures that seed module 3 (multitemp_aamd).

**Input:**  `runs/<system>/<run_id>/conformation_pool/`
  (all `AF2_rMSA/<depth>/` ensembles + any CGMD branch: `calvados/`, `hps_ss/`, etc.)
**Output:** `runs/<system>/<run_id>/clustering/`
  `cc_0.pdb` ... (heavy-atom, CA-aligned cluster centers) + `cluster_sources.json`

## What it does
1. **Pool** every AF2 MSA depth + the CGMD ensemble into one set, tracking each
   frame's source. CGMD dirs are discovered dynamically — both `hps-ss` and
   `hps_ss` are found regardless of the naming convention.
2. **Filter** (optional): steric clash, peptide-bond geometry. Both **on** by default
   (`enabled: true` in the run's `config/clustering.yaml`; set to `false` to disable).
3. **Features** (`feature_mode`):
   - `descriptors`: IDP descriptors (Rg, e2e, asphericity) + CV-filtered CB-CB
     distances (CB, CA for glycine). Default.
   - `pca`: PCA on the CV-filtered CB-CB distances.
   CV threshold auto-solves to keep ~`cv_target` features (default 500); short
   IDPs with fewer pairs keep all of them.
4. **Cluster** (`cluster_method`): `kmeans`, `regular_space` (auto-tunes min_dist
   to the target count), or `both` (splits `num_clusters` between the two).
5. **Re2e cap** (optional): if a cluster center's end-to-end distance exceeds
   `max_re2e_nm`, it is replaced with the nearest frame in that cluster whose
   Re2e satisfies the threshold — keeping the same conformational coverage with
   a more MD-practical starting structure. Set `max_re2e_nm: null` to disable.
6. **Write** the closest frame to each center as a heavy-atom PDB + a JSON
   recording each center's source label, global frame index, and source frame.
7. **Align** all written centers to `cc_0` by CA superposition so they overlay
   for visualization without additional processing.

## Install (one time)
```bash
cd ../shared && cp paths.sh.template paths.sh && vim paths.sh   # if not already done
cd ../clustering && ./install.sh     # builds tools/env (CPU, no GPU)
```

## Run
Uses the same per-sequence run file as module 1 (for system + run_id + cgmd):
```bash
./run_clustering.sh ../runs/AAQAA3/AAQAA3.yaml --run-id run_000
./run_clustering.sh ../runs/AAQAA3/AAQAA3.yaml --run-id test_v1
./run_clustering.sh ../runs/AAQAA3/AAQAA3.yaml --run-id run_000 --force   # replace existing clustering/ output
```
Module 1 must have produced `conformation_pool/` for that (system, run_id) first.

## Config (the run's `config/clustering.yaml`)
| Key | Default | Description |
|-----|---------|-------------|
| `feature_mode` | `descriptors` | `descriptors` or `pca` |
| `pca_components` | `2` | PCA components (used when `feature_mode: pca`) |
| `cv_mode` | `target` | `target` (auto-solve threshold) or `threshold` (fixed) |
| `cv_target` | `500` | target number of CV-selected CB features |
| `cv_threshold` | — | fixed CV threshold (used when `cv_mode: threshold`); tune to your system |
| `cluster_method` | `kmeans` | `kmeans`, `regular_space`, or `both` |
| `num_clusters` | `10` | number of cluster centers |
| `random_seed` | `42` | k-means random seed |
| `max_re2e_nm` | `null` | Re2e cap (nm); replace extended centers with compact cluster members |
| `filters.steric_clash.enabled` | `true` | steric clash filter |
| `filters.peptide_bond.enabled` | `true` | peptide bond geometry filter |

To cluster in PCA space instead, copy `config/clustering_pca.template.yaml`
over the run's `config/clustering.yaml` (or just set `feature_mode: pca`).
PCA selects for global-size extremes, so it is better suited to analysis than
to seeding MD: its centers can be far more extended than the descriptor-based
ones, and correspondingly more expensive to solvate.

## Analysis tools
```bash
# Rg vs Re2e + P(Rg) plots per generator, cluster centers marked:
python cluster_plots.py --run <.../runs/<sys>/<run_id>>
```

## Example
`example/` contains a worked example (the IN zinc-finger fragment):
- `IN_data/` — conformation pool (AF2 + CALVADOS trajectories)
- `picking_initial_structures_IN.ipynb` — interactive selection + alignment notebook
- `selected_structures_all/` — 10 aligned cluster centers
- `IN_selected_structures.pdf` — Rg/Re2e analysis of the selected structures

A notebook (`clustering.ipynb`) is included for interactive exploration with the
same functions as `cluster.py`, plus 2D feature-space visualization.
