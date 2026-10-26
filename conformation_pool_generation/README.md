# Module 1: conformation_pool_generation

Generate a diverse all-atom conformational pool for an IDP from its sequence,
via three complementary generators. Every generator produces an all-atom
trajectory (`traj_AA.dcd` + topology); the pools are combined in module 2
(clustering).

| Generator | Method | Backmapping | Output |
|-----------|--------|-------------|--------|
| **ColabFold** | AlphaFold2 reduced-MSA sampling | none (AF2 is all-atom) | AF2sample.dcd + AF2sample_top.pdb (per MSA depth) |
| **CALVADOS2** | coarse-grained simulation | cg2all (Calpha) | traj_AA.dcd + top_AA.pdb |
| **HPS-SS** | coarse-grained simulation (secondary-structure-aware) | cg2all (Calpha) | traj_AA.dcd + top_AA.pdb |

Outputs: `runs/<system>/<run_id>/conformation_pool/`

The ColabFold and CALVADOS generators run through this module's orchestrator
(`run_module.sh`) on the cluster. The **HPS-SS** generator lives in the `hps_ss/`
subdirectory and runs independently with HOOMD-blue (v2); see
[`hps_ss/README.md`](hps_ss/README.md). Its backmapped `traj_AA.dcd` is pooled
with the others in clustering.

## Install

```bash
cd ../shared && cp paths.sh.template paths.sh && $EDITOR paths.sh   # set RUNS, MAMBA_*
cd ../conformation_pool_generation
./install.sh        # builds tools/ (colabfold, calvados, cg2all); Linux + NVIDIA GPU
```

Tools install under `conformation_pool_generation/tools/`. If `ghcr.io` is
throttled on your cluster, pre-seed the ColabFold image and install.sh skips the
pull:
```bash
apptainer pull colabfold.sif docker://ghcr.io/sokrypton/colabfold:1.6.2-cuda13
cp colabfold.sif tools/colabfold/containers/
```

The HPS-SS generator has its own, separate environment (HOOMD-blue v2):
```bash
cd hps_ss && ./install.sh        # builds hps_ss/tools/hoomd-env
```

## Run — ColabFold and CALVADOS

```bash
printf '>AAQAA3\nAAQAAAAQAAAAQAA\n' > AAQAA3.fasta
cp run.template.yaml AAQAA3.yaml        # edit fasta, msa_depths, cgmd

# interactive (grab a GPU node first)
./run_module.sh AAQAA3.yaml all
# SLURM
sbatch submit.sbatch AAQAA3.yaml all
```

### run_id + collisions
```bash
./run_module.sh AAQAA3.yaml all                          # run_id = default
./run_module.sh AAQAA3.yaml all --run-id test_calvados2  # named experiment
./run_module.sh AAQAA3.yaml all --run-id auto            # timestamp id
./run_module.sh AAQAA3.yaml cgmd --run-id test_calvados2 --force  # replace THIS stage only
```
- Non-empty stage output + no `--force` -> stops with a warning (never silent overwrite).
- `--force` clears only the selected stage's outputs; warns if downstream module
  outputs exist (they may be stale) but does not delete them.

### Stages / options
- Stages: `colabfold | cgmd | all`.
- `msa_depths: []` skips ColabFold; empty `cgmd:` skips CGMD.
- `STANDARDIZE=1` makes AF2 + CALVADOS share one amber14 all-atom topology;
  add `MINIMIZE=1` to also energy-minimize each frame.

## Run — HPS-SS

HPS-SS runs in its subdirectory with its own HOOMD environment, then is
backmapped to all-atom with the shared cg2all tool:

```bash
cd hps_ss
# 1. coarse-grained simulation (config-driven; see hps_ss/config/hpsss.yaml)
$MAMBA_BIN run -p tools/hoomd-env python run_hpsss.py \
    --config config/hpsss.yaml --sequence <seq.dat> --out-dir <run-dir>
# 2. prepare + backmap to all-atom (uses the module's cg2all env)
$MAMBA_BIN run -p ../tools/cg2all/env python backmap_hpsss.py \
    --sequence <seq.dat> --dcd <run-dir>/Production_dump.dcd --out-dir <run-dir>
$MAMBA_BIN run -p ../tools/cg2all/env convert_cg2all \
    -p <run-dir>/hpsss_fixed_cg.pdb -d <run-dir>/hpsss_cg.dcd \
    -o <run-dir>/traj_AA.dcd -opdb <run-dir>/top_AA.pdb \
    --cg CalphaBasedModel --device cpu
```

See [`hps_ss/README.md`](hps_ss/README.md) for the configuration (temperature,
production length, frames, burn-in) and details.

## References

ColabFold (Mirdita et al. 2022) / AlphaFold2 (Jumper et al. 2021); CALVADOS2
(Tesei & Lindorff-Larsen 2023); cg2all (Heo & Feig 2024); HPS-SS (Rizuan et al.
2022) with HOOMD-blue (Anderson et al. 2020). Full entries in the framework
`references.bib`.

See ../shared/schema.md for the run-directory contract, and the framework
README for the pre-download inventory and troubleshooting.
