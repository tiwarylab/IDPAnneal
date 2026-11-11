# Module 1: conformation_pool_generation

Generate a diverse all-atom conformational pool for an IDP from its sequence,
via three complementary generators. Every generator produces an all-atom
trajectory; the pools are combined in module 2 (clustering).

| Generator | Stage | Method | Backmapping | Output |
|-----------|-------|--------|-------------|--------|
| **ColabFold** | `colabfold` | AlphaFold2 reduced-MSA sampling | none (all-atom) | AF2sample.dcd + AF2sample_top.pdb (per MSA depth) |
| **CALVADOS2** | `cgmd` (`cgmd: calvados`) | coarse-grained | cg2all (Calpha) | traj_AA.dcd + top_AA.pdb |
| **HPS-SS** | `cgmd` (`cgmd: hps-ss`) | coarse-grained, secondary-structure-aware | cg2all (Calpha) | traj_AA.dcd + top_AA.pdb |

Outputs: `runs/<system>/<run_id>/conformation_pool/`
(`AF2_rMSA/`, `calvados/`, `hps_ss/`).

All three generators run through the module orchestrator `run_pool.sh`. The
two coarse-grained generators (CALVADOS, HPS-SS) are selected by the `cgmd` key
in the run file and share the cg2all backmapping step. HPS-SS uses HOOMD-blue (v2).

## Install

```bash
cd ../shared && cp paths.sh.template paths.sh && vim paths.sh   # vim/nano/your editor; set RUNS, MAMBA_*
cd ../conformation_pool_generation
./install.sh        # builds tools/ (colabfold, calvados, cg2all, hpsss)
```

The installer is split so ColabFold (which needs a container runtime) is separate
from the coarse-grained generators (which do not):
```bash
./install.sh             # everything: ColabFold + CALVADOS + cg2all + HPS-SS
./install_cg.sh          # only the coarse-grained generators (no apptainer needed)
./install_colabfold.sh   # only ColabFold (needs apptainer + internet)
```
ColabFold runs in an Apptainer/Singularity container, so a container runtime must
be on PATH for it (on module-based clusters, `module load apptainer` first). On
clusters without one, run `install_cg.sh` for the coarse-grained generators.

Tools install under `conformation_pool_generation/tools/`. If `ghcr.io` is
throttled, pre-seed the ColabFold image and the installer skips the pull:
```bash
apptainer pull colabfold.sif docker://ghcr.io/sokrypton/colabfold:1.6.2-cuda13
cp colabfold.sif tools/colabfold/containers/
```

## Run

```bash
printf '>AAQAA3\nAAQAAAAQAAAAQAA\n' > AAQAA3.fasta
../new_run.sh AAQAA3.fasta --msa-depths "8,16" --cgmd calvados   # creates the system + run_000
RUN=../runs/AAQAA3/AAQAA3.yaml ; ID=run_000

# interactive (grab a GPU node first)
./run_pool.sh $RUN --run-id $ID all
# SLURM
sbatch submit.sbatch $RUN --run-id $ID all
```

Choose the coarse-grained generator with the `cgmd` key in the run file:
`cgmd: calvados`, `cgmd: hps-ss`, or empty to skip the CG stage.

### run_id + collisions
```bash
./run_pool.sh $RUN --run-id run_000 all                  # a specific run's run_000
./init_run.sh $RUN --run-id test                         # make a named run, then:
./run_pool.sh $RUN --run-id test all                     # run it
./run_pool.sh $RUN --run-id test cgmd --force            # replace THIS stage only
```
- Non-empty stage output + no `--force` -> stops with a warning (never silent overwrite).
- `--force` clears only the selected stage's outputs; warns if downstream outputs
  exist (they may be stale) but does not delete them.

### Stages / options
- Stages: `colabfold | cgmd | all`.
- `msa_depths: []` skips ColabFold; empty `cgmd:` skips the CG stage.
- `STANDARDIZE=1` makes all generators share one amber14 all-atom topology;
  add `MINIMIZE=1` to also energy-minimize each frame.

## Configuration
Per run, under `runs/<system>/<run_id>/config/` (copied from the module
`config/*.default.yaml` at run creation):
- `colabfold.yaml` -- MSA depths, sampling
- `calvados.yaml`  -- CALVADOS2 CG parameters, discard
- `hpsss.yaml`     -- HPS-SS CG parameters (temperature, length, frames, steps to discard)

## References
ColabFold (Mirdita et al. 2022) / AlphaFold2 (Jumper et al. 2021); CALVADOS2
(Tesei & Lindorff-Larsen 2023); cg2all (Heo & Feig 2024); HPS-SS (Rizuan et al.
2022) with HOOMD-blue (Anderson et al. 2020). Full entries in the framework
`references.bib`.

See ../shared/schema.md for the run-directory contract.
