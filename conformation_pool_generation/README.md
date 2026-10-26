# Module 1: conformation_pool_generation

Generate IDP conformational ensembles from a sequence, via three complementary
generators:
- **ColabFold** (AF2 reduced-MSA) -> AF2sample.dcd + AF2sample_top.pdb (per depth)
- **CALVADOS2** + **cg2all** backmap -> traj_AA.dcd + top_AA.pdb
- **HPS-SS** coarse-grained model (Rizuan et al. 2022), run with HOOMD-blue, in
  the `hps_ss/` subdirectory -> a CG trajectory for backmapping. See
  `hps_ss/README.md`. This generator runs locally with HOOMD v2 and is
  installed/run independently of the cluster stages.

Outputs: `runs/<system>/<run_id>/conformation_pool/`

## Install (one time)
```bash
cd ../shared && cp paths.sh.template paths.sh && $EDITOR paths.sh   # set RUNS, MAMBA_*
cd ../conformation_pool_generation
./install.sh        # builds tools/ (colabfold, calvados, cg2all); Linux + NVIDIA GPU
```
Tools install under `conformation_pool_generation/tools/`. If `ghcr.io` is
throttled on your cluster, pre-seed the image and install.sh skips the pull:
```bash
apptainer pull colabfold.sif docker://ghcr.io/sokrypton/colabfold:1.6.2-cuda13   # on a fast host
cp colabfold.sif tools/colabfold/containers/
```

## Run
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

See ../shared/schema.md for the run-directory contract, and the framework
README for the pre-download inventory and troubleshooting.
