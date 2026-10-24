# Module 3: multitemp_aamd

Takes the module-2 cluster centers and runs multi-temperature all-atom MD:
GROMACS prep (solvate/ions/short NVT-NPT, CPU) per center, then OpenMM
equilibration + production (GPU) at each temperature.

**Input:**  `runs/<system>/<run_id>/clustering/selected_structures_all/cc_*.pdb`
**Output:** `runs/<system>/<run_id>/multitemp_aamd/rep_<i>/T_<temp>/`
            (per center i, per temperature: trajectories, checkpoints, thermo)

## Layout per run
```
multitemp_aamd/rep_<i>/            system.gro + system.top  (GROMACS prep)
multitemp_aamd/rep_<i>/T_<temp>/   OpenMM equil + 200 ns production
multitemp_aamd/prep_array.sl       SLURM array: prep all centers in parallel (CPU)
```

## Environments (two, by design)
GROMACS-CUDA and OpenMM-CUDA conflict in one conda env, and prep doesn't need a
GPU — so prep and production use separate envs:
- `gmx-env` : GROMACS (CPU) — system prep
- `omm-env` : OpenMM + ParmEd + MDTraj + NetCDF4 (CUDA) — equilibration + production

## Install (one time)
```bash
cd ../shared && cp paths.sh.template paths.sh && $EDITOR paths.sh    # if not done
cd ../multitemp_aamd && ./install.sh      # builds tools/gmx-env (CPU) + tools/omm-env (CUDA)
```
The production SLURM activates `idp-env`; either name the OpenMM env that, or
edit `slurm/production.sl` to activate `tools/omm-env`.

## Config (`config/sim.yaml`) — all parameters, nothing hardcoded
`forcefield`, `water`, `water_gmx`, `salt_conc`, `box_dist`, `ff_select`,
`water_select`, `equil_ns`, `prod_ns`, `temperatures`. Values shown are examples.

## Force fields
`forcefields/<name>.ff/` — add more here and point `forcefield:` at them.
Ships with `amber03ws.ff`.

## Run
```bash
# 1) set up all centers + per-temperature dirs from the run file
./setup.sh ../runs/<system>/<system>.yaml           # [--run-id ID]

# 2) GROMACS prep, all centers in parallel (CPU array):
sbatch runs/<system>/<run_id>/multitemp_aamd/prep_array.sl

# 3) after prep, submit production per center/temperature (GPU):
cd runs/<system>/<run_id>/multitemp_aamd/rep_0/T_300 && sbatch production.sl
#   ... (10 centers x N temperatures). restart.sl resumes from state_latest.chk.
```

## Notes
- Production reads `system.{gro,top}` from the parent `rep_<i>/` via symlink, so
  prep runs once per center and all temperatures share it.
- `run_production.py` writes a full DCD + a protein-subset NetCDF, checkpoints
  every 1 ns, and touches `simulation.finished` when done. The SLURM auto-restarts
  from the last checkpoint on "Particle coordinate is NaN".
- GROMACS prep is CPU + embarrassingly parallel (array), which scales to many
  centers better than a single GPU GROMACS build would.
