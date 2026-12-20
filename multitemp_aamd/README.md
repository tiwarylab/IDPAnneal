# Module 3: multitemp_aamd

Takes the module-2 cluster centers and runs multi-temperature all-atom MD:
GROMACS prep (solvate/ions/short NVT-NPT, CPU) per center, then OpenMM
equilibration + production (GPU) at each temperature.

**Input:**  `runs/<system>/<run_id>/clustering/cc_*.pdb`
**Output:** `runs/<system>/<run_id>/multitemp_aamd/rep_<i>/T_<temp>/`
            (per center i, per temperature: trajectories, checkpoints, thermo)

## Layout per run
```
multitemp_aamd/rep_<i>/            system.gro + system.top  (GROMACS prep)
multitemp_aamd/rep_<i>/T_<temp>/   OpenMM equil + 200 ns production
multitemp_aamd/prep_array.sl       SLURM array: prep all centers in parallel (CPU)
```


## Force fields and water models

Several force fields for disordered proteins are included under `forcefields/`,
each a self-contained GROMACS force field shipping its water models. This work
uses **amber03ws** and **amber03wsc** (`amber03w-sc`); the others are available
as options and can be selected or extended. The water-scaled Amber force fields
ship TIP4P/2005 and the recommended scaled TIP4P/2005s; a99SB-disp ships its own
TIP4P-D-based water.

| Force field | Description |
|-------------|-------------|
| `amber03ws` | Amber03w with protein-water interactions scaled (Best et al. 2014). The default; used for the validated runs. Includes the Luo & Roux (2010) potassium parameters. |
| `amber03w-sc` | Amber03w with side-chain-water interactions scaled (Phan et al. 2025). |
| `amber99sbws-STQp` | Water-scaled ff99SB variant (Phan et al. 2025). |
| `amber99sbws` | ff99SBws, water-scaled ff99SB (Best et al. 2014). |
| `amber99sbws-stq` | ff99SBws with polar-residue (STQ) corrections for low-complexity IDPs (Tang et al. 2020). |
| `a99SBdisp` | a99SB-disp (Robustelli et al. 2018), with its own TIP4P-D-based water model. |

Choose a force field with the `forcefield` key and its water model by name with
`water_select` (e.g. `tip4p2005s`) in `config/sim.yaml`. The pdb2gmx menu number
for that water is derived from the force field's `watermodels.dat` automatically,
so it need not be set by hand and is correct for each force field. See `CONFIG.md`.

## Environments

System preparation and MD production use separate environments:
- `gmx-env` — GROMACS (CPU), for system preparation
- `omm-env` — OpenMM (CUDA), for equilibration and production (the `stock` engine)
- `cupotential-env` — OpenMM + NVIDIA cuPotential plugin (optional `cupotential`
  engine; see the engine note below and the top-level README install notes)

## Install (one time)
```bash
cd ../shared && cp paths.sh.template paths.sh && vim paths.sh    # vim/nano/your editor; if not done
cd ../multitemp_aamd && ./install.sh      # builds tools/gmx-env (CPU) + tools/omm-env (CUDA)
```
Both environments are built under `tools/` by `install.sh`.

## Config (`config/sim.yaml`) — all parameters, nothing hardcoded
`forcefield`, `water`, `water_gmx`, `salt_conc`, `box_dist`, `ff_select`,
`water_select`, `equil_ns`, `train_ns`, `total_ns`, `temperatures`, `engine`.
Values shown are examples.

**`engine`** — the OpenMM engine: `stock` (standard OpenMM, the default) or
`cupotential` (NVIDIA cuPotential plugin, faster on GPU; opt-in, needs
`tools/cupotential-env`). `setup.sh` bakes the engine into each cell's `.sl` and
locks it in `.engine` on first run; stock and cupotential checkpoints are not
interchangeable, so a run keeps its engine across resumes. When extending a run
made before this key existed, add `engine: stock` to its `sim.yaml` before
re-running `setup.sh`.

cuPotential is tested with all six provided force fields, and self-checks the LJ
rebuild at startup (set `CUPOT_SELFCHECK=0` to skip). For a new or custom force
field, validate first: `run_production_cupotential.py -f system --check` (use it
only if rel error ~1e-4 or less; otherwise `engine: stock`).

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
  every 1 ns, and touches `simulation.finished` when done.

## Running the full campaign (many centers x temperatures)

`launch_campaign.sh` is an **idempotent** launcher: re-run it periodically and it
submits only the runs that are neither finished nor already queued, converging to
all-finished.

```bash
./launch_campaign.sh ../runs/<system>/<system>.yaml           # submit all unfinished
./launch_campaign.sh ../runs/<system>/<system>.yaml --dry-run # show what it would do
```
Per rep_<i>/T_<temp>: skips if `simulation.finished` exists, skips if a job is in
the queue, otherwise submits `production.sl` (which resumes from
`state_latest.chk`). A per-run `.resubmit_count` guards against a broken run being
resubmitted forever (`--max-resubmit N`, default 20).

Thanks to the step-accounting in `run_production.py`, each run converges to
exactly `prod_ns` regardless of how many times it is interrupted or resumed.

## Joining trajectories

Each restart/resume writes a new `traj<N>.nc`, so an interrupted run leaves
`traj1.nc`, `traj2.nc`, ... in a production directory. After the campaign
finishes, join these into one continuous trajectory per `rep_<i>/T_<temp>/`:

```bash
./join_trajectories.sh ../runs/<system>/<system>.yaml [--run-id ID]
```

This trims frames that overlap across restart boundaries and writes
`traj_joined.nc` in each directory. The downstream stages (AMINO, build_reference)
read `traj_joined.nc`, falling back to the raw `traj*.nc` segments if no joined
file is present (single-segment or legacy runs).
