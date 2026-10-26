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


## Force fields

Water-scaled Amber force fields for disordered proteins are included under
`forcefields/`, each a self-contained GROMACS force field with TIP4P/2005 and the
scaled TIP4P/2005s water models:

| Force field | Description |
|-------------|-------------|
| `amber03ws` | Amber03w with protein-water interactions scaled (Best et al. 2014). The default; used for the validated runs. Includes the Luo & Roux (2010) potassium parameters. |
| `amber03w-sc` | Amber03w with side-chain-water interactions scaled (Phan et al. 2025). |
| `amber99sbws-STQp` | Water-scaled ff99SB variant (Phan et al. 2025). |
| `amber99sbws` | ff99SBws, water-scaled ff99SB (Best et al. 2014). |
| `amber99sbws-stq` | ff99SBws with polar-residue (STQ) corrections for low-complexity IDPs (Tang et al. 2020). |
| `a99SBdisp` | a99SB-disp (Robustelli et al. 2018), with its own TIP4P-D-based water model. |

Select one with the `forcefield` key in `config/sim.yaml` and the matching water
model with the `water` / `water_select` keys. The water-scaled Amber force fields
use TIP4P/2005s (`water_select: tip4p2005s`); a99SB-disp uses its own water model
(`water_select: a99SBdisp_water`). The menu number is resolved from each force
field's `watermodels.dat` automatically, so only the name is needed. See `CONFIG.md`.

## Environments

System preparation and MD production use separate environments, because the
GROMACS and OpenMM CUDA builds cannot coexist in one environment and preparation
does not need a GPU:
- `gmx-env` — GROMACS (CPU), for system preparation
- `omm-env` — OpenMM (CUDA), for equilibration and production

## Install (one time)
```bash
cd ../shared && cp paths.sh.template paths.sh && $EDITOR paths.sh    # if not done
cd ../multitemp_aamd && ./install.sh      # builds tools/gmx-env (CPU) + tools/omm-env (CUDA)
```
Both environments are built under `tools/` by `install.sh`.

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


## Running the full campaign (many centers x temperatures)

`launch_campaign.sh` is an **idempotent** launcher: re-run it periodically and it
submits only the runs that are neither finished nor already queued. It converges
to all-finished, which makes it safe for preemptible (scavenger) nodes.

```bash
./launch_campaign.sh ../runs/<system>/<system>.yaml           # submit all unfinished
./launch_campaign.sh ../runs/<system>/<system>.yaml --dry-run # show what it would do
```
Per rep_<i>/T_<temp>: skips if `simulation.finished` exists, skips if a job is in
the queue, otherwise submits `production.sl` (which resumes from
`state_latest.chk`). A per-run `.resubmit_count` guards against a broken run being
resubmitted forever (`--max-resubmit N`, default 20).

production.sl has `#SBATCH --requeue`, so SLURM auto-requeues preempted jobs; the
launcher is the safety net for runs that fully die. Thanks to the step-accounting
in run_production.py, each run converges to exactly `prod_ns` regardless of how
many times it is interrupted.
