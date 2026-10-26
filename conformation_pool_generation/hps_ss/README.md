# HPS-SS coarse-grained generator (module 1)

A third conformation-pool generator (alongside the AlphaFold reduced-MSA and
CALVADOS generators): the HPS-SS coarse-grained model (Rizuan et al., JCIM 2022)
run with HOOMD-blue. One bead per residue, with Ashbaugh-Hatch (hydropathy)
pairwise interactions, Yukawa electrostatics, and sequence-dependent angle and
dihedral potentials that encode secondary-structure propensity.

This generator runs locally with HOOMD-blue (v2), independent of the cluster
stages. It produces a coarse-grained trajectory that can be backmapped to
all-atom and pooled with the other generators' output in module 2 (clustering).

## Files
- `run_hpsss.py`   -- config-driven driver: build chain -> equilibrate -> produce
- `hpsss_lib.py`   -- shared force field, system builder, and sequence parsing
- `gsd2pdb.py`     -- convert a gsd frame to a CA-bead PDB
- `stats_module.dat` -- HPS-SS per-residue parameters (mass, charge, sigma, lambda, eps_d)
- `config/hpsss.yaml` -- all run parameters

## Run
HPS-SS is normally run through the module orchestrator as the `cgmd: hps-ss`
backend (see ../README.md) -- `run_module.sh` runs the CG simulation, prepares
the trajectory, and backmaps it to all-atom with cg2all. The files here are the
engine it drives:
- `run_hpsss.py`   -- config-driven CG simulation (build -> equilibrate -> produce)
- `hpsss_lib.py`   -- force field, system builder, sequence parsing
- `backmap_hpsss.py` -- prepare the CG trajectory for cg2all
- `gsd2pdb.py`     -- convert a gsd frame to a CA-bead PDB
- `stats_module.dat` -- HPS-SS per-residue parameters

To run the CG simulation standalone (e.g. for development), with the HOOMD v2
environment built by the module install:
```bash
$MAMBA_BIN run -p ../tools/hpsss/env python run_hpsss.py \
    --config ../config/hpsss.yaml --sequence <seq.dat> --out-dir <dir>
```

## Backmapping to all-atom (cg2all)
HPS-SS is a Calpha-based coarse-grained model, so (like CALVADOS) its trajectory
is backmapped to all-atom with cg2all before pooling with the other generators.
First prepare the CG trajectory, then run cg2all (in its own env):
```bash
# 1. prepare (CA-named topology, unwrap/center) -- in the hoomd-env or any mdtraj env
python backmap_hpsss.py --sequence TDP-43_CTD.dat \
    --dcd hpsss_out/Production_dump.dcd --out-dir hpsss_out --name hpsss

# 2. cg2all backmap (in the cg2all env from the CALVADOS generator)
convert_cg2all -p hpsss_out/hpsss_fixed_cg.pdb -d hpsss_out/hpsss_cg.dcd \
    -o hpsss_out/traj_AA.dcd -opdb hpsss_out/top_AA.pdb \
    --cg CalphaBasedModel --device cpu
```
This produces `traj_AA.dcd` + `top_AA.pdb`, the all-atom ensemble for module 2.

Convert a single CG frame to PDB (for inspection):
```bash
python gsd2pdb.py --gsd hpsss_out/system.gsd --seq <three-letter-seq> --out frame0.pdb
```

## Time and frames
At the default settings the timestep is ~10 fs, so `production_steps: 30000000`
is 300 ns. `discard_steps` is a burn-in that is run but not recorded (default
`10000000` = the first 100 ns), and frames are then saved every `dump_period`
steps over the remaining window. The defaults record 2000 frames over the last
200 ns: `(30000000 - 10000000) / 10000 = 2000`. Set `discard_steps: 0` to record
the whole production.

## Note on equilibration
The chain is built as a straight line and must be relaxed before the full
secondary-structure force field is applied in production. Keep `equil_steps`
substantial (~100,000); too little equilibration can make production blow up
(NaN positions). Alternatively set `fire_steps` to run a FIRE energy
minimization first.

## Configuration
`config/hpsss.yaml` -- examples. Main keys: `temperature`, `production_steps`,
`equil_steps`, `dt_factor`, `seed`, `box_pad`, `pair_epsilon`, `debye_kappa`,
`r_cut`, `damping_ps`, `angle_e_alpha`, and the output cadences. The per-residue
force-field parameters are in `stats_module.dat`.

## Install
```bash
./install.sh
```
Builds `tools/hoomd-env` with HOOMD-blue v2 (conda-forge, pinned to the v2 API
the generator uses), gsd, numpy, and pyyaml. Runs on CPU.

## Requirements
HOOMD-blue v2 (with `hoomd.deprecated`), gsd, numpy, pyyaml. HOOMD v3/v4 will not
work -- the generator uses the v2 API. Runs on CPU.

## Reference
HPS-SS bonded potentials: Rizuan, Jovic, Phan, Kim & Mittal, "Developing bonded
potentials for a coarse-grained model of intrinsically disordered proteins,"
*J. Chem. Inf. Model.* 62, 4474-4485 (2022). Run with HOOMD-blue (Anderson et
al., *Comput. Mater. Sci.* 2020).
