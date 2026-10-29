# HPS-SS coarse-grained generator (module 1)

The HPS-SS coarse-grained model (Rizuan et al., JCIM 2022): one bead per
residue, with Ashbaugh-Hatch (hydropathy) pairwise interactions, Yukawa
electrostatics, and sequence-dependent angle and dihedral potentials that encode
secondary-structure propensity. This is a HOOMD-blue port of the model; the
original (LAMMPS) implementation and parameterization are at
https://github.com/azamat-rizuan/HPS-SS-model. It is one of the module's
coarse-grained conformation-pool generators, selected with `cgmd: hps-ss`.

## How it runs
HPS-SS runs through the module orchestrator as the `cgmd: hps-ss` backend (see
the module `README.md`): `run_module.sh` runs the coarse-grained simulation,
prepares the trajectory, and backmaps it to all-atom with cg2all, producing
`traj_AA.dcd` + `top_AA.pdb` in the run directory. The files here are the engine
the orchestrator drives:

- `run_hpsss.py`   -- the coarse-grained simulation (build chain -> equilibrate -> produce)
- `hpsss_lib.py`   -- force field, system builder, sequence parsing
- `backmap_hpsss.py` -- prepare the coarse-grained trajectory for cg2all
- `gsd2pdb.py`     -- convert a gsd frame to a Calpha-bead PDB (for inspection)
- `stats_module.dat` -- HPS-SS per-residue parameters (mass, charge, sigma, lambda, eps_d)

The HOOMD environment is built by the module `install.sh` at `tools/hpsss/env`.

## Running standalone (development)
To run the coarse-grained simulation directly, outside the orchestrator:
```bash
$MAMBA_BIN run -p ../tools/hpsss/env python run_hpsss.py \
    --config ../config/hpsss.yaml --sequence <sequence.dat> --out-dir <dir>
```
`<sequence.dat>` is a one-letter amino-acid sequence file. Then backmap to
all-atom with the module's cg2all environment:
```bash
$MAMBA_BIN run -p ../tools/cg2all/env python backmap_hpsss.py \
    --sequence <sequence.dat> --dcd <dir>/Production_dump.dcd --out-dir <dir>
$MAMBA_BIN run -p ../tools/cg2all/env convert_cg2all \
    -p <dir>/hpsss_fixed_cg.pdb -d <dir>/hpsss_cg.dcd \
    -o <dir>/traj_AA.dcd -opdb <dir>/top_AA.pdb --cg CalphaBasedModel --device cpu
```

## Configuration (`../config/hpsss.yaml`)
The sequence comes from the run file; the force-field parameters default to
`stats_module.dat`. The main keys:

| Key | Meaning |
|-----|---------|
| `temperature` | simulation temperature (K) |
| `dt_factor` | timestep factor (default gives ~10 fs/step) |
| `equil_steps` | equilibration steps (bonds + pair only), before the full force field |
| `production_steps` | total production steps (default 30,000,000 = 300 ns) |
| `discard_first_nframes` | leading recorded frames to discard at backmapping |
| `dump_period` | frame interval; frames kept = production/dump_period − discard_first_nframes |
| `seed`, `box_pad`, `pair_epsilon`, `debye_kappa`, `r_cut`, `damping_ps`, `angle_e_alpha` | model/box parameters |
| `fire_steps` | optional FIRE energy minimization before equilibration (0 = off) |

### Time and frames
At the default ~10 fs timestep, `production_steps: 30000000` is 300 ns. The whole
production is recorded (one frame every `dump_period` steps), and the leading
`discard_first_nframes` frames are dropped at the backmapping step. The defaults
record 3000 frames and discard the first 1000, keeping 2000 over the last 200 ns.

### Equilibration
The chain is built as a straight line and is relaxed during equilibration before
the full secondary-structure force field is applied. Keep `equil_steps`
substantial (~100,000); too little can destabilize the start of production. A
FIRE minimization (`fire_steps`) can be used instead for a shorter equilibration.

## Reference
HPS-SS model: Rizuan, Jovic, Phan, Kim & Mittal, "Developing bonded potentials
for a coarse-grained model of intrinsically disordered proteins," *J. Chem. Inf.
Model.* 62, 4474-4485 (2022). DOI: 10.1021/acs.jcim.2c00450. Original (LAMMPS)
implementation: https://github.com/azamat-rizuan/HPS-SS-model. This generator is
a HOOMD-blue port (Anderson et al., *Comput. Mater. Sci.* 2020).
