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
```bash
$MAMBA_BIN run -p tools/hoomd-env python run_hpsss.py \
    --config config/hpsss.yaml --sequence TDP-43_CTD.dat --out-dir ./hpsss_out
```
Produces `hpsss_out/Production_dump.dcd` (the CG trajectory) and `system.gsd`.

Convert a frame to PDB:
```bash
python gsd2pdb.py --gsd hpsss_out/system.gsd --seq <three-letter-seq> --out frame0.pdb
```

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
