# Module 4 — learning thermodynamics

Learns a low-dimensional thermodynamic model of the protein's conformational
landscape from the multi-temperature MD (module 3). The module has three stages,
run in order:

| Stage | Directory | Role |
|-------|-----------|------|
| AMINO | `amino/` | Reduce the pairwise-distance features into a small, non-redundant set of order parameters. |
| SPIB | `spib/` | Learn a reaction coordinate and metastable states from those order parameters. |
| ThermoMaps (TM) | `tm/` | Train a temperature-conditioned generative model over the reaction-coordinate space. |

The TM stage trains the model only. Generating new ensembles from it, and
mapping them back to structures, is module 5 (generation and backmapping). The
trained model and its metadata are the interface between the two modules.

Each stage reads the previous stage's output directly: SPIB reads AMINO's order
parameters; TM reads SPIB's representations, with a manifest file carrying the
mapping from each trajectory to its temperature.

## Inputs and outputs

```
Input:  runs/<system>/<run_id>/multitemp_aamd/        (module-3 MD)
Output: runs/<system>/<run_id>/learning_thermodynamics/
          amino/   order parameters + scaling
          spib/    reaction coordinate, metastable states, trajectory manifest
          tm/      trained model + run metadata
```

## Installation

```bash
./install.sh
```

Builds a single environment, `idp-env` (under `tools/`), used by all three
stages and shared with module 5. It contains both the CPU featurization tools
(mdtraj, scikit-learn) and the GPU training stack (PyTorch).

## Running

```bash
amino/run_amino.sh <run-file>     # AMINO
spib/run_spib.sh   <run-file>     # SPIB
tm/run_tm.sh       <run-file>     # ThermoMaps training
```

Each stage takes `--run-id ID`. AMINO and TM run inline by default and take
`--submit` to run as a batch job instead; SPIB submits by default and takes
`--prep-only` to stop after writing `config.ini` and the PCA-KMeans labels.

```bash
amino/run_amino.sh <run-file> --run-id R --submit
tm/run_tm.sh       <run-file> --run-id R --seed 42 --submit
```

TM writes to `tm_seed<N>/`, where N is the seed from `--seed` or, failing that,
from `config/tm.yaml`. Several seeds can therefore be trained against one SPIB
output without overwriting each other, and module 5 addresses each by seed.

The AMINO featurization runs on CPU; SPIB and TM training run on GPU.

AMINO holds the loaded trajectories in memory (`cache_trajs`), so the passes
over them — CV filter, COLVAR write, correlation pruning, SPIB scaling, SPIB
colvars — read from disk once rather than five times. For 60 trajectories of
4000 frames that is roughly 2 GB; set `cache_trajs: false` if memory is tight,
at the cost of re-reading on every pass.

The dissimilarity matrix is the bulk of AMINO's runtime and is computed in
parallel, sized from the job's CPU allocation. `amino.sl` asks for 8 cores on
the `medium` QOS; `default` caps at 4.

## Configuration

Each stage has its own config: `config/amino.yaml`, `config/spib.yaml`, and
`config/tm.yaml`. See the stage READMEs and the top-level `CONFIG.md` for all
keys.

AMINO, SPIB, and ThermoMaps are established methods from the Tiwary group,
integrated here; the stage directories include their implementations so the
framework is self-contained.
