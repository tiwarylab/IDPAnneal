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
./run_module.sh    <run-file>     # AMINO
spib/run_spib.sh   <run-file>     # SPIB
tm/run_tm.sh       <run-file>     # ThermoMaps training
```

The AMINO and SPIB featurization steps run on CPU; SPIB and TM training run on
GPU (batch scripts are provided in each stage for scheduler submission).

## Configuration

Each stage has its own config: `config/amino.yaml`, `config/spib.yaml`, and
`tm/config/tm.yaml`. See the stage READMEs and the top-level `CONFIG.md` for all
keys.

AMINO, SPIB, and ThermoMaps are established methods from the Tiwary group,
integrated here; the stage directories include their implementations so the
framework is self-contained.
