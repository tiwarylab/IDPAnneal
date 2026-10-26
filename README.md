# IDPAnneal

A modular framework for generating and validating conformational ensembles of
intrinsically disordered proteins (IDPs) across different environmental
conditions. Starting from a sequence, IDPAnneal builds a diverse conformational
pool, runs all-atom molecular dynamics across a range of conditions, learns a
low-dimensional thermodynamic model of the protein's conformational landscape,
and uses that model to generate new ensembles at conditions not simulated
directly — backmapped to physically realistic structures.

The current pipeline conditions on temperature. The underlying generative model
(exponentially tilted Thermodynamic Maps) also supports pressure and chemical
potential, and combinations of these, so the framework extends naturally to
other environmental variables.

## Pipeline

```
sequence
  |
  v  (1) conformation pool generation      diverse starting conformations
  |
  v  (2) clustering                         representative initial structures
  |
  v  (3) multi-temperature all-atom MD      equilibrium sampling across temperatures
  |
  v  (4) learning thermodynamics            order parameters -> reaction coordinate
  |          AMINO -> SPIB -> ThermoMaps     -> metastable states -> generative model
  |
  v  (5) generation and backmapping         new ensembles at any temperature,
             sample -> backmap                mapped back to structures
```

| # | Module | Input | Output |
|---|--------|-------|--------|
| 1 | `conformation_pool_generation` | sequence | diverse conformational pool |
| 2 | `clustering` | pool | representative initial structures |
| 3 | `multitemp_aamd` | initial structures | multi-temperature all-atom MD |
| 4 | `learning_thermodynamics` | MD trajectories | reaction coordinate, states, generative model |
| 5 | `generation_and_backmapping` | generative model | generated + backmapped ensembles |

An optional **`validation/`** folder provides analysis notebooks that compare a
generated ensemble against the training MD and an independent longer validation
MD (radius of gyration, secondary structure, free-energy surface, state
populations).

## How a run flows through the framework

Work is organized by **run**: a `(system, run_id)` pair. Every module writes its
output to a shared tree, so each stage reads the previous stage's output by
convention:

```
runs/<system>/<run_id>/
  conformation_pool/
  clustering/
  multitemp_aamd/
  learning_thermodynamics/   amino/  spib/  tm/
  generation_and_backmapping/
```

Each module has an orchestrator script that takes a **run file** (a short YAML
naming the system and its inputs) and resolves these paths automatically.

## Repository layout

```
IDPAnneal/
  README.md                       this file
  CONFIG.md                       complete configuration reference
  shared/
    paths.sh.template             framework-wide locations (copy to paths.sh)
  conformation_pool_generation/   module 1
  clustering/                      module 2
  multitemp_aamd/                 module 3
  learning_thermodynamics/        module 4  (amino/ spib/ tm/)
  generation_and_backmapping/     module 5
  validation/                     analysis notebooks (not a pipeline stage)
  runs/<system>/<run_id>/<module>/  all per-run outputs
```

## Requirements

- Linux with an NVIDIA GPU (CUDA). The GPU stages (MD production, model
  training, generation) require it; the CPU stages (featurization, clustering,
  analysis) do not.
- [micromamba](https://mamba.readthedocs.io/) or conda, for building the
  per-module environments.
- A SLURM scheduler is assumed by the provided batch scripts, but every stage
  can also be run directly (the batch scripts simply call the same orchestrators).

The framework is cluster-agnostic: all site-specific locations live in one file
(`shared/paths.sh`), and the SLURM scripts use standard directives you adjust
for your partitions and account.

## Installation

```bash
git clone <repository-url> IDPAnneal
cd IDPAnneal

# 1. set your cluster's locations
cd shared && cp paths.sh.template paths.sh && $EDITOR paths.sh
#    set RUNS (large shared storage) and MAMBA_ROOT_PREFIX / MAMBA_BIN
cd ..

# 2. build each module's environment (once per module)
cd conformation_pool_generation && ./install.sh && cd ..
cd clustering                   && ./install.sh && cd ..
cd multitemp_aamd               && ./install.sh && cd ..
cd learning_thermodynamics      && ./install.sh && cd ..   # builds the shared idp-env
#    module 5 reuses the learning_thermodynamics environment
```

Each `install.sh` builds a self-contained environment under that module's
`tools/` directory, so modules do not interfere with each other. Modules 4 and 5
share a single environment (`idp-env`).

## Running the pipeline

Each module is run through its orchestrator with a run file. In outline:

```bash
# define a run
cat > runs/MyProtein/MyProtein.yaml <<'YAML'
name: MyProtein
fasta: MyProtein.fasta
YAML

# 1. conformation pool
conformation_pool_generation/run_module.sh runs/MyProtein/MyProtein.yaml

# 2. clustering
clustering/run_module.sh runs/MyProtein/MyProtein.yaml

# 3. multi-temperature MD
multitemp_aamd/launch_campaign.sh runs/MyProtein/MyProtein.yaml

# 4. learning thermodynamics
learning_thermodynamics/run_module.sh      runs/MyProtein/MyProtein.yaml   # AMINO
learning_thermodynamics/spib/run_spib.sh   runs/MyProtein/MyProtein.yaml   # SPIB
learning_thermodynamics/tm/run_tm.sh       runs/MyProtein/MyProtein.yaml   # ThermoMaps

# 5. generation and backmapping
generation_and_backmapping/run_generation.sh runs/MyProtein/MyProtein.yaml
```

Each module's README documents its specific inputs, outputs, configuration, and
batch-submission script. All configuration keys are described in
[`CONFIG.md`](CONFIG.md).

## Configuration

Behaviour is controlled entirely by YAML config files (one per stage) plus the
run file. Nothing is hard-coded per system. See [`CONFIG.md`](CONFIG.md) for a
complete reference; the keys most often tuned per system are:

- **AMINO** — the number of collective variables and order parameters
- **SPIB** — the lag time, latent dimension, and information-bottleneck strength
  (which sets the number of metastable states)
- **ThermoMaps** — training epochs and the temperature-conditioning range
- **Generation** — which temperatures to generate at and how many samples

## Design principles

- **Modular.** Each stage is independent, with its own environment, config, and
  orchestrator. Stages communicate only through files in the shared run tree.
- **Explicit contracts.** Each stage reads the previous stage's output through a
  documented interface (for example, a manifest file carries the mapping from
  each trajectory to its temperature between the SPIB and ThermoMaps stages),
  rather than re-deriving information.
- **Config-driven.** All parameters live in YAML; scripts contain no
  system-specific values.
- **Reproducible defaults.** Where a choice affects correctness, the default is
  the safe one.

## References

The framework integrates the following methods. Please cite the relevant papers
when using IDPAnneal.

**Order parameters, reaction coordinate, and generative model (module 4):**
- AMINO — P. Ravindra, Z. Smith, P. Tiwary, "Automatic mutual information noise
  omission (AMINO): generating order parameters for molecular systems,"
  *Molecular Systems Design & Engineering* **5**, 339–348 (2020).
  DOI: 10.1039/C9ME00115H
- SPIB — D. Wang, P. Tiwary, "State predictive information bottleneck,"
  *Journal of Chemical Physics* **154**, 134111 (2021).
  arXiv:2011.10127
- Thermodynamic Maps — L. Herron, K. Mondal, J. S. Schneekloth, P. Tiwary,
  "Inferring phase transitions and critical exponents from limited observations
  with thermodynamic maps," *PNAS* **121** (52), e2321971121 (2024).
  DOI: 10.1073/pnas.2321971121
- Exponentially Tilted Thermodynamic Maps (expTM) — the temperature/pressure/
  chemical-potential-conditioned generative model used here.
  arXiv:2503.15080

**Conformational pool generation (module 1):**
- ColabFold — M. Mirdita, K. Schütze, Y. Moriwaki, L. Heo, S. Ovchinnikov,
  M. Steinegger, "ColabFold: making protein folding accessible to all,"
  *Nature Methods* **19**, 679–682 (2022). DOI: 10.1038/s41592-022-01488-1
- AlphaFold2 — J. Jumper et al., "Highly accurate protein structure prediction
  with AlphaFold," *Nature* **596**, 583–589 (2021).
  DOI: 10.1038/s41586-021-03819-2
- CALVADOS — G. Tesei, K. Lindorff-Larsen, "Improved predictions of phase
  behaviour of intrinsically disordered proteins by tuning the interaction
  range," *Open Research Europe* **2**, 94 (2022).
  DOI: 10.12688/openreseurope.14967.2
- cg2all (backmapping) — L. Heo, M. Feig, "One bead per residue can describe all-
  atom protein structures," *Structure* **32**, 97–111 (2024).
  DOI: 10.1016/j.str.2023.10.013
