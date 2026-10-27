# IDPAnneal

IDPAnneal is an end-to-end framework for predicting temperature-dependent,
state-resolved ensembles of intrinsically disordered proteins (IDPs). The
workflow has five stages:

1. **Pool generation** — a suite of physics- and AI-based methods (CALVADOS2,
   HPS-SS, AF2-rMSA) generates a broad pool of candidate structures that,
   regardless of individual physical fidelity, collectively span the rugged IDP
   energy landscape. New methods can be added to the suite.
2. **Clustering** — the structures are clustered into a compact set of
   representative conformations.
3. **Multi-temperature MD** — each representative seeds short all-atom MD
   simulations at several temperatures, broadening access to poorly sampled
   basins and providing the thermodynamic contrast needed to learn
   temperature-dependent state populations.
4. **Learning thermodynamics** — features from these simulations train SPIB,
   which identifies the metastable states and the slow degrees of freedom; the
   generative model (Thermodynamic Maps, TM) is then trained in this
   low-dimensional latent space rather than in high-dimensional coordinates,
   for efficiency.
5. **Generation + backmapping** — the trained TM model generates samples at
   arbitrary temperatures, which are backmapped to fully atomistic structures,
   yielding thermodynamically weighted, state-resolved ensembles at
   out-of-distribution temperatures and enhancing sampling at the training
   temperatures.

The underlying TM model (exponentially tilted Thermodynamic Maps) also supports
pressure and chemical potential, so the framework extends to other environmental
variables; any suitable latent-to-structure reconstruction method can be used
for backmapping.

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

The framework integrates established methods and tools; please cite the relevant
work when using IDPAnneal. Full BibTeX entries are in [`references.bib`](references.bib).

**Conformational pool generation (module 1)**
- AlphaFold2 — Jumper et al., *Nature* (2021) [`jumper2021highly`]
- ColabFold — Mirdita et al., *Nature Methods* (2022) [`mirdita2022colabfold`]
- CALVADOS — Tesei & Lindorff-Larsen, *Open Res. Eur.* (2023) [`tesei2023improved`];
  Tesei et al., *PNAS* (2021) [`tesei2021accurate`]
- cg2all backmapping — Heo & Feig, *Structure* (2024) [`heo2024one`]
- HPS-SS coarse-grained model — Rizuan et al., *JCIM* (2022) [`rizuan2022developing`],
  run with HOOMD-blue — Anderson et al., *Comput. Mater. Sci.* (2020) [`anderson2020hoomd`]

**Multi-temperature all-atom MD (module 3)**
- OpenMM — Eastman et al., *PLoS Comput. Biol.* (2017) [`eastman2017openmm`]
- GROMACS — Páll et al., *J. Chem. Phys.* (2020) [`pall2020heterogeneous`]
- Protein force fields (water-scaled Amber variants for disordered proteins):
  Amber03ws and Amber99SBws — Best et al., *JCTC* (2014) [`best2014balanced`];
  Amber03w-sc and Amber99SBws-STQp — Phan et al., *Nat. Commun.* (2025)
  [`phan2025optimized`];
  Amber99SBws-stq — Tang, Fawzi & Mittal, *JPCB* (2020) [`tang2020refining`];
  a99SB-disp — Robustelli et al., *PNAS* (2018) [`robustelli2018developing`];
  all built on ff99SB, Hornak et al., *Proteins* (2006) [`hornak2006comparison`],
  and the water-scaling approach of Best & Hummer, *JPCB* (2009) [`best2009hummer`]
- Potassium ion parameters — Luo & Roux, *JPCL* (2010) [`luo2010simulation`]
- TIP4P/2005 water — Abascal & Vega, *J. Chem. Phys.* (2005) [`abascal2005general`]

**Learning thermodynamics (module 4)**
- AMINO — Ravindra, Smith & Tiwary, *Mol. Syst. Des. Eng.* (2020) [`ravindra2020automatic`]
- SPIB — Wang & Tiwary, *J. Chem. Phys.* (2021) [`wang2021state`]
- Thermodynamic Maps — Wang, Herron & Tiwary, *PNAS* (2022) [`wang2022from`];
  Herron et al., *PNAS* (2024) [`herron2024inferring`]
- Exponentially tilted Thermodynamic Maps (temperature, pressure, chemical
  potential) — Lee et al., *Nat. Commun.* (2026) [`lee2026predicting`]
- AlphaFold2-RAVE / af2rave (feature and filtering methods) — Vani et al., *JCTC*
  (2023) [`vani2023af2rave`]; Teng et al., *Digital Discovery* (2025) [`teng2025af2rave`]

**Analysis and underlying methods**
- MDTraj — McGibbon et al., *Biophys. J.* (2015) [`mcgibbon2015mdtraj`]
- DSSP secondary structure — Kabsch & Sander, *Biopolymers* (1983) [`kabsch1983dictionary`]
- Denoising diffusion probabilistic models — Ho et al. (2020) [`ho2020denoising`]
