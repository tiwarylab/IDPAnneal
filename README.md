# IDPAnneal

A modular framework for IDP conformational ensemble generation, clustering,
multi-temperature MD, and thermodynamic learning. A **run** `(system, run_id)`
flows through the modules; all outputs share one tree (`shared/schema.md`).

## Modules

| # | Module | Input | Output |
|---|--------|-------|--------|
| 1 | `conformation_pool_generation` | FASTA | conformation pool (AF2 + CALVADOS/cg2all) |
| 2 | `clustering` | module 1 pool | cluster centers |
| 3 | `multitemp_aamd` | module 2 centers | multi-T all-atom MD |
| 4 | `learning_thermodynamics` | module 3 MD | learned thermodynamics |
| 5 | `generation_and_backmapping` | module 4 | generated + backmapped structures |

Modules 2-5 are stubs pending code.

## Layout
```
IDPAnneal/
  shared/        paths.sh.template, schema.md   (framework-wide config + contract)
  conformation_pool_generation/   module 1 (installable: install.sh -> tools/)
  clustering/ multitemp_aamd/ learning_thermodynamics/ generation_and_backmapping/
  runs/<system>/<run_id>/<module>/   all per-run outputs
```

## Quick start
```bash
git clone <private-repo-url> IDPAnneal
cd IDPAnneal/shared && cp paths.sh.template paths.sh && $EDITOR paths.sh   # set RUNS, MAMBA_*
cd ../conformation_pool_generation && ./install.sh
# then run (see that module's README)
printf '>AAQAA3\nAAQAAAAQAAAAQAA\n' > AAQAA3.fasta
cp run.template.yaml AAQAA3.yaml
./run_module.sh AAQAA3.yaml all
```

> **Platform:** Linux + NVIDIA GPU only.

## Pre-download inventory (module 1)

| Item | Size | Host | Throttle-prone? |
|---|---|---|---|
| ColabFold `.sif` | ~2.9 GB | ghcr.io/GitHub | **Yes** (pre-seed if slow) |
| AF2 weights | ~5.3 GB | ColabFold server | No |
| CALVADOS conda pkgs | ~100s MB | conda-forge | No |
| cg2all pip pkgs | ~300 MB | pytorch/dgl/pypi | No |
| cg2all checkpoint | 48 MB | Zenodo | No (install.sh curls directly) |

Only the `.sif` is large AND from a throttle-prone host. If your cluster
rate-limits ghcr.io, pull it on a well-connected machine and copy it to
`conformation_pool_generation/tools/colabfold/containers/` before `install.sh`.

## Troubleshooting (module 1)
- `.sif` pull slow/dies -> ghcr throttle; pre-seed (above).
- cg2all `import dgl` errors -> DGL too new; pinned stack in `envs/` avoids it.
- cg2all `torch has no attribute 'compiler'` -> e3nn too new; pinned to 0.5.1.
- cg2all checkpoint 0 bytes -> auto-downloader stalls; install.sh curls it.
- OpenMM `No template found ... terminal capping group` (STANDARDIZE=1) -> needs
  `pdbfixer` (install.sh includes it).
- conda env won't `mv` -> rebuild at new path, never move.
