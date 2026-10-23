# IDPAnneal run schema

A **run** is identified by `(system, run_id)` and flows through the modules.
All module outputs live under one tree so each module finds the previous one's
results predictably:

```
runs/<system>/<run_id>/<module>/
```

- `<system>`  : protein name (FASTA header), e.g. `AAQAA3`
- `<run_id>`  : experiment id. `default` if unspecified; a user name
                (`test_calvados2`); or a timestamp via `--run-id auto`
                (`20261023_143022`).
- `<module>`  : one of
    - `conformation_pool/`        (module 1: conformation_pool_generation)
    - `clustering/`               (module 2)
    - `multitemp_aamd/`           (module 3)
    - `learning_thermodynamics/`  (module 4)
    - `generation_and_backmapping/` (module 5)

## Module 1 output contract (what later modules consume)

```
runs/<system>/<run_id>/conformation_pool/
  AF2_rMSA/<depth>/AF2sample.dcd + AF2sample_top.pdb     (per MSA depth, e.g. 8_16/)
  calvados/traj_AA.dcd          + top_AA.pdb
```

(With `STANDARDIZE=1`, both branches share one amber14 all-atom topology.)

## Collision policy

- Output dir absent -> create and run.
- Output dir exists and non-empty -> **stop with a warning** (no overwrite).
- `--force` -> replace ONLY the selected stage's outputs.
- Overwriting a stage whose outputs feed later modules prints a **staleness
  warning** naming the downstream dirs that exist; it does NOT delete them.
