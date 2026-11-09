# validation

Compares a generated ensemble against molecular dynamics. Not a pipeline
stage: it reads the outputs of module 5 and produces the scientific
validation.

Three ensembles are compared, all in the same reaction-coordinate space:

| Ensemble | File | Source |
|----------|------|--------|
| Training MD | `training.pkl` | the MD the model was trained on |
| Validation MD | `validation.pkl` | an independent, longer MD |
| Generated | `idpanneal_<seed>.pkl` | generated and backmapped (module 5) |

The validation MD is projected through the reaction coordinate trained on
the training MD, so all three share one coordinate system and one set of
state definitions and can be compared directly.

Every figure works without `validation.pkl`, falling back to the training
MD as the reference, so a system can be looked at before its longer MD has
finished.

## Building the reference pickles

`training.pkl` and the generated ensembles come from module 5.
`validation.pkl` is the same reference builder in projection mode, pointed
at the longer MD:

```bash
generation_and_backmapping/build_reference.py <run-file> --validation \
  --md-root <validation-MD> --out <...>/validation.pkl
```

In this mode the observables are computed from the validation
trajectories, while the reaction-coordinate values and state labels come
from applying the trained model to them.

When a lag or beta scan has left several SPIB runs in one directory, set
`spib_prefix` in `generation.yaml` to the one the model was trained on --
otherwise the reference can be built in a different latent space than the
model lives in, and backmapping accepts nothing.

## Layout

```
helpers.py     loading and summarising, shared by every figure
style.py       colours, colormaps and type scale
figures/       one module per figure family -- see figures/README.md
notebooks/     a worked example over a real run
legacy/        the notebooks these modules replaced (untracked)
```

## helpers.py

| | |
|---|---|
| `load_pkl` | read one pickle |
| `load_run_dir` | the three ensembles from a module-5 output directory |
| `pool_format1`, `get_property` | a property at one temperature, from either pickle format |
| `common_temps`, `all_states` | what the ensembles have in common |
| `populations_by_temp`, `seed_populations` | state populations against a fixed state list, and their spread over seeds |
| `dssp_to_fractions`, `ss_fractions_per_frame` | secondary-structure indicators from raw DSSP codes, and their per-frame chain averages |
| `state_populations`, `spib_labels_unique`, `block_stats` | single-array utilities |

Two formats are in play: `training.pkl` and `validation.pkl` are
`Dict[temp][center][property]`, the generated ones are
`Dict[temp][property]`. `get_property` hides the difference; everything
else is written against it.

The state label in the pickles is a 1-D array of state ids.
`spib_labels_unique` is for SPIB's own one-hot `labels0.npy` files, not
for these.
