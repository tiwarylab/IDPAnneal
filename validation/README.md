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

The paired panels (Rg against temperature, the FES grid, the parity plots)
compare the generated ensemble to the MD at each MD temperature, so the
generated `sample_temperatures` (module 5) should include the MD temperatures. A
generated temperature the MD never ran is shown on its own as interpolated /
out-of-distribution (the open markers in `figure_rg_interp`); an MD temperature
the generated ensemble does not cover is left out of the paired comparison.

## Building the reference pickles

`training.pkl` and the generated ensembles come from module 5.
`validation.pkl` is the same reference builder in projection mode, over the
run's longer MD (`traj_joined.nc`):

```bash
generation_and_backmapping/run_reference.sh <system.yaml> --run-id ID --validation
```

In this mode the observables are computed from the validation trajectories,
while the reaction-coordinate values and state labels come from applying the
trained model to them. It reads its scaler from `training.pkl`, so build the
training reference first.

By default `validation.pkl` covers the whole `traj_joined.nc`, which overlaps
the training window. To build it from only the frames that training did not
use, add `--hold-out-training`:

```bash
generation_and_backmapping/run_reference.sh <system.yaml> --run-id ID --validation --hold-out-training
```

Per cell it skips the first `len(traj_train.nc)` frames of `traj_joined.nc`
(the training window), so `validation.pkl` shares no frames with
`training.pkl`. (`skip_frames` in the config does the same thing with an
explicit frame count.)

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
validation_figs.py  render every figure family for one run, headless (no notebook)
legacy/        the notebooks these modules replaced (untracked)
```

## Headless rendering

`validation_figs.py` runs the figure families over one run without a notebook,
writing PNGs to `<gen-dir>/validation_figs/`. Each family is guarded on its own,
and the MD/generated temperature overlap is reported so a thin paired comparison
is obvious:

```bash
"$MAMBA_BIN" run -p learning_thermodynamics/tools/idp-env \
  python validation/validation_figs.py \
    --gen-dir <run>/generation_and_backmapping --label NAME \
    --seeds 0,42,123 --first-resid 1 [--resid-range LO-HI]
```

`--seeds` lists the seeds present as `idpanneal_<seed>.pkl`; `--first-resid` /
`--resid-range` are residue NUMBERS, as in the figure modules.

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
