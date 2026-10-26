# validation

Analysis notebooks that compare a generated ensemble against molecular dynamics.
This is not a pipeline stage; it reads the outputs of module 5 and produces the
scientific validation.

Three ensembles are compared, all expressed in the same reaction-coordinate
space:

| Ensemble | File | Source |
|----------|------|--------|
| Training MD | `training.pkl` | the MD the model was trained on |
| Validation MD | `validation.pkl` | an independent, longer MD |
| Generated | `idpanneal_<seed>.pkl` | generated and backmapped (module 5) |

The validation MD is projected through the reaction coordinate that was trained
on the training MD, so all three ensembles share the same coordinate system and
state definitions and can be compared directly.

## Building the reference pickles

`training.pkl` and the generated ensembles are produced by module 5.
`validation.pkl` is produced by the same reference builder in projection mode,
pointed at the longer MD:

```bash
generation_and_backmapping/build_reference.py <run-file> --project-spib \
  --md-root <validation-MD> --out <...>/validation.pkl
```

In this mode the MD observables are computed from the validation trajectories,
while the reaction-coordinate values and state labels come from applying the
trained model to the validation MD.

## Notebooks

| Notebook | Compares |
|----------|----------|
| `compare_rg.ipynb` | Radius of gyration versus temperature, and its distribution. |
| `compare_dssp.ipynb` | Helix, strand, and coil fractions versus temperature. |
| `compare_fes_states.ipynb` | Free-energy surface in reaction-coordinate space and metastable-state populations. |

Each notebook takes the paths to the three pickles at the top and reads shared
functions from `helpers.py`. Secondary-structure fractions are computed in the
notebooks from the raw eight-state codes stored in the pickles.
