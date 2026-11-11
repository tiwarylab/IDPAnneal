# ThermoMaps — learning thermodynamics, stage 3

ThermoMaps (TM) trains a temperature-conditioned diffusion model over the SPIB
reaction-coordinate space. Once trained, the model can generate new samples at
any temperature, including temperatures not simulated directly. This stage
trains the model; generation and backmapping are module 5.

## Inputs and outputs

```
Input:  runs/<system>/<run_id>/learning_thermodynamics/spib/
          (per-trajectory representations + tm_manifest.json)
Output: runs/<system>/<run_id>/learning_thermodynamics/tm/
          models/                          trained checkpoints
          outputs/training/run_metadata.pt  normalization, temperature scaling,
                                            and model configuration
```

`run_metadata.pt` is the interface to module 5: it holds everything needed to
reconstruct the model and map generated samples back to physical units.

## Running

```bash
tm/run_tm.sh <system-file> --run-id ID --seed 42 --submit
```

Training runs on GPU (a batch script, `tm.sl`, is provided). The model reads each
trajectory's temperature from `tm_manifest.json` rather than from file order, and
takes its SPIB `file_prefix` from `promoted.json` (written by `promote_spib.sh`)
rather than from `tm.yaml`, so the prefix always matches the promoted model.
`--spib-prefix` may be given as a cross-check and errors if it disagrees with
`promoted.json`. Promote a SPIB model before running this stage.

## Configuration

The run's `config/tm.yaml`. The main keys are the number of training `epochs`, the
model capacity (`model_dim`, `num_resolutions`), and the temperature-conditioning
range (`scaled_temperature_min`/`max`). Checkpoints are saved periodically
(`checkpoint_interval`) in addition to a rolling latest checkpoint.

By default the loader requires every trajectory listed in the manifest to be
present (`strict: true`), so a training run uses the complete dataset; set
`strict: false` to train on whatever is present and skip missing files with a
warning. See `CONFIG.md` for the full list.
