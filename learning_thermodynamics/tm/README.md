# TM (ThermoMaps) — learning_thermodynamics (module 4, stage 3)

Trains a temperature-conditioned diffusion model (expTM) on the SPIB IB-space
representations, so new conformational samples can be generated at any
temperature. AMINO -> SPIB -> **TM (train)**.

**Generation/sampling is module 5** (generation_and_backmapping): it loads this
stage's trained model (`run_metadata.pt`) and generates IB samples, then
backmaps them to structures. This stage ends at the trained model.

**Input:**  `runs/<system>/<run_id>/learning_thermodynamics/spib/`
            (SPIB per-traj IB representations + `tm_manifest.json`)
**Output:** `runs/<system>/<run_id>/learning_thermodynamics/tm/`
            trained model (`models/`) + `outputs/original_training/run_metadata.pt`
            (the module-4 -> module-5 handoff: normalization + scaling + model config)

## Vendored, run as-is
`thermodynamic-maps/` is the upstream thermodynamic-maps(-with_exp_tilting)
package, kept whole and shared with module 5. Only `unet_1d` is retained
(the 2D/mlp architectures were unused and dropped). The training entry is
`runfile/train_tm.py` (renamed from run_tm_v1).

## SPIB-driven loader (improved)
`src/tm/core/loader.py` loads from the SPIB **tm_manifest.json** — the explicit
file -> temperature(-> pressure) contract SPIB writes — via
`NumpyTrajectoryDataset.from_manifest`. Temperature is the active condition;
pressure defaults to 0 (and is honored if the manifest sets it). Missing files
are skipped (strict=false) rather than crashing or being mislabeled by position.
The original positional traj<index> loader is kept for back-compat.

## Install
`../install.sh` builds `spib-tm-env` (torch + CUDA + einops), shared by SPIB and TM.

## Run (training)
```bash
./run_tm.sh ../../runs/<system>/<system>.yaml        # [--run-id ID]
# or GPU batch:
sbatch tm.sl ../../runs/<system>/<system>.yaml
```
Reads the SPIB output for that (system, run_id), trains, writes model +
run_metadata.pt.

## Config (`../config/tm.yaml`) -- examples
file_prefix/suffix (SPIB representation naming), scaled_temperature_min/max,
perturb_scale, strict; epochs, train_batch_size, learning_rate, model_dim,
num_resolutions, diffusion_timesteps, seed.
