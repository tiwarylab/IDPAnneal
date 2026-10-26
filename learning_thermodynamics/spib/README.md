# SPIB — learning_thermodynamics (module 4, stage 2)

State Predictive Information Bottleneck: learns reaction coordinates + metastable
states from the AMINO order parameters. AMINO -> **SPIB** -> TM.

**Input:**  `runs/<system>/<run_id>/learning_thermodynamics/amino/colvar_<i>_<T>.npy`
            (AMINO's selected-OP time series)
**Output:** `runs/<system>/<run_id>/learning_thermodynamics/spib/`
            `pca_labels/` (initial state labels), `config.ini` (auto-generated),
            `SPIB_*/` (trained RC, refined state labels, trajectory results)

## SPIB is vendored (run as-is)
`spib_src/` is the upstream tiwarylab/State-Predictive-Information-Bottleneck repo
(SPIB.py + SPIB_training.py + test_model_advanced.py), run verbatim via config.ini.

## Prep lives here (not in AMINO)
`prep_spib.py` reads AMINO's colvars, builds SPIB's initial state labels with
PCA + KMeans, and auto-generates `config.ini` (data + label path lists from the
discovered temps/centers -- not hardcoded). The AMINO stage stops at producing
the selected-OP colvars; everything SPIB-specific is in this stage.

## Install
`../install.sh` builds both envs: `amino-env` (CPU, prep) and `spib-env`
(GPU, torch+CUDA, training).

## Run
```bash
./run_spib.sh ../../runs/<system>/<system>.yaml           # prep + submit GPU SLURM
./run_spib.sh ../../runs/<system>/<system>.yaml --prep-only   # just labels + config.ini
```
Or interactively: `spib_prep.ipynb` (PCA/KMeans labels + plots), then submit `spib.sl`.

## Config (`../config/spib.yaml`) -- examples
- `amino_colvar_dir`, `out_dir` (set by run_spib.sh from the run file)
- `temps`: subset to include (omit = all found)
- `pca_n_comp` (50), `num_init_labels` (100), `random_seed` (42)
- `spib:` block -- SPIB hyperparameters (dt, d, encoder_type, neuron nums,
  batch_size, beta, learning_rate, refinements, ...) overriding config.ini.template

## Notes
- No redundant colvar copy: SPIB reads AMINO's colvars directly (config.ini points at them).
- SPIB needs a GPU (spib-env). Prep (PCA/KMeans) is CPU.
- TM is the next stage, consuming SPIB's output.
