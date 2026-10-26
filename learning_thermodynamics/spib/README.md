# SPIB — learning thermodynamics, stage 2

State Predictive Information Bottleneck (SPIB) learns a low-dimensional reaction
coordinate and a set of metastable states from the AMINO order parameters.

## Inputs and outputs

```
Input:  runs/<system>/<run_id>/learning_thermodynamics/amino/
Output: runs/<system>/<run_id>/learning_thermodynamics/spib/
          pca_labels/       initial state labels (PCA + k-means)
          config.ini        the SPIB run configuration
          tm_manifest.json  trajectory -> temperature mapping (for ThermoMaps)
          SPIB/             trained model: reaction coordinate, refined state
                            labels, per-trajectory representations
```

## Running

```bash
./run_spib.sh <run-file>               # prepare inputs, then train on GPU
./run_spib.sh <run-file> --prep-only   # prepare inputs only (CPU)
```

Preparation (building the initial state labels and the run configuration from
AMINO's output) runs on CPU; SPIB training runs on GPU via the provided batch
script. An interactive notebook, `spib_prep.ipynb`, reproduces the preparation
with plots.

After training, `analyze_spib.py` produces the standard diagnostics: the
reaction-coordinate space coloured by state, the free-energy surface, the number
of occupied states, and the per-temperature free energy.

## Configuration

`../config/spib.yaml`. The main keys are the lag time (`dt`), the
reaction-coordinate dimension (`d`), and the information-bottleneck strength
(`beta`, which controls how many metastable states are resolved). The number of
initial states (`num_init_labels`) is refined downward during training. See
`CONFIG.md` for the full list.

## Outputs for the next stage

ThermoMaps reads the per-trajectory representations in `SPIB/` together with
`tm_manifest.json`, which records each trajectory's temperature. This manifest is
the explicit contract between SPIB and ThermoMaps.
