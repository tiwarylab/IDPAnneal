# Module 5 — generation and backmapping

Generates new conformational ensembles from the trained ThermoMaps model
(module 4) at any temperature, and maps each generated sample back to a real
all-atom structure.

Backmapping is done by nearest-neighbour matching in the reaction-coordinate
space: each generated point is matched to the closest frame of the MD reference
(within a distance cutoff), and that frame's structure and properties are
adopted. The result is an ensemble of real structures whose distribution follows
the generated model at the requested temperature.

## Pipeline

```
trained TM model
  |
  v  sample_tm        generated reaction-coordinate samples per temperature
  |
  v  backmap          nearest MD-reference frame per sample
  |
  v  idpanneal_<seed>.pkl   generated ensemble (properties per temperature)
```

A reference of the MD is built once and reused:

```
build_reference  ->  training.pkl   (MD observables + reaction-coordinate values)
```

## Components

| Script | Role |
|--------|------|
| `build_reference.py` | Build the MD reference (`training.pkl`): per-frame radius of gyration, end-to-end distance, asphericity, secondary structure, and reaction-coordinate values, with provenance so matched frames can be recovered as structures. |
| `sample_tm.py` | Generate reaction-coordinate samples from a trained model at the requested temperatures. |
| `backmap.py` | Match generated samples to the nearest reference frame and write the generated ensemble. |
| `run_reference.sh` | Build the MD reference: `training.pkl`, or `validation.pkl` with `--validation`. CPU. |
| `run_generation.sh` | Sample the trained model for each seed (`samples_seed<seed>/`). GPU. |
| `run_backmap.sh` | Match each seed's samples to the reference and write `idpanneal_<seed>.pkl`. CPU. |

## Running

The module is three explicit stages (the reference is built once and reused;
sampling is GPU, reference and backmap are CPU):

```bash
# 1. reference (training.pkl), once per run
./run_reference.sh <system-file> --run-id R                 # [--submit] for a CPU batch job
./run_reference.sh <system-file> --run-id R --validation    # validation.pkl (reads traj_joined.nc)

# 2. sample the trained model(s) on GPU
./run_generation.sh <system-file> --run-id R --seeds "0 42 123" --submit

# 3. backmap each seed's samples to idpanneal_<seed>.pkl (CPU)
./run_backmap.sh <system-file> --run-id R --seeds "0 42 123"   # [--emit-structures]
```

`--validation` projects held-out MD through the trained SPIB so `validation.pkl` shares
the latent space of `training.pkl`. It recomputes whichever features the model trained on
(amino, pairwise, or writhe), auto-detected from the feature backend's manifest; add
`--cuda` to compute writhe on GPU.

`--seeds` overrides the config `seeds:` list and takes a space- or
comma-separated set. Each seed reads its own `tm_seed<N>/` model, and
`sample_tm.py` seeds its sampler from that model's metadata, so the training and
sampling seeds stay locked together. The module uses the `idp-env` environment
from module 4. Keeping the three stages separate lets the seeds sample in
parallel GPU jobs while the reference build and backmapping stay off the GPU.

## Output format

The MD reference pickles (`training.pkl`, and `validation.pkl` if built) are
nested by temperature and trajectory index:

```
data[temperature][index][property]
```

The generated ensembles (`idpanneal_<seed>.pkl`) are nested by temperature:

```
data[temperature][property]
```

Both carry the same properties: radius of gyration (`rg`), end-to-end distance
(`e2e`), asphericity (`asph`), per-residue secondary structure (`dssp`, raw
eight-state codes), the two reaction-coordinate values (`spib1`, `spib2`), and
the state label (`spib_label`). The generated ensembles additionally carry
`eps`, the backmapping distance for each accepted sample.

## Configuration

The run's `config/generation.yaml`. The main keys are the temperatures to generate at
(`sample_temperatures`), the number of samples (`num_samples`), and the
backmapping acceptance cutoff (`backmap_max_distance`). See `CONFIG.md` for the
full list.
