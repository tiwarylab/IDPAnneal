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
| `run_generation.sh` | Orchestrator: build the reference, then sample and backmap for each model seed. |

## Running

```bash
./run_generation.sh <run-file>                    # full pipeline
./run_generation.sh <run-file> --emit-structures  # also write matched frames as trajectories
./run_generation.sh <run-file> --skip-reference   # reuse an existing reference
./run_generation.sh <run-file> --submit           # run as a batch job (GPU)
```

Sampling runs on GPU; the reference build and backmapping run on CPU. The module
uses the `idp-env` environment from module 4. Without `--submit` everything runs
inline, which on a login node means sampling falls back to CPU and takes several
hours per temperature.

### Running seeds in parallel

`seeds:` in the config lists every trained TM seed to sample, and the stages run
in sequence within one job. To spread them across jobs instead, build the shared
reference once, then submit each seed separately:

```bash
./run_generation.sh <run-file> --run-id R --reference-only
./run_generation.sh <run-file> --run-id R --seeds 0   --skip-reference --submit
./run_generation.sh <run-file> --run-id R --seeds 42  --skip-reference --submit
./run_generation.sh <run-file> --run-id R --seeds 123 --skip-reference --submit
```

`--seeds` overrides the config list and takes a space- or comma-separated set,
so seeds can also be grouped. Each seed reads its own `tm_seed<N>/` model, and
`sample_tm.py` seeds its sampler from that model's metadata, so the training and
sampling seeds stay locked together.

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

`config/generation.yaml`. The main keys are the temperatures to generate at
(`sample_temperatures`), the number of samples (`num_samples`), and the
backmapping acceptance cutoff (`backmap_max_distance`). See `CONFIG.md` for the
full list.
