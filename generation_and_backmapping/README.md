# Module 5: generation_and_backmapping

Generates new conformational ensembles at any temperature from the trained
ThermoMaps model (module 4), and backmaps the generated SPIB-latent samples to
real structures via nearest-neighbour matching against the training MD.

```
sequence -> ... -> SPIB RC + states -> TM model  (modules 1-4)
                                         |
                       sample_tm  ->  generated IB points (per temperature)
                                         |
                       backmap    ->  nearest training-MD frame  ->  idpanneal_<seed>.pkl
```

## Pieces
- `build_reference.py` -- builds `training.pkl` (FORMAT 1: `Dict[temp][idx][prop]`)
  by combining module-3 MD observables (rg, e2e, asph, per-residue 8-state dssp)
  with SPIB latents + labels, frame-aligned, plus per-frame provenance
  (`_traj`/`_top`/`_frame`) so matched frames can be pulled back as structures.
- `sample_tm.py` -- vendored TM generator (uses the shared thermodynamic-maps
  package from module 4). Loads `run_metadata.pt` + a seed's checkpoint, samples
  `num_samples` IB points per temperature -> `T=<T>_P=<P>/*.npz`.
- `backmap.py` -- latent-NN backmapping. Standardizes generated + reference
  latents with the same training-MD scaler, matches each generated point to the
  nearest reference frame within `backmap_max_distance`, and writes
  `idpanneal_<seed>.pkl` (FORMAT 2: `Dict[temp][prop]`) with rg/e2e/asph/dssp/
  spib1/spib2/spib_label + `eps` (acceptance distance). `--emit-structures`
  also writes the matched frames as a DCD+PDB per temperature.

## Formats
- FORMAT 1 (training.pkl, validation.pkl): `Dict[temp][idx][prop]`, idx = center 0-9
- FORMAT 2 (idpanneal_<seed>.pkl): `Dict[temp][prop]`, after backmapping
Properties (same names both): rg, e2e, asph, dssp (frames x residues, raw
8-state codes H/B/E/G/I/T/S/space), spib1, spib2, spib_label; idpanneal adds eps.
Helix/strand/coil fractions are derived from the raw dssp codes in analysis.

## Run
```bash
./run_generation.sh ../runs/<system>/<system>.yaml                 # full pipeline
./run_generation.sh ../runs/<system>/<system>.yaml --emit-structures
./run_generation.sh ../runs/<system>/<system>.yaml --skip-reference  # reuse training.pkl
# GPU batch:
sbatch generation.sl ../runs/<system>/<system>.yaml
```

## Config (`config/generation.yaml`) -- examples
- md_layout (framework | legacy), protein_selection, keep_frames
- seeds (same as trained TM seeds), num_samples (100000), sample_batch_size
- sample_temperatures (default = the 6 MD training temps; user can add more, e.g.
  280..460), sample_pressures ([0])
- backmap_max_distance (latent-space cutoff), emit_structures

## Env
Single `idp-env` (torch + mdtraj + einops + scipy + sklearn), built by module 4's
`install.sh`. Sampling uses the torch side; reference build + backmap use mdtraj/scipy.
