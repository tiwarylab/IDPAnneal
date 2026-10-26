# Module 4: learning_thermodynamics

Learns reaction coordinates and metastable-state thermodynamics from the
multi-temperature MD (module 3). Three stages: **AMINO -> SPIB -> TM**.

```
amino/   stage 1 -- AMINO: reduce pairwise-distance order parameters to a small
                    non-redundant informative set (vendored af2rave AMINO)
spib/    stage 2 -- SPIB: learn RCs + metastable states from the AMINO OPs
                    (vendored tiwarylab SPIB); prep builds PCA/KMeans initial
                    labels + config.ini
tm/      stage 3 -- (coming next)
```

Clean boundary: AMINO owns "which order parameters + their values"; SPIB owns
"initial labels + config + training". SPIB reads AMINO's colvars directly.

## Install
```bash
cd ../shared && cp paths.sh.template paths.sh && $EDITOR paths.sh   # if not done
cd ../learning_thermodynamics && ./install.sh      # amino-env (CPU) + spib-env (GPU)
```

## Run
```bash
# stage 1: AMINO
./run_module.sh ../runs/<system>/<system>.yaml                 # -> amino/

# stage 2: SPIB (after AMINO)
spib/run_spib.sh ../runs/<system>/<system>.yaml               # prep + submit GPU SLURM
spib/run_spib.sh ../runs/<system>/<system>.yaml --prep-only   # labels + config.ini only
```

Each stage also has an all-in-one notebook (`amino/amino_pipeline.ipynb`,
`spib/spib_prep.ipynb`) for interactive work with plots.

## Output
```
runs/<system>/<run_id>/learning_thermodynamics/
  amino/   amino_selected_features.pkl, colvar_<i>_<T>.npy, scaling
  spib/    pca_labels/, config.ini, SPIB_*/ (trained RC + refined states)
```

See `amino/` and `spib/` subdir READMEs + `config/{amino,spib}.yaml` for params.
Both AMINO and SPIB are vendored upstream code (from tiwarylab), run as-is.
