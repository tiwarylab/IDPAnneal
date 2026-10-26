# Module 4: learning_thermodynamics

Learns reaction coordinates and temperature-dependent thermodynamics from the
multi-temperature MD (module 3), and trains a generative model over them.
Three stages: **AMINO -> SPIB -> TM (train)**.

```
amino/   stage 1 -- AMINO: reduce pairwise-distance order parameters to a small
                    informative set (vendored af2rave AMINO)
spib/    stage 2 -- SPIB: learn RCs + metastable states; prep writes PCA/KMeans
                    labels, config.ini, and tm_manifest.json (vendored tiwarylab SPIB)
tm/      stage 3 -- TM (train): temperature-conditioned diffusion model over the
                    SPIB IB space (vendored thermodynamic-maps). TRAINING ONLY.
```

Generation/sampling (loading TM's model to produce new samples) + backmapping to
structures is **module 5** (generation_and_backmapping). The TM stage here ends
at the trained model; `run_metadata.pt` is the module-4 -> module-5 contract.

Clean chaining: SPIB reads AMINO's colvars directly; TM reads SPIB's
representations via the explicit `tm_manifest.json`. Each stage's output is the
next stage's input, by an explicit contract rather than re-derivation.

## Install
```bash
cd ../shared && cp paths.sh.template paths.sh && $EDITOR paths.sh   # if not done
cd ../learning_thermodynamics && ./install.sh      # amino-env (CPU) + spib-tm-env (GPU)
```

## Run
```bash
./run_module.sh    ../runs/<system>/<system>.yaml              # stage 1: AMINO
spib/run_spib.sh   ../runs/<system>/<system>.yaml              # stage 2: SPIB (prep + train)
tm/run_tm.sh       ../runs/<system>/<system>.yaml              # stage 3: TM train
```

## Output
```
runs/<system>/<run_id>/learning_thermodynamics/
  amino/   selected OPs + colvar_<i>_<T>.npy + scaling
  spib/    pca_labels/, config.ini, tm_manifest.json, SPIB_*/ (RC + states)
  tm/      models/ + outputs/original_training/run_metadata.pt  (-> module 5)
```

See each subdir README + `config/{amino,spib,tm}.yaml`. AMINO, SPIB, and
thermodynamic-maps are vendored upstream code (tiwarylab), run as-is.
