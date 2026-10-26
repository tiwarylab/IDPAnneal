# validation  (analysis, not a pipeline module)

Compares three ensembles to check whether IDPAnneal (and the training MD it is
built on) reproduces an independent, longer validation MD:

    training.pkl         training MD, SPIB-native            (format 1)
    validation.pkl       longer independent MD, SPIB-projected (format 1)
    idpanneal_<seed>.pkl generated + backmapped              (format 2)

All three live in the SAME SPIB latent space, because validation.pkl is projected
through the SPIB model trained on the training MD (not a new SPIB). That is the
key to making the comparison valid.

## Building the pickles
- training.pkl, idpanneal_<seed>.pkl: produced by module 5
  (generation_and_backmapping: build_reference.py, backmap.py).
- validation.pkl: build_reference.py with --project-spib, pointed at the longer
  validation MD. It computes MD observables (rg/e2e/asph/dssp) from the
  validation trajectories, and gets spib1/spib2/spib_label by projecting the
  validation MD through the TRAINED SPIB (AMINO OPs -> training scaling ->
  trained encoder -> trained decoder MLP -> argmax label). Example:

      python generation_and_backmapping/build_reference.py \
        --config <generation.yaml> --project-spib \
        --spib-dir <training spib_out> --md-root <validation MD root> \
        --out <...>/validation.pkl

## Notebooks (faithful ports, deduplicated)
- compare_rg.ipynb          -- Rg vs temperature + Rg distributions, all three ensembles
- compare_dssp.ipynb        -- helix/beta/coil fractions vs T (from raw dssp codes),
                               plus per-residue helix/beta propensity
- compare_fes_states.ipynb  -- FES in SPIB space (-log H contours) + per-temperature
                               state populations (table + lines)

## helpers.py
Shared: dssp_to_fractions, spib_labels_unique (your exact functions), pickle
loaders (format 1 / format 2), per-frame SS fractions, block-averaged SEM,
state populations. Secondary-structure fractions are derived here from the raw
8-state dssp codes stored in the pickles.
