# Clustering validation — IN

Reproducibility reference: proves this repo's clustering logic reproduces the
original IN result **exactly** (the same 10 cluster centers).

## Contents
- `validate_IN_clustering.ipynb` — runs the clustering on the IN inputs and
  asserts it reproduces the original 10 center frames.
- `IN_data/` — the IN inputs (AF2 reduced-MSA ensemble + CALVADOS/cg2all ensemble).

## Run
```bash
# needs mdtraj, scikit-learn (>=1.4), numpy  (the clustering env has these)
jupyter notebook validate_IN_clustering.ipynb
# or headless:
jupyter nbconvert --to notebook --execute validate_IN_clustering.ipynb
```

## Expected result
```
features after CV>=0.38 filter: 573
final feature matrix: (1320, 576)
center frames (sorted): [277, 325, 439, 632, 806, 954, 1032, 1060, 1090, 1219]
MATCH: reproduces the original notebook's 10 centers
```
Writes `centers_out/cc_0.pdb` ... `cc_9.pdb` (heavy-atom cluster centers).

## Settings (matched to the original notebook)
- feature atoms: CB (CA for glycine)
- CV threshold: 0.38 (fixed)
- features: [Rg, e2e, asphericity] + CV-filtered CB distances
- KMeans: n_clusters=10, random_state=42, n_init='auto' (sklearn >= 1.4)
- no structural filters

## Note on the production module vs this validation
The production `cluster.py` differs by **intentional** choices, not bugs:
- pins `n_init=10` for version-independent determinism (this validation uses
  `n_init='auto'` to match the original notebook, which ran on sklearn >= 1.4);
- defaults to auto-solving the CV threshold to ~500 features (here fixed at 0.38);
- enables steric-clash / peptide-bond filters by default (off here).
With matching settings, the production module produces these same centers.

**sklearn version matters:** the original `KMeans(random_state=42)` left `n_init`
unset, so its result depends on the sklearn default (10 on <=1.3, 'auto'=1 on
>=1.4). This validation pins `n_init='auto'` to match the run that produced the
reference centers. Reproduce on sklearn >= 1.4.
