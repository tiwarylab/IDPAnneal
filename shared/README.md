# shared/

Helpers used by more than one module, so no single module owns them.

## MD quick-look: `md_qc.py`

A fast check that a multi-temperature MD ran smoothly before trusting it: Rg
against time, one figure per cluster (rep), one subplot per temperature. A
flat, stationary trace means the cell equilibrated and sampled without a
blow-up; a step or drift flags a cell to inspect. Runs in idp-env, styled to
match the validation figures. Meant to grow -- Rg is the first panel.

```bash
"$MAMBA_BIN" run -p <framework>/learning_thermodynamics/tools/idp-env \
  python shared/md_qc.py runs/<system>/<run_id>/multitemp_aamd --out /tmp/qc
#   --traj traj_joined.nc (default) or traj_train.nc ; one rep_<i>_rg.png per rep
#   each panel: raw Rg + a moving-average overlay (labelled) + the mean line
#   --smooth-ns N  fixed averaging window in ns (so train and joined match; default 2% of length)
#   --no-smooth    raw Rg only
```

## Representative structures: `structures.py` + `render.py`

A two-step pair that turns SPIB states (or a generated ensemble) into
per-state cartoon PNGs. Extraction and rendering run in different
environments, so they are two scripts:

```
structures.py  (idp-env)    pickle / SPIB output ──► aligned per-state PDBs
render.py      (pymol-env)   PDBs                 ──► PNGs
```

`render.py` needs its own PyMOL env (kept out of idp-env so Qt/OpenGL do
not perturb the pipeline envs):

```bash
"$MAMBA_BIN" create -p shared/tools/pymol-env -c conda-forge pymol-open-source -y
```

### structures.py — per-state representative PDBs

Two sources, which answer two different questions:

- **Option A — what the states *are* (reference MD).** The state is a region
  of SPIB latent space; its exemplars are the MD frames assigned to it.
  Temperature changes only populations, not structures.
  - `--from-spib <dt_dir>` reads a screening `dt_<N>/` directly (per-frame
    SPIB labels + the AMINO provenance beside the colvars), so it works
    **while choosing a lag, before `training.pkl` exists**.
  - `--from-pickle training.pkl` uses the promoted reference.
- **Option B — what the model *produced* (generated).** The generated latents
  were matched to real MD frames; B pulls those for the generated frames in
  each state, so it can differ from the raw MD subset if the generator
  over/under-samples part of a state.
  - `--from-pickle idpanneal_<seed>.pkl --prov <backmapped_structures>`.
    Needs `backmap.py --emit-provenance`, which writes
    `backmapped_T<temp>_prov.npz` aligned to the pickle rows.

Grouping follows the source: `--by state` for both; `--by state,temp` **only
for B** (generation is per-temperature, so "state N at temp X" is a real
sub-ensemble — for an MD source the structures do not depend on T and the
tool rejects it).

Selection per group: `--select random --n 20` (default) or `medoid` (the N
most central frames). Fewer than N available keeps all.

Output: one **aligned multi-model** PDB per group — `state_<N>.pdb` (or
`state_<N>_T<temp>.pdb` for B) — medoid-superposed over `--fit-selection`
(default `name CA`) so it opens pre-aligned in PyMOL/VMD/Chimera.
`--split` also writes each frame as its own PDB under `state_<N>/`. A
`structures_manifest.json` records frames available/selected, the medoid
model, and per-model provenance.

### render.py — cartoon PNGs

Draws each group as one cartoon: the medoid frame in colour, the **full
ensemble** pale behind it (every other frame). `--n-pale K` thins the cloud to
K frames, `--no-pale` draws only the medoid, `--pale-ss` gives the pale frames
secondary structure (helices/sheets) instead of a plain tube. Accepts a
multi-model PDB, a `--per-dir` directory of single-frame PDBs, or a DCD (+
topology). `--palette` cycles a colour per input; `--fit-selection` sets the
overlay atoms; `--scale` fixes the view half-width for honest per-state sizing.

### Example — SPIB states at a screening lag

```bash
IDP=<framework>/learning_thermodynamics/tools/idp-env
PYM=shared/tools/pymol-env
RUN=runs/<system>/<run_id>

"$MAMBA_BIN" run -p "$IDP" python shared/structures.py \
  --from-spib "$RUN/learning_thermodynamics/spib/screening_dt/dt_5" \
  --md-root "$RUN/multitemp_aamd" --out /tmp/dt5/pdb
"$MAMBA_BIN" run -p "$PYM" python shared/render.py \
  /tmp/dt5/pdb/state_*.pdb --palette --out /tmp/dt5/png
```

For Option B, first re-run `backmap.py … --emit-provenance`, then
`structures.py --from-pickle idpanneal_<seed>.pkl --prov <backmapped_structures> --by state,temp`.
