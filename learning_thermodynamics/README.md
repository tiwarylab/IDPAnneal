# Module 4: learning_thermodynamics

Three stages: **AMINO** -> SPIB -> TM. This is the **AMINO** stage.

AMINO reduces the (large) set of pairwise-distance order parameters from the
multi-temperature MD to a small, non-redundant informative set, and prepares the
SPIB inputs.

**Input:**  `runs/<system>/<run_id>/multitemp_aamd/rep_<i>/T_<temp>/traj*.nc`
            (module-3 protein-subset trajectories; temperatures discovered from T_<temp>/)
**Output:** `runs/<system>/<run_id>/learning_thermodynamics/amino/`
            COLVAR .dat per (center,temp), selected-feature dicts, AMINO order
            parameters, and `spib_inputs/` (scaled colvar .npy + feature dict) for SPIB.

## AMINO is vendored (no af2rave install)
`amino/af2amino/` contains the real af2rave AMINO source (amino.py + wrapper.py +
colvar.py from tiwarylab/af2rave), made standalone (numpy + tqdm + mdtraj only).

## Install (one time)
```bash
cd ../shared && cp paths.sh.template paths.sh && $EDITOR paths.sh   # if not done
cd ../learning_thermodynamics && ./install.sh     # builds tools/amino-env (CPU)
```

## Run
```bash
./run_module.sh ../runs/<system>/<system>.yaml      # [--run-id ID]
```
Reads module-3 MD trajectories for that (system, run_id); writes to
`.../learning_thermodynamics/amino/`. An all-in-one notebook
(`amino/amino_pipeline.ipynb`) does every step interactively with plots.

## Config (`config/amino.yaml`) -- all examples, nothing hardcoded
- `atom_type`: CA (default) | CB
- `cv_mode`: threshold (fixed `cv_threshold`) | target (auto to ~`cv_target`)
- `keep_ns`: 200 ns cap per trajectory
- `cv_frames_per_traj`: CV-filter pass strides each traj to ~this many frames
  (AMINO itself uses ALL frames of the CV-selected features)
- `amino_n`: 100 (max order parameters AMINO considers; user-tunable)
- `ignore_correlated_feats`: false; `corr_threshold`: 0.9

## Notes
- Temperatures are discovered from the `T_<temp>/` dirs, not configured.
- Two striding regimes by design: cheap CV filter on ~1000 frames/traj; AMINO on
  all frames.
- The `.nc` cadence is 0.05 ns/frame (20 frames/ns), so `keep_ns=200` -> 4000 frames.
- SPIB and TM are the next stages (added later), consuming `spib_inputs/`.
