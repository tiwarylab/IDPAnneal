"""
run_amino.py  --  module 4 (learning_thermodynamics) AMINO stage.

Pipeline (matches the IN notebook, driven by config/amino.yaml):
  1. discover MD trajectories from module 3 (runs/<sys>/<rid>/multitemp_aamd/
     rep_<i>/T_<temp>/traj*.nc), temperatures discovered from the T_<temp> dirs.
  2. CA (or CB) pairwise distance features.
  3. CV filter: pooled over all (center,temp), using a STRIDED subset
     (~cv_frames_per_traj per trajectory) so the CV pass is cheap; two modes:
       cv_mode=threshold  -> keep CV >= cv_threshold (fixed)
       cv_mode=target     -> auto-solve threshold to ~cv_target (short sys keep all)
  4. write COLVAR .dat files (scaled 0..1) per (center,temp) over ALL frames.
  5. AMINO (vendored) on those COLVAR files -> selected order parameters.
  6. optional correlation pruning (ignore_correlated_feats).
  7. SPIB prep: write scaled colvar .npy per (center,temp) + feature dicts.

Outputs -> runs/<sys>/<rid>/learning_thermodynamics/amino/
"""

import os
import sys
import glob
import pickle
import argparse
from itertools import combinations
import numpy as np
import mdtraj as md

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from amino import AMINO
from amino.colvar import Colvar


# --------------------------------------------------------------------------- #
# trajectory discovery + loading (module-3 layout)
# --------------------------------------------------------------------------- #
def discover(mt_dir, traj_glob, temp_glob="T_*"):
    """Return {temp: {rep_index: (rep_dir, [traj files])}} discovered from
    rep_<i>/<temp_glob>/<traj_glob>. Temperatures parsed from the temp dir name
    (last underscore-separated integer). temp_glob is 'T_*' (new module 3) or
    'openmm_*' (older layout)."""
    out = {}
    for rep in sorted(glob.glob(os.path.join(mt_dir, "rep_*"))):
        i = int(os.path.basename(rep).split("_")[1])
        for td in sorted(glob.glob(os.path.join(rep, temp_glob))):
            try:
                T = int(os.path.basename(td).split("_")[-1])
            except ValueError:
                continue
            trajs = sorted(glob.glob(os.path.join(td, traj_glob)))
            if not trajs:
                # raw segments only as a legacy fallback: after an extension they
                # hold more than the training window, so warn loudly
                trajs = sorted(glob.glob(os.path.join(td, "traj[1-9]*.nc")))
                if trajs:
                    print(f"[discover] WARNING {td}: no {traj_glob}, using raw "
                          f"segments -- run join_trajectories.sh --train")
            if trajs:
                out.setdefault(T, {})[i] = (rep, trajs)
    return out


def protein_subset_top(rep_dir, topology, selection="not water"):
    """Load the per-rep topology and return the subset mdtraj Topology matching
    the trajectory's atoms. selection is the mdtraj selection the .nc was written
    with ('not water' for new module 3; the old layout .nc may be protein-only)."""
    full = md.load(os.path.join(rep_dir, topology))
    sel = full.topology.select(selection)
    return full.atom_slice(sel)


def load_traj(rep_dir, trajs, topology, keep_frames, stride, selection='not water'):
    top = protein_subset_top(rep_dir, topology, selection)
    t = md.load(trajs, top=top.topology)
    if t.unitcell_vectors is not None:
        t = t.make_molecules_whole()
    ca = t.topology.select("name CA")
    t = t.superpose(t, 0, atom_indices=ca)
    if keep_frames is not None:
        t = t[:keep_frames]
    if stride and stride > 1:
        t = t[::stride]
    return t


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
def repr_atoms(top, atom_type):
    if atom_type == "CA":
        return top.select("name CA")
    # CB, CA for glycine
    ati = []
    for i, res in enumerate(top.residues):
        if str(res)[:3] == "GLY":
            ati.append(top.select(f"name CA and resid {i}")[0])
        else:
            ati.append(top.select(f"name CB and resid {i}")[0])
    return np.array(ati)


def dist_features(traj, atom_type, pairs=None):
    if pairs is None:
        at = repr_atoms(traj.topology, atom_type)
        pairs = np.array(list(combinations(at, 2)))
    return md.compute_distances(traj, atom_pairs=pairs), pairs


# --------------------------------------------------------------------------- #
# CV selection
# --------------------------------------------------------------------------- #
def cv_select(cat, mode, cv_threshold, cv_target):
    mean = cat.mean(0); std = cat.std(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(mean != 0, std / mean, np.nan)
    navail = int(np.sum(~np.isnan(cv)))
    if mode == "threshold":
        if cv_threshold is None:
            raise SystemExit("ERROR: cv_mode=threshold needs cv_threshold set in the "
                             "config (inspect the CV histogram in the picking notebook "
                             "first, or use cv_mode=target).")
        keep = np.where((~np.isnan(cv)) & (cv >= cv_threshold))[0]
        print(f"[cv] mode=threshold cv>={cv_threshold}: keeps {len(keep)}/{navail}")
        return keep, float(cv_threshold), cv
    if navail <= cv_target:
        keep = np.where(~np.isnan(cv))[0]
        print(f"[cv] mode=target: available ({navail}) <= target; keep all {len(keep)}")
        return keep, 0.0, cv
    order = np.argsort(cv)[::-1]
    keep = np.sort(order[:cv_target])
    thr = float(cv[order[cv_target - 1]])
    print(f"[cv] mode=target {cv_target}: thr={thr:.3f} keeps {len(keep)}/{navail}")
    return keep, thr, cv


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def run_plain_pairwise(reduce_mode, reps, temps, byT, get_traj, atom_type, out_dir, cfg):
    """Plain pairwise producer (no AMINO): reduce=none -> all CA/CB distances, min-maxed;
    reduce=pca -> PCA(n_pca) of them. Writes colvar_<i>_<T>.npy + transform (for module-5
    projection); no labels (SPIB prep does PCA+KMeans)."""
    import json as _json
    feats, order, pairs = [], [], None
    for i in reps:
        for T in temps:
            if i not in byT[T]:
                continue
            d, pairs = dist_features(get_traj(i, T), atom_type, pairs)
            feats.append(d.astype(np.float64)); order.append((i, T))
    pooled = np.concatenate(feats)
    manifest = {"features": f"pairwise_{reduce_mode}", "reduce": reduce_mode,
                "atom_type": atom_type, "n_pairs": int(pooled.shape[1]),
                "pairs": pairs.tolist()}
    if reduce_mode == "pca":
        from sklearn.decomposition import PCA
        k = min(int(cfg.get("n_pca", 150)), pooled.shape[1])
        pca = PCA(n_components=k, svd_solver="covariance_eigh").fit(pooled)
        proj = pca.transform(pooled)
        pmin = proj.min(0); prng = proj.max(0) - pmin; prng[prng == 0] = 1.0
        np.save(f"{out_dir}/pca_mean.npy", pca.mean_.astype(np.float32))
        np.save(f"{out_dir}/pca_components.npy", pca.components_.astype(np.float32))
        np.save(f"{out_dir}/pca_min.npy", pmin.astype(np.float32))
        np.save(f"{out_dir}/pca_range.npy", prng.astype(np.float32))
        scaled = ((proj - pmin) / prng).astype(np.float32)
        manifest["n_pca"] = int(k)
    elif reduce_mode == "none":
        fmin = pooled.min(0); frng = pooled.max(0) - fmin; frng[frng == 0] = 1.0
        np.save(f"{out_dir}/feat_min.npy", fmin.astype(np.float32))
        np.save(f"{out_dir}/feat_range.npy", frng.astype(np.float32))
        scaled = ((pooled - fmin) / frng).astype(np.float32)
    else:
        raise SystemExit(f"ERROR: reduce must be amino|pca|none, got {reduce_mode!r}")
    offs = np.cumsum([0] + [f.shape[0] for f in feats])
    for j, (i, T) in enumerate(order):
        np.save(f"{out_dir}/colvar_{i}_{T}.npy", scaled[offs[j]:offs[j + 1]])
    _json.dump(manifest, open(f"{out_dir}/feature_manifest.json", "w"), indent=2)
    print(f"[pairwise:{reduce_mode}] wrote {len(order)} colvars (no AMINO, no labels; "
          f"SPIB prep will PCA+KMeans) -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt-dir", default=None, help="MD dir (overrides data_dir in config)")
    ap.add_argument("--out-dir", default=None, help="output dir (overrides out_dir in config)")
    ap.add_argument("--config", required=True)
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(a.config))
    mt_dir = a.mt_dir or cfg.get("data_dir")
    if not mt_dir:
        raise SystemExit("ERROR: set data_dir in the config or pass --mt-dir")
    out_dir = a.out_dir or cfg.get("out_dir")
    if not out_dir:
        raise SystemExit("ERROR: set out_dir in the config or pass --out-dir")
    os.makedirs(out_dir, exist_ok=True)
    atom_type = cfg.get("atom_type", "CA")
    SELE = cfg.get("selection", "not water")
    dt_ps = None  # inferred from traj if needed; keep_ns handled by frame count below

    # discover trajectories + temperatures
    byT = discover(mt_dir, cfg.get("traj_glob", "traj*.nc"), cfg.get("temp_glob", "T_*"))
    if not byT:
        raise FileNotFoundError(f"no trajectories under {mt_dir} (run module 3 first)")
    temps = sorted(byT.keys())
    want = cfg.get("temps")
    if want:
        want = [int(t) for t in want]
        missing = [t for t in want if t not in temps]
        if missing:
            print(f"[discover] WARNING requested temps not found: {missing}")
        temps = [t for t in temps if t in want]
    reps = sorted({i for T in byT for i in byT[T]})
    print(f"[discover] using temps={temps}  centers={reps}")

    # ---- frame budget: keep_ns -> frames. module-3 .nc saves every 0.05*freq_save
    # steps = every 0.05 ns, so 200 ns -> 4000 frames. Expose as keep_frames.
    if cfg.get("keep_frames") is not None:
        keep_frames = int(cfg["keep_frames"])
        print(f"[frames] keep_frames={keep_frames} (explicit)")
    else:
        keep_ns = cfg.get("keep_ns", 200)
        frames_per_ns = cfg.get("frames_per_ns", 20)
        keep_frames = int(keep_ns * frames_per_ns)
        print(f"[frames] keep_frames={keep_frames} (= {keep_ns} ns x {frames_per_ns} frames/ns)")
    cv_fpt = cfg.get("cv_frames_per_traj", 1000)

    # Load each trajectory once: the stages below (CV filter, COLVAR write,
    # correlation pruning, SPIB scaling, SPIB colvars) walk the same 60
    # trajectories, and re-reading them each time dominated the runtime.
    _traj_cache = {}
    _cache_on = bool(cfg.get("cache_trajs", True))
    def get_traj(i, T):
        key = (i, T)
        if _cache_on and key in _traj_cache:
            return _traj_cache[key]
        rep_dir, trajs = byT[T][i]
        t = load_traj(rep_dir, trajs, cfg.get("topology", "system.gro"),
                      keep_frames, stride=1, selection=SELE)
        if _cache_on:
            _traj_cache[key] = t
        return t

    # reduce=pca|none skip AMINO (plain pairwise); reduce=amino (default) runs it below.
    reduce_mode = str(cfg.get("reduce", "amino")).lower()
    if reduce_mode != "amino":
        run_plain_pairwise(reduce_mode, reps, temps, byT, get_traj, atom_type, out_dir, cfg)
        return

    # ---- PASS 1: CV-filter using STRIDED frames (cheap) ----
    # stride chosen per-trajectory so each contributes ~cv_fpt frames
    pairs = None
    cv_blocks = []
    for i in reps:
        for T in temps:
            if i not in byT[T]:
                continue
            # peek length to pick stride giving ~cv_fpt frames
            t_full = get_traj(i, T)
            stride = max(1, t_full.n_frames // cv_fpt)
            t = t_full[::stride]
            d, pairs = dist_features(t, atom_type, pairs)
            cv_blocks.append(d)
    cat = np.concatenate(cv_blocks)
    print(f"[cv-pass] pooled {cat.shape[0]} strided frames, {cat.shape[1]} pairs")
    keep_idx, thr, cv = cv_select(cat, cfg.get("cv_mode", "target"),
                                  cfg.get("cv_threshold", None),
                                  cfg.get("cv_target", 500))
    sel_pairs = pairs[keep_idx]
    headers = [f"f{k}" for k in range(len(keep_idx))]
    print(f"[cv] selected {len(keep_idx)} features")

    # scaling from the strided CV pass (min/range over selected features)
    sel_cat = cat[:, keep_idx]
    min_all = sel_cat.min(0); max_all = sel_cat.max(0); range_all = max_all - min_all
    range_all[range_all == 0] = 1.0

    af = out_dir
    np.save(f"{af}/min_all.npy", min_all)
    np.save(f"{af}/max_all.npy", max_all)
    np.save(f"{af}/range_all.npy", range_all)
    selected_features = {k: {"cov": float(cv[keep_idx[k]]),
                             "pair": [int(sel_pairs[k][0]), int(sel_pairs[k][1])]}
                         for k in range(len(keep_idx))}
    with open(f"{af}/coeffvar_selected_features.pkl", "wb") as fi:
        pickle.dump(selected_features, fi)

    # ---- write COLVAR .dat over ALL frames (AMINO uses all frames) ----
    colvar_files = []
    scaled_blocks = []          # the same data AMINO reads, kept in memory
    for i in reps:
        for T in temps:
            if i not in byT[T]:
                continue
            t = get_traj(i, T)                                         # ALL frames
            d, _ = dist_features(t, atom_type, sel_pairs)
            scaled = (d - min_all) / range_all
            scaled_blocks.append(scaled)
            fn = f"{af}/{i}_{T}.dat"
            np.savetxt(fn, scaled, fmt="%2.5f",
                       header=f"{' '.join(headers)}", comments="#! FIELDS ")
            colvar_files.append(fn)
    print(f"[colvar] wrote {len(colvar_files)} COLVAR files (all frames)")

    # ---- AMINO (all frames via the COLVAR files) ----
    _akw = dict(n=int(cfg.get("amino_n", 100)),
                bins=int(cfg.get("amino_bins", 50)),
                kde_bandwidth=float(cfg.get("amino_kde_bandwidth", 0.02)),
                verbose=True)
    if cfg.get("amino_from_file", False):
        # parse the .dat files back (the original path, kept for comparison)
        amino = AMINO.from_file(colvar_files, **_akw)
    else:
        # the arrays are already in memory; Colvar._data is (features, frames)
        amino = AMINO.from_colvar(
            Colvar(header=headers, data=np.concatenate(scaled_blocks, axis=0).T),
            **_akw)
    result = amino.result
    print(f"[amino] selected {len(result)} order parameters: {result}")
    if len(result) == _akw["n"]:
        print(f"[amino] WARNING: selection hit the amino_n cap ({_akw['n']}); AMINO may "
              f"want more OPs. Rerun with a larger amino_n to check it has converged.")

    amino_sel = {fn: {"pair": selected_features[int(fn[1:])]["pair"]} for fn in result}

    # How these indices were produced. Anything that recomputes the features
    # -- build_reference.py --project-spib -- has to match it exactly: a
    # different topology orders the atoms differently, and a different
    # superposition changes the long-range distances.
    import json as _json
    prov = {
        "topology": cfg.get("topology", "system.gro"),
        "selection": cfg.get("md_selection", "not water"),
        "atom_type": atom_type,
        "make_molecules_whole": True,
        "superpose": "own_frame_0",
    }
    with open(f"{af}/amino_provenance.json", "w") as fi:
        _json.dump(prov, fi, indent=1)
    print(f"[amino] wrote {af}/amino_provenance.json: {prov}")
    amino_pairs = np.array([amino_sel[k]["pair"] for k in amino_sel])

    # ---- optional correlation pruning ----
    if cfg.get("ignore_correlated_feats", False):
        feats = []
        for i in reps:
            for T in temps:
                if i not in byT[T]:
                    continue
                t = get_traj(i, T)
                feats.append(md.compute_distances(t, atom_pairs=amino_pairs))
        feats = np.concatenate(feats)
        C = np.abs(np.corrcoef(feats.T))
        thr_c = cfg.get("corr_threshold", 0.9)
        keys = list(amino_sel.keys()); drop = set()
        for xi, yi in zip(*np.where(C >= thr_c)):
            if xi < yi and keys[yi] not in drop:
                drop.add(keys[yi])
        amino_sel = {k: v for k, v in amino_sel.items() if k not in drop}
        amino_pairs = np.array([amino_sel[k]["pair"] for k in amino_sel])
        print(f"[corr] pruned {len(drop)} correlated (>|{thr_c}|) -> {len(amino_sel)} kept")

    # ---- SPIB prep: scaled colvar .npy per (center,temp) + feature dicts ----
    spib_blocks = []
    for i in reps:
        for T in temps:
            if i not in byT[T]:
                continue
            t = get_traj(i, T)
            spib_blocks.append(md.compute_distances(t, atom_pairs=amino_pairs))
    allf = np.concatenate(spib_blocks)
    smin = allf.min(0); smax = allf.max(0); srange = smax - smin; srange[srange == 0] = 1.0
    spib_dir = os.path.join(out_dir, "spib_inputs")
    os.makedirs(spib_dir, exist_ok=True)
    np.save(f"{spib_dir}/min_all.npy", smin)
    np.save(f"{spib_dir}/max_all.npy", smax)
    np.save(f"{spib_dir}/range_all.npy", srange)
    with open(f"{spib_dir}/amino_selected_features.pkl", "wb") as fi:
        pickle.dump(amino_sel, fi)
    for i in reps:
        for T in temps:
            if i not in byT[T]:
                continue
            t = get_traj(i, T)
            d = md.compute_distances(t, atom_pairs=amino_pairs)
            np.save(f"{spib_dir}/colvar_{i}_{T}.npy", (d - smin) / srange)
    print(f"[spib] wrote {len(reps)*len(temps)} scaled colvar .npy -> {spib_dir}")

    # summary
    with open(f"{af}/amino_summary.txt", "w") as fh:
        fh.write(f"temps {temps}\ncenters {reps}\n")
        fh.write(f"cv_mode {cfg.get('cv_mode')} threshold {thr} -> {len(keep_idx)} features\n")
        fh.write(f"amino_n {cfg.get('amino_n')} -> {len(result)} OPs; "
                 f"after corr-prune {len(amino_sel)}\n")
    print(f"[done] AMINO stage complete -> {out_dir}")


if __name__ == "__main__":
    main()
