"""
run_writhe.py -- module 4 writhe feature backend (parallel to amino/run_amino.py).

Per (center, temp): CA trace -> writhe(L), then reduce=pca -> PCA(n_pca) | reduce=none
-> raw features, min-max [0,1]. Writes colvar_<i>_<T>.npy, feature_manifest.json, and
the fitted transform (pca_*.npy for pca, feat_*.npy for none) so module 5 projects
independent MD. Initial SPIB labels are left to SPIB prep (KMeans on the pca features,
PCA+KMeans on the raw ones).
"""
import os
import glob
import json
import argparse
import numpy as np
import mdtraj as md
from writhe_tools.writhe import Writhe


def discover(mt_dir, traj_glob, temp_glob="T_*", temps=None):
    """Find rep_<i>/<temp_glob>/<traj_glob>, ordered temp-major then center."""
    cells = []
    for rep in sorted(glob.glob(os.path.join(mt_dir, "rep_*")),
                      key=lambda p: int(p.split("_")[-1])):
        i = int(rep.split("_")[-1])
        for td in sorted(glob.glob(os.path.join(rep, temp_glob))):
            T = int(os.path.basename(td).split("_")[-1])
            if temps and T not in temps:
                continue
            tj = os.path.join(td, traj_glob)
            if os.path.isfile(tj):
                cells.append((i, T, rep, tj))
    cells.sort(key=lambda c: (c[1], c[0]))
    return cells


def ca_xyz(rep_dir, traj, topology, selection, keep):
    """Centered CA coordinates (writhe is rigid-motion invariant; no superpose)."""
    full = md.load(os.path.join(rep_dir, topology))
    sub = full.atom_slice(full.topology.select(selection))
    t = md.load(traj, top=sub.topology)
    if t.unitcell_vectors is not None:
        t = t.make_molecules_whole()
    t = t[:keep]
    ca = t.atom_slice(t.topology.select("name CA"))
    return ca.center_coordinates().xyz.astype(np.float64)


def writhe_cell(xyz, lengths, cuda, equal):
    """One writhe block per segment length, concatenated. With equal, each block
    is scaled to unit total variance so no length dominates the joint PCA."""
    blocks = []
    for L in lengths:
        w = Writhe(xyz=xyz)
        w.compute_writhe(length=L, cuda=cuda, multi_proc=False, store_results=True)
        blocks.append(np.asarray(w.writhe_features, dtype=np.float64))
    if equal and len(blocks) > 1:
        blocks = [b / np.sqrt(b.var(0).sum()) for b in blocks]
    return np.hstack(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt-dir", default=None, help="MD dir (overrides data_dir)")
    ap.add_argument("--out-dir", default=None, help="output dir (overrides out_dir)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args()

    import yaml
    from sklearn.decomposition import PCA
    cfg = yaml.safe_load(open(a.config))
    mt = a.mt_dir or cfg.get("data_dir")
    out = a.out_dir or cfg.get("out_dir")
    if not mt or not out:
        raise SystemExit("ERROR: set data_dir and out_dir (config or CLI)")
    os.makedirs(out, exist_ok=True)

    temps = [int(x) for x in cfg["temps"]] if cfg.get("temps") else None
    lengths = [int(x) for x in str(cfg.get("writhe_lengths", "1")).split(",")]
    n_pca = int(cfg.get("n_pca", 150))
    equal = bool(cfg.get("equal_length_scaling", False))
    keep = int(cfg.get("keep_frames", 4000))
    topology = cfg.get("topology", "system.gro")
    selection = cfg.get("selection", "not water")
    traj_glob = cfg.get("traj_glob", "traj_train.nc")

    cells = discover(mt, traj_glob, cfg.get("temp_glob", "T_*"), temps)
    if not cells:
        raise SystemExit(f"ERROR: no {traj_glob} under {mt}/rep_*/{cfg.get('temp_glob','T_*')}")
    print(f"[writhe] {len(cells)} cells, lengths={lengths}, n_pca={n_pca}", flush=True)

    feats, order = [], []
    for i, T, rep, tj in cells:
        f = writhe_cell(ca_xyz(rep, tj, topology, selection, keep), lengths, a.cuda, equal)
        feats.append(f.astype(np.float32))
        order.append((i, T))
        print(f"[writhe] {i}_{T} -> {f.shape}", flush=True)

    pooled = np.vstack(feats).astype(np.float64)

    # reduce=none -> raw writhe features, no PCA (SPIB prep does PCA+KMeans labels)
    if str(cfg.get("reduce", "pca")).lower() == "none":
        fmin = pooled.min(0); frng = pooled.max(0) - fmin; frng[frng == 0] = 1.0
        np.save(f"{out}/feat_min.npy", fmin.astype(np.float32))      # for module-5 projection
        np.save(f"{out}/feat_range.npy", frng.astype(np.float32))
        scaled = ((pooled - fmin) / frng).astype(np.float32)
        offs = np.cumsum([0] + [f.shape[0] for f in feats])
        for j, (i, T) in enumerate(order):
            np.save(f"{out}/colvar_{i}_{T}.npy", scaled[offs[j]:offs[j + 1]])
        json.dump({"features": "writhe_plain", "reduce": "none", "lengths": lengths,
                   "writhe_dims": int(pooled.shape[1]), "equal_length_scaling": equal},
                  open(f"{out}/feature_manifest.json", "w"), indent=2)
        print(f"[writhe] reduce=none: wrote {len(order)} raw colvars (labels: SPIB prep) "
              f"-> {out}", flush=True)
        return

    k = min(n_pca, pooled.shape[1])
    pca = PCA(n_components=k, svd_solver="covariance_eigh").fit(pooled)
    proj = pca.transform(pooled)
    pmin = proj.min(0)
    prng = proj.max(0) - pmin
    prng[prng == 0] = 1.0

    np.save(f"{out}/pca_mean.npy", pca.mean_.astype(np.float32))
    np.save(f"{out}/pca_components.npy", pca.components_.astype(np.float32))
    np.save(f"{out}/pca_min.npy", pmin.astype(np.float32))
    np.save(f"{out}/pca_range.npy", prng.astype(np.float32))

    scaled = ((proj - pmin) / prng).astype(np.float32)      # SPIB input (labels: SPIB prep)
    offs = np.cumsum([0] + [f.shape[0] for f in feats])
    for j, (i, T) in enumerate(order):
        np.save(f"{out}/colvar_{i}_{T}.npy", scaled[offs[j]:offs[j + 1]])
    json.dump({"features": "writhe", "reduce": "pca", "lengths": lengths, "n_pca": int(k),
               "writhe_dims": int(pooled.shape[1]), "equal_length_scaling": equal},
              open(f"{out}/feature_manifest.json", "w"), indent=2)
    print(f"[writhe] reduce=pca: wrote {len(order)} colvars + transform (labels: SPIB prep) "
          f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
