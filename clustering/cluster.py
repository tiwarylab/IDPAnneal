"""
cluster.py  --  module 2 (clustering) core logic for IDPAnneal.

Pools the module-1 conformation pool (all AF2 MSA depths + the CGMD branch),
optionally filters out bad structures (steric clash / peptide bond,
logic ported from tiwarylab/af2rave), builds features (IDP descriptors +
CV-filtered CB-CB distances, or PCA on those distances), clusters (k-means,
regular-space, or both), and writes cluster-center PDBs to the run's
clustering/ dir with a source-label record.

Reads config from config/clustering.yaml; paths come from the run spec +
shared/paths.sh (resolved by run_module.sh and passed in).
"""

import os
import json
import glob
import argparse
import numpy as np
import mdtraj as md


# --------------------------------------------------------------------------- #
# selections
# --------------------------------------------------------------------------- #
CB_OR_GLY_CA = "name CB or (resname GLY and name CA)"   # CB, CA for glycine
CA = "name CA"


# --------------------------------------------------------------------------- #
# pooling: gather all AF2 depths + the CGMD branch into one trajectory
# --------------------------------------------------------------------------- #
def load_pool(cp_dir, cgmd_engine):
    """Load every ensemble under conformation_pool/, KEEPING each source as its
    own full-resolution trajectory (no atom reduction).

    Sources differ in total atom count (AF2 heavy-atom vs CGMD all-atom-with-H),
    but share the same residues, so CB/CA-GLY and CA selections are identical in
    count across sources. We therefore pool at the FEATURE level, not by joining
    trajectories -- each source keeps its own atoms for filtering and for saving
    cluster-center PDBs.

    Returns a list of (label, md.Trajectory), AF2 depths first, CGMD last.
    """
    members = []
    for depth_dir in sorted(glob.glob(os.path.join(cp_dir, "AF2_rMSA", "*"))):
        if not os.path.isdir(depth_dir):
            continue
        top = os.path.join(depth_dir, "AF2sample_top.pdb")
        traj_file = None
        for ext in ("dcd", "xtc"):
            cand = os.path.join(depth_dir, f"AF2sample.{ext}")
            if os.path.exists(cand):
                traj_file = cand; break
        if traj_file and os.path.exists(top):
            members.append((f"AF2_{os.path.basename(depth_dir)}", traj_file, top))
    # the run file's cgmd name may use '-' while the generator wrote the dir with
    # '_' (e.g. cgmd: hps-ss -> hps_ss/). Try the name as-is, then hyphen/underscore
    # variants, so the CGMD branch is always found.
    _cgmd_variants = [cgmd_engine, cgmd_engine.replace("-", "_"),
                      cgmd_engine.replace("_", "-")]
    for _cg in dict.fromkeys(_cgmd_variants):   # dedup, keep order
        cgmd_dir = os.path.join(cp_dir, _cg)
        cdcd = os.path.join(cgmd_dir, "traj_AA.dcd")
        ctop = os.path.join(cgmd_dir, "top_AA.pdb")
        if os.path.exists(cdcd) and os.path.exists(ctop):
            members.append((_cg, cdcd, ctop))
            break
    if not members:
        raise FileNotFoundError(f"no ensembles found under {cp_dir}")

    out = []
    for label, tf, top in members:
        t = md.load(tf, top=top)
        t.unitcell_vectors = None   # single chain; no PBC needed downstream
        out.append((label, t))
    # sanity: residue count must match across sources
    nres = {t.n_residues for _, t in out}
    if len(nres) > 1:
        raise ValueError(f"sources disagree on residue count: {nres}")
    print(f"[pool] {sum(t.n_frames for _, t in out)} frames from {len(out)} sources: "
          + ", ".join(f"{l}({t.n_frames})" for l, t in out))
    return out


# --------------------------------------------------------------------------- #
# alignment + descriptors (CA-based)
# --------------------------------------------------------------------------- #
def align_ca(traj):
    ca = traj.topology.select(CA)
    return traj.superpose(traj, frame=0, atom_indices=ca)


def idp_descriptors(traj):
    rg = md.compute_rg(traj)
    asph = md.asphericity(traj)
    a0 = traj.top.select("name CA and resid 0")
    aN = traj.top.select(f"name CA and resid {traj.n_residues - 1}")
    e2e = md.compute_distances(traj, atom_pairs=np.stack([a0, aN]).T)[:, 0]
    return np.stack([rg, e2e, asph]).T   # (n_frames, 3)


# --------------------------------------------------------------------------- #
# Re2e (end-to-end distance) for all frames of a trajectory
# --------------------------------------------------------------------------- #
def compute_re2e(traj):
    """Per-frame end-to-end distance (CA[0] to CA[-1]) in nm."""
    ca = traj.atom_slice(traj.topology.select("name CA"))
    n = ca.n_atoms
    return np.linalg.norm(ca.xyz[:, 0, :] - ca.xyz[:, n-1, :], axis=1)


# --------------------------------------------------------------------------- #
# filters (ported from af2rave; operate on trajectory frames, return keep-mask)
# --------------------------------------------------------------------------- #
def peptide_bond_mask(traj, mean_cutoff=0.14, std_cutoff=0.02):
    """Keep frames whose backbone C-N peptide bonds are realistic.
    Cutoffs in nm (af2rave uses Angstrom: 1.4/0.2 -> 0.14/0.02 nm)."""
    pairs = []
    for c in traj.topology.chains:
        cid = c.index
        selC = traj.topology.select(f"chainid {cid} and name C")
        selN = traj.topology.select(f"chainid {cid} and name N")
        if len(selC) < 2 or len(selN) < 2:
            continue
        pairs.append(np.column_stack((selN[1:], selC[:-1])))
    if not pairs:
        return np.ones(traj.n_frames, bool)
    pairs = np.vstack(pairs)
    d = md.compute_distances(traj, pairs)        # nm
    return (d.mean(1) <= mean_cutoff) & (d.std(1) <= std_cutoff)


def steric_clash_mask(traj, min_dist=0.11):
    """Keep frames with no non-bonded heavy-atom overlap (< min_dist nm).
    af2rave default 1.1 Angstrom -> 0.11 nm."""
    heavy = traj.topology.select("not element H")
    bonded = {(b[0].index, b[1].index) for b in traj.topology.bonds}
    bonded |= {(j, i) for i, j in bonded}
    keep = np.ones(traj.n_frames, bool)
    sub = traj.atom_slice(heavy)
    from scipy.spatial import cKDTree
    hv = np.asarray(heavy)
    for f in range(sub.n_frames):
        tree = cKDTree(sub.xyz[f])
        close = tree.query_pairs(r=min_dist, output_type="ndarray")
        bad = False
        for i, j in close:
            gi, gj = hv[i], hv[j]
            if (gi, gj) not in bonded:
                bad = True
                break
        keep[f] = not bad
    return keep




# --------------------------------------------------------------------------- #
# CB-CB distance features + CV selection (auto-solve threshold to target count)
# --------------------------------------------------------------------------- #
def cb_distance_features(traj):
    idx = traj.topology.select(CB_OR_GLY_CA)
    from itertools import combinations
    pairs = np.array(list(combinations(idx, 2)), dtype=int)
    d = md.compute_distances(traj, pairs, periodic=False)   # (n_frames, n_pairs)
    return d, pairs


def cv_select(dist, mode="target", cv_target=500, cv_threshold=0.38):
    """Select distance features by coefficient of variation.

    mode='target'    : auto-solve the CV threshold to keep ~cv_target features;
                       if fewer pairs exist than cv_target, keep ALL.
    mode='threshold' : keep all features with CV >= cv_threshold (fixed).

    Returns (selected_dist, kept_indices, threshold_used, cv)."""
    mean = dist.mean(0)
    std = dist.std(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(mean != 0, std / mean, np.nan)
    n_avail = int(np.sum(~np.isnan(cv)))

    if mode == "threshold":
        keep = np.where((~np.isnan(cv)) & (cv >= cv_threshold))[0]
        print(f"[cv] mode=threshold cv>={cv_threshold}: keeps {len(keep)} / {n_avail}")
        return dist[:, keep], keep, float(cv_threshold), cv

    # mode == 'target'
    if n_avail <= cv_target:
        keep = np.where(~np.isnan(cv))[0]
        print(f"[cv] mode=target: available pairs ({n_avail}) <= target ({cv_target}); keeping all {len(keep)}")
        return dist[:, keep], keep, 0.0, cv
    order = np.argsort(cv)[::-1]
    keep = np.sort(order[:cv_target])
    thr = float(cv[order[cv_target - 1]])
    print(f"[cv] mode=target {cv_target}: threshold={thr:.3f} keeps {len(keep)} / {n_avail}")
    return dist[:, keep], keep, thr, cv


# --------------------------------------------------------------------------- #
# clustering
# --------------------------------------------------------------------------- #
def kmeans_centers(features, n_clusters, seed=42, n_init=10):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init).fit(features)
    centers = km.cluster_centers_
    d = np.linalg.norm(features[:, None, :] - centers[None, :, :], axis=2)
    ids = np.array([np.argmin(d[:, i]) for i in range(n_clusters)])
    return ids, km.labels_


def regular_space_centers(features, n_target, seed=0, max_iter=40):
    """Regular-space clustering, auto-tuning min_dist to yield ~n_target centers.
    Ported/adapted from af2rave.regular_space_clustering."""
    def cluster(min_dist):
        z = features
        npoints, ndim = z.shape
        rng = np.random.default_rng(seed)
        perm = rng.permutation(npoints)
        data = z[perm]
        cid = [perm[0]]
        i = 1
        while i < npoints:
            cur = z[cid]
            dd = np.linalg.norm(data[i][None, :] - cur, axis=1) / np.sqrt(ndim)
            if np.all(dd > min_dist):
                cid.append(perm[i])
            i += 1
            if len(cid) > n_target * 4:   # runaway guard
                break
        return np.array(cid)
    # binary-search min_dist for ~n_target centers
    lo, hi = 1e-4, float(np.linalg.norm(features.std(0)) + 1e-6) * 5
    best = None
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        ids = cluster(mid)
        if abs(len(ids) - n_target) <= max(1, n_target // 20):
            best = ids; break
        if len(ids) > n_target:
            lo = mid           # need bigger min_dist -> fewer centers
        else:
            hi = mid
        best = ids
    # trim/pad to exactly n_target if close
    if len(best) > n_target:
        best = best[:n_target]
    print(f"[regular_space] {len(best)} centers (target {n_target})")
    # labels: assign every point to nearest center
    d = np.linalg.norm(features[:, None, :] - features[best][None, :, :], axis=2)
    labels = d.argmin(1)
    return best, labels


def run_pca(features, n_components=2):
    from sklearn.decomposition import PCA
    p = PCA(n_components=n_components)
    return p.fit_transform(features), p


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cp-dir", required=True, help="conformation_pool/ dir (module 1 output)")
    ap.add_argument("--out-dir", required=True, help="clustering/ output dir")
    ap.add_argument("--cgmd", default="calvados", help="CGMD engine subfolder name")
    ap.add_argument("--config", required=True, help="clustering.yaml")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(a.out_dir, exist_ok=True)
    f = cfg.get("filters", {})

    # 1. load each source as its own full-resolution trajectory
    members = load_pool(a.cp_dir, a.cgmd)

    # 2. per-source: align (CA), filter, then collect features at full resolution.
    #    Pool at the FEATURE level so heterogeneous atom counts never need joining.
    cb_list, desc_list, label_list = [], [], []
    kept_trajs = []   # (label, filtered+aligned traj) for center extraction
    n_before = 0
    filter_report = {}   # per-source: total / kept / dropped-by-reason
    for label, t in members:
        n_before += t.n_frames
        n_src = t.n_frames
        t = align_ca(t)
        keep = np.ones(t.n_frames, bool)
        dropped = {}
        if f.get("steric_clash", {}).get("enabled", False):
            m = steric_clash_mask(t, f["steric_clash"].get("min_dist_nm", 0.11))
            dropped["steric_clash"] = int((~m).sum())
            keep &= m
        if f.get("peptide_bond", {}).get("enabled", False):
            pb = f["peptide_bond"]
            m = peptide_bond_mask(t, pb.get("mean_cutoff_nm", 0.14), pb.get("std_cutoff_nm", 0.02))
            dropped["peptide_bond"] = int((~m).sum())
            keep &= m
        t = t.slice(np.where(keep)[0])
        kept_trajs.append((label, t))
        filter_report[label] = {"total": int(n_src), "kept": int(t.n_frames),
                                "dropped": int(n_src - t.n_frames),
                                "dropped_by_filter": dropped}
        d, _ = cb_distance_features(t)          # (n_frames, n_pairs) -- same n_pairs across sources
        cb_list.append(d)
        desc_list.append(idp_descriptors(t))
        label_list += [label] * t.n_frames
    n_kept = sum(t.n_frames for _, t in kept_trajs)
    print(f"[filter] kept {n_kept}/{n_before} frames")
    for label, r in filter_report.items():
        by = ", ".join(f"{k}:{v}" for k, v in r["dropped_by_filter"].items()) or "none"
        print(f"[filter]   {label}: kept {r['kept']}/{r['total']} "
              f"(dropped {r['dropped']}; by {by})")

    labels_frame = np.array(label_list, dtype=object)
    cb = np.vstack(cb_list)                      # pooled CB distances
    desc = np.vstack(desc_list)                  # pooled IDP descriptors
    # map a global frame index -> (source index, local frame index) for saving
    bounds = np.cumsum([0] + [t.n_frames for _, t in kept_trajs])

    # 3. CV-select CB distances, build feature matrix
    mode = cfg.get("feature_mode", "descriptors")
    dsel, kept_idx, thr, cv = cv_select(
        cb, mode=cfg.get("cv_mode", "target"),
        cv_target=cfg.get("cv_target", 500),
        cv_threshold=cfg.get("cv_threshold", 0.38))
    if mode == "descriptors":
        feats = np.hstack([desc, dsel])
    elif mode == "pca":
        feats, _ = run_pca(dsel, cfg.get("pca_components", 2))
    else:
        raise ValueError(f"feature_mode must be descriptors|pca, got {mode}")
    print(f"[features] mode={mode} shape={feats.shape}")

    # 4. clustering
    method = cfg.get("cluster_method", "kmeans")
    n = int(cfg.get("num_clusters", 10))
    seed = int(cfg.get("random_seed", 42))
    n_init = cfg.get("n_init", 10)
    if method == "kmeans":
        ids, cluster_labels = kmeans_centers(feats, n, seed, n_init)
    elif method == "regular_space":
        ids, cluster_labels = regular_space_centers(feats, n, seed)
    elif method == "both":
        nk = n // 2; nr = n - nk
        ik, lk = kmeans_centers(feats, nk, seed, n_init)
        ir, lr = regular_space_centers(feats, nr, seed)
        ids = np.concatenate([ik, ir])
        # rebuild labels: assign each frame to nearest center in combined set
        _d = np.linalg.norm(feats[:, None, :] - feats[ids][None, :, :], axis=2)
        cluster_labels = _d.argmin(1)
    else:
        raise ValueError(f"cluster_method must be kmeans|regular_space|both, got {method}")
    ids = np.unique(ids)
    print(f"[cluster] method={method} -> {len(ids)} centers")

    # resolve: map global frame index -> (source_idx, local_frame_idx)
    def resolve(gi):
        si = int(np.searchsorted(bounds, gi, side="right") - 1)
        return si, gi - bounds[si]

    # 5a. optional Re2e cap: replace any center exceeding max_re2e_nm with the
    #     nearest frame in that cluster that satisfies the threshold.
    max_re2e = cfg.get("max_re2e_nm", None)
    if max_re2e:
        # compute Re2e for every pooled frame
        re2e_all = np.concatenate([compute_re2e(t) for _, t in kept_trajs])
        new_ids = ids.copy()
        for k, gi in enumerate(ids):
            if re2e_all[gi] <= max_re2e:
                continue   # primary center is fine
            # find all frames in this cluster, sorted by feature distance to center
            mask = np.where(cluster_labels == k)[0]
            dists = np.linalg.norm(feats[mask] - feats[gi], axis=1)
            order = mask[np.argsort(dists)]
            ok = order[re2e_all[order] <= max_re2e]
            if len(ok):
                new_ids[k] = ok[0]
                si_old, li_old = resolve(gi); si_new, li_new = resolve(ok[0])
                lold = kept_trajs[si_old][0]; lnew = kept_trajs[si_new][0]
                print(f"[re2e_cap] cc_{k}: Re2e={re2e_all[gi]:.2f}>{max_re2e} nm "
                      f"({lold} fr{li_old}) -> Re2e={re2e_all[ok[0]]:.2f} nm "
                      f"({lnew} fr{li_new})")
            else:
                print(f"[re2e_cap] WARNING cc_{k}: no frame in cluster {k} "
                      f"with Re2e<={max_re2e} nm; keeping original center")
        ids = new_ids

    # 5. write centers (heavy-atom only) from the right source trajectory
    record = {}
    for k, gi in enumerate(ids):
        si, li = resolve(gi)
        label, t = kept_trajs[si]
        frame = t[li].atom_slice(t.topology.select("not element H"))
        frame.save_pdb(os.path.join(a.out_dir, f"cc_{k}.pdb"))
        record[f"cc_{k}.pdb"] = {"global_frame": int(gi), "source": str(label),
                                 "source_frame": int(li)}

    # Align the written centers to a common reference (cc_0) by CA so the
    # individual cc_*.pdb overlay for visualization.
    _align_ref = md.load(os.path.join(a.out_dir, "cc_0.pdb"))
    _ref_ca = _align_ref.topology.select("name CA")
    for k in range(len(ids)):
        _cp = os.path.join(a.out_dir, f"cc_{k}.pdb")
        _ct = md.load(_cp)
        _cca = _ct.topology.select("name CA")
        if len(_cca) == len(_ref_ca):
            _ct.superpose(_align_ref, atom_indices=_cca, ref_atom_indices=_ref_ca)
            _ct.save_pdb(_cp)
    print(f"[align] {len(ids)} centers aligned to cc_0 (CA)")

    with open(os.path.join(a.out_dir, "cluster_sources.json"), "w") as fh:
        json.dump({"centers": record,
                   "feature_mode": mode, "cluster_method": method,
                   "cv_target": cfg.get("cv_target", 500), "cv_threshold": thr,
                   "n_features": int(feats.shape[1]),
                   "n_frames_pooled": int(n_before),
                   "n_frames_kept": int(sum(t.n_frames for _, t in kept_trajs)),
                   "filter_report": filter_report}, fh, indent=2)
    print(f"[write] {len(ids)} cluster centers -> {a.out_dir}")


if __name__ == "__main__":
    main()
