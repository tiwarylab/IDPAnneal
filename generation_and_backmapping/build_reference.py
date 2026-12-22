"""
build_reference.py  --  module 5 (generation_and_backmapping)

Builds the backmapping reference (training.pkl) in FORMAT 1:
    Dict[temp][idx][prop]
where temp is one of the MD temperatures (int), idx is the cluster-center index
(0-9), and prop holds per-frame, frame-aligned arrays:
    rg        radius of gyration (nm)                 md.compute_rg
    e2e       end-to-end CA(first)-CA(last) distance  md.compute_distances
    asph      asphericity                             md.asphericity
    spib1/2   SPIB latent, STANDARDIZED by the training reference's pooled
              mean and std (written to <out>_scaler.json); --raw-latents
              stores them unscaled
    dssp      per-residue 8-state DSSP codes          md.compute_dssp(simplified=False)
              shape (n_frames, n_residues); fractions (hel/beta/coil/alpha_hel)
              are derived downstream from these raw codes
    spib1     SPIB latent coordinate 1                (from SPIB representations)
    spib2     SPIB latent coordinate 2
    spib_label  global SPIB state index per frame     spib_labels_unique(labels)
    _traj     provenance: source trajectory file      (internal; for structure output)
    _frame    provenance: frame index in that traj    (internal; for structure output)

Combines MD-derived observables (rg/e2e/asph/dssp from module-3 trajectories)
with SPIB-derived latents + labels (from the SPIB stage output), frame-aligned.
The _traj/_frame provenance lets backmap.py optionally pull the exact matched
frames back out as a structure trajectory.
"""

import os
import re
import glob
import json
import pickle
import argparse
import numpy as np


# ------------------------- user's helper functions (verbatim) -------------------------
def spib_labels_unique(spib_labels):
    """Global SPIB state index per frame, preserved across trajectories
    (the column index of the one-hot label, i.e. the original 100-label index)."""
    c_array = np.where(spib_labels == 1)[1]
    color_array = [col for col in c_array]
    return color_array
# -------------------------------------------------------------------------------------



# ------------------- trained-SPIB projection (for --project-spib / validation) -------------------
# Projects NEW MD (not part of SPIB training) through the SPIB model trained on
# the training MD, so validation.pkl lives in the SAME latent space as training.pkl.

def _relu(x):
    return np.maximum(0, x)


def load_spib_model(prefix, checkpoint=None, device="cpu"):
    """Load the trained SPIB encoder (.npy) + decoder (from the checkpoint
    state_dict). prefix is the SPIB output prefix; checkpoint defaults to
    <prefix>cpt0/IB_final_cpt.pt."""
    import torch
    import glob as _glob
    if checkpoint is None:
        # the checkpoint dir is "<prefix without trailing _>cpt0" (SPIB drops the
        # trailing underscore before cpt0). Try that, then a couple of fallbacks.
        cands = [f"{prefix.rstrip('_')}cpt0/IB_final_cpt.pt",
                 f"{prefix}cpt0/IB_final_cpt.pt"]
        cands += _glob.glob(f"{prefix.rstrip('_')}*cpt0/IB_final_cpt.pt")
        checkpoint = next((c for c in cands if os.path.isfile(c)), cands[0])
    enc_w = np.load(prefix + "z_mean_encoder_weight0.npy")
    enc_b = np.load(prefix + "z_mean_encoder_bias0.npy")
    sd = torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"]
    dec_idx = sorted({int(k.split(".")[1]) for k in sd
                      if k.startswith("decoder.") and k.endswith(".weight")})
    dec = [(sd[f"decoder.{i}.weight"].cpu().numpy(),
            sd[f"decoder.{i}.bias"].cpu().numpy()) for i in dec_idx]
    return {"enc_w": enc_w, "enc_b": enc_b, "dec": dec}


def colvar_to_latent(colvar, model):
    """colvar features -> SPIB latent (encoder_mean): z = x @ W.T + b."""
    return np.asarray(colvar) @ model["enc_w"].T + model["enc_b"]


def spib_labels_from_latent(z, model):
    """SPIB state label per frame: run the decoder MLP (ReLU between Linear
    layers), argmax over the logits (the 100-state space)."""
    h = np.asarray(z)
    dec = model["dec"]
    for i, (W, b) in enumerate(dec):
        h = h @ W.T + b
        if i < len(dec) - 1:
            h = _relu(h)
    return np.argmax(h, axis=1)


def amino_colvar_on_traj(t, features_pkl, ref_subtop, scaling_dir, atom_type="CA"):
    """Compute the AMINO-selected order parameters on an mdtraj trajectory,
    scaled by the TRAINING min/range -- the same features/scaling SPIB trained
    on. Returns (n_frames, n_features)."""
    import pickle
    import mdtraj as md
    # ref_subtop may be a Trajectory or a Topology; get its topology either way
    ref_top = ref_subtop.topology if hasattr(ref_subtop, "topology") else ref_subtop
    ca_ref = list(ref_top.select("name %s" % atom_type))
    ca_pos = {a: k for k, a in enumerate(ca_ref)}
    feats = pickle.load(open(features_pkl, "rb"))
    keys = list(feats)                               # NATIVE order = colvar column order
    ca_t = t.topology.select("name %s" % atom_type)
    pairs = np.array([[ca_t[ca_pos[feats[k]["pair"][0]]],
                       ca_t[ca_pos[feats[k]["pair"][1]]]] for k in keys])
    d = md.compute_distances(t, pairs)
    mn = np.load(os.path.join(scaling_dir, "min_all.npy"))
    rg = np.load(os.path.join(scaling_dir, "range_all.npy"))
    return (d - mn) / rg


def _apply_transform(raw, transform_dir, reduce_mode):
    """Apply the producer's saved transform to raw features. reduce=pca: PCA
    (pca_mean/components) then min-max (pca_min/range). reduce=none: min-max only
    (feat_min/range). The .npy files are the ones the producer wrote at train time."""
    if reduce_mode == "pca":
        mean = np.load(os.path.join(transform_dir, "pca_mean.npy"))
        comps = np.load(os.path.join(transform_dir, "pca_components.npy"))
        pmin = np.load(os.path.join(transform_dir, "pca_min.npy"))
        prng = np.load(os.path.join(transform_dir, "pca_range.npy"))
        proj = (raw - mean) @ comps.T
        return ((proj - pmin) / prng).astype(np.float32)
    fmin = np.load(os.path.join(transform_dir, "feat_min.npy"))
    frng = np.load(os.path.join(transform_dir, "feat_range.npy"))
    return ((raw - fmin) / frng).astype(np.float32)


def writhe_colvar_on_traj(t, transform_dir, lengths=(1,), equal=False, cuda=False,
                          reduce_mode="pca"):
    """Writhe order parameters on an mdtraj trajectory, projected with the TRAINING
    transform in transform_dir -- the same features SPIB trained on. reduce=pca
    applies the saved PCA; reduce=none min-maxes the raw features. Writhe is
    rigid-motion invariant, so no superpose."""
    from writhe_tools.writhe import Writhe
    ca = t.atom_slice(t.topology.select("name CA")).center_coordinates()
    xyz = ca.xyz.astype(np.float64)
    blocks = []
    for L in lengths:
        w = Writhe(xyz=xyz)
        w.compute_writhe(length=int(L), cuda=cuda, multi_proc=False, store_results=True)
        blocks.append(np.asarray(w.writhe_features, dtype=np.float64))
    if equal and len(blocks) > 1:
        blocks = [b / np.sqrt(b.var(0).sum()) for b in blocks]
    return _apply_transform(np.hstack(blocks), transform_dir, reduce_mode)


def pairwise_colvar_on_traj(t, transform_dir, atom_type, pairs, reduce_mode):
    """Plain pairwise distances on an mdtraj trajectory, projected with the TRAINING
    transform in transform_dir (reduce=pca or none). `pairs` are the producer's
    atom indices; remap them by CA/CB ordinal position so column order matches
    regardless of absolute indexing. Distances are rigid-invariant, so no superpose."""
    import mdtraj as md
    pairs = np.asarray(pairs)
    sel = t.topology.select("name %s" % atom_type)
    prod = np.unique(pairs)                               # producer's atom indices, sorted
    pos = {int(a): k for k, a in enumerate(prod)}
    new_pairs = np.array([[sel[pos[int(a)]], sel[pos[int(b)]]] for a, b in pairs])
    raw = md.compute_distances(t, new_pairs)
    return _apply_transform(raw, transform_dir, reduce_mode)
# -------------------------------------------------------------------------------------------------


def load_tm_manifest(spib_dir):
    """Read the SPIB tm_manifest.json: the (traj -> temp, center) mapping."""
    with open(os.path.join(spib_dir, "tm_manifest.json")) as fh:
        data = json.load(fh)
    return data["trajectories"] if isinstance(data, dict) else data


def spib_prefix(spib_subdir, select=None):
    """The SPIB output prefix in spib_subdir.

    A lag or beta scan writes every run into this one directory, so `select`
    (any unique substring of the filename, e.g. "b=0.0001" or "t=60_b=0.0001")
    names the one to read. Picking the wrong run builds the reference in a
    different latent space than the model was trained in."""
    hits = sorted(glob.glob(os.path.join(spib_subdir, "*_z_mean_encoder_weight0.npy")))
    if not hits:
        raise FileNotFoundError(f"no SPIB output in {spib_subdir}")
    if select:
        hits = [h for h in hits if select in os.path.basename(h)]
        if not hits:
            raise SystemExit(f"ERROR: no SPIB run matching {select!r} in {spib_subdir}")
    if len(hits) > 1:
        names = "\n  ".join(os.path.basename(h).replace("_z_mean_encoder_weight0.npy", "")
                            for h in hits)
        raise SystemExit(
            f"ERROR: {len(hits)} SPIB runs in {spib_subdir}:\n  {names}\n"
            f"Set spib_prefix in the config (or --spib-prefix) to the one the "
            f"model was trained on, e.g. spib_prefix: \"b=0.0001\"")
    return hits[0][: -len("z_mean_encoder_weight0.npy")]


def _n_frames(path, top=None):
    """Frame count of a .nc without loading coordinates when possible."""
    try:
        from netCDF4 import Dataset
        with Dataset(path) as nc:
            return int(nc.dimensions["frame"].size)
    except Exception:
        import mdtraj as _md
        return int(_md.load(path, top=top).n_frames)


def md_traj_path(md_root, center, temp, layout, traj_name, top_name, top_selection):
    """Resolve (trajectory, topology) for (center, temp).

    legacy    : traj = <root>/rep_<i>/openmm_<T>/<traj_name>
                top  = <root>/rep_<i>/<top_name>   (rep-level, e.g. start_sys.pdb);
                the topology is sliced to top_selection (e.g. 'not water') so its
                atom count matches the stripped trajectory.
    framework : traj = <root>/rep_<i>/T_<T>/<traj_name>
                top  = <root>/rep_<i>/T_<T>/<top_name> (fallback system.gro)
    """
    import glob as _glob
    def _resolve_traj(d):
        p = os.path.join(d, traj_name)
        if os.path.isfile(p):
            return p
        # fallback: every raw production segment, in numeric order (a resumed
        # run writes traj1.nc, traj2.nc, ...; mdtraj.load concatenates a list)
        segs = _glob.glob(os.path.join(d, "traj[1-9]*.nc"))
        if not segs:
            return p
        def _n(x):
            m = re.search(r"traj(\d+)\.nc$", os.path.basename(x))
            return int(m.group(1)) if m else 0
        segs.sort(key=_n)
        return segs if len(segs) > 1 else segs[0]
    if layout == "legacy":
        d = os.path.join(md_root, f"rep_{center}", f"openmm_{temp}")
        top = os.path.join(md_root, f"rep_{center}", top_name)
        return _resolve_traj(d), top
    d = os.path.join(md_root, f"rep_{center}", f"T_{temp}")
    rep = os.path.join(md_root, f"rep_{center}")
    # topology: prefer the T dir, else the rep-level topology (framework runs keep
    # one system.gro / start_sys.pdb per rep, shared across all its temperatures).
    top = os.path.join(d, top_name)
    if not os.path.isfile(top):
        for cand in (os.path.join(d, "system.gro"),
                     os.path.join(rep, top_name),
                     os.path.join(rep, "system.gro"),
                     os.path.join(rep, "start_sys.pdb")):
            if os.path.isfile(cand):
                top = cand
                break
    return _resolve_traj(d), top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="generation.yaml")
    ap.add_argument("--spib-dir", default=None, help="SPIB output dir (overrides config)")
    ap.add_argument("--md-root", default=None, help="MD trajectories root (overrides config)")
    ap.add_argument("--out", default=None, help="output training.pkl (overrides config)")
    ap.add_argument("--scaler-from", default=None,
                    help="a training reference whose scaler to reuse (the "
                         "pickle; its _scaler.json is read beside it). "
                         "Required with --validation.")
    ap.add_argument("--skip-provenance-check", action="store_true",
                    help="project even when amino_provenance.json disagrees "
                         "with the configured topology/selection (the latents "
                         "will not match what the encoder was trained on)")
    ap.add_argument("--raw-latents", action="store_true",
                    help="store spib1/spib2 unstandardized (the old behaviour)")
    ap.add_argument("--spib-prefix", default=None,
                    help="which SPIB run to read when the dir holds several "
                         "(any unique substring, e.g. 'b=0.0001'); overrides "
                         "spib_prefix in the config")
    ap.add_argument("--validation", action="store_true",
                    help="build a validation reference: implies --project-spib and "
                         "keep_frames=null (the whole trajectory). Use --hold-out-training "
                         "(or skip_frames in the config) to exclude the training window.")
    ap.add_argument("--hold-out-training", action="store_true",
                    help="with --validation, build from the frames AFTER the training "
                         "window: per cell, skip the first len(traj_train.nc) frames of "
                         "traj_joined.nc, so validation.pkl shares no frames with training.pkl.")
    ap.add_argument("--project-spib", action="store_true",
                    help="project NEW MD through the trained SPIB (for validation.pkl): "
                         "recompute the training features (amino | pairwise | writhe, "
                         "auto-detected from the producer's feature_manifest.json), apply "
                         "the saved transform, then the trained encoder+decoder for "
                         "spib1/spib2/spib_label. Without this, SPIB latents are read from "
                         "the SPIB output (training.pkl).")
    ap.add_argument("--cuda", action="store_true",
                    help="compute writhe on GPU (writhe feature backend only)")
    a = ap.parse_args()

    import yaml
    import mdtraj as md
    cfg = yaml.safe_load(open(a.config))
    spib_dir = a.spib_dir or cfg["spib_dir"]
    md_root = a.md_root or cfg["md_root"]
    out = a.out or cfg.get("reference_out", os.path.join(spib_dir, "training.pkl"))
    layout = cfg.get("md_layout", "framework")
    top_selection = cfg.get("md_selection", "not water")    # subset topology to match stripped traj
    prot_selection = cfg.get("protein_selection", "protein")
    traj_name = cfg.get("traj_name", "traj_train.nc")
    if a.validation:
        traj_name = cfg.get("validation_traj_name", "traj_joined.nc")
    top_name = cfg.get("topology", "start_sys.pdb")
    keep_frames = cfg.get("keep_frames")                    # cap per traj (align w/ SPIB)
    if a.validation:
        a.project_spib = True
        keep_frames = None                                  # whole trajectory
        print("[ref] --validation: project-spib on, keep_frames ignored")
    skip_frames = cfg.get("skip_frames") or 0               # drop leading frames (held-out tail)
    rg_atoms = str(cfg.get("rg_atoms", "all")).upper()      # all | CA (clustering uses CA)
    if rg_atoms not in ("ALL", "CA"):
        raise SystemExit(f"ERROR: rg_atoms must be 'all' or 'CA', got {rg_atoms!r}")
    # cache the sliced topology per rep (rep-level topology shared across temps)
    _subset_top_cache = {}

    # Fail before the work, not after: the projection takes minutes, and a
    # missing scaler is knowable now.
    if not a.raw_latents and (a.validation or a.project_spib) \
            and not a.scaler_from:
        raise SystemExit(
            "ERROR: --validation / --project-spib needs --scaler-from "
            "<training.pkl> so the projected coordinates share the training "
            "coordinate system (or --raw-latents to store them unstandardized)")

    manifest = load_tm_manifest(spib_dir)
    # feature backend (amino | writhe), stamped into tm_manifest.json by spib-prep
    features_backend = "amino"
    _tmp = os.path.join(spib_dir, "tm_manifest.json")
    if os.path.isfile(_tmp):
        _d = json.load(open(_tmp))
        if isinstance(_d, dict):
            features_backend = str(_d.get("features", "amino")).lower()
    prefix = spib_prefix(os.path.join(spib_dir, "SPIB"),
                         a.spib_prefix or cfg.get("spib_prefix"))
    print(f"[ref] {len(manifest)} trajectories; layout={layout}"
          + (f"; skip_frames={skip_frames}" if skip_frames else "")
          + f"; rg_atoms={rg_atoms}"
          + (f"; keep_frames={keep_frames}" if keep_frames else "")
          + (" [project-spib: trained-SPIB projection]" if a.project_spib else ""))

    # for --project-spib: load the trained SPIB model + feature transform
    spib_model = ref_subtop = features_pkl = scaling_dir = None
    transform_dir = wr_lengths = pw_pairs = None
    wr_equal = False
    descriptor = "amino"
    reduce_mode = "amino"
    pw_atom_type = "CA"
    if a.project_spib:
        spib_model = load_spib_model(prefix)
        # the AMINO features + scaling live in the AMINO colvar dir, which SPIB's
        # config.ini points at (traj_data = <amino_colvar_dir>/colvar_<i>_<T>.npy).
        # Config keys override; else derive from config.ini; else fall back.
        amino_colvar_dir = None
        cfgini = os.path.join(spib_dir, "config.ini")
        if os.path.isfile(cfgini):
            import configparser
            cp = configparser.ConfigParser(allow_no_value=True); cp.optionxform = str
            cp.read(cfgini)
            raw = cp.get("Data", "traj_data", fallback="").replace("[", "").replace("]", "")
            first = raw.split(",")[0].strip()
            if first:
                amino_colvar_dir = os.path.dirname(first)
        transform_dir = cfg.get("feature_transform_dir") or amino_colvar_dir \
            or os.path.join(spib_dir, "spib_inputs")
        # authoritative feature spec = producer's feature_manifest.json (descriptor x
        # reduce). Absent -> AMINO (which writes none), or old writhe (reduce defaults pca).
        fm = {}
        _fmp = os.path.join(transform_dir, "feature_manifest.json")
        if os.path.isfile(_fmp):
            fm = json.load(open(_fmp))
        feat_name = str(fm.get("features", features_backend)).lower()
        descriptor = ("writhe" if "writhe" in feat_name
                      else "pairwise" if "pairwise" in feat_name else "amino")
        reduce_mode = str(fm.get("reduce",
                          "pca" if descriptor == "writhe" else "amino")).lower()

        if descriptor == "writhe":
            wr_lengths = [int(x) for x in fm.get("lengths", [1])]
            wr_equal = bool(fm.get("equal_length_scaling", False))
            print(f"[ref] trained SPIB loaded (decoder {len(spib_model['dec'])} layers); "
                  f"writhe/{reduce_mode} transform={transform_dir} lengths={wr_lengths}")
        elif descriptor == "pairwise":
            pw_atom_type = str(fm.get("atom_type", "CA"))
            pw_pairs = np.asarray(fm.get("pairs"))
            if pw_pairs.ndim != 2:
                raise SystemExit(
                    f"ERROR: pairwise projection needs 'pairs' in {_fmp}; not found")
            print(f"[ref] trained SPIB loaded (decoder {len(spib_model['dec'])} layers); "
                  f"pairwise/{reduce_mode} {pw_atom_type} transform={transform_dir} "
                  f"n_pairs={len(pw_pairs)}")
        else:
            features_pkl = cfg.get("amino_features") or (
                os.path.join(amino_colvar_dir, "amino_selected_features.pkl")
                if amino_colvar_dir else
                os.path.join(spib_dir, "spib_inputs", "amino_selected_features.pkl"))
            scaling_dir = cfg.get("amino_scaling_dir") or (
                amino_colvar_dir or os.path.join(spib_dir, "spib_inputs"))
            print(f"[ref] trained SPIB loaded (decoder {len(spib_model['dec'])} layers); "
                  f"features={os.path.basename(features_pkl)}")

            # What AMINO did, if it recorded it. The feature indices are indices
            # into that topology, computed after that preprocessing, so a
            # mismatch here means the projection would feed the encoder features
            # it was never trained on -- which looks plausible and is wrong.
            _prov_path = os.path.join(os.path.dirname(features_pkl),
                                      "amino_provenance.json")
            if os.path.isfile(_prov_path):
                import json as _json
                with open(_prov_path) as _fh:
                    _prov = _json.load(_fh)
                print(f"[ref] AMINO provenance: {_prov}")
                _mismatch = []
                if _prov.get("topology") not in (None, top_name):
                    _mismatch.append(f"topology {_prov['topology']!r} "
                                     f"vs configured {top_name!r}")
                if _prov.get("selection") not in (None, top_selection):
                    _mismatch.append(f"selection {_prov['selection']!r} "
                                     f"vs configured {top_selection!r}")
                if _prov.get("superpose") not in (None, "own_frame_0"):
                    _mismatch.append(f"superpose {_prov['superpose']!r}, which "
                                     f"this projection does not reproduce")
                if _mismatch and a.skip_provenance_check:
                    print("[ref] WARNING: provenance mismatch, continuing anyway:")
                    for _m in _mismatch:
                        print(f"[ref]   {_m}")
                    _mismatch = []
                if _mismatch:
                    raise SystemExit(
                        "ERROR: the AMINO features were computed differently "
                        "from how this projection would compute them:\n  "
                        + "\n  ".join(_mismatch)
                        + "\nThe projected latents would be wrong. Fix the "
                          "config to match, or pass --skip-provenance-check if "
                          "you are certain.")
            else:
                print("[ref] no amino_provenance.json beside the features; "
                      "assuming the AMINO defaults (system.gro, not water, "
                      "whole + superpose on frame 0)")

    reference = {}
    for e in manifest:
        k = int(e["traj"]); temp = int(e["temp"])
        # center from the colvar filename colvar_<i>_<T>.npy
        m = re.search(r"colvar_(\d+)_\d+", e.get("file", ""))
        center = int(m.group(1)) if m else k
        traj_f, top_f = md_traj_path(md_root, center, temp, layout,
                                     traj_name, top_name, top_selection)
        _tf = traj_f if isinstance(traj_f, list) else [traj_f]
        cell_skip = int(skip_frames)
        if a.hold_out_training:
            _cell_dir = os.path.dirname(_tf[0])
            _tt = os.path.join(_cell_dir, "traj_train.nc")
            if os.path.isfile(_tt):
                cell_skip = max(cell_skip, _n_frames(_tt))
            else:
                print(f"[ref] WARNING --hold-out-training: no traj_train.nc in "
                      f"{_cell_dir}; using skip_frames={skip_frames}")
        if not (all(os.path.isfile(x) for x in _tf) and os.path.isfile(top_f)):
            print(f"[ref] WARNING skip (missing MD): {traj_f}"); continue
        if len(_tf) > 1:
            print(f"[ref]   WARNING {len(_tf)} raw segments "
                  f"({', '.join(os.path.basename(x) for x in _tf)}) concatenated "
                  f"without trimming restart overlaps; run "
                  f"multitemp_aamd/join_trajectories.sh to build traj_joined.nc")

        # load the MD trajectory (both modes need it for rg/dssp/e2e). For the
        # trained-SPIB projection we also keep the not-water subset (the AMINO
        # feature atoms live there), so compute colvars BEFORE protein-slicing.
        if top_f not in _subset_top_cache:
            full = md.load(top_f)
            _subset_top_cache[top_f] = full.atom_slice(full.topology.select(top_selection))
        subtop = _subset_top_cache[top_f]
        t_sub = md.load(traj_f, top=subtop)                  # not-water subset (AMINO space)
        nf = t_sub.n_frames
        if cell_skip:
            if nf <= cell_skip:
                print(f"[ref] WARNING skip (only {nf} frames, skip="
                      f"{cell_skip}): {traj_f}")
                continue
            t_sub = t_sub[cell_skip:]
            nf = t_sub.n_frames
        if keep_frames is not None:
            nf = min(nf, int(keep_frames))
            t_sub = t_sub[:nf]

        if a.project_spib:
            # trained-SPIB projection: feature OPs -> training scaling -> encoder/decoder.
            # Same preprocessing as the producer: molecules whole; AMINO also superposes
            # on frame 0 (writhe and pairwise distances are rigid-invariant, so they don't).
            if t_sub.unitcell_vectors is not None:
                t_sub = t_sub.make_molecules_whole()
            if descriptor == "writhe":
                colvar = writhe_colvar_on_traj(t_sub, transform_dir, wr_lengths, wr_equal,
                                               a.cuda, reduce_mode)
            elif descriptor == "pairwise":
                colvar = pairwise_colvar_on_traj(t_sub, transform_dir, pw_atom_type,
                                                 pw_pairs, reduce_mode)
            else:
                _ca = t_sub.topology.select("name CA")
                if len(_ca):
                    t_sub = t_sub.superpose(t_sub, 0, atom_indices=_ca)
                colvar = amino_colvar_on_traj(t_sub, features_pkl, subtop, scaling_dir)
            z = colvar_to_latent(colvar, spib_model)
            spib1spib2 = z
            spib_label = np.asarray(spib_labels_from_latent(z, spib_model))
        else:
            # training.pkl: read SPIB's own representations + labels for this traj
            spib1spib2 = np.load(f"{prefix}traj{k}_mean_representation0.npy")
            labels = np.load(f"{prefix}traj{k}_labels0.npy")
            spib_label = np.asarray(spib_labels_unique(labels))

        # protein-only for rg/dssp/e2e
        t = t_sub.atom_slice(t_sub.topology.select(prot_selection))
        # align frame counts (use the min); warn on mismatch
        n = min(t.n_frames, len(spib1spib2), len(spib_label))
        if not (t.n_frames == len(spib1spib2) == len(spib_label)):
            print(f"[ref] NOTE T={temp} center={center}: frame counts differ "
                  f"(MD {t.n_frames}, spib {len(spib1spib2)}, labels {len(spib_label)}) "
                  f"-> using first {n}")
        t = t[:n]
        rg = md.compute_rg(t.atom_slice(t.topology.select("name CA"))
                           if rg_atoms == "CA" else t)
        asph = md.asphericity(t)
        ca = t.topology.select("name CA")
        e2e = md.compute_distances(t, [[ca[0], ca[-1]]])[:, 0] if len(ca) >= 2 else np.full(n, np.nan)
        dssp = md.compute_dssp(t, simplified=False)          # (n, n_res) 8-state codes

        reference.setdefault(temp, {})[center] = {
            "rg": rg[:n], "e2e": e2e[:n], "asph": asph[:n],
            "dssp": dssp[:n],
            "spib1": spib1spib2[:n, 0], "spib2": spib1spib2[:n, 1],
            "spib_label": spib_label[:n],
            "_traj": traj_f, "_top": top_f, "_top_selection": top_selection,
            "_frame": np.arange(cell_skip, cell_skip + n),
        }
        print(f"[ref] T={temp} center={center}: {n} frames")

    # ---- standardize the latents -----------------------------------------
    # The scaler is the TRAINING reference's pooled mean and std. A
    # validation reference reuses it instead of computing its own: two
    # scalers would put the two ensembles in two coordinate systems while
    # labelling both SPIB_1 and SPIB_2.
    if not a.raw_latents:
        if a.scaler_from:
            sp = os.path.splitext(a.scaler_from)[0] + "_scaler.json"
            if not os.path.isfile(sp):
                raise SystemExit(
                    f"ERROR: no scaler at {sp}. Build the training reference "
                    f"first, or pass --raw-latents.")
            with open(sp) as fh:
                sc = json.load(fh)
            mean, std = np.asarray(sc["mean"]), np.asarray(sc["std"])
            print(f"[ref] scaler from {os.path.basename(sp)}: "
                  f"mean {mean.round(4)} std {std.round(4)}")
        elif a.validation or a.project_spib:
            raise SystemExit(
                "ERROR: --validation needs --scaler-from <training.pkl> so the "
                "projected coordinates share the training coordinate system "
                "(or --raw-latents to store them unstandardized)")
        else:
            pooled = np.concatenate([
                np.column_stack([reference[T][c]["spib1"],
                                 reference[T][c]["spib2"]])
                for T in reference for c in reference[T]])
            mean, std = pooled.mean(axis=0), pooled.std(axis=0)
            std[std == 0] = 1.0
            print(f"[ref] scaler from this reference: "
                  f"mean {mean.round(4)} std {std.round(4)}")
        for T in reference:
            for c in reference[T]:
                e = reference[T][c]
                for i, key in enumerate(("spib1", "spib2")):
                    e[key] = ((np.asarray(e[key], dtype=np.float64) - mean[i])
                              / std[i]).astype(np.float32)
        sp_out = os.path.splitext(out)[0] + "_scaler.json"
        with open(sp_out, "w") as fh:
            json.dump({"mean": mean.tolist(), "std": std.tolist(),
                       "source": os.path.basename(a.scaler_from)
                       if a.scaler_from else "self"}, fh, indent=1)
        print(f"[ref] wrote {sp_out}")

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(reference, fh)
    ntemp = len(reference); ntraj = sum(len(v) for v in reference.values())
    print(f"[ref] wrote {out}  ({ntemp} temps, {ntraj} trajectories, format 1)")


if __name__ == "__main__":
    main()
