"""
build_reference.py  --  module 5 (generation_and_backmapping)

Builds the backmapping reference (training.pkl) in FORMAT 1:
    Dict[temp][idx][prop]
where temp is one of the MD temperatures (int), idx is the cluster-center index
(0-9), and prop holds per-frame, frame-aligned arrays:
    rg        radius of gyration (nm)                 md.compute_rg
    e2e       end-to-end CA(first)-CA(last) distance  md.compute_distances
    asph      asphericity                             md.asphericity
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


def load_tm_manifest(spib_dir):
    """Read the SPIB tm_manifest.json: the (traj -> temp, center) mapping."""
    with open(os.path.join(spib_dir, "tm_manifest.json")) as fh:
        data = json.load(fh)
    return data["trajectories"] if isinstance(data, dict) else data


def spib_prefix(spib_subdir):
    hits = glob.glob(os.path.join(spib_subdir, "*_z_mean_encoder_weight0.npy"))
    if not hits:
        raise FileNotFoundError(f"no SPIB output in {spib_subdir}")
    return hits[0][: -len("z_mean_encoder_weight0.npy")]


def md_traj_path(md_root, center, temp, layout, traj_name, top_name, top_selection):
    """Resolve (trajectory, topology) for (center, temp).

    legacy    : traj = <root>/rep_<i>/openmm_<T>/<traj_name>
                top  = <root>/rep_<i>/<top_name>   (rep-level, e.g. start_sys.pdb);
                the topology is sliced to top_selection (e.g. 'not water') so its
                atom count matches the stripped trajectory.
    framework : traj = <root>/rep_<i>/T_<T>/<traj_name>
                top  = <root>/rep_<i>/T_<T>/<top_name> (fallback system.gro)
    """
    if layout == "legacy":
        traj = os.path.join(md_root, f"rep_{center}", f"openmm_{temp}", traj_name)
        top = os.path.join(md_root, f"rep_{center}", top_name)
        return traj, top
    d = os.path.join(md_root, f"rep_{center}", f"T_{temp}")
    top = os.path.join(d, top_name)
    if not os.path.isfile(top):
        top = os.path.join(d, "system.gro")
    return os.path.join(d, traj_name), top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="generation.yaml")
    ap.add_argument("--spib-dir", default=None, help="SPIB output dir (overrides config)")
    ap.add_argument("--md-root", default=None, help="MD trajectories root (overrides config)")
    ap.add_argument("--out", default=None, help="output training.pkl (overrides config)")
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
    traj_name = cfg.get("traj_name", "traj1.nc")
    top_name = cfg.get("topology", "start_sys.pdb")
    keep_frames = cfg.get("keep_frames")                    # cap per traj (align w/ SPIB)
    # cache the sliced topology per rep (rep-level topology shared across temps)
    _subset_top_cache = {}

    manifest = load_tm_manifest(spib_dir)
    prefix = spib_prefix(os.path.join(spib_dir, "SPIB"))
    print(f"[ref] {len(manifest)} trajectories; layout={layout}")

    reference = {}
    for e in manifest:
        k = int(e["traj"]); temp = int(e["temp"])
        # center from the colvar filename colvar_<i>_<T>.npy
        m = re.search(r"colvar_(\d+)_\d+", e.get("file", ""))
        center = int(m.group(1)) if m else k
        traj_f, top_f = md_traj_path(md_root, center, temp, layout,
                                     traj_name, top_name, top_selection)
        if not (os.path.isfile(traj_f) and os.path.isfile(top_f)):
            print(f"[ref] WARNING skip (missing MD): {traj_f}"); continue

        # SPIB latents + labels for this traj
        spib1spib2 = np.load(f"{prefix}traj{k}_mean_representation0.npy")  # (nf, 2)
        labels = np.load(f"{prefix}traj{k}_labels0.npy")                  # (nf, nstates)
        spib_label = np.asarray(spib_labels_unique(labels))

        # MD observables -- load traj against the selection-subset of the topology
        # so the topology atom count matches the stripped trajectory.
        if top_f not in _subset_top_cache:
            full = md.load(top_f)
            _subset_top_cache[top_f] = full.atom_slice(full.topology.select(top_selection))
        subtop = _subset_top_cache[top_f]
        t = md.load(traj_f, top=subtop)
        sel = t.topology.select(prot_selection)
        t = t.atom_slice(sel)
        nf = t.n_frames
        if keep_frames is not None:
            nf = min(nf, int(keep_frames))
            t = t[:nf]
        # align frame counts across SPIB + MD (use the min); warn on mismatch
        n = min(nf, len(spib1spib2), len(spib_label))
        if not (nf == len(spib1spib2) == len(spib_label)):
            print(f"[ref] NOTE T={temp} center={center}: frame counts differ "
                  f"(MD {nf}, spib {len(spib1spib2)}, labels {len(spib_label)}) "
                  f"-> using first {n}")
        t = t[:n]
        rg = md.compute_rg(t)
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
            "_frame": np.arange(n),
        }
        print(f"[ref] T={temp} center={center}: {n} frames")

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(reference, fh)
    ntemp = len(reference); ntraj = sum(len(v) for v in reference.values())
    print(f"[ref] wrote {out}  ({ntemp} temps, {ntraj} trajectories, format 1)")


if __name__ == "__main__":
    main()
