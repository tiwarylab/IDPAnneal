"""
backmap.py  --  module 5 (generation_and_backmapping)

Latent-space nearest-neighbour backmapping. For each TM-generated IB point (per
generation temperature), find the nearest training-MD reference frame in the
SHARED standardized SPIB latent space (within a distance cutoff), and adopt that
real frame's properties. Produces idpanneal_<seed>.pkl in FORMAT 2:
    Dict[temp][prop]
with the same property names as the reference (rg, e2e, asph, dssp, spib1,
spib2, spib_label) plus:
    eps   the acceptance distance in latent space (backmapping error) per frame

Both the generated latents and the reference latents are standardized with the
SAME training-MD scaler before the nearest-neighbour query, so the match is in a
common space.

Optionally (--emit-structures) the matched reference frames are pulled from the
source MD trajectories (via the reference's _traj/_top/_frame provenance) and
written as one structure trajectory per temperature.
"""

import os
import re
import glob
import pickle
import argparse
import numpy as np
from collections import defaultdict


CONDITION = re.compile(r"^T=(?P<temp>[-+0-9.eE]+)_P=(?P<press>[-+0-9.eE]+)$")


def coordinate_channel(target):
    target = np.asarray(target)
    if target.ndim == 2:
        return target
    if target.ndim == 3:
        return target[:, 0, :]
    raise ValueError(f"unexpected generated target shape: {target.shape}")


def load_generated(samples_dir):
    """Generated latents per temperature, from sample_tm's T=*_P=*/*.npz."""
    batches = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(samples_dir, "T=*_P=*", "*.npz"))):
        m = CONDITION.match(os.path.basename(os.path.dirname(path)))
        if m is None:
            continue
        temp = float(m["temp"])
        with np.load(path, allow_pickle=False) as data:
            if "target" in data:
                batches[temp].append(coordinate_channel(data["target"]))
    return {t: np.concatenate(v) for t, v in batches.items()}


def pool_reference(reference):
    """Flatten the format-1 reference into pooled per-frame arrays + provenance.
    Returns the stacked latents (raw), the per-property pooled arrays, and the
    (traj, top, frame) provenance per pooled frame."""
    lat, props, prov = [], defaultdict(list), []
    prop_keys = None
    for temp in sorted(reference):
        for center in sorted(reference[temp]):
            d = reference[temp][center]
            n = len(d["spib1"])
            lat.append(np.stack([d["spib1"], d["spib2"]], axis=1))
            if prop_keys is None:
                prop_keys = [k for k in d if not k.startswith("_")]
            for k in prop_keys:
                props[k].append(np.asarray(d[k])[:n])
            sel = d.get("_top_selection")
            for fi in range(n):
                prov.append((d["_traj"], d["_top"], sel, int(d["_frame"][fi])))
    latents = np.concatenate(lat)
    pooled = {}
    for k in prop_keys:
        parts = props[k]
        pooled[k] = (np.concatenate(parts) if np.asarray(parts[0]).ndim == 1
                     else np.concatenate(parts, axis=0))
    return latents, pooled, prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--samples-dir", required=True, help="sample_tm output (T=*_P=*/)")
    ap.add_argument("--reference", required=True, help="training.pkl")
    ap.add_argument("--out", required=True, help="idpanneal_<seed>.pkl")
    ap.add_argument("--emit-structures", action="store_true",
                    help="also write matched frames as a structure trajectory per temp")
    ap.add_argument("--structures-dir", default=None)
    a = ap.parse_args()

    import yaml
    from scipy.spatial import cKDTree
    cfg = yaml.safe_load(open(a.config))
    max_dist = float(cfg.get("backmap_max_distance", 0.5))

    reference = pickle.load(open(a.reference, "rb"))
    ref_latents, pooled, prov = pool_reference(reference)

    # shared standardization (training-MD scaler) applied to BOTH spaces
    mean = ref_latents.mean(axis=0)
    std = ref_latents.std(axis=0)
    std[std == 0] = 1.0
    ref_std = (ref_latents - mean) / std
    tree = cKDTree(ref_std)

    generated = load_generated(a.samples_dir)
    print(f"[backmap] {len(generated)} generation temps; "
          f"reference {len(ref_latents)} frames; cutoff {max_dist}")

    prop_keys = [k for k in pooled]
    out = {}
    emit = defaultdict(list)   # temp -> list of pooled frame indices (for structures)
    for temp in sorted(generated):
        g = generated[temp]
        g_std = (g - mean) / std                 # generated are standardized the same way
        dist, idx = tree.query(g_std)
        accept = dist <= max_dist
        sel = idx[accept]
        entry = {k: (np.asarray(pooled[k])[sel]) for k in prop_keys}
        entry["eps"] = dist[accept]              # backmapping error (acceptance distance)
        out[int(round(temp))] = entry
        if a.emit_structures:
            emit[int(round(temp))] = sel
        print(f"[backmap] T={temp:g}: {accept.sum()}/{len(g)} accepted "
              f"(frac {accept.mean():.3f}, mean eps {dist[accept].mean():.3f})"
              if accept.any() else f"[backmap] T={temp:g}: 0 accepted (raise cutoff)")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as fh:
        pickle.dump(out, fh)
    print(f"[backmap] wrote {a.out} (format 2, {len(out)} temps)")

    # optional: pull matched frames from source MD into a structure trajectory
    if a.emit_structures:
        import mdtraj as md
        sdir = a.structures_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)),
                                                 "backmapped_structures")
        os.makedirs(sdir, exist_ok=True)
        for temp, sel in emit.items():
            frames = []
            # group matched frames by source trajectory to load each once
            by_traj = defaultdict(list)
            for pooled_i in sel:
                tf, tp, tsel, fr = prov[pooled_i]
                by_traj[(tf, tp, tsel)].append(fr)
            for (tf, tp, tsel), frs in by_traj.items():
                top = md.load(tp)
                if tsel:
                    top = top.atom_slice(top.topology.select(tsel))
                    t = md.load(tf, top=top)
                else:
                    t = md.load(tf, top=tp)
                frames.append(t[frs])
            if frames:
                full = frames[0] if len(frames) == 1 else frames[0].join(frames[1:])
                full.save_dcd(os.path.join(sdir, f"backmapped_T{temp}.dcd"))
                full[0].save_pdb(os.path.join(sdir, f"backmapped_T{temp}_top.pdb"))
                print(f"[backmap] structures T={temp}: {full.n_frames} frames -> {sdir}")


if __name__ == "__main__":
    main()
