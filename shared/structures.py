"""Extract per-state representative structures as aligned PDBs (idp-env).

Companion to shared/render.py: structures.py pulls the frames, render.py draws
them. Two environments (mdtraj here, PyMOL there), so two scripts in shared/.

Two sources, which correspond to two meanings of "what does state N look like":

  Option A -- structures from the reference MD. The state is a region of SPIB
  latent space; its exemplars are the MD frames assigned to it. Generation does
  not enter. Sources:
    --from-spib <dt_dir>          SPIB screening output (per-frame labels); works
                                  during dt selection, BEFORE training.pkl exists
    --from-pickle training.pkl    the promoted reference (spib_label + provenance)

  Option B -- structures the model produced. The generated latents were matched
  (backmapped) to real MD frames; B pulls THOSE frames for the generated frames
  in state N. Shows what the generator rendered for the state, which can differ
  from the raw MD subset if it over/under-samples part of it. Source:
    --from-pickle idpanneal_<seed>.pkl  with  --prov <backmapped_structures dir>
                                  (backmap.py --emit-provenance writes the
                                  per-row traj/top/selection/frame .npz)

Grouping:
  --by state         both A and B (B pools its generated frames over temperature)
  --by state,temp    B ONLY -- generation is run per temperature, so "state N at
                     temp X" is a distinct generated sub-ensemble. For A the
                     structures do not depend on T (only the populations do), so
                     --by state,temp is rejected for an A source.

Selection per group: random N (default 20) or medoid (the N most central frames).
Output: one aligned multi-model PDB per group (state_<N>.pdb, or
state_<N>_T<temp>.pdb for B state,temp), superposed on the group medoid over
--fit-selection so it opens pre-aligned in PyMOL/VMD/Chimera. --split also writes
each frame as its own PDB. A manifest records availability, the medoid model, and
per-model provenance.

    "$MAMBA_BIN" run -p <framework>/learning_thermodynamics/tools/idp-env \\
        python shared/structures.py <source> --md-root <...> --out <dir> [options]
"""
import argparse
import configparser
import glob
import json
import os
import pickle
import re
import sys

import numpy as np

try:
    import mdtraj as md
except Exception as exc:                                    # pragma: no cover
    sys.exit(f"structures.py needs mdtraj; run it in idp-env. import error: {exc}")


# --------------------------------------------------------------------------- #
# frame references: (state, temp, traj, top, top_selection, frame)
# --------------------------------------------------------------------------- #
def _md_path(md_root, center, temp, traj_name, layout="framework"):
    """Resolve a trajectory for (center, temp); framework layout by default,
    with the raw-segment fallback build_reference uses."""
    if layout == "legacy":
        d = os.path.join(md_root, f"rep_{center}", f"openmm_{temp}")
    else:
        d = os.path.join(md_root, f"rep_{center}", f"T_{temp}")
    p = os.path.join(d, traj_name)
    if os.path.isfile(p):
        return p, d
    segs = sorted(glob.glob(os.path.join(d, "traj[1-9]*.nc")),
                  key=lambda x: int(re.search(r"traj(\d+)\.nc$", os.path.basename(x)).group(1)))
    return (segs if len(segs) > 1 else (segs[0] if segs else p)), d


def _spib_prefix(spib_dir):
    hits = sorted(glob.glob(os.path.join(spib_dir, "SPIB", "*_z_mean_encoder_weight0.npy")))
    if not hits:
        sys.exit(f"structures.py: no SPIB output under {spib_dir}/SPIB")
    base = hits[0][: -len("z_mean_encoder_weight0.npy")]
    return base


def _compact_states(onehot_list):
    """One-hot per-traj labels -> global compact state id per frame, consistent
    across trajectories (sorted unique), matching the reference's numbering."""
    raw = [np.where(oh == 1)[1] if oh.ndim == 2 else oh.astype(int) for oh in onehot_list]
    uniq = sorted(set(int(x) for a in raw for x in a))
    remap = {s: i for i, s in enumerate(uniq)}
    return [np.array([remap[int(x)] for x in a]) for a in raw]


def refs_from_spib(dt_dir, md_root, traj_name, topology, selection, layout):
    """Option A, screening. Per-frame (state, temp, traj, top, sel, frame) from a
    dt_<N>/ SPIB output. Frame j of trajectory k maps to MD frame j (AMINO writes
    colvars over all frames, stride=1)."""
    cfg = configparser.ConfigParser(allow_no_value=True); cfg.optionxform = str
    cfg.read(os.path.join(dt_dir, "config.ini"))
    raw = cfg.get("Data", "traj_data").replace("[", "").replace("]", "").split(",")
    colvars = [os.path.basename(p.strip()) for p in raw]
    prefix = _spib_prefix(dt_dir)
    # provenance for topology/selection if present beside the colvars
    prov = {}
    for amp in glob.glob(os.path.join(os.path.dirname(dt_dir), "**", "amino_provenance.json"),
                         recursive=True)[:1]:
        prov = json.load(open(amp))
    topology = topology or prov.get("topology", "system.gro")
    selection = selection or prov.get("selection", "not water")

    onehots, meta = [], []
    for k, cv in enumerate(colvars):
        m = re.search(r"colvar_(\d+)_(\d+)\.npy", cv)
        if not m:
            print(f"[struct] WARNING unparseable colvar name {cv}; skipping traj {k}"); continue
        center, temp = int(m.group(1)), int(m.group(2))
        lp = f"{prefix}traj{k}_labels0.npy"
        if not os.path.isfile(lp):
            print(f"[struct] WARNING no labels for traj {k} ({lp})"); continue
        onehots.append(np.load(lp)); meta.append((center, temp))
    states_per_traj = _compact_states(onehots)

    refs = []
    for (center, temp), states in zip(meta, states_per_traj):
        traj, d = _md_path(md_root, center, temp, traj_name, layout)
        top = os.path.join(d, topology)
        if not os.path.isfile(top):
            top = os.path.join(md_root, f"rep_{center}", topology)
        for j, s in enumerate(states):
            refs.append((int(s), temp, traj, top, selection, j))
    return refs


def refs_from_training(pkl, by_temp=False):
    """Option A, promoted. Per-frame refs from training.pkl (format 1:
    dict[temp][idx] with spib_label + _traj/_top/_top_selection/_frame)."""
    data = pickle.load(open(pkl, "rb"))
    refs = []
    for temp in data:
        try:
            T = int(temp)
        except (TypeError, ValueError):
            continue
        for idx in data[temp]:
            cell = data[temp][idx]
            lab = np.asarray(cell["spib_label"])
            tr, tp = cell["_traj"], cell["_top"]
            sel = cell.get("_top_selection")
            fr = np.asarray(cell["_frame"])
            for i, s in enumerate(lab):
                refs.append((int(s), T, tr, tp, sel, int(fr[i])))
    return refs


def refs_from_generated(pkl, prov_dir):
    """Option B. Per-frame refs from idpanneal_<seed>.pkl (format 2:
    dict[temp][prop], has spib_label) + the per-temp provenance .npz that
    backmap.py --emit-provenance writes (traj/top/top_selection/frame aligned to
    the pickle rows)."""
    data = pickle.load(open(pkl, "rb"))
    refs = []
    for temp in data:
        try:
            T = int(temp)
        except (TypeError, ValueError):
            continue
        lab = np.asarray(data[temp]["spib_label"])
        pf = os.path.join(prov_dir, f"backmapped_T{T}_prov.npz")
        if not os.path.isfile(pf):
            print(f"[struct] WARNING no provenance for T={T} ({pf}); skipping"); continue
        p = np.load(pf, allow_pickle=True)
        traj, top, sel, frame = p["traj"], p["top"], p["top_selection"], p["frame"]
        if not (len(traj) == len(lab)):
            print(f"[struct] WARNING T={T}: provenance rows {len(traj)} != pickle rows "
                  f"{len(lab)}; skipping"); continue
        for i, s in enumerate(lab):
            tj = traj[i].tolist() if hasattr(traj[i], "tolist") else traj[i]
            tp = top[i].tolist() if hasattr(top[i], "tolist") else top[i]
            sv = sel[i]
            refs.append((int(s), T, tj, tp,
                         (None if sv in ("", None) else str(sv)), int(frame[i])))
    return refs


# --------------------------------------------------------------------------- #
# grouping, selection, extraction
# --------------------------------------------------------------------------- #
def group_refs(refs, by):
    groups = {}
    for s, temp, tr, tp, sel, fr in refs:
        key = (s,) if by == "state" else (s, temp)
        groups.setdefault(key, []).append((tr, tp, sel, fr))
    return groups


def _load_frame_stack(members, cache):
    """Load the chosen frames into one Trajectory, reduced to PROTEIN on a single
    shared topology.
    members: list of (traj, top, sel, frame).

    Each cell is loaded with its own `sel` topology (to match that cell's .nc atom
    count), then reduced to protein and rebuilt onto one shared protein topology.
    Per-replica solvation differs -- box size varies in GROMACS prep, so the number
    of ions in 'not water' differs across cells -- which otherwise makes the
    cross-cell join fail on mismatched atom counts / topologies. Protein is the
    same everywhere, and representative structures are protein-only anyway."""
    frames = []
    shared_protein_top = None
    for tr, tp, sel, fr in members:
        key = (tp, sel)
        if key not in cache:
            full = md.load(tp)
            sub = full.atom_slice(full.topology.select(sel)) if sel else full
            prot = sub.topology.select("protein")
            cache[key] = (sub.topology, prot)
        subtop, prot = cache[key]
        tfiles = tr if isinstance(tr, list) else [tr]
        t = md.load(tfiles, top=subtop)
        if fr >= t.n_frames:
            print(f"[struct] WARNING frame {fr} >= {t.n_frames} in {tfiles}; skipping")
            continue
        psub = t[fr].atom_slice(prot)
        if shared_protein_top is None:
            shared_protein_top = psub.topology
        # rebuild on the shared topology so every frame is join-compatible
        frames.append(md.Trajectory(psub.xyz, shared_protein_top))
    if not frames:
        return None
    stack = frames[0] if len(frames) == 1 else frames[0].join(frames[1:])
    return stack


def _medoid(stack, fit_idx):
    """Index (0-based) of the frame with smallest mean RMSD to the others, over
    fit_idx atoms."""
    n = stack.n_frames
    if n < 3:
        return 0
    D = np.zeros((n, n))
    for i in range(n):
        D[i] = md.rmsd(stack, stack, i, atom_indices=fit_idx)
    return int(np.argmin(D.mean(axis=1)))


def select(members, mode, n, seed, cache):
    """Return (chosen_members, stack_aligned_or_None, medoid_model_index).
    random: n random members (cheap). medoid: the n most central (needs a load)."""
    rng = np.random.default_rng(seed)
    if mode == "random" or len(members) <= n:
        idx = rng.permutation(len(members))[:n] if len(members) > n else np.arange(len(members))
        chosen = [members[i] for i in sorted(idx)]
        return chosen, None, None
    # medoid mode: load all, rank by centrality, keep the n nearest the medoid
    stack = _load_frame_stack(members, cache)
    if stack is None:
        return [], None, None
    fit_idx = stack.topology.select("name CA")
    D = np.zeros((stack.n_frames, stack.n_frames))
    for i in range(stack.n_frames):
        D[i] = md.rmsd(stack, stack, i, atom_indices=fit_idx)
    order = np.argsort(D.mean(axis=1))[:n]
    chosen = [members[i] for i in sorted(order)]
    return chosen, None, None


def extract(groups, out_dir, select_mode, n, seed, fit_selection, split, by):
    os.makedirs(out_dir, exist_ok=True)
    cache = {}
    manifest = []
    for key in sorted(groups):
        members = groups[key]
        chosen, _, _ = select(members, select_mode, n, seed, cache)
        if not chosen:
            continue
        stack = _load_frame_stack(chosen, cache)
        if stack is None:
            continue
        fit_idx = stack.topology.select(fit_selection)
        if len(fit_idx) == 0:
            print(f"[struct] WARNING fit-selection '{fit_selection}' matched no atoms; "
                  f"using 'name CA'")
            fit_idx = stack.topology.select("name CA")
        med = _medoid(stack, fit_idx)
        stack.superpose(stack, med, atom_indices=fit_idx)
        name = f"state_{key[0]}" if by == "state" else f"state_{key[0]}_T{key[1]}"
        out_pdb = os.path.join(out_dir, name + ".pdb")
        stack.save_pdb(out_pdb)
        if split:
            sd = os.path.join(out_dir, name); os.makedirs(sd, exist_ok=True)
            for mi in range(stack.n_frames):
                tr, tp, sel, fr = chosen[mi]
                T = key[1] if by != "state" else "_"
                stack[mi].save_pdb(os.path.join(
                    sd, f"m{mi:02d}_T{T}_f{fr}.pdb"))
        manifest.append({
            "group": name, "state": key[0],
            "temp": (key[1] if by != "state" else None),
            "available": len(members), "selected": stack.n_frames,
            "medoid_model": med, "output": out_pdb,
            "provenance": [{"traj": (m[0] if not isinstance(m[0], list) else m[0][0]),
                            "frame": m[3]} for m in chosen],
        })
        print(f"[struct] {name}: {len(members)} available -> {stack.n_frames} selected, "
              f"medoid model {med} -> {os.path.basename(out_pdb)}", flush=True)
    mpath = os.path.join(out_dir, "structures_manifest.json")
    json.dump(manifest, open(mpath, "w"), indent=2)
    print(f"[struct] {len(manifest)} group(s); manifest -> {mpath}")


def main():
    ap = argparse.ArgumentParser(description="Per-state representative structures (aligned PDBs).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-spib", metavar="DT_DIR",
                     help="SPIB screening dir (holds SPIB/, config.ini) -- Option A, "
                          "works before training.pkl")
    src.add_argument("--from-pickle", metavar="PKL",
                     help="training.pkl (Option A) or idpanneal_<seed>.pkl (Option B, "
                          "with --prov)")
    ap.add_argument("--prov", default=None,
                    help="Option B: backmapped_structures dir with backmapped_T<temp>_prov.npz")
    ap.add_argument("--md-root", default=None,
                    help="MD root (rep_<i>/T_<T>/...) -- required for --from-spib")
    ap.add_argument("--traj-name", default="traj_train.nc",
                    help="trajectory AMINO read (default traj_train.nc)")
    ap.add_argument("--topology", default=None, help="topology filename (default from provenance)")
    ap.add_argument("--selection", default=None, help="MD atom selection (default from provenance)")
    ap.add_argument("--layout", choices=["framework", "legacy"], default="framework")
    ap.add_argument("--out", required=True)
    ap.add_argument("--by", choices=["state", "state,temp"], default="state")
    ap.add_argument("--select", choices=["random", "medoid"], default="random")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--fit-selection", default="name CA")
    ap.add_argument("--split", action="store_true",
                    help="also write each selected frame as its own PDB under state_<N>/")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    is_B = bool(a.from_pickle and a.prov)
    if a.by == "state,temp" and not is_B:
        sys.exit("structures.py: --by state,temp is only meaningful for Option B "
                 "(generated frames, --from-pickle idpanneal + --prov). For an MD "
                 "source the per-state structures do not depend on temperature; use --by state.")

    if a.from_spib:
        if not a.md_root:
            sys.exit("structures.py: --from-spib needs --md-root")
        refs = refs_from_spib(a.from_spib, a.md_root, a.traj_name,
                              a.topology, a.selection, a.layout)
    elif a.prov:
        refs = refs_from_generated(a.from_pickle, a.prov)
    else:
        refs = refs_from_training(a.from_pickle)

    if not refs:
        sys.exit("structures.py: no frames resolved from the source")
    groups = group_refs(refs, a.by)
    print(f"[struct] {len(refs)} frames -> {len(groups)} group(s) by {a.by}")
    extract(groups, a.out, a.select, a.n, a.seed, a.fit_selection, a.split, a.by)


if __name__ == "__main__":
    main()
