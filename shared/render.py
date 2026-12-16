"""Batch-render conformational ensembles to publication PNGs with PyMOL.

A "group" is one ensemble, drawn as one cartoon: the medoid frame (closest to
the group mean by pairwise RMSD over the fit selection) in colour, the other
frames pale behind it, so the image shows a representative structure and the
spread around it. A group can be supplied three ways:
  - a multi-model PDB file                       (each model is a frame)
  - a directory of single-frame PDBs, with --per-dir   (each PDB is a frame;
    e.g. a per-state dir of frame_NN_repR_T<temp>_f<idx>.pdb)
  - a DCD trajectory + topology                  (backmap.py --emit-structures
    writes backmapped_T<temp>.dcd + backmapped_T<temp>_top.pdb per temperature)
A single-model PDB is drawn on its own.

PyMOL is kept out of idp-env so its Qt/OpenGL stack does not perturb the
pipeline envs; render.py runs in its own env:

    "$MAMBA_BIN" create -p <framework>/shared/tools/pymol-env \\
        -c conda-forge pymol-open-source -y
    "$MAMBA_BIN" run -p <framework>/shared/tools/pymol-env \\
        python shared/render.py <inputs> --out <dir> [options]

Grouping (by state, by temperature, or both) and frame selection (random /
medoid / spread) are shared/structures.py's job; render.py renders whatever
groups it is handed, one PNG per input file.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

try:
    import pymol
    from pymol import cmd
except Exception as exc:                                    # pragma: no cover
    sys.exit(f"render.py needs PyMOL; run it in the pymol-env "
             f"(see the module header). import error: {exc}")

# A default qualitative palette, cycled across inputs with --palette. Chosen to
# stay distinct in greyscale and for red-green deficiency.
PALETTE = ["#2E6F9E", "#C0392B", "#1F9E8C", "#D1651C",
           "#8C5AA8", "#7A8B99", "#B8860B", "#4F5D6B", "#B5478C"]


def publication_settings(ray_trace_mode=0, cartoon_sampling=20, bg_opaque=False):
    """The render quality/appearance settings, applied once per session.

    antialias 4        supersampled edges -- a ribbon silhouette is where
                       jaggies are unmistakable
    cartoon_sampling   how finely the ribbon spline is diced; the default
                       facets a curve at figure size
    ray_shadows off    a shadow on a lone molecule on white adds a false
                       sense of a light source
    depth_cue/fog off  a flat, evenly lit object reproduces the same on
                       coated or uncoated paper
    ray_trace_mode 0   no outline: the cartoon's own edges are the shape
    """
    cmd.set("ray_opaque_background", 1 if bg_opaque else 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("ambient", 0.22)
    cmd.set("specular", 0.15)
    cmd.set("antialias", 4)
    cmd.set("ray_trace_mode", ray_trace_mode)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("ray_trace_fog", 0)
    cmd.set("cartoon_sampling", cartoon_sampling)
    cmd.set("ribbon_sampling", cartoon_sampling)
    cmd.set("cartoon_discrete_colors", 0)
    cmd.set("hash_max", 300)


def medoid_frame(obj, n, sel="name CA"):
    """Frame with the smallest mean pairwise RMSD to the others (Kabsch),
    over `sel`. The group's typical structure has to BE one of the frames;
    an averaged coordinate set has broken geometry no frame visited.
    Returns (1-based medoid state, mean pairwise RMSD)."""
    coords = []
    for i in range(1, n + 1):
        coords.append(np.array(
            cmd.get_model(f"{obj} and {sel}", state=i).get_coord_list()))
    X = np.array(coords)
    if X.ndim != 3 or X.shape[1] == 0:
        return 1, 0.0                                      # nothing to compare
    X = X - X.mean(axis=1, keepdims=True)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            H = X[i].T @ X[j]
            U, S, Vt = np.linalg.svd(H)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            R = Vt.T @ np.diag([1, 1, d]) @ U.T
            r = np.sqrt(((X[j] - X[i] @ R.T) ** 2).sum(axis=1).mean())
            D[i, j] = D[j, i] = r
    return int(np.argmin(D.mean(axis=1))) + 1, float(D.mean())


def _hex_rgb(h):
    return [int(h[k:k + 2], 16) / 255 for k in (1, 3, 5)]


def render_group(name, files, out_png, hero_hex, n_pale=None, fit_sel="name CA",
                 highlight="medoid", scale=None, ray=1800, dpi=600, top=None,
                 pale_ss=False):
    """Render one group (multi-model PDB, dir of single-frame PDBs, or DCD) to
    a single cartoon PNG. Returns a manifest dict."""
    n = load_group(files, top=top)

    # fit selection with a safe fallback (a bad selection matches nothing)
    sel = fit_sel
    if cmd.count_atoms(f"reps and ({sel})") == 0:
        print(f"[render] WARNING fit-selection '{sel}' matched no atoms in "
              f"{name}; falling back to 'name CA'")
        sel = "name CA"

    med, spread = (1, 0.0)
    if n > 1 and highlight == "medoid":
        med, spread = medoid_frame("reps", n, sel=sel)
    elif highlight == "first":
        med = 1

    # superpose on the chosen frame over `sel`, so the pale cloud shows the
    # ensemble's internal spread, not arbitrary positions in the box
    if n > 1:
        cmd.intra_fit(f"reps and ({sel})", med)
    cmd.split_states("reps")
    cmd.delete("reps")
    objs = sorted(cmd.get_object_list("all"))
    hero = [o for o in objs if o.endswith(f"{med:04d}")]
    hero = hero[0] if hero else objs[0]

    cmd.hide("everything")
    cmd.dss()

    # the ensemble backdrop: a subset drawn as thin pale tubes (no helix
    # ribbons competing with the hero), subordinate but still legible
    others = [o for o in objs if o != hero]
    if highlight == "none":
        others = objs                                      # no hero; all pale
    drawn_pale = []
    want = len(others) if n_pale is None else n_pale
    if others and want > 0:
        if want >= len(others):
            pale = others                              # show every remaining frame
        else:
            step = max(1, len(others) // want)
            pale = others[::step][:want]
            for o in [x for x in others if x not in pale]:
                cmd.delete(o)
        for o in pale:
            cmd.show("cartoon", o)
            if pale_ss:
                # show secondary structure on the ensemble too (helices/sheets),
                # thinner than the hero so it stays subordinate
                cmd.cartoon("automatic", o)
                cmd.set("cartoon_tube_radius", 0.18, o)
                cmd.set("cartoon_loop_radius", 0.14, o)
            else:
                cmd.cartoon("tube", o)
                cmd.set("cartoon_tube_radius", 0.24, o)
            cmd.color("grey55", o)
            cmd.set("cartoon_transparency", 0.40, o)
        drawn_pale = pale
    else:
        for o in others:
            cmd.delete(o)

    if highlight != "none":
        cmd.show("cartoon", hero)
        cmd.cartoon("automatic", hero)
        cmd.set("cartoon_tube_radius", 0.34, hero)
        cmd.set("cartoon_loop_radius", 0.26, hero)
        cmd.set_color("hero_c", _hex_rgb(hero_hex))
        cmd.color("hero_c", hero)
        cmd.set("cartoon_transparency", 0.0, hero)
        cmd.orient(hero)
    else:
        cmd.orient("all")

    # a fixed-size box per render (honest sizing): PyMOL's auto-zoom fits each
    # molecule to the frame, normalising away the very size differences a
    # conformational figure is about. With --scale, zoom to six points on the
    # axes at +/-R so R is the view half-width in Angstrom (not the cube
    # diagonal, which is sqrt(3) larger and draws everything as a speck).
    anchor = hero if highlight != "none" else "all"
    if scale:
        cx, cy, cz = cmd.centerofmass(anchor)
        for dx, dy, dz in ((scale, 0, 0), (-scale, 0, 0), (0, scale, 0),
                           (0, -scale, 0), (0, 0, scale), (0, 0, -scale)):
            cmd.pseudoatom("scalebox", pos=[cx + dx, cy + dy, cz + dz])
        cmd.zoom("scalebox", buffer=0.0, complete=1)
        cmd.delete("scalebox")
    else:
        # fit EVERY shown object (hero + pale cloud + disordered tails), with
        # complete=1 so the bounding sphere covers all atoms and nothing is
        # clipped at the edges or in depth
        cmd.zoom("visible", buffer=4.0, complete=1)

    cmd.ray(ray, ray)
    cmd.png(out_png, dpi=dpi)
    return {"group": name, "n_inputs": len(files), "output": out_png, "n_frames": n,
            "medoid": med - 1, "mean_pairwise_rmsd": round(spread, 3),
            "fit_selection": sel, "pale": len(drawn_pale)}


def _auto_top(dcd):
    """Topology for a DCD: a sibling <stem>_top.pdb, else the only *_top.pdb
    in the same directory."""
    d = os.path.dirname(os.path.abspath(dcd))
    stem = os.path.splitext(os.path.basename(dcd))[0]
    cand = os.path.join(d, stem + "_top.pdb")
    if os.path.isfile(cand):
        return cand
    tops = glob.glob(os.path.join(d, "*_top.pdb"))
    return tops[0] if len(tops) == 1 else None


def build_groups(inputs, pattern, per_dir):
    """List of (name, files). With --per-dir each directory is ONE group
    (its matching PDBs are the frames); otherwise each file is a group and a
    directory expands to one group per file."""
    groups = []
    for p in inputs:
        if os.path.isdir(p):
            files = sorted(glob.glob(os.path.join(p, pattern)))
            if not files:
                print(f"[render] WARNING no {pattern} in {p}"); continue
            if per_dir:
                groups.append((os.path.basename(os.path.normpath(p)), files))
            else:
                for f in files:
                    groups.append((os.path.splitext(os.path.basename(f))[0], [f]))
        elif os.path.isfile(p):
            groups.append((os.path.splitext(os.path.basename(p))[0], [p]))
        else:
            print(f"[render] WARNING not found: {p}")
    return groups


def load_group(files, top=None):
    """Load a group into the object 'reps' as N states. Handles a multi-model
    PDB, many single-frame PDBs, or a DCD (+ topology). Returns N."""
    cmd.delete("all")
    pdbs = [f for f in files if f.lower().endswith(".pdb")]
    dcds = [f for f in files if f.lower().endswith(".dcd")]
    if dcds:
        dcd = dcds[0]
        t = top or _auto_top(dcd)
        if not t:
            sys.exit(f"render.py: DCD {dcd} needs a topology (--top or a "
                     f"sibling *_top.pdb)")
        cmd.load(t, "reps")
        cmd.load_traj(dcd, "reps", state=1)   # frames overwrite from state 1
    elif len(pdbs) == 1:
        cmd.load(pdbs[0], "reps")             # multi-model -> states
    else:
        for k, f in enumerate(sorted(pdbs), 1):
            cmd.load(f, "reps", state=k)      # one single-frame PDB per state
    return cmd.count_states("reps")


def main():
    ap = argparse.ArgumentParser(
        description="Render multi-model PDBs to publication cartoon PNGs (PyMOL).")
    ap.add_argument("inputs", nargs="+", help="PDB/DCD file(s) or directory(ies)")
    ap.add_argument("--out", required=True, help="output directory for PNGs")
    ap.add_argument("--glob", default="*.pdb",
                    help="pattern for directory inputs (default *.pdb)")
    ap.add_argument("--per-dir", action="store_true",
                    help="treat each input DIRECTORY as one group (its matching "
                         "PDBs are the frames) -- e.g. a per-state dir of "
                         "single-frame PDBs. Without it, each file is a group.")
    ap.add_argument("--top", default=None,
                    help="topology PDB for a DCD input (default: a sibling "
                         "*_top.pdb, as backmap --emit-structures writes)")
    ap.add_argument("--highlight", choices=["medoid", "first", "none"],
                    default="medoid",
                    help="which frame is coloured: medoid (default), first, "
                         "or none (ensemble only, all pale)")
    ap.add_argument("--hero-color", default=None,
                    help="hex colour for the highlighted frame (default: first "
                         "palette colour, or cycle with --palette)")
    ap.add_argument("--palette", action="store_true",
                    help="cycle the built-in palette across inputs (one colour "
                         "per file) instead of a single hero colour")
    ap.add_argument("--n-pale", type=int, default=None,
                    help="pale ensemble frames behind the hero (default: ALL remaining "
                         "frames in the group; pass a number to subset)")
    ap.add_argument("--pale-ss", action="store_true",
                    help="draw the pale ensemble with secondary structure (helices/sheets) "
                         "instead of a plain tube, so SS shows on all frames not just the hero")
    ap.add_argument("--no-pale", action="store_true",
                    help="draw only the medoid representative, with no pale ensemble behind it "
                         "(same as --n-pale 0)")
    ap.add_argument("--fit-selection", default="name CA",
                    help="atoms the superposition uses (default 'name CA'); for "
                         "a disordered chain, fit the structured region to make "
                         "the overlay readable, e.g. 'name CA and resi 320-333'")
    ap.add_argument("--scale", type=float, default=None,
                    help="fixed view half-width in Angstrom (honest per-group "
                         "sizing); default auto-orient + zoom")
    ap.add_argument("--ray", type=int, default=1800, help="ray pixels (default 1800)")
    ap.add_argument("--dpi", type=int, default=600, help="PNG dpi (default 600)")
    ap.add_argument("--cartoon-sampling", type=int, default=20)
    ap.add_argument("--bg-opaque", action="store_true",
                    help="opaque background (default transparent)")
    ap.add_argument("--manifest", default=None,
                    help="manifest path (default <out>/render_manifest.json)")
    a = ap.parse_args()

    groups = build_groups(a.inputs, a.glob, a.per_dir)
    if not groups:
        sys.exit("render.py: no input groups found")
    os.makedirs(a.out, exist_ok=True)

    pymol.finish_launching(["pymol", "-cq"])
    publication_settings(cartoon_sampling=a.cartoon_sampling, bg_opaque=a.bg_opaque)

    manifest = []
    for i, (name, files) in enumerate(groups):
        out_png = os.path.join(a.out, name + ".png")
        if a.palette:
            hero = PALETTE[i % len(PALETTE)]
        else:
            hero = a.hero_color or PALETTE[0]
        rec = render_group(name, files, out_png, hero_hex=hero,
                           n_pale=(0 if a.no_pale else a.n_pale),   # a.n_pale None => all
                           fit_sel=a.fit_selection, highlight=a.highlight,
                           scale=a.scale, ray=a.ray, dpi=a.dpi, top=a.top,
                           pale_ss=a.pale_ss)
        manifest.append(rec)
        print(f"[render] {name}: {rec['n_frames']} frames, medoid "
              f"{rec['medoid']}, mean pairwise RMSD "
              f"{rec['mean_pairwise_rmsd']} A -> {os.path.basename(out_png)}",
              flush=True)

    mpath = a.manifest or os.path.join(a.out, "render_manifest.json")
    with open(mpath, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[render] {len(manifest)} image(s); manifest -> {mpath}")


if __name__ == "__main__":
    main()
