"""
cluster_plots.py
================
Clustering diagnostics for all generators in a conformation pool:
  (1) Rg vs Re2e scatter colored by generator, cluster centers marked.
  (2) P(Rg) distribution per generator with cluster-center Rg values marked.

Usage:
  python cluster_plots.py --run <.../runs/<sys>/<run_id>> [--out <dir>]
                          [--clustering-dir <dir>]
"""
import argparse, os, glob, json
import numpy as np
import mdtraj as md
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rg_re2e(traj):
    ca = traj.atom_slice(traj.topology.select("name CA"))
    rg = md.compute_rg(ca)
    n = ca.n_atoms
    e2e = np.linalg.norm(ca.xyz[:, 0, :] - ca.xyz[:, n-1, :], axis=1)
    return rg, e2e


def load_pool(cp_dir):
    """Discover all generators dynamically from the conformation_pool directory.
    Loads AF2 depths + any subdir with traj_AA.dcd/top_AA.pdb (calvados, hps_ss, etc.)."""
    pools = {}
    # AF2 depths
    for depth_dir in sorted(glob.glob(os.path.join(cp_dir, "AF2_rMSA", "*"))):
        if not os.path.isdir(depth_dir): continue
        top = os.path.join(depth_dir, "AF2sample_top.pdb")
        tf = next((os.path.join(depth_dir, f"AF2sample.{e}") for e in ("dcd", "xtc")
                   if os.path.exists(os.path.join(depth_dir, f"AF2sample.{e}"))), None)
        if tf and os.path.exists(top):
            pools[f"AF2_{os.path.basename(depth_dir)}"] = md.load(tf, top=top)
    # other generators: any subdir with traj_AA.dcd + top_AA.pdb
    skip = {"AF2_rMSA", "logs"}
    for d in sorted(os.listdir(cp_dir)):
        if d in skip: continue
        dpath = os.path.join(cp_dir, d)
        if not os.path.isdir(dpath): continue
        tf = os.path.join(dpath, "traj_AA.dcd")
        tp = os.path.join(dpath, "top_AA.pdb")
        if os.path.exists(tf) and os.path.exists(tp):
            pools[d] = md.load(tf, top=tp)
    return pools


def gen_colors(labels):
    """Assign a color to each generator label. AF2 depths share one color."""
    cmap = plt.cm.tab10
    color_map = {}
    ci = 0
    for label in labels:
        if label.startswith("AF2"):
            color_map[label] = cmap(1)   # all AF2 depths same color (orange)
        elif label not in color_map:
            # skip index 1 (reserved for AF2)
            ci += 1
            color_map[label] = cmap((ci + 1) % 10)
    return color_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help=".../runs/<system>/<run_id>")
    ap.add_argument("--out", default=None)
    ap.add_argument("--clustering-dir", default=None,
                    help="dir with cc_*.pdb + cluster_sources.json (default: <run>/clustering)")
    a = ap.parse_args()
    cp = os.path.join(a.run, "conformation_pool")
    clu = a.clustering_dir or os.path.join(a.run, "clustering")
    out = a.out or clu
    os.makedirs(out, exist_ok=True)

    pools = load_pool(cp)
    if not pools:
        raise SystemExit(f"no generator trajectories under {cp}")
    print("[plot] generators:", {k: v.n_frames for k, v in pools.items()})

    data = {k: rg_re2e(v) for k, v in pools.items()}
    all_rg  = np.concatenate([d[0] for d in data.values()])
    all_e2e = np.concatenate([d[1] for d in data.values()])
    colors = gen_colors(list(pools.keys()))

    # cluster centers from cluster_sources.json
    centers_rg, centers_e2e, center_src = [], [], []
    csj = os.path.join(clu, "cluster_sources.json")
    if os.path.exists(csj):
        rec = json.load(open(csj))["centers"]
        for name in sorted(rec, key=lambda s: int(''.join(filter(str.isdigit, s)))):
            p = os.path.join(clu, name)
            if os.path.exists(p):
                t = md.load(p); rg, e2e = rg_re2e(t)
                centers_rg.append(rg[0]); centers_e2e.append(e2e[0])
                center_src.append(rec[name]["source"])

    # ---- Plot 1: Rg vs Re2e colored by generator ----
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for g, (rg, e2e) in data.items():
        ax.scatter(rg, e2e, s=12, alpha=0.5, label=f"{g} ({len(rg)})",
                   color=colors.get(g, "gray"))
    if centers_rg:
        ax.scatter(centers_rg, centers_e2e, marker="*", s=240, c="black",
                   edgecolors="w", linewidths=0.8, zorder=5, label="centers")
        for i, (x, y) in enumerate(zip(centers_rg, centers_e2e)):
            ax.annotate(f"{i}:{center_src[i][:4]}", (x, y), fontsize=7, zorder=6)
    ax.set_xlabel(r"$R_g$ (nm)"); ax.set_ylabel(r"$R_{e2e}$ (nm)")
    ax.set_title("Rg vs Re2e by generator (centers starred, labeled by source)")
    ax.legend(loc="upper left", markerscale=1.5)
    p1 = os.path.join(out, "rg_re2e_bygen.png")
    plt.tight_layout(); plt.savefig(p1, dpi=150)
    print("[plot] wrote", p1)

    # ---- Plot 2: P(Rg) per generator + center Rg marks ----
    from scipy.stats import gaussian_kde
    fig, ax = plt.subplots(figsize=(8, 3.2))
    grid = np.linspace(all_rg.min() - 0.1, all_rg.max() + 0.1, 200)
    for g, (rg, _) in data.items():
        if len(rg) > 5:
            kde = gaussian_kde(rg)
            ax.plot(grid, kde(grid), label=f"{g} ({len(rg)})",
                    color=colors.get(g, "gray"))
    if centers_rg:
        ax.scatter(centers_rg, [0.5] * len(centers_rg), marker="*", s=120,
                   c="green", edgecolors="k", zorder=5, label="centers")
    ax.set_xlabel(r"$R_g$ (nm)"); ax.set_ylabel(r"$P(R_g)$")
    ax.set_title("Rg distribution per generator (green stars = cluster-center Rg)")
    ax.legend(loc="upper right", fontsize=8)
    p2 = os.path.join(out, "prg_bygen.png")
    plt.tight_layout(); plt.savefig(p2, dpi=150)
    print("[plot] wrote", p2)

    if center_src:
        from collections import Counter
        print("[plot] cluster-center sources:", dict(Counter(center_src)))


if __name__ == "__main__":
    main()
