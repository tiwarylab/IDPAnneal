"""
cluster_plots.py
================
Clustering diagnostics for all generators in a conformation pool:
  (1) Rg vs Re2e scatter, colored by cluster label, with cluster centers marked,
      and per-generator markers so you can see where each generator sits.
  (2) P(Rg) distribution per generator, with the cluster-center Rg values marked.

This shows where each generator's ensemble lives in Rg/Re2e space and which
generators the cluster centers were drawn from (e.g. why BioEmu centers were/weren't
selected -- if BioEmu overlaps regions already covered, no distinct center lands on it).

Usage (run with an env that has mdtraj + sklearn + matplotlib, e.g. clustering/tools/env):
  python cluster_plots.py --run <.../runs/<sys>/<run_id>> [--out <dir>]
"""
import argparse, os, glob, json
import numpy as np
import mdtraj as md
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# backbone-only generators (resolution differs from all-atom):
BB_ONLY_GENS = {"bioemu"}   # these have traj_bb.dcd + top_bb.pdb

def rg_re2e(traj):
    ca = traj.atom_slice(traj.topology.select("name CA"))
    rg = md.compute_rg(ca)                                   # nm
    n = ca.n_atoms
    e2e = np.linalg.norm(ca.xyz[:, 0, :] - ca.xyz[:, n-1, :], axis=1)   # nm
    return rg, e2e

def load_pool(cp_dir):
    """Return dict: generator_label -> trajectory. Discovers generators dynamically
    so any CGMD engine (calvados, hps_ss, ...) and direct generators are found
    without hardcoding — avoids the hps-ss/hps_ss naming mismatch."""
    pools = {}
    # AF2 depths
    for depth_dir in sorted(glob.glob(os.path.join(cp_dir, "AF2_rMSA", "*"))):
        if not os.path.isdir(depth_dir): continue
        top = os.path.join(depth_dir, "AF2sample_top.pdb")
        tf = next((os.path.join(depth_dir, f"AF2sample.{e}") for e in ("dcd","xtc")
                   if os.path.exists(os.path.join(depth_dir, f"AF2sample.{e}"))), None)
        if tf and os.path.exists(top):
            pools[f"AF2_{os.path.basename(depth_dir)}"] = md.load(tf, top=top)
    # discover all non-AF2 generators dynamically: any subdir with traj_AA.dcd/top_AA.pdb
    # or traj_bb.dcd/top_bb.pdb (backbone-only like bioemu)
    skip = {"AF2_rMSA", "logs"}
    for d in sorted(os.listdir(cp_dir)):
        if d in skip: continue
        dpath = os.path.join(cp_dir, d)
        if not os.path.isdir(dpath): continue
        # backbone-only (e.g. bioemu)
        if d in BB_ONLY_GENS:
            tf, tp = os.path.join(dpath,"traj_bb.dcd"), os.path.join(dpath,"top_bb.pdb")
        else:
            tf, tp = os.path.join(dpath,"traj_AA.dcd"), os.path.join(dpath,"top_AA.pdb")
        if os.path.exists(tf) and os.path.exists(tp):
            pools[d] = md.load(tf, top=tp)
    return pools

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help=".../runs/<system>/<run_id>")
    ap.add_argument("--out", default=None)
    ap.add_argument("--clustering-dir", default=None, help="dir with cc_*.pdb + cluster_sources.json (default: <run>/clustering)")
    ap.add_argument("--k", type=int, default=10, help="clusters for coloring (match clustering)")
    a = ap.parse_args()
    cp = os.path.join(a.run, "conformation_pool")
    clu = a.clustering_dir or os.path.join(a.run, "clustering")
    out = a.out or clu
    os.makedirs(out, exist_ok=True)

    pools = load_pool(cp)
    if not pools:
        raise SystemExit(f"no generator trajectories under {cp}")
    print("[plot] generators:", {k: v.n_frames for k, v in pools.items()})

    # per-generator Rg, Re2e
    data = {k: rg_re2e(v) for k, v in pools.items()}
    all_rg  = np.concatenate([d[0] for d in data.values()])
    all_e2e = np.concatenate([d[1] for d in data.values()])
    labels_gen = np.concatenate([[k]*len(d[0]) for k, d in data.items()])

    # cluster labels for coloring (kmeans on [Rg,Re2e] just for the 2D view)
    X = np.column_stack([all_rg, all_e2e])
    km = KMeans(n_clusters=a.k, random_state=42, n_init=10).fit(X)
    clabels = km.labels_

    # cluster-center Rg/Re2e from cluster_sources.json (the REAL centers), if present
    centers_rg, centers_e2e, center_src = [], [], []
    csj = os.path.join(clu, "cluster_sources.json")
    if os.path.exists(csj):
        rec = json.load(open(csj))["centers"]
        for name in sorted(rec, key=lambda s: int(''.join(filter(str.isdigit, s)))):
            p = os.path.join(clu, name)
            if os.path.exists(p):
                t = md.load(p)
                rg, e2e = rg_re2e(t)
                centers_rg.append(rg[0]); centers_e2e.append(e2e[0])
                center_src.append(rec[name]["source"])

    # ---- Plot 1: Rg vs Re2e colored by cluster, generators by marker ----
    gen_markers = {"calvados": "o", "idpforge": "s", "bioemu": "^"}
    for k in pools:
        if k.startswith("AF2"): gen_markers[k] = "D"
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sc = ax.scatter(all_rg, all_e2e, c=clabels, cmap="tab10", s=10, alpha=0.5)
    # overlay generator identity with distinct edge markers at low alpha
    for g, (rg, e2e) in data.items():
        ax.scatter(rg, e2e, s=14, facecolors="none",
                   edgecolors="k", linewidths=0.15, alpha=0.25)
    # cluster centers (red stars) + which generator
    if centers_rg:
        ax.scatter(centers_rg, centers_e2e, marker="*", s=240, c="red",
                   edgecolors="k", linewidths=0.8, zorder=5, label="cluster centers")
        for i,(x,y,sgen) in enumerate(zip(centers_rg, centers_e2e, center_src)):
            ax.annotate(f"{i}", (x,y), fontsize=8, fontweight="bold", zorder=6)
    ax.set_xlabel(r"$R_g$ (nm)"); ax.set_ylabel(r"$R_{e2e}$ (nm)")
    ax.set_title("Rg vs Re2e (colored by cluster; red stars = centers)")
    cbar = plt.colorbar(sc, ax=ax, ticks=range(a.k)); cbar.set_label("Cluster label")
    ax.legend(loc="upper left")
    p1 = os.path.join(out, "rg_re2e_clusters.png"); plt.tight_layout(); plt.savefig(p1, dpi=150)
    print("[plot] wrote", p1)

    # ---- Plot 1b: Rg vs Re2e colored by GENERATOR (so BioEmu is visible) ----
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    colors = {"calvados":"tab:blue","idpforge":"tab:green","bioemu":"tab:red"}
    for k in pools:
        if k.startswith("AF2"): colors[k]="tab:orange"
    for g,(rg,e2e) in data.items():
        ax.scatter(rg, e2e, s=12, alpha=0.5, label=f"{g} ({len(rg)})",
                   color=colors.get(g,"gray"))
    if centers_rg:
        ax.scatter(centers_rg, centers_e2e, marker="*", s=240, c="black",
                   edgecolors="w", linewidths=0.8, zorder=5, label="centers")
        for i,(x,y) in enumerate(zip(centers_rg, centers_e2e)):
            ax.annotate(f"{i}:{center_src[i][:4]}", (x,y), fontsize=7, zorder=6)
    ax.set_xlabel(r"$R_g$ (nm)"); ax.set_ylabel(r"$R_{e2e}$ (nm)")
    ax.set_title("Rg vs Re2e by generator (centers starred, labeled by source)")
    ax.legend(loc="upper left", markerscale=1.5)
    p1b = os.path.join(out, "rg_re2e_bygen.png"); plt.tight_layout(); plt.savefig(p1b, dpi=150)
    print("[plot] wrote", p1b)

    # ---- Plot 2: P(Rg) per generator + center Rg marks ----
    fig, ax = plt.subplots(figsize=(8, 3.2))
    grid = np.linspace(all_rg.min()-0.1, all_rg.max()+0.1, 200)
    from scipy.stats import gaussian_kde
    for g,(rg,_) in data.items():
        if len(rg) > 5:
            kde = gaussian_kde(rg); ax.plot(grid, kde(grid), label=f"{g} ({len(rg)})",
                                            color=colors.get(g,"gray"))
    if centers_rg:
        ax.scatter(centers_rg, [0.5]*len(centers_rg), marker="*", s=120,
                   c="green", edgecolors="k", zorder=5, label="centers")
    ax.set_xlabel(r"$R_g$ (nm)"); ax.set_ylabel(r"$P(R_g)$")
    ax.set_title("Rg distribution per generator (green stars = cluster-center Rg)")
    ax.legend(loc="upper right", fontsize=8)
    p2 = os.path.join(out, "prg_bygen.png"); plt.tight_layout(); plt.savefig(p2, dpi=150)
    print("[plot] wrote", p2)

    # ---- summary: center source counts ----
    if center_src:
        from collections import Counter
        print("[plot] cluster-center sources:", dict(Counter(center_src)))

if __name__ == "__main__":
    main()
