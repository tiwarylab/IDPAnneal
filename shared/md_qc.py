"""Quick MD QC: Rg vs time, one figure per cluster (rep), one subplot per
temperature. A smooth, stationary Rg says the run equilibrated and sampled
without a blow-up; a step or drift flags a cell to look at.

This is a quick-look tool, meant to grow -- Rg is the first panel; add more
observables later. Runs in idp-env (mdtraj), styled to match validation/.

    "$MAMBA_BIN" run -p <framework>/learning_thermodynamics/tools/idp-env \\
        python shared/md_qc.py <run>/multitemp_aamd --out <dir> [--traj traj_joined.nc]

Input is a run's multitemp_aamd/ (rep_<i>/T_<temp>/<traj>). --traj picks the
trajectory: traj_train.nc (the training window) or traj_joined.nc (the full
run, default). One PNG per rep: rep_<i>_rg.png, a grid over its temperatures.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

try:
    import mdtraj as md
except Exception as exc:                                    # pragma: no cover
    sys.exit(f"md_qc.py needs mdtraj; run it in idp-env. import error: {exc}")


# ---- style: the same family as validation/figures (fig_rg.py) ----
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.edgecolor": "0.25", "axes.linewidth": 0.9,
    "axes.labelcolor": "0.15", "axes.titleweight": "bold",
    "text.color": "0.15", "xtick.color": "0.25", "ytick.color": "0.25",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
})
FS = {"letter": 13, "title": 8.5, "axlabel": 7.5, "tick": 6.8, "note": 6.5}
cm_temp = plt.cm.plasma


def _subtop(top_path, selection):
    full = md.load(top_path)
    if selection:
        return full.atom_slice(full.topology.select(selection))
    return full


def _resolve(cell_dir, traj_name):
    """(trajectory, topology) for one rep_<i>/T_<temp> cell, with the raw-segment
    fallback and the rep-level topology the framework uses."""
    p = os.path.join(cell_dir, traj_name)
    if os.path.isfile(p):
        traj = p
    else:
        segs = sorted(glob.glob(os.path.join(cell_dir, "traj[1-9]*.nc")),
                      key=lambda x: int(re.search(r"traj(\d+)\.nc$", os.path.basename(x)).group(1)))
        traj = segs if len(segs) > 1 else (segs[0] if segs else p)
    rep_dir = os.path.dirname(cell_dir)
    for cand in (os.path.join(cell_dir, "system.gro"),
                 os.path.join(rep_dir, "system.gro"),
                 os.path.join(rep_dir, "start_sys.pdb"),
                 os.path.join(cell_dir, "start_sys.pdb")):
        if os.path.isfile(cand):
            return traj, cand
    return traj, os.path.join(rep_dir, "system.gro")


def rg_series(traj, top, selection, ns_per_frame):
    tfiles = traj if isinstance(traj, list) else [traj]
    if not all(os.path.isfile(x) for x in tfiles) and not isinstance(traj, list):
        return None, None
    sub = _subtop(top, selection)
    t = md.load(tfiles, top=sub)
    rg = md.compute_rg(t)                         # nm
    time = np.arange(t.n_frames) * ns_per_frame
    return time, rg


def main():
    ap = argparse.ArgumentParser(description="MD QC: Rg vs time per rep x temperature.")
    ap.add_argument("mt", help="a run's multitemp_aamd/ directory")
    ap.add_argument("--out", required=True, help="output directory for PNGs")
    ap.add_argument("--traj", default="traj_joined.nc",
                    help="trajectory per cell (traj_joined.nc default, or traj_train.nc)")
    ap.add_argument("--selection", default="not water",
                    help="atom selection for the topology/Rg (default 'not water')")
    ap.add_argument("--ns-per-frame", type=float, default=0.05,
                    help="protein .nc frame spacing (default 0.05 = 20 frames/ns)")
    ap.add_argument("--ncol", type=int, default=3, help="subplot columns (default 3)")
    ap.add_argument("--no-smooth", action="store_true",
                    help="do not draw the running-mean overlay (raw Rg only)")
    ap.add_argument("--smooth-ns", type=float, default=None,
                    help="running-mean window in ns (fixed, so train and joined use the "
                         "same window); default is 2%% of each trajectory's length")
    a = ap.parse_args()
    root = os.path.abspath(a.mt)
    os.makedirs(a.out, exist_ok=True)

    cells = glob.glob(os.path.join(root, "rep_*", "T_*"))
    if not cells:
        sys.exit(f"md_qc.py: no rep_*/T_* under {root}")
    reps = sorted({int(re.search(r"rep_(\d+)", c).group(1)) for c in cells})
    temps = sorted({int(re.search(r"T_(\d+)", c).group(1)) for c in cells})
    tcol = {T: cm_temp(i / max(len(temps) - 1, 1)) for i, T in enumerate(temps)}
    print(f"[md-qc] {len(reps)} reps x {len(temps)} temps; trajectory {a.traj}")

    for rep in reps:
        present = [T for T in temps if os.path.isdir(os.path.join(root, f"rep_{rep}", f"T_{T}"))]
        if not present:
            continue
        ncol = min(a.ncol, len(present))
        nrow = int(np.ceil(len(present) / ncol))
        fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                                 figsize=(3.0 * ncol, 2.0 * nrow))
        drew_smooth = False
        for k, T in enumerate(present):
            ax = axes[k // ncol][k % ncol]
            cell = os.path.join(root, f"rep_{rep}", f"T_{T}")
            traj, top = _resolve(cell, a.traj)
            try:
                time, rg = rg_series(traj, top, a.selection, a.ns_per_frame)
            except Exception as e:
                ax.text(0.5, 0.5, f"load failed\n{type(e).__name__}", ha="center",
                        va="center", transform=ax.transAxes, fontsize=FS["note"], color="0.4")
                ax.set_title(f"{T} K", fontsize=FS["title"]); continue
            if rg is None or len(rg) == 0:
                ax.text(0.5, 0.5, "no trajectory", ha="center", va="center",
                        transform=ax.transAxes, fontsize=FS["note"], color="0.4")
                ax.set_title(f"{T} K", fontsize=FS["title"]); continue
            ax.plot(time, rg, lw=0.6, color=tcol[T], alpha=0.9)
            # running mean to read drift through the noise
            if not a.no_smooth and len(rg) >= 50:
                w = (max(1, int(round(a.smooth_ns / a.ns_per_frame)))
                     if a.smooth_ns else max(5, len(rg) // 50))
                w = min(w, len(rg))
                run = np.convolve(rg, np.ones(w) / w, mode="valid")
                ax.plot(time[w - 1:], run, lw=1.3, color="0.15", alpha=0.8,
                        label="moving average")
                drew_smooth = True
            mu, sd = float(np.mean(rg)), float(np.std(rg))
            ax.axhline(mu, lw=0.7, ls="--", color="0.45", zorder=0)
            ax.set_title(f"{T} K", fontsize=FS["title"], pad=2)
            ax.text(0.97, 0.93, f"$\\mu$={mu:.2f}  $\\sigma$={sd:.2f} nm",
                    ha="right", va="top", transform=ax.transAxes,
                    fontsize=FS["note"], color="0.35")
            ax.tick_params(labelsize=FS["tick"], pad=1.5)
            ax.grid(True, ls="--", lw=0.4, color="0.9", zorder=0)
            if k // ncol == nrow - 1:
                ax.set_xlabel("time (ns)", fontsize=FS["axlabel"], labelpad=2)
            if k % ncol == 0:
                ax.set_ylabel(r"$R_g$ (nm)", fontsize=FS["axlabel"], labelpad=2)
        for k in range(len(present), nrow * ncol):
            axes[k // ncol][k % ncol].axis("off")
        fig.suptitle(f"rep {rep}  —  $R_g$ vs time  ({a.traj})",
                     fontsize=FS["title"], fontweight="bold")
        if drew_smooth:
            from matplotlib.lines import Line2D
            _lab = (f"moving average ({a.smooth_ns:g} ns)" if a.smooth_ns else "moving average")
            fig.legend(handles=[Line2D([], [], color="0.15", lw=1.3, label=_lab)],
                       loc="upper right", frameon=False, fontsize=FS["note"],
                       bbox_to_anchor=(0.995, 0.995))
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out = os.path.join(a.out, f"rep_{rep}_rg.png")
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"[md-qc] rep {rep}: {len(present)} temps -> {os.path.basename(out)}", flush=True)
    print(f"[md-qc] done -> {a.out}")


if __name__ == "__main__":
    main()
