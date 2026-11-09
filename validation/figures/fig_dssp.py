"""
validation/fig_dssp.py -- secondary structure, per residue and as a parity.

Two figures:

  figure_ss_profile  helix / beta / coil fraction at every residue, one panel
                     per class, each method a curve with a SEM band over
                     replicas (trajectories for MD, seeds for IDPAnneal)

  figure_ss_parity   the model's fraction against the MD's, one point per
                     residue, over a residue range of your choosing

Fractions are derived here from the raw eight-state DSSP codes in the
pickles, via helpers.dssp_to_fractions:

    helix  H G I        beta  E B        coil  everything else

The alpha-only class (H) is available as "alpha" where a figure wants to
separate 3-10 and pi helix from alpha.

    from fig_dssp import load_ss, figure_ss_profile, figure_ss_parity
    d = load_ss(GEN_DIR)
    figure_ss_profile(GEN_DIR, "TDP43 CR", reduced=d, temp=300)
    figure_ss_parity(GEN_DIR, "TDP43 CR", reduced=d, resid_range=(10, 24))
"""

import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# helpers.py and style.py live one directory up
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from style import METHOD_COLORS, FS                       # noqa: E402
import helpers as H                                       # noqa: E402

CLASSES = ("helix", "beta", "coil")
CLASS_LABEL = {"helix": "Helix (H/G/I)", "alpha": r"$\alpha$-helix (H)",
               "beta": "Beta (E/B)", "coil": "Coil"}
METHOD_ORDER = ("Training MD", "IDPAnneal", "Validation MD")


# =========================================================================== #
# loading
# =========================================================================== #
def _per_residue(dssp):
    """Per-residue fraction of each class, from raw DSSP codes.

    dssp is (frames, residues) of single-letter codes; the mean over frames
    gives, for each residue, the fraction of the ensemble in that class."""
    helix, alpha, coil, beta = H.dssp_to_fractions(dssp)
    return {"helix": helix.mean(axis=0), "alpha": alpha.mean(axis=0),
            "coil": coil.mean(axis=0), "beta": beta.mean(axis=0)}


def _replicas(d, T, fmt1):
    """Each replica's raw DSSP block at one temperature.

    Replicas are what the SEM is taken over: trajectories for the MD
    (format 1, keyed by center) and seeds for IDPAnneal, which arrive as a
    list of separate pickles."""
    if fmt1:
        return [np.asarray(d[T][i]["dssp"]) for i in sorted(d[T])]
    return [np.asarray(d[T]["dssp"])]


def load_ss(gen_dir, seeds=(0, 42, 123), data=None, temps=None):
    """Per-residue secondary-structure fractions for every method.

    Returns, per temperature and method, the replica mean and SEM of each
    class's per-residue profile, and the per-replica profiles themselves.
    The raw DSSP arrays are dropped: a profile is n_residues long, so
    everything downstream fits in memory even when the pickles do not.
    """
    training, validation, idp = data if data else \
        H.load_run_dir(gen_dir, seeds=seeds)

    pool = [training] + ([validation] if validation is not None else []) + idp
    temps = sorted(temps) if temps is not None else H.common_temps(*pool)

    out, n_res = {}, None
    for T in temps:
        per_method = {}
        blocks = {"Training MD": _replicas(training, T, True),
                  "IDPAnneal": [np.asarray(s[T]["dssp"]) for s in idp]}
        if validation is not None:
            blocks["Validation MD"] = _replicas(validation, T, True)

        for method, reps in blocks.items():
            profiles = [_per_residue(b) for b in reps]
            per_method[method] = {}
            for cls in ("helix", "alpha", "beta", "coil"):
                stack = np.array([p[cls] for p in profiles])
                per_method[method][cls] = {
                    "mean": stack.mean(axis=0),
                    "sem": (stack.std(axis=0, ddof=1) / np.sqrt(len(stack))
                            if len(stack) > 1 else np.zeros(stack.shape[1])),
                    # kept because the error on a RESIDUE-AVERAGED fraction
                    # cannot be rebuilt from per-residue SEMs: residues
                    # within one replica move together
                    "replicas": stack,
                }
                n_res = stack.shape[1]
        out[T] = per_method

    return {"profiles": out, "temps": temps, "n_residues": n_res,
            "methods": [m for m in METHOD_ORDER if m in out[temps[0]]],
            "has_validation": validation is not None}


def resid_index(reduced, resid_range, first_resid=1):
    """Slice for a residue range given in residue NUMBERS, not indices.

    first_resid is the number of the first residue in the pickles, so a
    fragment numbered from 306 can be asked about as (320, 333) rather than
    (14, 27)."""
    if resid_range is None:
        return slice(None)
    lo, hi = resid_range
    return slice(max(0, lo - first_resid), hi - first_resid + 1)


# =========================================================================== #
# per-residue profiles
# =========================================================================== #
def figure_ss_profile(gen_dir, label, temp, seeds=(0, 42, 123), out=None,
                      data=None, reduced=None, classes=CLASSES,
                      first_resid=1, resid_range=None, legend=True,
                      panel_size=(6.2, 1.9), ylim=(0, 1)):
    """Helix / beta / coil at every residue, one panel per class.

    The band is +/-1 SEM over replicas, so it shows sampling uncertainty
    rather than the spread of the ensemble: a residue helical in half the
    frames has a fraction of 0.5 with a band that may be very tight.

    Every panel runs 0-1: a fraction's range is the whole axis, and letting
    each class autoscale made a class the chain barely visits fill its panel
    like one it is in most of the time. ylim=None restores autoscaling for a
    close look at a narrow class.
    """
    d = reduced or load_ss(gen_dir, seeds=seeds, data=data)
    if temp not in d["profiles"]:
        raise SystemExit(f"ERROR: no data at {temp} K. "
                         f"Available: {d['temps']}")
    prof = d["profiles"][temp]
    sl = resid_index(d, resid_range, first_resid)
    x = np.arange(d["n_residues"])[sl] + first_resid

    n = len(classes)
    fig, axes = plt.subplots(n, 1, sharex=True, squeeze=False,
                             figsize=(panel_size[0], panel_size[1] * n))
    for k, cls in enumerate(classes):
        ax = axes[k][0]
        for m in d["methods"]:
            mu = prof[m][cls]["mean"][sl]
            se = prof[m][cls]["sem"][sl]
            ax.plot(x, mu, color=METHOD_COLORS[m], lw=1.6, zorder=3,
                    label=m)
            ax.fill_between(x, mu - se, mu + se, color=METHOD_COLORS[m],
                            alpha=0.22, lw=0, zorder=2)
        ax.set_ylabel(CLASS_LABEL.get(cls, cls), fontsize=FS["axlabel"])
        ax.grid(alpha=0.25, ls=":")
        ax.tick_params(labelsize=FS["tick_a"], direction="in",
                       top=True, right=True)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if legend and k == 0:
            ax.legend(frameon=False, fontsize=FS.get("legend", 7.5),
                      ncol=len(d["methods"]), loc="upper center",
                      bbox_to_anchor=(0.5, 1.32), handlelength=1.6,
                      columnspacing=1.4)
    axes[-1][0].set_xlabel("Residue", fontsize=FS["axlabel"])
    fig.suptitle(f"{label}  —  secondary structure per residue  "
                 f"(T = {temp} K)", fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig, d


# =========================================================================== #
# parity
# =========================================================================== #
def figure_ss_parity(gen_dir, label, seeds=(0, 42, 123), out=None, data=None,
                     reduced=None, classes=CLASSES, temps=None,
                     resid_range=None, first_resid=1, reference=None,
                     panel_size=(2.9, 2.9), legend=True):
    """Model fraction against reference fraction, one point per residue.

    Every residue at every temperature is a point, coloured by temperature.
    The reference is the validation MD when there is one, else the training
    MD -- named on the axis either way, since which it is changes what the
    figure claims.

    resid_range restricts it to a region of interest, in residue numbers:
    a disordered chain with one short helix has most residues pinned near
    zero, and those points say nothing about whether the helix is right.
    """
    d = reduced or load_ss(gen_dir, seeds=seeds, data=data)
    ref = reference or ("Validation MD" if d["has_validation"]
                        else "Training MD")
    if ref not in d["methods"]:
        raise SystemExit(f"ERROR: no {ref} in the data; have {d['methods']}")
    models = [m for m in d["methods"] if m != ref]
    temps = sorted(temps) if temps is not None else d["temps"]
    sl = resid_index(d, resid_range, first_resid)

    norm = mpl.colors.Normalize(vmin=min(temps), vmax=max(temps))
    cmap = plt.cm.plasma

    n = len(classes)
    fig, axes = plt.subplots(1, n, squeeze=False,
                             figsize=(panel_size[0] * n, panel_size[1]))
    stats = {}
    for k, cls in enumerate(classes):
        ax = axes[0][k]
        hi = 0.0
        for m in models:
            xs, ys, ts = [], [], []
            for T in temps:
                p = d["profiles"][T]
                xs.append(p[ref][cls]["mean"][sl])
                ys.append(p[m][cls]["mean"][sl])
                ts.append(np.full(len(xs[-1]), T))
            xs, ys, ts = (np.concatenate(a) for a in (xs, ys, ts))
            hi = max(hi, xs.max(), ys.max())
            ax.scatter(xs, ys, c=ts, cmap=cmap, norm=norm,
                       marker="*" if m == "IDPAnneal" else "o",
                       s=46 if m == "IDPAnneal" else 16,
                       edgecolor="0.15", linewidth=0.3, alpha=0.85,
                       zorder=3, label=m)
            rmse = float(np.sqrt(np.mean((ys - xs) ** 2)))
            stats.setdefault(cls, {})[m] = {"rmse": rmse, "n": len(xs)}

        lim = (0, max(hi * 1.08, 1e-3))
        ax.plot(lim, lim, ls="--", color="0.35", lw=1.0, zorder=1)
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(CLASS_LABEL.get(cls, cls), fontsize=FS["col_title"],
                     fontweight="bold")
        ax.set_xlabel(f"{ref} fraction", fontsize=FS["axlabel"])
        if k == 0:
            ax.set_ylabel("Model fraction", fontsize=FS["axlabel"])
        ax.tick_params(labelsize=FS["tick_a"], direction="in",
                       top=True, right=True)
        ax.grid(alpha=0.25, ls=":")
        txt = "\n".join(f"{m}: RMSE {stats[cls][m]['rmse']:.3f}"
                        for m in models)
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top",
                ha="left", fontsize=FS.get("stats", 7))

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cb = fig.colorbar(sm, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("Temperature (K)", fontsize=FS["axlabel"])
    cb.ax.tick_params(labelsize=FS["tick_a"])

    rr = (f"residues {resid_range[0]}-{resid_range[1]}" if resid_range
          else "all residues")
    fig.suptitle(f"{label}  —  secondary structure parity, {rr}",
                 fontweight="bold", y=1.04)
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    for cls in stats:
        for m, v in stats[cls].items():
            print(f"[ss] {cls:>5}  {m:<14} RMSE {v['rmse']:.4f}  "
                  f"n = {v['n']}")
    return fig, stats


def figure_ss_mean_parity(gen_dir, label, seeds=(0, 42, 123), out=None,
                          data=None, reduced=None, classes=CLASSES,
                          temps=None, resid_range=None, first_resid=1,
                          reference=None, panel_size=(2.9, 2.9),
                          legend=True):
    """Chain-averaged fraction, model against reference, one point per
    temperature.

    The per-residue parity asks whether the model is right residue by
    residue; this asks whether it is right on average over the range, which
    is the number usually quoted. Six points per method instead of 246, so
    each can carry an error bar.

    The error bar is the SEM over replicas of the residue-averaged value:
    each replica is averaged over the range first, then the spread of those
    averages is taken. Averaging the per-residue SEMs instead would treat
    residues within a replica as independent, which they are not.
    """
    d = reduced or load_ss(gen_dir, seeds=seeds, data=data)
    ref = reference or ("Validation MD" if d["has_validation"]
                        else "Training MD")
    if ref not in d["methods"]:
        raise SystemExit(f"ERROR: no {ref} in the data; have {d['methods']}")
    models = [m for m in d["methods"] if m != ref]
    temps = sorted(temps) if temps is not None else d["temps"]
    sl = resid_index(d, resid_range, first_resid)

    def mean_sem(T, method, cls):
        """Residue-averaged fraction and its SEM over replicas."""
        reps = d["profiles"][T][method][cls]["replicas"][:, sl]
        per_rep = reps.mean(axis=1)
        sem = (per_rep.std(ddof=1) / np.sqrt(len(per_rep))
               if len(per_rep) > 1 else 0.0)
        return float(per_rep.mean()), float(sem)

    norm = mpl.colors.Normalize(vmin=min(temps), vmax=max(temps))
    cmap = plt.cm.plasma

    n = len(classes)
    fig, axes = plt.subplots(1, n, squeeze=False,
                             figsize=(panel_size[0] * n, panel_size[1]))
    stats = {}
    for k, cls in enumerate(classes):
        ax = axes[0][k]
        lo, hi = np.inf, -np.inf
        for m in models:
            xs, xe, ys, ye = [], [], [], []
            for T in temps:
                mx, sx = mean_sem(T, ref, cls)
                my, sy = mean_sem(T, m, cls)
                xs.append(mx); xe.append(sx); ys.append(my); ye.append(sy)
            xs, ys = np.array(xs), np.array(ys)
            lo = min(lo, xs.min(), ys.min()); hi = max(hi, xs.max(), ys.max())
            ax.errorbar(xs, ys, xerr=xe, yerr=ye, fmt="none",
                        ecolor="0.55", elinewidth=0.8, capsize=2, zorder=2)
            ax.scatter(xs, ys, c=temps, cmap=cmap, norm=norm,
                       marker="*" if m == "IDPAnneal" else "o",
                       s=120 if m == "IDPAnneal" else 46,
                       edgecolor="0.15", linewidth=0.5, zorder=3, label=m)
            rmse = float(np.sqrt(np.mean((ys - xs) ** 2)))
            stats.setdefault(cls, {})[m] = {"rmse": rmse, "n": len(xs)}

        pad = max((hi - lo) * 0.18, 1e-3)
        lim = (max(0.0, lo - pad), hi + pad)
        ax.plot(lim, lim, ls="--", color="0.35", lw=1.0, zorder=1)
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(CLASS_LABEL.get(cls, cls), fontsize=FS["col_title"],
                     fontweight="bold")
        ax.set_xlabel(f"{ref} mean fraction", fontsize=FS["axlabel"])
        if k == 0:
            ax.set_ylabel("Model mean fraction", fontsize=FS["axlabel"])
        ax.tick_params(labelsize=FS["tick_a"], direction="in",
                       top=True, right=True)
        ax.grid(alpha=0.25, ls=":")
        ax.text(0.04, 0.96,
                "\n".join(f"{m}: RMSE {stats[cls][m]['rmse']:.4f}"
                           for m in models),
                transform=ax.transAxes, va="top", ha="left",
                fontsize=FS.get("stats", 7))

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cb = fig.colorbar(sm, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cb.set_label("Temperature (K)", fontsize=FS["axlabel"])
    cb.ax.tick_params(labelsize=FS["tick_a"])

    rr = (f"residues {resid_range[0]}-{resid_range[1]}" if resid_range
          else "whole chain")
    fig.suptitle(f"{label}  —  mean secondary-structure parity, {rr}",
                 fontweight="bold", y=1.04)
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    for cls in stats:
        for m, v in stats[cls].items():
            print(f"[ss-mean] {cls:>5}  {m:<14} RMSE {v['rmse']:.4f}  "
                  f"n = {v['n']}")
    return fig, stats
