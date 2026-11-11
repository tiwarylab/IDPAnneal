"""
validation/fig_rg.py -- mean Rg against temperature.

Two figures from one pass over the data:

  figure_rg_md      the model against the MD, at the temperatures the MD
                    actually ran
  figure_rg_interp  IDPAnneal across every temperature it was sampled at,
                    filled where MD exists and open at the unseen
                    temperatures, so the interpolation is visible as
                    interpolation

A generated temperature with no MD is "OOD" here only in the sense that no
reference exists for it; it still lies inside the trained range unless the
sampling went beyond it.

Error bars are +/-1 SEM over replicas: trajectories for MD, seeds for
IDPAnneal. The trend line is a polynomial whose degree BIC picks from the
validation MD, applied to every method so the curves are comparable.

    from fig_rg import figure_rg_md, figure_rg_interp
    figure_rg_md(GEN_DIR, label="TDP43 CR", out="fig_rg_md.png")
"""

import os
import sys

import numpy as np
import matplotlib
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
from scipy.stats import pearsonr, spearmanr, linregress

# helpers.py and style.py live one directory up
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import helpers as H

"""
Design system for the Rg figures.

Deliberately the same design system as the other figures: identical method colours,
type scale and panel-letter style, so the two figures read as one family.
Anything defined here that also exists elsewhere is defined to the same
value on purpose; keep them in step if either changes.
"""


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.edgecolor": "0.25",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "0.15",
    "axes.titleweight": "bold",
    "text.color": "0.15",
    "xtick.color": "0.25",
    "ytick.color": "0.25",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "pdf.compression": 6,
})


# temperature scale (the same map the parity panels use)
cm_temp = plt.cm.plasma

# free energy -- kept for the contour levels and for reuse
cm_fessa = LinearSegmentedColormap.from_list(
    "fessa",
    ["#1F3B73", "#2F9294", "#50B28D", "#A7D655", "#FFE03E", "#FFA955", "#D6573B"],
)

METHOD_COLORS = {
    "Training MD": "#2E6F9E",    # steel blue
    "IDPAnneal": "#D1651C",      # burnt orange  (the method on trial)
    "Validation MD": "#4F5D6B",  # slate         (the reference)
}

METHODS = ["Training MD", "IDPAnneal", "Validation MD"]


def methods_in(data):
    """The methods this run actually has, in METHODS order.

    A system whose long MD has not finished has no validation ensemble, and
    every drawer that iterates METHODS blindly would raise on it.
    """
    have = data["stats"] if "stats" in data else data
    return [m for m in METHODS if m in have]

# ONE type scale for the whole figure. Five sizes, each with a single job,
# so a label's size says what KIND of thing it is rather than which panel
# it happens to live in. Anything that needs a size takes one of these --
# there is no sixth size for a special case.
#
#   letter    panel letters
#   title     every subplot title, in all three panels
#   axlabel   every axis label
#   tick      every tick label
#   legend    the three keys
#   note      everything written inside an axes: RMSE values, band names,
#             the called-out numbers above a break
FS = {
    "letter": 13,
    "title": 8.5,
    "axlabel": 7.5,
    "tick": 6.8,
    "legend": 7.0,
    "note": 6.5,
}
# Older names kept as aliases so no call site has to care which is which.
FS.update(col_title=FS["title"], bar_title=FS["title"],
          bar_tick=FS["tick"], cbar_tick=FS["tick"],
          cbar_label=FS["axlabel"], suptitle=FS["title"],
          method=FS["title"], sysname=FS["title"],
          stats=FS["note"], bar_value=FS["note"], rmse=FS["note"])

PANEL_LETTER = dict(fontsize=FS["letter"], fontweight="bold", color="0.05")

"""
Rg loading.

The pickles are large, so each system is summarised in ONE pass
and the raw arrays are dropped: per-temperature mean/SEM of Rg, and a
per-temperature P(Rg) histogram with a SEM band over independent replicas
(trajectories for MD, seeds for IDPAnneal). Everything panels A-D need is
derived from those summaries, so nothing has to re-open a pickle.
"""



def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _replica_hists(replicas, edges):
    """Mean, SEM and the per-replica histograms themselves.

    The individual replicas are kept, not just their mean: the divergence
    has no uncertainty without them, since KL is computed from whole
    distributions rather than from points that carry their own error.
    """
    probs = []
    for rg in replicas:
        counts, _ = np.histogram(np.asarray(rg).ravel(), bins=edges)
        total = counts.sum()
        probs.append(counts / total if total else counts.astype(float))
    probs = np.asarray(probs)
    sem = (probs.std(axis=0, ddof=1) / np.sqrt(len(probs))
           if len(probs) > 1 else np.zeros(probs.shape[1]))
    return probs.mean(axis=0), sem, probs


"""
Trend fitting and divergence.
"""



def safe_sems(sems):
    """Replace zero/NaN SEMs with the smallest real one, so 1/SEM weights work."""
    sems = np.asarray(sems, dtype=float)
    good = sems[np.isfinite(sems) & (sems > 0)]
    fallback = good.min() if good.size else 1.0
    return np.where(np.isfinite(sems) & (sems > 0), sems, fallback)


def extract_at_temps(stats, temps):
    use = [t for t in temps if t in stats]
    return (np.array(use, dtype=float),
            np.array([stats[t]["mean"] for t in use], dtype=float),
            np.array([stats[t]["sem"] for t in use], dtype=float))


def select_polynomial_degree(temps, means, sems, degrees=(0, 1, 2),
                             delta_bic=0.5, verbose=True):
    """Pick the trend's polynomial degree from Validation MD alone.

    Fits are weighted by 1/SEM and scored by BIC; the SIMPLEST model within
    `delta_bic` of the best BIC wins, so the line stays a visual guide
    rather than a curve fitted to noise. The chosen degree is then applied
    unchanged to all three methods -- fitting each one separately would let
    the guides differ in shape and invite reading structure into it.
    """
    temps = np.asarray(temps, float)
    means = np.asarray(means, float)
    sems = safe_sems(sems)
    n = len(temps)

    results = []
    for deg in degrees:
        if n < deg + 1:
            continue
        coeff = np.polyfit(temps, means, deg=deg, w=1.0 / sems)
        chi2 = np.sum(((means - np.polyval(coeff, temps)) / sems) ** 2)
        results.append({"degree": deg, "chi2": chi2,
                        "bic": chi2 + (deg + 1) * np.log(n)})

    if not results:
        raise ValueError("not enough Validation MD points to fit a trend")

    best_bic = min(r["bic"] for r in results)
    chosen = min((r for r in results if r["bic"] <= best_bic + delta_bic),
                 key=lambda r: r["degree"])["degree"]

    if verbose:
        names = {0: "constant", 1: "linear", 2: "quadratic"}
        for r in results:
            print(f"    degree {r['degree']} ({names[r['degree']]:<9}) "
                  f"chi2 = {r['chi2']:8.3f}  BIC = {r['bic']:8.3f}  "
                  f"dBIC = {r['bic'] - best_bic:7.3f}")
        print(f"    -> degree {chosen} ({names[chosen]})")

    return chosen


def polynomial_guide(temps, means, sems, degree, n=200):
    """x, y of the weighted polynomial trend line."""
    temps = np.asarray(temps, float)
    coeff = np.polyfit(temps, np.asarray(means, float), deg=degree,
                       w=1.0 / safe_sems(sems))
    xfit = np.linspace(temps.min(), temps.max(), n)
    return xfit, np.polyval(coeff, xfit)


def rmse_vs_validation(data, temps=None,
                       methods=("Training MD", "IDPAnneal")):
    """RMSE of mean Rg against the reference, over the training temperatures.

    The reference is the validation MD where there is one. Without it the
    training MD stands in -- the same substitution the panel makes -- and
    it drops out of the methods, since its RMSE against itself is zero and
    printing it would read as a result.
    """
    temps = temps if temps is not None else data["train_temps"]
    ref_name = ("Validation MD" if "Validation MD" in data["stats"]
                else "Training MD")
    _, ref, _ = extract_at_temps(data["stats"][ref_name], temps)
    out = {}
    for method in methods:
        if method == ref_name or method not in data["stats"]:
            continue
        _, other, _ = extract_at_temps(data["stats"][method], temps)
        out[method] = float(np.sqrt(np.mean((other - ref) ** 2)))
    return out


def kl_divergence(p, q, eps=1e-10):
    """KL(p || q) in nats, over a shared bin grid.

    Both histograms get a small floor before renormalising: a bin the model
    never visits would otherwise send KL to infinity on the strength of one
    empty bin, which says more about sampling than about the model.
    """
    p = np.asarray(p, float) + eps
    q = np.asarray(q, float) + eps
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


def kld_per_system(system_rg, systems, methods=("Training MD", "IDPAnneal")):
    """KL(Validation || model) per temperature, with a replica-based error.

    Point estimate: KL of the replica-averaged histograms, which is what the
    bars show.

    Error bar: the model's replicas (trajectories for MD, the three seeds
    for IDPAnneal) are each scored against the same averaged reference, and
    the SEM of those values is reported. It measures how much the divergence
    moves under the model's own sampling noise. Two honest caveats: it does
    NOT include the reference's sampling noise, and with only three seeds a
    SEM is a coarse estimate. Note also that KL is non-linear, so the mean
    of the per-replica values is not the same as the value computed from the
    mean histogram -- the bar is the latter, by Jensen's inequality the
    smaller of the two.
    """
    out = {}
    for _, label in systems:
        d = system_rg[label]
        out[label] = {}
        # KL(Validation || model) is defined only where both the reference
        # and the model have a histogram -- the MD/generated overlap
        kl_temps = [t for t in d["train_temps"]
                    if "Validation MD" in d["hists"].get(t, {})
                    and all(m in d["hists"][t] for m in methods)]
        for method in methods:
            values, errors = [], []
            for t in kl_temps:
                ref = d["hists"][t]["Validation MD"][0]
                mean_q, _, replicas = d["hists"][t][method]

                values.append(kl_divergence(ref, mean_q))

                per_replica = np.array([kl_divergence(ref, q) for q in replicas])
                errors.append(
                    float(per_replica.std(ddof=1) / np.sqrt(len(per_replica)))
                    if len(per_replica) > 1 else 0.0)

            values = np.array(values)
            out[label][method] = {
                "per_temp": values,
                "per_temp_sem": np.array(errors),
                "temps": list(kl_temps),
                "mean": float(values.mean()) if len(values) else 0.0,
                "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
    return out


def kld_table(kld, system_rg, systems, display_name=None):
    """Per-temperature KL for every system, including those not plotted.

    Panels C and D only have room for two systems; this prints the same
    quantity for all of them so the ones left out of the figure are still
    on the record.
    """
    if display_name is None:
        display_name = lambda s: s

    for _, label in systems:
        temps = system_rg[label]["train_temps"]
        train = kld[label]["Training MD"]
        idp = kld[label]["IDPAnneal"]

        print(f"\n{display_name(label)}  ({label})")
        print(f"  {'T (K)':>7} {'Training MD':>20} {'IDPAnneal':>20} "
              f"{'ratio':>7}")
        for t, a, ae, b, be in zip(temps, train["per_temp"],
                                   train["per_temp_sem"], idp["per_temp"],
                                   idp["per_temp_sem"]):
            ratio = a / b if b > 0 else float("inf")
            print(f"  {t:>7g} {a:>11.4f} +/- {ae:<5.4f} "
                  f"{b:>11.4f} +/- {be:<5.4f} {ratio:>7.2f}")
        print(f"  {'mean':>7} {train['mean']:>11.4f}       "
              f"{idp['mean']:>11.4f}")
        print(f"  {'SD(T)':>7} {train['sd']:>11.4f}       {idp['sd']:>11.4f}")

"""
The five panel drawers.
"""



def resolve_degrees(spec, auto):
    """Per-method trend degree: an int for all, a dict to override some."""
    if spec is None:
        return {m: auto for m in METHODS}
    if isinstance(spec, dict):
        return {m: int(spec.get(m, auto)) for m in METHODS}
    return {m: int(spec) for m in METHODS}


# One y tick step for the Rg axis.
RG_TICK_STEP = 0.05


def draw_rg_vs_temp(ax, data, label, degree_spec=None, ylim=None,
                    show_xlabel=False, show_ylabel=False,
                    verbose=False, dx_frac=0.07, show_rmse=True):
    """Mean Rg against temperature for all three methods, with a trend guide.

    The degree defaults to whatever BIC picks from Validation MD, applied to
    all three methods; `degree_spec` overrides it per method for systems
    where one method genuinely trends and the others do not.
    """
    stats = data["stats"]
    temps = data["train_temps"]

    # the reference the degree is chosen on: the validation MD when there
    # is one, else the training MD -- which is also what the panel compares
    # against in that case
    ref = "Validation MD" if "Validation MD" in stats else "Training MD"
    vt, vm, vs = extract_at_temps(stats[ref], temps)
    if verbose:
        print(f"  {label}:")
    auto = select_polynomial_degree(vt, vm, vs, verbose=verbose)
    degrees = resolve_degrees(degree_spec, auto)
    if verbose and degrees != {m: auto for m in METHODS if m in stats}:
        print("    override -> " + ", ".join(f"{m}: {d}" for m, d in degrees.items()))

    spacing = np.min(np.diff(vt)) if len(vt) > 1 else 10.0
    dx = {"Validation MD": -dx_frac * spacing,
          "IDPAnneal": 0.0,
          "Training MD": +dx_frac * spacing}
    # One marker per method, so the three are told apart by SHAPE as well
    # as colour -- the points sit almost on top of one another at every
    # temperature, and colour alone fails in greyscale and for the ~8% of
    # male readers with a red-green deficiency.
    style = {"Validation MD": dict(marker="o", ms=4.0, zorder=5),
             "IDPAnneal": dict(marker="*", ms=7.6, zorder=6),
             "Training MD": dict(marker="s", ms=3.4, zorder=4)}

    for method in ("Validation MD", "Training MD", "IDPAnneal"):
        if method not in stats:
            continue
        t, m, sem = extract_at_temps(stats[method], temps)
        color = METHOD_COLORS[method]
        xf, yf = polynomial_guide(t, m, sem, degrees[method])
        ax.plot(xf, yf, color=color, lw=1.2, alpha=0.45, zorder=1)
        ax.errorbar(t + dx[method], m, yerr=sem, linestyle="none",
                    color=color, ecolor=color, mfc=color, mec=color,
                    elinewidth=1.0, capsize=1.6, capthick=0.9,
                    **style[method])

    ax.set_title(label, fontsize=FS["col_title"], fontweight="bold", pad=3)
    ax.set_xticks(vt)
    ax.set_xlim(vt.min() - 0.6 * spacing, vt.max() + 0.6 * spacing)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.tick_params(direction="in", top=True, right=True, length=2.5,
                   labelsize=FS["tick"], pad=1.5)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax.grid(True, linestyle="--", linewidth=0.4, color="0.9", zorder=0)
    ax.set_axisbelow(True)
    # One tick step for all four systems: a reader comparing panels is
    # then comparing the same physical distance, whatever each panel's
    # absolute Rg happens to be.
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(RG_TICK_STEP))

    if show_ylabel:
        ax.set_ylabel(r"Mean $R_g$ (nm)", fontsize=FS["axlabel"], labelpad=2)
    if show_xlabel:
        ax.set_xlabel("Temperature (K)", fontsize=FS["axlabel"], labelpad=2)

    # RMSE as a LEGEND rather than a text block: each row carries its
    # method's stroke and marker, so the number is tied to a curve without
    # the reader matching names. Upper right in every panel -- a fixed
    # corner reads as part of the design, a corner that moves per panel
    # reads as an accident.
    if show_rmse:
        r = rmse_vs_validation(data, temps)
        _have = [m for m in METHODS if m in stats]
        all_t = np.concatenate([extract_at_temps(stats[mm], temps)[0] + dx[mm]
                                for mm in _have])
        all_m = np.concatenate([extract_at_temps(stats[mm], temps)[1]
                                for mm in _have])
        draw_rmse_note(ax, r, xs=all_t, ys=all_m)

    return degrees


def draw_rmse_note(ax, rmse, xs=None, ys=None, methods=("Training MD",
                                                        "IDPAnneal"),
                   x=0.985, y=0.975, gap=0.012):
    """The RMSE VALUES only, in the upper right, in the method's colour.

    What each number compares is stated once, in the key --
    "RMSE (Training MD vs Validation MD)" set in the same two colours.
    Repeating that sentence in all four panels spent about a third of each
    panel's width restating something that never changes; here the panel
    carries what differs between panels, and the key carries what does not.
    """
    notes = []
    # only what the caller measured: without a validation ensemble the
    # training MD is the reference and has no RMSE of its own
    for mm in (m for m in methods if m in rmse):
        t = ax.text(x, y, f"RMSE = {rmse[mm]:.3f} nm",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=FS["note"], color=METHOD_COLORS[mm],
                    fontweight="bold", zorder=7)
        notes.append(t)
        ax.figure.canvas.draw()
        bb = ax.transAxes.inverted().transform(t.get_window_extent())
        y = bb[0][1] - gap

    if xs is not None and ys is not None:
        make_room_for(ax, notes, xs, ys)
    return notes


def make_room_for(ax, artists, xs, ys, pad_frac=0.05, tries=3):
    """Raise the top y limit until `artist` clears every data point.

    A fixed corner for the RMSE box is what keeps the four panels looking
    like one design, but in a panel where Rg rises with temperature that
    corner is exactly where the hottest points are -- the top temperature
    disappeared under the box. Rather than move the box, or silently draw
    over a point, the panel grows upward by however much it takes. A
    system that has room to begin with is left at the limits it was given.
    """
    fig = ax.figure
    artists = artists if isinstance(artists, (list, tuple)) else [artists]
    for _ in range(tries):
        fig.canvas.draw()
        grew = False
        for artist in artists:
            patch = getattr(artist, "get_bbox_patch", lambda: None)()
            box = (patch or artist).get_window_extent()
            (x0, y0), (x1, y1) = ax.transData.inverted().transform(
                [[box.x0, box.y0], [box.x1, box.y1]])
            under = (xs >= min(x0, x1)) & (xs <= max(x0, x1)) & (ys >= y0)
            if not under.any():
                continue
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + (ys[under].max() - y0) + pad_frac * (hi - lo))
            grew = True
        if not grew:
            return False
    return True


def rg_view_range(data, temps=None, floor=1e-4, pad=0.04):
    """x range covering where P(Rg) is actually non-negligible."""
    temps = temps if temps is not None else data["train_temps"]
    lo_i, hi_i = len(data["centers"]) - 1, 0
    for temp in temps:
        if temp not in data["hists"]:
            continue
        for method in methods_in(data):
            if method not in data["hists"][temp]:
                continue
            p = data["hists"][temp][method][0]
            idx = np.nonzero(p > floor)[0]
            if idx.size:
                lo_i, hi_i = min(lo_i, idx[0]), max(hi_i, idx[-1])
    lo = data["centers"][max(lo_i, 0)]
    hi = data["centers"][min(hi_i, len(data["centers"]) - 1)]
    span = max(hi - lo, 1e-6)
    return lo - pad * span, hi + pad * span


def draw_rg_distribution(ax, data, temp, title=None, show_xlabel=True,
                         show_ylabel=False, show_means=True):
    """P(Rg) at one temperature, mean over replicas with a SEM band.

    Each method's mean Rg is marked with a vertical line. The distributions
    are skewed, so the mean does not sit at the peak -- and it is the mean,
    not the mode, that the Rg panel plots and the RMSE is computed from, so
    drawing it here connects the two panels.
    """
    for method in methods_in(data):
        if temp not in data["hists"] or method not in data["hists"][temp]:
            continue                      # method not sampled at this temperature
        mean, sem = data["hists"][temp][method][:2]
        color = METHOD_COLORS[method]
        ax.plot(data["centers"], mean, lw=1.3, color=color, zorder=3)
        ax.fill_between(data["centers"], np.clip(mean - sem, 0, None),
                        mean + sem, color=color, alpha=0.22, lw=0, zorder=2)

    if show_means:
        for method in methods_in(data):
            if temp not in data["stats"].get(method, {}):
                continue
            ax.axvline(data["stats"][method][temp]["mean"],
                       color=METHOD_COLORS[method], lw=1.0,
                       linestyle=(0, (4, 2)), alpha=0.9, zorder=4)

    ax.set_xlim(*rg_view_range(data, temps=[temp]))
    ax.set_ylim(bottom=0)
    if title:
        ax.set_title(title, fontsize=FS["col_title"], fontweight="bold", pad=3)
    ax.tick_params(direction="in", top=True, right=True, length=2.5,
                   labelsize=FS["tick"], pad=1.5)
    ax.grid(True, linestyle="--", linewidth=0.4, color="0.9", zorder=0)
    ax.set_axisbelow(True)

    if show_ylabel:
        ax.set_ylabel(r"$P(R_g)$", fontsize=FS["axlabel"], labelpad=2)
    if show_xlabel:
        ax.set_xlabel(r"$R_g$ (nm)", fontsize=FS["axlabel"], labelpad=2)



# Category axis padding: the room below the last category is a reserved
# strip for the legend, so no bar can reach it whatever the numbers are. The
# spine still stops at the last category rather than running past it.
BAR_YLIM = lambda n: (-1.75, n - 1 + 0.72)
BAR_SPINE = lambda n: (-0.62, n - 1 + 0.62)


# Shared y limit for every divergence panel. One scale across all four
# systems is what makes them comparable at a glance -- without it, a panel
# whose worst temperature is 0.01 looks as bad as one at 0.13, because each
# had autoscaled to its own maximum.
KLD_YMAX = 0.08

# Systems whose panel gets a BROKEN y axis instead: a low region on the
# shared 0-KLD_YMAX scale and, above a break, a second region carrying the
# off-scale bars. IN needs one because two of its 280 K bars are off scale
# and they differ from each other more than 4-fold (0.601 vs 0.140) -- a
# truncated bar with a printed value shows the numbers but destroys that
# ratio, which is the thing worth seeing.
#
#   high   (lo, hi) of the upper region. `lo` == KLD_YMAX means the two
#          regions are contiguous: no range of values is hidden, only the
#          scale changes across the break.
#   scale  "log" or "linear" for the upper region. Log, for IN, because a
#          linear region tall enough for 0.601 leaves 0.140 a 2% stub.
#   ticks  explicit upper-region ticks; the strip is ~0.25 in tall, which
#          is not enough for an automatic locator to be trusted.
#   frac   share of the cell height the upper region takes.
#   annotate  {index, values, ratio}: call out one temperature's pair in
#          the upper region. The strip is empty to the right of it, so the
#          numbers and their ratio cost no space at all.
KLD_BREAK = {
    "IN": dict(high=(KLD_YMAX, 1.0), scale="log", ticks=[0.2, 0.6],
               frac=0.20, gap=0.070,
               annotate=dict(index=0, values=True, ratio=True)),
}

# Severity bands, shaded behind every divergence panel. The thresholds are
# a reading aid, not a test: KL has no universal "significant" value, so
# these mark where the four systems' numbers actually separate. "Large"
# starts at KLD_YMAX, so by construction it exists only ABOVE a break: an
# unbroken panel shows small and moderate, and a value in the third band
# is exactly a value that would not have fitted on the shared scale.
# Quote the thresholds in the caption as the convention this figure uses.
#
#   (lo, hi, label, colour, alpha)
KLD_BANDS = (
    (0.00, 0.02, "small", "#3B8C6E", 0.10),
    (0.02, KLD_YMAX, "moderate", "#D9A441", 0.15),
    (KLD_YMAX, np.inf, "large", "#B3452F", 0.11),
)


def _kld_band_shading(ax, bands=KLD_BANDS):
    """Wash the severity bands in behind everything else."""
    if not bands:
        return
    top = ax.get_ylim()[1]
    for lo, hi, _label, colour, alpha in bands:
        if lo >= top:
            continue
        ax.axhspan(lo, min(hi, top), facecolor=colour, alpha=alpha,
                   edgecolor="none", zorder=0)


def _kld_band_key(ax, bands=KLD_BANDS, ymax=KLD_YMAX):
    """Name the bands once, right-aligned inside one panel.

    In the panel that carries it, the right-hand columns are the warm
    temperatures -- the ones that converge -- so the upper two bands are
    empty there and the labels land on white.
    """
    if not bands:
        return
    x = ax.get_xlim()[1] - 0.25
    for lo, hi, label, colour, _alpha in bands:
        hi = min(hi, ymax)
        if lo >= ymax:
            continue
        ax.text(x, 0.5 * (lo + hi), label, ha="right", va="center",
                fontsize=FS["stats"], color=colour, style="italic",
                zorder=2)


def _kld_bars(ax, temps, train, idp, bar_w, offset):
    """The grouped bars themselves, drawn identically on every axes that
    shows them -- both halves of a broken panel draw the full data and let
    their own y limits decide what is visible."""
    x = np.arange(len(temps))
    for vals, off, method in ((np.asarray(train, float), -offset, "Training MD"),
                              (np.asarray(idp, float), +offset, "IDPAnneal")):
        ax.bar(x + off, np.asarray(vals, float), bar_w,
               color=METHOD_COLORS[method], edgecolor="0.2", linewidth=0.5,
               zorder=3)
    return x


def _kld_style(ax, temps, x, show_xlabel, show_ylabel, ylabel=True):
    """Grid, ticks and spines shared by broken and unbroken panels."""
    ax.set_xlim(-0.72, len(temps) - 0.28)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.45, color="0.88",
            zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction="in", length=2.2, labelsize=FS["tick"], pad=1.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if show_xlabel:
        ax.set_xlabel("Temperature (K)", fontsize=FS["axlabel"], labelpad=2)


# The y axis names the quantity; the key above the block says which
# distribution is P and which is Q for each colour. Units are nats
# throughout -- stated in the caption rather than on four axes.
KLD_YLABEL = r"$D_{\mathrm{KL}}(P\,\|\,Q)$"


def draw_kld_vbars(ax, temps, train, idp, title=None, show_xlabel=True,
                   show_ylabel=False, bar_w=0.38, offset=0.20,
                   ymax=KLD_YMAX, bands=KLD_BANDS, band_key=False):
    """KL per temperature as VERTICAL grouped bars.

    Vertical because of the cell shape: four of these have to fit under
    the distributions, which leaves it short and wide. Horizontal bars in that
    space come out roughly 0.05 in thick and unreadable, whereas the wide,
    short cell suits temperature running along x.

    Colours are the figure key's; one two-entry key above the block serves
    all four panels, so no panel carries a legend inside its own axes --
    at this size a boxed legend would eat a third of the plotting area.

    `ymax` is the shared ceiling. A system with bars above it should get a
    broken axis (`draw_kld_vbars_broken`) rather than be drawn here, where
    an over-range bar would simply be cut off at the spine.
    """
    x = _kld_bars(ax, temps, train, idp, bar_w, offset)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:g}" for t in temps])
    ax.set_ylim(0, ymax)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))

    _kld_band_shading(ax, bands)
    if band_key:
        _kld_band_key(ax, bands, ymax)
    _kld_style(ax, temps, x, show_xlabel, show_ylabel)
    if title:
        ax.set_title(title, fontsize=FS["col_title"], fontweight="bold", pad=3)
    if show_ylabel:
        ax.set_ylabel(KLD_YLABEL, fontsize=FS["axlabel"], labelpad=2)


# =========================================================================== #
# loading from a framework run directory
# =========================================================================== #
def load_rg(gen_dir, bins=60, seeds=(0, 42, 123), data=None):
    """Reduce one system's pickles to what the Rg panels need.

    The pickles are large, so this makes one pass and keeps only summaries:
    per-temperature Rg mean/SEM per method, and a per-temperature P(Rg) with
    a SEM band over replicas.

    `train_temps` are the temperatures the MD ran. Any further temperature in
    the generated pickles is kept in `all_temps` and drawn as an open marker:
    there is no MD to compare it against.
    """
    training, validation, idp = data if data else \
        H.load_run_dir(gen_dir, seeds=seeds)

    train_temps = sorted(training.keys())
    all_temps = sorted(idp[0].keys())
    ood_temps = [t for t in all_temps if t not in train_temps]

    # one bin grid per system, spanning every method at the shared
    # temperatures, so histograms compare bin by bin and KL is defined
    lo, hi = np.inf, -np.inf
    for T in train_temps:
        arrays = [H.get_property(training, T, "rg")]
        if validation is not None and T in validation:
            arrays.append(H.get_property(validation, T, "rg"))
        arrays += [H.get_property(s, T, "rg") for s in idp if T in s]
        for rg in arrays:
            rg = np.asarray(rg).ravel()
            lo, hi = min(lo, rg.min()), max(hi, rg.max())
    edges = np.linspace(lo, hi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def md_stats(d):
        """Per-temperature mean/SEM, trajectories as replicas."""
        out = {}
        for T in sorted(d):
            means, sds = [], []
            for idx in sorted(d[T]):
                rg = np.asarray(d[T][idx]["rg"]).ravel()
                means.append(rg.mean()); sds.append(rg.std(ddof=1))
            means = np.array(means)
            out[T] = {"traj_mean": means, "traj_sd": np.array(sds),
                      "mean": means.mean(),
                      "sem": means.std(ddof=1) / np.sqrt(len(means))
                      if len(means) > 1 else 0.0}
        return out

    def idp_stats(seeds_data):
        """Same, with the seeds as the replicas."""
        out = {}
        for T in sorted(seeds_data[0]):
            means, sds = [], []
            for s in seeds_data:
                rg = np.asarray(s[T]["rg"]).ravel()
                means.append(rg.mean()); sds.append(rg.std(ddof=1))
            means = np.array(means)
            out[T] = {"seed_mean": means, "seed_sd": np.array(sds),
                      "mean": means.mean(),
                      "sem": means.std(ddof=1) / np.sqrt(len(means))
                      if len(means) > 1 else 0.0}
        return out

    hists = {}
    for T in train_temps:
        h = {"Training MD": _replica_hists(
                [training[T][i]["rg"] for i in sorted(training[T])], edges)}
        # IDPAnneal only where every seed sampled this temperature -- the
        # generated set may cover a subset of the MD temperatures
        if all(T in s for s in idp):
            h["IDPAnneal"] = _replica_hists([s[T]["rg"] for s in idp], edges)
        if validation is not None and T in validation:
            h["Validation MD"] = _replica_hists(
                [validation[T][i]["rg"] for i in sorted(validation[T])], edges)
        hists[T] = h

    stats = {"Training MD": md_stats(training),
             "IDPAnneal": idp_stats(idp)}
    if validation is not None:
        stats["Validation MD"] = md_stats(validation)

    overlap_temps = [T for T in train_temps if all(T in s for s in idp)]
    return {"stats": stats, "train_temps": train_temps,
            "all_temps": all_temps, "ood_temps": ood_temps,
            "overlap_temps": overlap_temps,
            "edges": edges, "centers": centers, "hists": hists,
            "has_validation": validation is not None}


# =========================================================================== #
# the two figures
# =========================================================================== #
def _rg_legend(ax, methods, has_unseen=False, loc="best"):
    """Name every series the panel drew.

    Built by hand rather than from the axes handles: the trend line and the
    markers are separate artists per method, so collecting handles gives two
    entries for each. These proxies carry the marker and the colour, which is
    what identifies a series."""
    from matplotlib.lines import Line2D
    h = []
    for m in methods:
        h.append(Line2D([], [], color=METHOD_COLORS[m],
                        marker=METHOD_MARKERS.get(m, "o"),
                        ms=METHOD_MS.get(m, 6), lw=1.6, mec=METHOD_COLORS[m],
                        label=m))
    if has_unseen:
        h.append(Line2D([], [], color=METHOD_COLORS["IDPAnneal"],
                        marker="*", ms=11, mfc="white", mew=1.3,
                        mec=METHOD_COLORS["IDPAnneal"], linestyle="none",
                        label="IDPAnneal — unseen T (no MD)"))
    ax.legend(handles=h, frameon=False, fontsize=FS.get("legend", 7.5),
              loc=loc, handlelength=1.8, borderpad=0.3,
              labelspacing=0.35, handletextpad=0.5)


# marker per method, so a series is identifiable without colour alone
METHOD_MARKERS = {"Training MD": "s", "IDPAnneal": "*", "Validation MD": "o"}
METHOD_MS = {"Training MD": 5.5, "IDPAnneal": 10, "Validation MD": 5.5}


def _panel(data, label, ax, temps, methods, degree_spec, ylim, show_rmse):
    """One Rg-vs-T panel restricted to `temps` and `methods`."""
    sub = {"stats": {m: {T: v for T, v in data["stats"][m].items()
                         if T in temps}
                     for m in methods if m in data["stats"]},
           "train_temps": [t for t in data["train_temps"] if t in temps],
           "edges": data["edges"], "centers": data["centers"],
           "hists": data["hists"]}
    draw_rg_vs_temp(ax, sub, label, degree_spec=degree_spec, ylim=ylim,
                    show_xlabel=True, show_ylabel=True, show_rmse=show_rmse)
    return sub


def figure_rg_md(gen_dir, label, seeds=(0, 42, 123), out=None, data=None,
                 reduced=None, degree_spec=None, ylim=None, show_rmse=True,
                 figsize=(4.6, 4.4), legend=True, legend_loc="best"):
    """IDPAnneal against the MD, at the MD's own temperatures.

    Generated temperatures with no MD are left out: this panel is the
    comparison, and a point with nothing to compare against does not belong
    in it. figure_rg_interp shows those."""
    d = reduced or load_rg(gen_dir, seeds=seeds, data=data)
    fig, ax = plt.subplots(figsize=figsize)
    methods = [m for m in ("Training MD", "IDPAnneal", "Validation MD")
               if m in d["stats"]]
    _panel(d, label, ax, d["train_temps"], methods, degree_spec, ylim,
           show_rmse)
    if legend:
        _rg_legend(ax, methods, has_unseen=False, loc=legend_loc)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig, d


def figure_rg_interp(gen_dir, label, seeds=(0, 42, 123), out=None, data=None,
                     reduced=None, degree_spec=None, ylim=None,
                     with_md=True, figsize=(4.6, 4.4), legend=True,
                     legend_loc="best"):
    """IDPAnneal at every temperature it was sampled at.

    Filled where the MD ran, open where it did not. with_md keeps the MD in
    pale behind it, so the interpolated points can be read against the
    measured ones; with_md=False shows the model alone."""
    d = reduced or load_rg(gen_dir, seeds=seeds, data=data)
    if not d["ood_temps"]:
        print(f"[fig] {label}: no generated temperature outside the MD set")
    fig, ax = plt.subplots(figsize=figsize)

    methods = ["IDPAnneal"]
    if with_md:
        methods += [m for m in ("Training MD", "Validation MD")
                    if m in d["stats"]]
    _panel(d, label, ax, d["all_temps"], methods, degree_spec, ylim,
           show_rmse=False)

    # open markers for the temperatures with no MD behind them
    st = d["stats"]["IDPAnneal"]
    ood = [T for T in d["ood_temps"] if T in st]
    if ood:
        ax.errorbar([T for T in ood], [st[T]["mean"] for T in ood],
                    yerr=[st[T]["sem"] for T in ood],
                    fmt="*", ms=11, mfc="white",
                    mec=METHOD_COLORS["IDPAnneal"], mew=1.3,
                    ecolor=METHOD_COLORS["IDPAnneal"], capsize=2.5,
                    lw=1.0, linestyle="none", zorder=6)
    if legend:
        _rg_legend(ax, methods, has_unseen=bool(ood), loc=legend_loc)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig, d


# =========================================================================== #
# P(Rg) and the divergence from it
# =========================================================================== #
# Severity bands for a 0-1 divergence axis. A reading aid, not a test: KL
# has no universal "significant" value, and these edges are only where the
# differences between a close model and a poor one become easy to see.
KLD_BANDS_01 = (
    (0.000, 0.010, "small", "#3B8C6E", 0.10),
    (0.010, 0.040, "moderate", "#D9A441", 0.15),
    (0.040, 0.100, "large", "#B3452F", 0.11),
)


def _dist_legend(ax, methods, loc="upper right"):
    """Name the P(Rg) curves. Lines, not markers: the distribution panels
    draw curves with a shaded SEM band and no markers at all."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=METHOD_COLORS[m], lw=1.8, label=m)
         for m in methods]
    ax.legend(handles=h, frameon=False, fontsize=FS.get("legend", 7),
              loc=loc, handlelength=1.6, borderpad=0.25,
              labelspacing=0.3, handletextpad=0.5)


def _kld_legend(ax, loc="upper right"):
    """Name the two bar series as the divergences they are.

    "Training MD" alone would read as the training ensemble's own value;
    each bar is a distance between two distributions, so the label names
    both."""
    from matplotlib.patches import Patch
    h = [Patch(facecolor=METHOD_COLORS[m], edgecolor="none",
               label=rf"$D_{{\mathrm{{KL}}}}$(Validation MD $\|$ {m})")
         for m in ("Training MD", "IDPAnneal")]
    ax.legend(handles=h, frameon=False, fontsize=FS.get("legend", 7),
              loc=loc, handlelength=1.1, borderpad=0.25,
              labelspacing=0.3, handletextpad=0.5)


def kld_for_system(reduced, label="system",
                   methods=("Training MD", "IDPAnneal")):
    """KL(Validation || model) per temperature, for one system.

    Wraps the multi-system routine in a one-entry dict. Validation is the
    reference, so there is nothing to compute without it."""
    if not reduced.get("has_validation"):
        raise SystemExit(
            "ERROR: KL needs validation.pkl -- it is the reference the "
            "models are scored against")
    out = kld_per_system({label: reduced}, [(label, label)], methods)[label]
    return out


def figure_rg_dist(gen_dir, label, seeds=(0, 42, 123), out=None, data=None,
                   reduced=None, temps=None, ncol=3, show_means=True,
                   panel_size=(3.0, 2.3)):
    """P(Rg) at each temperature, one panel per temperature.

    temps defaults to every MD temperature. Each panel is the replica mean
    with a SEM band -- trajectories for MD, seeds for IDPAnneal -- so the
    spread shown is sampling uncertainty, not the width of the ensemble.
    """
    d = reduced or load_rg(gen_dir, seeds=seeds, data=data)
    temps = list(temps) if temps is not None else list(d["train_temps"])
    n = len(temps)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(panel_size[0] * ncol,
                                      panel_size[1] * nrow))
    for k, T in enumerate(temps):
        ax = axes[k // ncol][k % ncol]
        draw_rg_distribution(ax, d, T, title=f"{T} K",
                             show_xlabel=(k // ncol == nrow - 1),
                             show_ylabel=(k % ncol == 0),
                             show_means=show_means)
    for k in range(n, nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.suptitle(f"{label}  —  $P(R_g)$ per temperature", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig, d


def figure_rg_dist_kld(gen_dir, label, seeds=(0, 42, 123), out=None,
                       data=None, reduced=None, temps=None, ncol=3,
                       show_means=True, panel_size=(3.0, 2.3), ymax=0.1,
                       bands=KLD_BANDS_01, legend=True, bar_w=0.26,
                       bar_offset=0.15):
    """The distributions above the divergence computed from them.

    Same histograms in both halves: the KL numbers are exactly the distance
    between the curves drawn above, which is the point of showing them
    together rather than in separate figures.

    The divergence axis is fixed at 0-`ymax` (0.1 by default) so panels
    from different systems can be set beside each other, and shaded by
    `bands` to say what counts as small, moderate and large. A bar above
    the ceiling is cut by the spine, so its value is written at the top of
    the axis -- the number survives even though the length cannot.

    bar_w / bar_offset size the paired bars. The drawer's own defaults
    (0.38 / 0.2) nearly close the gap between temperature groups; these are
    narrower so the pairs read as pairs."""
    d = reduced or load_rg(gen_dir, seeds=seeds, data=data)
    k = kld_for_system(d, label)
    temps = list(temps) if temps is not None else list(d["train_temps"])
    n = len(temps)
    nrow = int(np.ceil(n / ncol))

    fig = plt.figure(figsize=(panel_size[0] * ncol,
                              panel_size[1] * nrow + 2.6))
    gs = fig.add_gridspec(nrow + 1, ncol,
                          height_ratios=[1.0] * nrow + [1.15],
                          hspace=0.55, wspace=0.30)
    for j, T in enumerate(temps):
        ax = fig.add_subplot(gs[j // ncol, j % ncol])
        draw_rg_distribution(ax, d, T, title=f"{T} K",
                             show_xlabel=(j // ncol == nrow - 1),
                             show_ylabel=(j % ncol == 0),
                             show_means=show_means)
    ax_k = fig.add_subplot(gs[nrow, :])
    tr = k["Training MD"]["per_temp"]
    ip = k["IDPAnneal"]["per_temp"]
    kl_temps = k["IDPAnneal"].get("temps", list(d["train_temps"]))
    draw_kld_vbars(ax_k, list(kl_temps), tr, ip,
                   title=None, show_xlabel=True, show_ylabel=True,
                   ymax=ymax, bands=bands, band_key=False,
                   bar_w=bar_w, offset=bar_offset)
    ax_k.set_ylim(0, ymax)

    # A bar taller than the ceiling is clipped at the spine with nothing to
    # say so. Write its value at the top, above the bar it belongs to, so
    # the panel never understates a divergence it cannot draw.
    over = [(T, v, m) for m, vals in (("Training MD", tr), ("IDPAnneal", ip))
            for T, v in zip(kl_temps, vals) if v > ymax]
    if over:
        xs = {T: i for i, T in enumerate(kl_temps)}
        dx = {"Training MD": -bar_offset, "IDPAnneal": bar_offset}
        for T, v, m in over:
            ax_k.annotate(f"{v:.2f}", xy=(xs[T] + dx[m], ymax),
                          xytext=(0, 2), textcoords="offset points",
                          ha="center", va="bottom", rotation=90,
                          fontsize=FS.get("stats", 7),
                          color=METHOD_COLORS[m], fontweight="bold",
                          clip_on=False, zorder=6)
        print(f"[kld] {len(over)} bar(s) above the {ymax:g} ceiling, "
              f"value written on the axis")
    # the band names, placed inside the axes at each band's midpoint; the
    # key is drawn here rather than by draw_kld_vbars so it follows the
    # 0-1 edges above rather than the drawer's own ceiling
    if bands:
        xr = ax_k.get_xlim()
        for lo, hi, name, colour, _a in bands:
            if lo >= ymax:
                continue
            # outside the right spine: inside, the warmest temperature's
            # bars run straight through the words
            ax_k.text(xr[1] + 0.015 * (xr[1] - xr[0]),
                      0.5 * (lo + min(hi, ymax)), name,
                      ha="left", va="center", style="italic",
                      fontsize=FS.get("stats", 7), color=colour,
                      clip_on=False, zorder=2)
    if legend:
        _kld_legend(ax_k)
        _dist_legend(fig.axes[0],
                     [m for m in ("Training MD", "IDPAnneal",
                                  "Validation MD") if m in d["stats"]])

    fig.suptitle(
        rf"{label}  —  $P(R_g)$ per temperature, and "
        rf"$D_{{\mathrm{{KL}}}}$(Validation MD $\|$ model)",
        fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig, (d, k)
