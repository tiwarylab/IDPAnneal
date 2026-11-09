"""
validation/fig_spib.py -- SPIB landscape and state-population parity.

Panel A: free energy, state projection and the population profile in the SPIB
latent space, one row per ensemble (Training MD / IDPAnneal / Validation MD;
the last is dropped when there is no validation.pkl yet).

Panel B: per-(temperature, state) population of Training MD and of IDPAnneal,
each against the Validation MD, on a broken axis so the rare states and the
dominant one are both readable. One marker shape per method, so a point
carries its method when a column is read on its own; colour is spent on
temperature. `show_improvement` ghosts the training point and arrows to where
IDPAnneal moved it.

    from fig_spib import figure_spib
    figure_spib(GEN_DIR, label="TDP43 CR", fes_temp=300,
                out="fig_spib_tdp43.png")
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
from style import *                      # noqa: F401,F403
from style import cm_fessa, cm_temp, STATE_PALETTE, METHOD_COLORS, FS
import helpers as H

"""
State-population parity, on a broken axis.
"""



# One shape per method, so a point carries its method even when
# the two columns are looked at separately -- colour is spent on
# temperature here and cannot do it.
PARITY_MARKER = {"Training MD": "o", "IDPAnneal": "*"}

# A five-pointed star has thin arms and a mostly empty bounding box, so it
# has to be drawn bigger than a circle to carry the same weight. These are
# marker sizes in points; the training scatter is sized in points SQUARED
# and converts below.
PARITY_MS = {"Training MD": 4.6, "IDPAnneal": 7.8}

RARE_HI = 0.1

LOW_END = 0.62
HIGH_START = 0.70
BREAK_MID = 0.5 * (LOW_END + HIGH_START)

LOW_TICK_CANDIDATES = [
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05,
    0.1, 0.2, 0.5, 1.0, 2, 5, 10, 20, 50,
]
HIGH_TICK_CANDIDATES = [50, 60, 65, 70, 75, 80, 85, 90, 95, 97, 99, 100]

RARE_CANDIDATE_TICKS = np.array([
    None, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1,
])
RARE_CANDIDATE_LABELS = [
    "0", r"$10^{-8}$", r"$10^{-7}$", r"$10^{-6}$", r"$10^{-5}$",
    r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$",
]


def format_tick(v):
    if v == int(v) and v >= 1:
        return str(int(v))
    return f"{v:g}"


def make_tick_candidates(lo, hi, candidates):
    ticks = sorted(set([lo, hi] + [v for v in candidates if lo < v < hi]))
    return np.array(ticks), [format_tick(v) for v in ticks]


def make_broken_transform(low_lo, low_hi, high_lo, high_hi):
    def transform(values):
        scalar_input = np.isscalar(values)
        values = np.atleast_1d(np.asarray(values, dtype=float))
        result = np.full(values.shape, np.nan, dtype=float)

        low_mask = (values >= low_lo) & (values <= low_hi)
        if np.any(low_mask):
            low_fraction = (
                np.log10(values[low_mask] / low_lo) / np.log10(low_hi / low_lo)
            )
            result[low_mask] = LOW_END * low_fraction

        high_mask = (values >= high_lo) & (values <= high_hi)
        if np.any(high_mask):
            high_fraction = (values[high_mask] - high_lo) / (high_hi - high_lo)
            result[high_mask] = HIGH_START + (1.0 - HIGH_START) * high_fraction

        if scalar_input:
            return result[0]
        return result

    return transform


def in_main_range(values, low_lo, low_hi, high_lo, high_hi):
    values = np.asarray(values)
    return (
        ((values >= low_lo) & (values <= low_hi))
        | ((values >= high_lo) & (values <= high_hi))
    )


def zero_to_level(values, level):
    values = np.asarray(values)
    return np.where(values == 0, level, values)


def add_break_marks(ax):
    p = BREAK_MID
    d = 0.012
    gap = 0.010
    segments = [
        ([p - gap - d, p - gap + d], [-d, +d]),
        ([p + gap - d, p + gap + d], [-d, +d]),
        ([p - gap - d, p - gap + d], [1 - d, 1 + d]),
        ([p + gap - d, p + gap + d], [1 - d, 1 + d]),
        ([-d, +d], [p - gap - d, p - gap + d]),
        ([-d, +d], [p + gap - d, p + gap + d]),
        ([1 - d, 1 + d], [p - gap - d, p - gap + d]),
        ([1 - d, 1 + d], [p + gap - d, p + gap + d]),
    ]
    for xs, ys in segments:
        ax.plot(xs, ys, transform=ax.transAxes, color="0.25", lw=1.0, clip_on=False)


def add_break_band(ax):
    band_color = "#F1F3F5"
    edge_color = "#DCE0E5"
    ax.axvspan(LOW_END, HIGH_START, color=band_color, zorder=0, lw=0)
    for xb in (LOW_END, HIGH_START):
        ax.axvline(xb, color=edge_color, lw=0.5, zorder=0)
    ax.axhspan(LOW_END, HIGH_START, color=band_color, zorder=0, lw=0)
    for yb in (LOW_END, HIGH_START):
        ax.axhline(yb, color=edge_color, lw=0.5, zorder=0)


def make_rare_inset(ax, zero_level):
    axin = ax.inset_axes([0.62, 0.11, 0.33, 0.33])
    axin.set_facecolor("white")
    axin.patch.set_alpha(0.97)
    axin.patch.set_zorder(10)
    for spine in axin.spines.values():
        spine.set_zorder(12)
    axin.set_xscale("log")
    axin.set_yscale("log")
    rare_plot_min = zero_level * 0.65
    axin.set_xlim(rare_plot_min, RARE_HI)
    axin.set_ylim(rare_plot_min, RARE_HI)
    axin.plot([zero_level, RARE_HI], [zero_level, RARE_HI],
              "--", color="0.30", lw=0.9, zorder=1)
    axin.axhline(zero_level, color=ZERO_COLOR, linestyle=":", lw=0.9, alpha=0.8, zorder=1)
    axin.axvline(zero_level, color=ZERO_COLOR, linestyle=":", lw=0.9, alpha=0.8, zorder=1)
    axin.set_aspect("equal", adjustable="box")
    axin.tick_params(direction="in", top=True, right=True, which="both",
                     labelsize=5.5, length=2.0, pad=1.2)
    for spine in axin.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("0.3")
    axin.text(0.05, 0.95, "Rare (<0.1%)", transform=axin.transAxes,
              ha="left", va="top", fontsize=6, fontweight="bold", color="0.25",
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
              zorder=13)
    return axin


def report_axis_break(system_data, systems, axis_ranges, display_name=None,
                      max_listed=10):
    """Account for every population a parity panel does not draw.

    A panel plots only values inside [low_lo, low_hi] or [high_lo, high_hi].
    Anything else -- in the omitted band between the two, below the low
    floor, or above the high ceiling -- is simply absent, with nothing in
    the figure to show it was dropped. So moving a boundary can silently
    delete points that were visible before.

    This prints how many points each region is swallowing and the series /
    temperature / value of the ones inside the break, so the ranges can be
    checked against the data instead of against the picture.

    figure_spib does not call it; run it by hand when choosing axis_range
    for a new system:

        from fig_spib import spib_parity_data, report_axis_break
        d = spib_parity_data(training, validation, idp)
        report_axis_break({"my system": d}, [("my system", "my system")],
                          {"my system": ((0.1, 20), (60, 100))}, str)
    """
    # Rows are keyed by the INTERNAL label, which is what the axis-range
    # mapping uses; the printed name is shown alongside when they differ.
    if display_name is None:
        display_name = lambda st: st

    print("Axis-break check -- populations outside the drawn ranges are NOT plotted")
    print(f"  {'system':<20} {'break band':>12} {'in break':>9} "
          f"{'below floor':>12} {'above ceiling':>14}")

    for _, label in systems:
        d = system_data[label]
        (low_lo, low_hi), (high_lo, high_hi) = axis_ranges[label]

        n_states = max(int(d.get("n_states", 1)), 1)
        series = (("Training MD", np.asarray(d["train_all"])),
                  ("IDPAnneal", np.asarray(d["idp_all"])),
                  ("Validation MD", np.asarray(d["valid_all"])))

        in_break, below, above = [], 0, 0
        for name, values in series:
            for i in np.where((values > low_hi) & (values < high_lo))[0]:
                in_break.append((name, float(d["temp_all"][i]),
                                 int(i % n_states), float(values[i])))
            below += int(np.count_nonzero(values < low_lo))
            above += int(np.count_nonzero(values > high_hi))

        shown = display_name(label)
        name = label if shown == label else f"{label} ({shown})"
        print(f"  {name:<20} {f'{low_hi:g}-{high_lo:g}%':>12} {len(in_break):>9} "
              f"{below:>12} {above:>14}")

        for name, temp, slot, value in sorted(in_break, key=lambda h: -h[3])[:max_listed]:
            print(f"      -> {name:<14} T = {temp:g} K   state #{slot:<3} {value:6.2f}%")
        if len(in_break) > max_listed:
            print(f"      -> ... and {len(in_break) - max_listed} more")

    print("  (below floor = rare/zero states; visible only with show_inset=True)")


def plot_system_row(
    fig, ax_train, ax_idp, data, panel_letter, system_name, cmap, norm,
    low_range, high_range,
    show_col_titles=False, show_xlabel=False, show_inset=True,
    show_ci=True, show_letter=True, show_name=True, show_ylabel=True,
    show_11_label=True, show_improvement=False,
):
    """Draw one system's two parity panels into the given pair of axes."""

    LOW_LO, LOW_HI = low_range
    HIGH_LO, HIGH_HI = high_range

    valid_all = data["valid_all"]
    train_all = data["train_all"]
    idp_all = data["idp_all"]
    idp_sem_all = data["idp_sem_all"]
    temp_all = data["temp_all"]

    axes = (ax_train, ax_idp)

    # ---- metrics (from ORIGINAL values) --------------------------------
    train_rmse = np.sqrt(np.mean((train_all - valid_all) ** 2))
    idp_rmse = np.sqrt(np.mean((idp_all - valid_all) ** 2))
    train_pearson, _ = pearsonr(valid_all, train_all)
    idp_pearson, _ = pearsonr(valid_all, idp_all)
    train_spearman, _ = spearmanr(valid_all, train_all)
    idp_spearman, _ = spearmanr(valid_all, idp_all)
    train_slope, _, _, _, _ = linregress(valid_all, train_all)
    idp_slope, _, _, _, _ = linregress(valid_all, idp_all)

    # ---- visual zero level ---------------------------------------------
    all_values = np.concatenate([valid_all, train_all, idp_all])
    positive_values = all_values[all_values > 0]
    zero_level = positive_values.min() / 1000

    valid_plot = zero_to_level(valid_all, zero_level)
    train_plot = zero_to_level(train_all, zero_level)
    idp_plot = zero_to_level(idp_all, zero_level)

    transform = make_broken_transform(LOW_LO, LOW_HI, HIGH_LO, HIGH_HI)

    main_train_mask = (
        in_main_range(valid_all, LOW_LO, LOW_HI, HIGH_LO, HIGH_HI)
        & in_main_range(train_all, LOW_LO, LOW_HI, HIGH_LO, HIGH_HI)
    )
    main_idp_mask = (
        in_main_range(valid_all, LOW_LO, LOW_HI, HIGH_LO, HIGH_HI)
        & in_main_range(idp_all, LOW_LO, LOW_HI, HIGH_LO, HIGH_HI)
    )

    valid_main_plot = transform(valid_all)
    train_main_plot = transform(train_all)
    idp_main_plot = transform(idp_all)

    ax_train.scatter(
        valid_main_plot[main_train_mask], train_main_plot[main_train_mask],
        c=temp_all[main_train_mask], cmap=cmap, norm=norm,
        marker=PARITY_MARKER["Training MD"],
        s=PARITY_MS["Training MD"] ** 2,
        edgecolor="0.15", linewidth=0.4, alpha=0.9, zorder=3,
    )

    # On one system only, show the MOVE rather than the endpoint: a ghost
    # of where the training ensemble put each state, and an arrow to where
    # IDPAnneal put it. It doubles the ink, so it is off by default and
    # worth turning on for one figure rather than a whole set.
    if show_improvement:
        both = main_train_mask & main_idp_mask
        for j in np.where(both)[0]:
            xj = valid_main_plot[j]
            ax_idp.plot(xj, train_main_plot[j],
                        marker=PARITY_MARKER["Training MD"],
                        ms=PARITY_MS["Training MD"],
                        mfc=METHOD_COLORS["Training MD"], alpha=0.30,
                        mec=METHOD_COLORS["Training MD"], mew=0.5,
                        linestyle="none", zorder=2)
            ax_idp.annotate(
                "", xy=(xj, idp_main_plot[j]), xytext=(xj,
                                                       train_main_plot[j]),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="0.45",
                                alpha=0.65, shrinkA=2.0, shrinkB=3.0,
                                mutation_scale=6), zorder=2)

        # A state the training ensemble puts on this axis and IDPAnneal
        # puts off the bottom of it. There is no marker to arrow TO, so the
        # arrow runs to the axis limit and the value is written beside it --
        # otherwise the panel just shows one point fewer than its
        # neighbour and reads as though the system had fewer states.
        left = (main_train_mask & ~main_idp_mask
                & (np.asarray(idp_all) < LOW_LO))
        for j in np.where(left)[0]:
            xj = valid_main_plot[j]
            ax_idp.plot(xj, train_main_plot[j],
                        marker=PARITY_MARKER["Training MD"],
                        ms=PARITY_MS["Training MD"],
                        mfc=METHOD_COLORS["Training MD"], alpha=0.30,
                        mec=METHOD_COLORS["Training MD"], mew=0.5,
                        linestyle="none", zorder=2)
            ax_idp.annotate(
                "", xy=(xj, 0.0), xytext=(xj, train_main_plot[j]),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="0.45",
                                alpha=0.75, shrinkA=2.0, shrinkB=0.0,
                                mutation_scale=6), zorder=2)
            ax_idp.annotate(
                f"{idp_all[j]:.2f}%", xy=(xj, 0.0), xytext=(3, 3),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=FS["stats"], color="0.25", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                          pad=0.8))

    for i in np.where(main_idp_mask)[0]:
        color = cmap(norm(temp_all[i]))
        x = valid_main_plot[i]
        y = idp_main_plot[i]
        y_original = idp_all[i]
        err = idp_sem_all[i]

        if LOW_LO <= y_original <= LOW_HI:
            lower_original = max(LOW_LO, y_original - err)
            upper_original = min(LOW_HI, y_original + err)
        else:
            lower_original = max(HIGH_LO, y_original - err)
            upper_original = min(HIGH_HI, y_original + err)

        y_lower_plot = transform(lower_original)
        y_upper_plot = transform(upper_original)

        ax_idp.errorbar(
            x, y, yerr=np.array([[y - y_lower_plot], [y_upper_plot - y]]),
            fmt=PARITY_MARKER["IDPAnneal"], ms=PARITY_MS["IDPAnneal"],
            mfc=color, mec="0.15", mew=0.4,
            ecolor=color, elinewidth=0.8, capsize=1.5, alpha=0.9, zorder=4,
        )

    # ---- optional 95% agreement band -----------------------------------
    def ci_halfwidth_dex(pred):
        both_pos = (valid_all > 0) & (pred > 0)
        if both_pos.sum() < 3:
            return None
        resid = np.log10(pred[both_pos]) - np.log10(valid_all[both_pos])
        return 1.96 * np.std(resid, ddof=1)

    def draw_ci_band(ax, half_dex):
        if half_dex is None:
            return
        factor = 10 ** half_dex
        for lo, hi in ((LOW_LO, LOW_HI), (HIGH_LO, HIGH_HI)):
            grid = np.linspace(lo, hi, 100)
            upper = np.clip(grid * factor, lo, hi)
            lower = np.clip(grid / factor, lo, hi)
            ax.fill_between(transform(grid), transform(lower), transform(upper),
                            color="#999999", alpha=0.18, lw=0, zorder=0)

    if show_ci:
        draw_ci_band(ax_train, ci_halfwidth_dex(train_all))
        draw_ci_band(ax_idp, ci_halfwidth_dex(idp_all))

    # ---- 1:1 lines ------------------------------------------------------
    for ax in axes:
        ax.plot([transform(LOW_LO), transform(LOW_HI)],
                [transform(LOW_LO), transform(LOW_HI)],
                linestyle=(0, (5, 3)), color="#555555", lw=1.0, zorder=1)
        ax.plot([transform(HIGH_LO), transform(HIGH_HI)],
                [transform(HIGH_LO), transform(HIGH_HI)],
                linestyle=(0, (5, 3)), color="#555555", lw=1.0, zorder=1)


    # ---- "1:1 agreement", placed where the diagonal is actually free ----
    #
    # Drawn once for the whole grid, on the first row's Training MD panel.
    #
    # A fixed position along the diagonal works for some systems and lands
    # squarely under the data for others. Instead, slide the label along
    # the low-region diagonal and keep the spot with the most clearance from
    # the points this panel actually draws, preferring the middle when
    # several spots are equally free.
    if show_11_label:
        ax_w_in = ax_train.get_position().width * fig.get_size_inches()[0]
        text_in = len("1:1 agreement") * FS["inline"] * 0.50 / 72.0
        text_len = (text_in / np.sqrt(2)) / max(ax_w_in, 1e-6)
        y_off = 0.03

        lo_t = 0.04
        hi_t = max(lo_t + 0.01, LOW_END - text_len)
        cand = np.linspace(lo_t, hi_t, 30)
        along = np.linspace(0.0, text_len, 5)

        # Left-hand (Training MD) panel only: one annotation is enough to
        # identify the dashed line, and repeating it in the IDPAnneal panel
        # just costs clear space on the diagonal.
        panels = ((ax_train, valid_main_plot[main_train_mask],
                   train_main_plot[main_train_mask]),)

        for ax, px, py in panels:
            if len(px):
                pts = np.column_stack([px, py])
                clearance = np.array([
                    np.min(np.hypot((c + along)[:, None] - pts[None, :, 0],
                                    (c + along + y_off)[:, None] - pts[None, :, 1]))
                    for c in cand
                ])
                roomy = cand[clearance >= 0.85 * clearance.max()]
                t = roomy[np.argmin(np.abs(roomy - 0.5 * (lo_t + hi_t)))]
            else:
                t = 0.5 * (lo_t + hi_t)

            ax.text(t, t + y_off, "1:1 agreement",
                    rotation=45, rotation_mode="anchor", ha="left", va="bottom",
                    fontsize=FS["inline"], color="#555555", zorder=2)

    # ---- ticks ----------------------------------------------------------
    # Minimum spacing between kept ticks, in plot-fraction units, derived
    # from how much room a rotated tick label PHYSICALLY needs on this
    # panel. The panels are small on a Letter-sized page, so a fixed
    # fraction either wastes ticks on big panels or overlaps labels on
    # small ones; measuring the axes keeps labels legible at any size.
    ax_w_in = ax_train.get_position().width * fig.get_size_inches()[0]
    label_h_in = FS["tick_c"] * 1.3 / 72.0
    MIN_TICK_GAP = max(0.08, (label_h_in / np.sin(np.deg2rad(40))) / ax_w_in)

    def thin(values, labels, force_label=None):
        """Greedy minimum-spacing thinning in PLOT-fraction space, so tick
        labels can never collide however the ranges are chosen. The two
        regions are thinned independently, which guarantees each one keeps
        its own lower endpoint -- in particular HIGH_LO, the tick that
        anchors the right/top side of the axis break."""
        pos = transform(values)
        kept_p, kept_l = [pos[0]], [labels[0]]
        for p_, l_ in zip(pos[1:], labels[1:]):
            if p_ - kept_p[-1] >= MIN_TICK_GAP:
                kept_p.append(p_)
                kept_l.append(l_)
            elif force_label is not None and l_ == force_label:
                kept_p[-1] = p_
                kept_l[-1] = l_
        return kept_p, kept_l

    low_vals, low_labs = make_tick_candidates(LOW_LO, LOW_HI, LOW_TICK_CANDIDATES)
    high_vals, high_labs = make_tick_candidates(HIGH_LO, HIGH_HI, HIGH_TICK_CANDIDATES)

    lp, ll = thin(low_vals, low_labs)
    hp, hl = thin(high_vals, high_labs, force_label=format_tick(HIGH_HI))

    main_ticks_plot = np.array(lp + hp)
    main_tick_labels = ll + hl

    for ax in axes:
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axisbelow(True)
        ax.grid(True, which="major", linestyle="--", linewidth=0.5,
                color="0.88", alpha=0.9, zorder=0)
        ax.set_xticks(main_ticks_plot)
        ax.set_xticklabels(main_tick_labels, rotation=40, ha="right",
                           rotation_mode="anchor", fontsize=FS["tick_c"])
        ax.set_yticks(main_ticks_plot)
        ax.set_yticklabels(main_tick_labels, fontsize=FS["tick_c"])
        ax.tick_params(direction="in", top=True, right=True, length=2.5, pad=1.5)

        if show_xlabel:
            ax.set_xlabel("Validation MD state population (%)", fontsize=FS["axlabel"])

        add_break_band(ax)
        add_break_marks(ax)

    if show_letter:
        ax_train.text(-0.14, 1.08, panel_letter, transform=ax_train.transAxes,
                      ha="left", va="top", fontsize=FS["letter"], fontweight="bold", color="0.1")

    if show_name:
        row_pos = ax_train.get_position()
        fig.text(row_pos.x0 - 0.055, (row_pos.y0 + row_pos.y1) / 2, system_name,
                 ha="center", va="center", rotation=90,
                 fontsize=FS["sysname"], fontweight="bold", color="0.1")

    # ---- rare-state insets ----------------------------------------------
    if show_inset:
        axin_train = make_rare_inset(ax_train, zero_level)
        axin_idp = make_rare_inset(ax_idp, zero_level)

        rare_train_mask = (valid_all < RARE_HI) & (train_all < RARE_HI)
        rare_idp_mask = (valid_all < RARE_HI) & (idp_all < RARE_HI)

        axin_train.scatter(valid_plot[rare_train_mask], train_plot[rare_train_mask],
                           c=temp_all[rare_train_mask], cmap=cmap, norm=norm,
                           marker=PARITY_MARKER["Training MD"], s=16,
                           edgecolor="black", linewidth=0.4,
                           alpha=0.9, zorder=3)

        for i in np.where(rare_idp_mask)[0]:
            color = cmap(norm(temp_all[i]))
            x, y = valid_plot[i], idp_plot[i]
            if idp_all[i] == 0:
                axin_idp.plot(x, y, marker=PARITY_MARKER["IDPAnneal"],
                              linestyle="None", ms=5.6,
                              mfc=color, mec="black", mew=0.4, alpha=0.9, zorder=4)
            else:
                err = idp_sem_all[i]
                lower_err = max(0, min(err, idp_all[i] - zero_level))
                axin_idp.errorbar(x, y, yerr=np.array([[lower_err], [err]]),
                                  fmt="o", ms=3.6, mfc=color, mec="black", mew=0.4,
                                  ecolor=color, elinewidth=0.6, capsize=1.0,
                                  alpha=0.9, zorder=4)

        rare_candidate_ticks = RARE_CANDIDATE_TICKS.copy()
        rare_candidate_ticks[0] = zero_level
        rare_candidate_ticks = rare_candidate_ticks.astype(float)
        rare_plot_min = zero_level * 0.65
        rare_tick_mask = ((rare_candidate_ticks >= rare_plot_min)
                          & (rare_candidate_ticks <= RARE_HI))
        rare_ticks = rare_candidate_ticks[rare_tick_mask]
        rare_labels = [l for l, keep in zip(RARE_CANDIDATE_LABELS, rare_tick_mask) if keep]

        for axin in (axin_train, axin_idp):
            axin.set_xticks(rare_ticks)
            axin.set_xticklabels(rare_labels, rotation=45, ha="right",
                                 rotation_mode="anchor")
            axin.set_yticks(rare_ticks)
            axin.set_yticklabels(rare_labels)
            axin.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            axin.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            for tick_label in axin.get_xticklabels() + axin.get_yticklabels():
                if tick_label.get_text() == "0":
                    tick_label.set_color(ZERO_COLOR)
                    tick_label.set_fontweight("bold")

    # ---- stats boxes ------------------------------------------------------
    train_text = (f"RMSE = {train_rmse:.2f}%\n"
                  f"slope = {train_slope:.3f}")
    # The factor is the point of the row, so it is stated rather than left
    # for the reader to divide two numbers in two different boxes.
    idp_text = (f"RMSE = {idp_rmse:.2f}%\n"
                f"slope = {idp_slope:.3f}")

    for ax, txt, key in ((ax_train, train_text, "Training MD"),
                         (ax_idp, idp_text, "IDPAnneal")):
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha="left", va="top",
                fontsize=FS["stats"], linespacing=1.4, zorder=5,
                bbox=dict(facecolor="white", edgecolor=METHOD_COLORS[key],
                          linewidth=0.7, alpha=0.9, boxstyle="round,pad=0.24"))

    if show_col_titles:
        ax_train.set_title("Training MD", fontsize=FS["col_title"], fontweight="bold",
                           color=METHOD_COLORS["Training MD"], pad=5)
        ax_idp.set_title("IDPAnneal", fontsize=FS["col_title"], fontweight="bold",
                         color=METHOD_COLORS["IDPAnneal"], pad=5)

    if show_ylabel:
        ax_train.set_ylabel("Training MD population (%)", fontsize=FS["axlabel"])
        ax_idp.set_ylabel("IDPAnneal population (%)", fontsize=FS["axlabel"])

    return {
        "train_rmse": train_rmse, "idp_rmse": idp_rmse,
        "train_pearson": train_pearson, "idp_pearson": idp_pearson,
        "train_spearman": train_spearman, "idp_spearman": idp_spearman,
        "train_slope": train_slope, "idp_slope": idp_slope,
        "n_states": int(data.get("n_states", 0)),
    }

"""
SPIB free-energy surface and state projection for the
representative system, one method per row.

State identity is carried by a DISCRETE COLORBAR (see
`make_state_colorbar`) instead of `S#` text stamped at each cluster
centroid: the text competed with the scatter, had to be dodged around
white contour lines, and silently dropped any state below
`MIN_LABEL_FRAC`.
"""



BINS = 100

# X_LIMS / Y_LIMS set both the view AND the histogram: compute_fes reads
# them at call time, so the bins always span exactly what is drawn. Binning
# over a wider fixed window and cropping the view would put most of the
# bins outside the panel and leave the surface looking smoothed.
FES_LIMS = (-4.0, 4.0)
X_LIMS = (-4.0, 4.0)
Y_LIMS = (-2.0, 4.0)
LIMS = FES_LIMS          # back-compat alias

X_TICKS = [-4, -2, 0, 2, 4]
Y_TICKS = [-2, 0, 2, 4]

LEVELS = np.arange(0, 6.0, 1.2)

COL_LABELS = ["Training MD", "IDPAnneal", "Validation MD"]


def compute_fes(latent_space, bins=None, lims=None):
    """Free energy on the CURRENT latent limits.

    bins and lims are resolved here rather than as default arguments: a
    default is bound once at definition, so set_latent_limits could move the
    axes while the histogram stayed on the old range -- the surface was then
    binned over a window several times the one on screen and came out
    smooth. x and y also get their own range; a single square one wastes
    bins on whichever axis is shorter."""
    bins = BINS if bins is None else bins
    if lims is None:
        xr, yr = X_LIMS, Y_LIMS
    else:
        xr = yr = lims
    H, xedges, yedges = np.histogram2d(
        latent_space[:, 0], latent_space[:, 1], bins=bins, range=[xr, yr]
    )
    H = np.where(H > 0, H, np.nan)
    fes = -np.log(H)
    fes -= np.nanmin(fes)
    x_centers = (xedges[:-1] + xedges[1:]) / 2
    y_centers = (yedges[:-1] + yedges[1:]) / 2
    return x_centers, y_centers, fes.T


def fes_band_color(index=0, levels=LEVELS, cmap=None):
    """The exact fill colour contourf gives one free-energy band.

    Read back from a throwaway contour set rather than sampled from the
    colormap by hand: with extend="max" matplotlib adds an extra band and
    renormalises, so cm_fessa(0) is a deep blue while the 0-1.2 band
    actually renders teal. Deriving it rather than hard-coding keeps any
    consumer in step if LEVELS ever change.
    """
    cmap = cmap or cm_fessa
    fig = plt.figure()
    try:
        ax = fig.add_subplot()
        grid = np.linspace(levels[0], levels[-1] * 1.5, 400).reshape(20, 20)
        cs = ax.contourf(grid, levels=levels, cmap=cmap, extend="max")
        return mpl.colors.to_hex(cs.get_facecolor()[index])
    finally:
        plt.close(fig)


# The teal of the lowest free-energy band, kept for anything that needs to
# sit in the landscape's palette rather than pick an unrelated colour.
FES_BAND0_COLOR = fes_band_color(0)


def rank_colors(columns, rank_by=-1):
    """Order states by population -- most populated first -- and colour by rank.

    SPIB emits sparse, arbitrary state ids (S0, S6, S9, ..., S79) whose
    numeric order carries no information. Renumbering by population makes
    the label meaningful (rank 1 is always the most populated basin) and,
    since STATE_PALETTE is an ordered sweep, turns the discrete colorbar
    into a population ordering instead of an arbitrary shuffle.

    Ranking uses one reference column (`rank_by`; -1 = the last column,
    which is Validation MD when there is one and IDPAnneal otherwise -- the
    same reference the parity panel measures against) so every row of the
    landscape shares a single state -> colour mapping. Pooled counts across every
    column break ties and rank any state the reference never visits.

    Returns
    -------
    ordered : state ids, most populated first
    colors  : {state id -> hex colour}
    labels  : ["1", "2", ...] aligned with `ordered`
    """
    all_states = np.unique(np.concatenate([s for _, s in columns]))

    ref_states = columns[rank_by][1]
    ref = {int(s): int(np.count_nonzero(ref_states == s)) for s in all_states}
    pooled = {
        int(s): int(sum(np.count_nonzero(states == s) for _, states in columns))
        for s in all_states
    }

    ordered = sorted((int(s) for s in all_states),
                     key=lambda st: (-ref[st], -pooled[st], st))

    if len(ordered) > len(STATE_PALETTE):
        print(f"Warning: {len(ordered)} states, {len(STATE_PALETTE)} colors; repeating.")

    colors = {st: STATE_PALETTE[i % len(STATE_PALETTE)]
              for i, st in enumerate(ordered)}
    labels = [str(i + 1) for i in range(len(ordered))]

    return np.array(ordered), colors, labels


def draw_block_rotated(axs, columns, name=None,
                       show_col_titles=False, show_xlabels=False,
                       method_labels=False):
    """
    axs: (n_methods, 2) array -- three rows normally, two when there is
        no validation ensemble to draw.
        Row r = method r (Training MD / IDPAnneal / Validation MD).
        Col 0 = FES, Col 1 = state projection.
    columns: [(lspace, states), ...] in method order
        [Training MD, IDPAnneal, Validation MD].

    Returns (contourf_handle, ordered_states, state_color_map, rank_labels)
    — the last three feed the discrete state colorbar.
    """
    all_states, colors, rank_labels = rank_colors(columns)
    cf = None

    for row, (lspace, states) in enumerate(columns):
        xc, yc, fes = compute_fes(lspace)

        # --- FES (col 0) ---
        cf = axs[row, 0].contourf(
            xc, yc, fes, levels=LEVELS, cmap=cm_fessa, extend="max"
        )

        # --- state projection (col 1) ---
        ax = axs[row, 1]
        order = sorted(all_states, key=lambda s: -np.count_nonzero(states == s))

        for state in order:
            mask = states == state
            if not np.any(mask):
                continue
            ax.scatter(
                lspace[mask, 0], lspace[mask, 1],
                s=1.8, color=colors[int(state)], alpha=0.65,
                linewidths=0, zorder=2, rasterized=True,
            )

        ax.contour(xc, yc, fes, levels=LEVELS, colors="white",
                   linewidths=0.6, zorder=5)

        # The method name is NOT the y label: it goes in the far-left
        # gutter (method_labels), which frees the y label slot for the axis
        # quantity itself.
        axs[row, 0].set_ylabel(r"$SPIB_2$", fontsize=FS["axlabel"], labelpad=1.5)
        if method_labels:
            axs[row, 0].text(
                -0.30, 0.5, COL_LABELS[row], transform=axs[row, 0].transAxes,
                rotation=90, ha="center", va="center", fontsize=FS["method"],
                fontweight="bold", color=METHOD_COLORS[COL_LABELS[row]],
            )

    if show_col_titles:
        axs[0, 0].set_title("Free energy", fontsize=FS["col_title"], fontweight="bold", pad=3)
        axs[0, 1].set_title("State projection", fontsize=FS["col_title"], fontweight="bold", pad=3)

    if show_xlabels:
        for c in (0, 1):
            axs[-1, c].set_xlabel(r"$SPIB_1$", fontsize=FS["axlabel"], labelpad=1.5)

    for ax in axs.flat:
        ax.set_xlim(X_LIMS)
        ax.set_ylim(Y_LIMS)
        ax.set_xticks(X_TICKS)
        ax.set_yticks(Y_TICKS)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(direction="in", top=True, right=True, labelsize=FS["tick_a"],
                       length=2.5, pad=1.5)

    for ax in axs[:-1, :].flat:
        ax.tick_params(labelbottom=False)
    for ax in axs[:, 1]:
        ax.tick_params(labelleft=False)

    return cf, all_states, colors, rank_labels


def draw_population_profile(ax, states, ordered_states, colors, xlim,
                            show_xticks=False):
    """Per-state population for one method, one bar per state, LOG axis.

    A stacked composition bar cannot show this: the top-ranked state holds
    most of the ensemble, so on a linear 0-100% scale every other state
    collapses into a sliver. One bar per state on a log axis keeps rank 1 at
    ~75% and rank 10 at ~0.01% both readable, and because every method shares
    one x range the profiles can be compared row to row. A state below the
    axis floor draws no visible bar; figure_spib notes how many under the
    bottom row.

    Bars run top to bottom in population-rank order, coloured to match the
    state colorbar, so no y tick labels are needed.
    """
    states = np.asarray(states).reshape(-1)
    total = max(states.size, 1)
    lo, hi = xlim

    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(len(ordered_states) - 0.5, -0.5)    # rank 1 at the top

    for i, st in enumerate(ordered_states):
        pct = 100.0 * np.count_nonzero(states == st) / total
        if pct <= lo:
            continue
        ax.barh(i, pct - lo, height=0.74, left=lo,
                color=colors[int(st)], edgecolor="none", zorder=3)

    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", which="major", linestyle="--", linewidth=0.4,
            color="0.86", zorder=0)

    # Keep both endpoints when thinning -- dropping the top decade loses the
    # anchor that says how far the axis actually goes.
    decades = [10.0 ** k for k in range(-6, 3) if lo <= 10.0 ** k <= hi]
    if len(decades) > 3:
        keep = np.unique(np.linspace(0, len(decades) - 1, 3).round().astype(int))
        decades = [decades[i] for i in keep]
    ax.set_xticks(decades)
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xticklabels(
        [f"{d:g}" for d in decades] if show_xticks else [],
        rotation=45, ha="right", rotation_mode="anchor",
    )
    ax.tick_params(direction="in", length=2, labelsize=FS["cbar_tick"], pad=1.5)

    for sp in ax.spines.values():
        sp.set_linewidth(0.7)
        sp.set_color("0.3")


POP_XLIM = (0.1, 100.0)   # population-profile axis, in %


def make_state_colorbar(fig, cax, ordered_states, colors, rank_labels,
                        fontsize=None):
    """Discrete, one swatch per SPIB state, in population-rank order."""
    if fontsize is None:
        fontsize = FS["state_tick"]
    listed = ListedColormap([colors[int(s)] for s in ordered_states])
    bounds = np.arange(len(ordered_states) + 1) - 0.5
    norm = BoundaryNorm(bounds, listed.N)

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=listed)
    sm.set_array([])

    cbar = fig.colorbar(
        sm, cax=cax, orientation="horizontal",
        ticks=np.arange(len(ordered_states)), drawedges=True,
    )
    cbar.dividers.set_color("white")
    cbar.dividers.set_linewidth(0.9)
    cbar.outline.set_linewidth(0.7)
    cbar.outline.set_edgecolor("0.3")
    labels = list(rank_labels)

    # Measure the space each tick actually gets and tilt the labels only if
    # they would not fit upright -- the count of states varies by system.
    width_in = cax.get_position().width * fig.get_size_inches()[0]
    per_tick = width_in / max(len(labels), 1)
    widest = max(len(t) for t in labels) * fontsize * 0.62 / 72.0

    if widest > 0.86 * per_tick:
        cbar.ax.set_xticklabels(labels, rotation=45, ha="right",
                                rotation_mode="anchor")
    else:
        cbar.ax.set_xticklabels(labels)

    cbar.ax.tick_params(labelsize=fontsize, length=0, pad=1.5)
    cbar.set_label("SPIB state (population rank)", fontsize=FS["cbar_label"], labelpad=2)
    return cbar# =========================================================================== #
# data
# =========================================================================== #
def spib_parity_data(training, validation, idp_seeds):
    """Per-(temperature, state) populations in %, for the parity panel.

    The reference axis is the validation MD where it exists, else training."""
    ref = validation if validation is not None else training
    temps = H.common_temps(training, ref, *idp_seeds)
    states = H.all_states(training, validation, *idp_seeds)

    tr = H.populations_by_temp(training, temps, states)
    rf = H.populations_by_temp(ref, temps, states)
    idp, idp_sem = H.seed_populations(idp_seeds, temps, states)

    return {
        "valid_all": rf.reshape(-1),
        "train_all": tr.reshape(-1),
        "idp_all": idp.reshape(-1),
        "idp_sem_all": idp_sem.reshape(-1),
        "temp_all": np.repeat(temps, len(states)),
        "train_temps": np.asarray(temps),
        "n_states": len(states), "n_temps": len(temps), "states": states,
        "ref_is_validation": validation is not None,
    }


def spib_fes_columns(training, validation, idp_seeds, temp):
    """[(latent, states)] per ensemble at one temperature, for the landscape."""
    if temp not in training:
        raise SystemExit(
            f"ERROR: no MD at {temp} K. Available: "
            f"{sorted(training.keys())}")
    T = temp

    def block(d, TT):
        return (np.column_stack([H.get_property(d, TT, "spib1").reshape(-1),
                                 H.get_property(d, TT, "spib2").reshape(-1)]),
                H.get_property(d, TT, "spib_label").reshape(-1).astype(int))

    cols = [block(training, T)]
    labels = ["Training MD"]
    # the seeds are pooled: one IDPAnneal row, not three
    s1 = np.concatenate([H.get_property(s, T, "spib1").reshape(-1) for s in idp_seeds])
    s2 = np.concatenate([H.get_property(s, T, "spib2").reshape(-1) for s in idp_seeds])
    sl = np.concatenate([H.get_property(s, T, "spib_label").reshape(-1) for s in idp_seeds])
    cols.append((np.column_stack([s1, s2]), sl.astype(int)))
    labels.append("IDPAnneal")
    if validation is not None and T in validation:
        cols.append(block(validation, T))
        labels.append("Validation MD")
    return cols, labels, T


# =========================================================================== #
# latent limits: the module constants are tuned for one system
# =========================================================================== #
def auto_limits(columns, pad=0.12, nice=0.5):
    """(xlim, ylim) covering every ensemble's latent points, padded.

    Takes either the (latent, states) pairs figure_spib builds or plain
    (n, 2) coordinate arrays -- only the coordinates are read."""
    pts = np.concatenate([c[0] if isinstance(c, tuple) else c
                          for c in columns])
    out = []
    for k in (0, 1):
        lo, hi = pts[:, k].min(), pts[:, k].max()
        m = (hi - lo) * pad
        out.append((np.floor((lo - m) / nice) * nice,
                    np.ceil((hi + m) / nice) * nice))
    return out[0], out[1]


def set_latent_limits(xlim, ylim, n_ticks=5):
    g = globals()
    g["X_LIMS"], g["Y_LIMS"] = tuple(xlim), tuple(ylim)
    # kept for anything still reading them; compute_fes uses X_LIMS/Y_LIMS
    g["FES_LIMS"] = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))
    g["LIMS"] = g["FES_LIMS"]
    g["X_TICKS"] = [round(v, 2) for v in np.linspace(*xlim, n_ticks)]
    g["Y_TICKS"] = [round(v, 2) for v in np.linspace(*ylim, n_ticks)]


# =========================================================================== #
# the figure
# =========================================================================== #
def figure_spib(gen_dir, label, fes_temp=300, seeds=(0, 42, 123), out=None,
                axis_range=None, limits=None, pop_xlim=None, data=None,
                show_improvement=False, show_inset=False,
                show_11_label=False, show_ci=False, bins=None,
                colorbars=True, panel_letters=("A", "B")):
    """The landscape panel beside the parity panel, for one system.

    limits     (xlim, ylim) for the latent axes; None = from the data
    axis_range ((low_lo, low_hi), (high_lo, high_hi)) for the parity break
    data       (training, validation, idp_seeds) if already loaded
    bins       FES histogram bins per axis (default 100)
    show_improvement  ghost the training point and arrow to IDPAnneal, so
               the move is visible rather than just the endpoint
    show_inset        the rare-state (<0.1%) inset axes
    show_11_label     the "1:1 agreement" label along the diagonal
    show_ci           the 95% agreement band (the grey diagonal swath)
    colorbars         free-energy and state scales under the landscape, and
               the temperature scale beside the parity panel
    panel_letters     (landscape, parity); None for neither
    """
    training, validation, idp = data if data else H.load_run_dir(gen_dir, seeds=seeds)
    columns, col_labels, T_used = spib_fes_columns(training, validation, idp, fes_temp)
    pdata = spib_parity_data(training, validation, idp)

    ref_name = "Validation MD" if pdata["ref_is_validation"] else "Training MD"
    print(f"[fig] {label}: {pdata['n_temps']} temps x {pdata['n_states']} states; "
          f"landscape at {T_used} K; parity vs {ref_name}")

    set_latent_limits(*(limits if limits else auto_limits(columns)))
    if bins is not None:
        globals()["BINS"] = int(bins)
    global COL_LABELS
    COL_LABELS = list(col_labels)
    px = pop_xlim or POP_XLIM

    nrow = len(columns)
    # one extra, short row for the scales under the landscape
    fig = plt.figure(figsize=(14.5, 2.9 * nrow + 0.9))
    heights = [1.0] * nrow + [0.16]
    gs = fig.add_gridspec(nrow + 1, 6,
                          width_ratios=[1.0, 1.0, 0.62, 0.10, 1.25, 1.25],
                          height_ratios=heights,
                          wspace=0.38, hspace=0.34)

    axs = np.empty((nrow, 2), dtype=object)
    for r in range(nrow):
        axs[r, 0] = fig.add_subplot(gs[r, 0])
        axs[r, 1] = fig.add_subplot(gs[r, 1])
    cf, ordered, colors, rank_labels = draw_block_rotated(
        axs, columns, show_col_titles=True, show_xlabels=True,
        method_labels=True)

    for r, (lspace, states) in enumerate(columns):
        ax_p = fig.add_subplot(gs[r, 2])
        ax_pop_last = ax_p
        draw_population_profile(ax_p, states, ordered, colors, px,
                                show_xticks=(r == nrow - 1))
        # a state rarer than the axis floor draws a bar of no length, so
        # the row would show fewer bars than the colorbar lists states
        n_below = sum(1 for st in ordered
                      if 0 < np.mean(states == st) * 100 < px[0])
        n_zero = sum(1 for st in ordered if np.mean(states == st) == 0)
        if r == nrow - 1 and (n_below or n_zero):
            bits = []
            if n_below:
                bits.append(f"{n_below} state{'s' if n_below > 1 else ''} "
                            f"< {px[0]:g}%")
            if n_zero:
                bits.append(f"{n_zero} unvisited")
            ax_p.text(0.5, -0.17, ", ".join(bits) + " not shown",
                      transform=ax_p.transAxes, ha="center", va="top",
                      fontsize=FS["tick_a"], color="0.40")
        if r == 0:
            ax_p.set_title("Population (%)", fontsize=FS["col_title"],
                           fontweight="bold", pad=3)

    low_range, high_range = axis_range or ((0.1, 20), (60, 100))
    norm = mpl.colors.Normalize(vmin=pdata["temp_all"].min(),
                                vmax=pdata["temp_all"].max())
    ax_tr = fig.add_subplot(gs[:nrow, 4])
    ax_id = fig.add_subplot(gs[:nrow, 5])
    plot_system_row(fig, ax_tr, ax_id, pdata, "C", label, cm_temp, norm,
                    low_range, high_range, show_col_titles=True,
                    show_xlabel=True, show_improvement=show_improvement,
                    show_inset=show_inset, show_11_label=show_11_label,
                    show_ci=show_ci, show_letter=False, show_name=False)

    # The title sits over the landscape's three columns, which is what it
    # names. As a suptitle it floated over the parity panel too, which has
    # its own headings and a different x axis entirely.
    pos_l = axs[0, 0].get_position(fig)
    pos_r = fig.axes[-1].get_position(fig) if False else None
    fig.canvas.draw_idle()
    left = axs[0, 0].get_position().x0
    right = ax_pop_last.get_position().x1
    top = axs[0, 0].get_position().y1
    fig.text((left + right) / 2, top + 0.045,
             f"{label}  —  SPIB latent space (T = {T_used} K)",
             ha="center", va="bottom", fontweight="bold",
             fontsize=FS.get("suptitle", 11))

    if panel_letters:
        la, lc = panel_letters
        fig.text(left - 0.045, top + 0.045, la, ha="left", va="bottom",
                 fontweight="bold", fontsize=FS.get("panel", 14))
        fig.text(ax_tr.get_position().x0 - 0.045,
                 ax_tr.get_position().y1 + 0.012, lc,
                 ha="left", va="bottom", fontweight="bold",
                 fontsize=FS.get("panel", 14))

    if colorbars:
        # free energy: the contourf handle carries the exact band colours
        cax_f = fig.add_subplot(gs[nrow, 0])
        cb = fig.colorbar(cf, cax=cax_f, orientation="horizontal",
                          ticks=LEVELS)
        cb.set_label(r"Free energy ($k_B T$)", fontsize=FS["axlabel"],
                     labelpad=2)
        cb.ax.tick_params(labelsize=FS["tick_a"], length=2.5, pad=1.5)
        cb.outline.set_linewidth(0.6)

        # SPIB states, as a discrete strip in population-rank order
        cax_s = fig.add_subplot(gs[nrow, 1])
        make_state_colorbar(fig, cax_s, ordered, colors, rank_labels,
                            fontsize=FS["tick_a"])

        # temperature, beside the parity panel
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cm_temp)
        sm.set_array([])
        cax_t = fig.add_axes([ax_id.get_position().x1 + 0.012,
                              ax_id.get_position().y0,
                              0.008,
                              ax_id.get_position().height])
        cbt = fig.colorbar(sm, cax=cax_t)
        cbt.set_label("Temperature (K)", fontsize=FS["axlabel"], labelpad=3)
        cbt.ax.tick_params(labelsize=FS["tick_a"], length=2.5, pad=1.5)
        cbt.outline.set_linewidth(0.6)

    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig, pdata


# =========================================================================== #
# the landscape at every temperature
# =========================================================================== #
def figure_fes_grid(gen_dir, label, seeds=(0, 42, 123), out=None, data=None,
                    temps=None, limits=None, bins=None, panel=1.55,
                    colorbar=True):
    """Free energy in the SPIB latent space, temperatures across, ensembles
    down.

    temps defaults to every temperature the MD ran. The IDPAnneal row pools
    the seeds, as in figure_spib: the rows compare ensembles, and a seed is
    a replica of one ensemble rather than an ensemble of its own.

    limits are shared by every panel and taken from all the data unless you
    pass them, and the contour levels are the module's LEVELS throughout --
    a landscape drawn on its own scale would make every temperature look
    alike.
    """
    training, validation, idp = data if data else \
        H.load_run_dir(gen_dir, seeds=seeds)

    temps = sorted(temps) if temps is not None else sorted(training.keys())
    rows = [("Training MD", training), ("IDPAnneal", idp)]
    if validation is not None:
        rows.append(("Validation MD", validation))

    def latent(d, T):
        """The 2D latent points of one ensemble at one temperature."""
        if isinstance(d, list):                      # the seeds, pooled
            x = np.concatenate([H.get_property(s, T, "spib1").reshape(-1)
                                for s in d if T in s])
            y = np.concatenate([H.get_property(s, T, "spib2").reshape(-1)
                                for s in d if T in s])
        else:
            x = H.get_property(d, T, "spib1").reshape(-1)
            y = H.get_property(d, T, "spib2").reshape(-1)
        return np.column_stack([x, y])

    cells = {(r, T): latent(d, T) for r, (_, d) in enumerate(rows)
             for T in temps}
    if limits is None:
        limits = auto_limits(list(cells.values()))
    set_latent_limits(*limits)
    if bins is not None:
        globals()["BINS"] = int(bins)

    nrow, ncol = len(rows), len(temps)
    fig, axes = plt.subplots(nrow, ncol, squeeze=False, sharex=True,
                             sharey=True,
                             figsize=(panel * ncol + 0.6,
                                      panel * nrow + 1.1))
    cf = None
    for r, (name, _) in enumerate(rows):
        for c, T in enumerate(temps):
            ax = axes[r][c]
            xc, yc, fes = compute_fes(cells[(r, T)])
            cf = ax.contourf(xc, yc, fes, levels=LEVELS, cmap=cm_fessa,
                             extend="max")
            ax.set_xlim(X_LIMS); ax.set_ylim(Y_LIMS)
            ax.set_xticks(X_TICKS); ax.set_yticks(Y_TICKS)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(direction="in", top=True, right=True,
                           labelsize=FS["tick_a"], length=2.5, pad=1.5)
            if r == 0:
                ax.set_title(f"{T} K", fontsize=FS["col_title"], pad=4)
            if c == 0:
                ax.set_ylabel(r"$SPIB_2$", fontsize=FS["axlabel"],
                              labelpad=2)
                ax.text(-0.42, 0.5, name, transform=ax.transAxes,
                        rotation=90, ha="center", va="center",
                        fontsize=FS["method"], fontweight="bold",
                        color=METHOD_COLORS[name])
            if r == nrow - 1:
                ax.set_xlabel(r"$SPIB_1$", fontsize=FS["axlabel"],
                              labelpad=2)

    if colorbar:
        cax = fig.add_axes([0.37, -0.02, 0.26, 0.022])
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal",
                          ticks=LEVELS)
        cb.set_label(r"Free energy ($k_B T$)", fontsize=FS["axlabel"],
                     labelpad=2)
        cb.ax.tick_params(labelsize=FS["tick_a"], length=2.5, pad=1.5)
        cb.outline.set_linewidth(0.6)

    fig.suptitle(label, fontweight="bold", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig
