"""
validation/fig_states.py -- state-resolved view of the generated ensembles.

Two panels:

  figure_state_heatmap  population of every state against temperature, a
                        states x temperature grid coloured by decade
  figure_state_panel    the ensemble at ONE temperature taken apart: each
                        state's population, its mean Rg, and its secondary
                        structure

What this answers that an ensemble average cannot: an ensemble whose mean Rg
falls with temperature can do it by every state contracting, or by weight
moving from an extended state to a compact one, and those are different
physics. The states separate the two.

Seeds are the replicas, so an error bar here means what it means in the Rg
and secondary-structure figures.

    from fig_states import load_states, figure_state_heatmap, figure_state_panel
    S = load_states(GEN_DIR)
    figure_state_heatmap(GEN_DIR, "TDP43 CR", summary=S)
    figure_state_panel(GEN_DIR, "TDP43 CR", summary=S, temp=300)
"""

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
from matplotlib import patheffects as pe

# helpers.py and style.py live one directory up
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import helpers as H

"""State-resolved interpretation of temperature-dependent ensembles.

The claim this figure has to carry is that an ensemble average can be
FLAT while the ensemble changes, and can CHANGE while every state stays
put -- and that the same observable in two systems can move for opposite
reasons. Only a decomposition into states distinguishes those, so the
figure is built as: what the average shows, what the states are doing,
and the arithmetic that connects them.

Every panel is drawn from the IDPAnneal ensembles, averaged over the
three seeds, with the SEM across seeds as the error. A state's curve is
the mean over the frames assigned to it at that temperature; the
ensemble curve is the mean over all frames, which is the same thing as
the population-weighted sum of the state curves -- and the figure shows
that identity rather than asserting it.
"""


# Type 42 (TrueType): journals reject Type 3, and its text cannot be
# selected or searched.
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

# ARIAL, or the nearest thing installed. The list is tried in order, so
# a machine with Arial uses Arial and one without falls to Liberation
# Sans or Nimbus Sans -- both metric-compatible clones, which means the
# glyphs have the same widths and the figure lays out identically
# whichever is found. DejaVu (matplotlib's default) is last, as a
# guarantee that something is always available.
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans",
                                   "Nimbus Sans", "DejaVu Sans"]
# keep maths in the same face rather than in Computer Modern
mpl.rcParams["mathtext.fontset"] = "custom"
mpl.rcParams["mathtext.rm"] = "sans"
mpl.rcParams["mathtext.it"] = "sans:italic"
mpl.rcParams["mathtext.bf"] = "sans:bold"

INK, MUTED, RULE = "#1A1A1A", "#5A6472", "#C9CFD6"

FS = {"letter": 11.0, "panel": 8.8, "axlabel": 8.2, "tick": 7.2,
      "legend": 7.2, "note": 6.9, "sys": 9.6}

# The two OBSERVABLES keep the colours they carry in Figures 2 and 3:
# Rg purple, helix teal. A reader who has seen those figures does not
# have to re-learn which axis is which.
RG_C = "#8C5AA8"
HELIX_C = "#2A8193"

# The two MECHANISMS. These are new to this figure, so they get a pair
# that neither observable uses: a population shift is a change in how
# much of each state there is, an intra-state shift is a change inside a
# state, and the whole figure turns on telling them apart.
POP_C = "#C86A1E"
INTRA_C = "#3E6E8E"

# States are categorical, so the palette is categorical -- and ordered so
# that the DOMINANT state (drawn first in every system) gets the steady
# blue the eye returns to, with the minor states in hues that separate
# from it and from each other.
STATE_PALETTE = ["#2E6F9E", "#C0392B", "#1F9E8C", "#D1651C",
                 "#8C5AA8", "#7A8B99", "#B8860B", "#4F5D6B", "#B5478C"]


def state_colors(states, dominant=None):
    """One colour per state, the dominant one first in the palette."""
    order = list(states)
    if dominant is not None and dominant in order:
        order.remove(dominant)
        order = [dominant] + order
    return {s: STATE_PALETTE[i % len(STATE_PALETTE)]
            for i, s in enumerate(order)}

def _spines(ax, grid="y"):
    """Two spines, a hairline horizontal grid, and nothing else.

    Vertical gridlines were doing no work on any panel here -- the x
    axis is either temperature, which the ticks already place, or a
    handful of named states, where a line per state turns the panel into
    a table. Dropping them takes out roughly half the ink.
    """
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_linewidth(0.9)
        ax.spines[k].set_color("#4A4A4A")
    ax.tick_params(direction="out", length=2.8, width=0.8,
                   labelsize=FS["tick"], pad=2.0, color="#4A4A4A")
    if grid:
        ax.grid(True, axis=grid, linestyle=(0, (1, 3.0)), linewidth=0.5,
                color="0.88", zorder=0)
    ax.set_axisbelow(True)


def temp_label_mask(t, label_every=None, label_step=None):
    """Which temperatures get a printed label.

    `label_step` is in KELVIN and is the honest option: label every
    multiple of 20 K and the labels are a ruler, evenly spaced in the
    quantity they measure, whatever the run happened to sample.
    `label_every` counts COLUMNS instead, which keeps the labels evenly
    spaced on the page but lets the gaps between them mean different
    things at different ends of the axis. Neither is right for every
    run, so both are available and the caller chooses.
    """
    if label_step:
        keep = {i for i, x in enumerate(t) if round(x) % label_step == 0}
        if keep:
            return keep
    step = label_every or (1 if len(t) <= 8 else 2)
    return set(range(0, len(t), step)) | {len(t) - 1}


def _pct(v, _pos=None):
    """A population as a percentage, with only the digits it needs."""
    if v <= 0:
        return "0"
    pct = v * 100.0
    if pct >= 10:
        return f"{pct:.0f}%"
    if pct >= 1:
        return f"{pct:.0f}%"
    if pct >= 0.1:
        return f"{pct:.1f}%"
    return f"{pct:g}%"


# The population heat map's ramp. Populations span five decades, so the
# bands ARE decades: a colour is read back as an order of magnitude
# rather than as a position on a gradient, and the bar's numbers are
# round by construction.
#
# The ramp is NEUTRAL on purpose. Every hue in this figure already means
# something -- purple $R_g$, teal helix, and nine categorical state
# colours -- so a coloured population ramp would be the tenth meaning
# competing with all of them. Grey-blue carries magnitude and nothing
# else; state identity stays with the coloured row labels and their
# swatches, which are the same colours as the structures below.
POP_BANDS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
# The top of the logit scale. It cannot be 1 -- logit(1) is infinite --
# and the value chosen says how close to "the whole ensemble" the ramp
# still resolves. 99.99% is one step beyond the largest population
# a dominant state reaches, so nothing is clipped and no colour is
# wasted on a range the data never enters.
LOGIT_MAX = 0.9999
POP_COLORS = ["#CBD8E0", "#9BB1C1", "#6A879E", "#3B5B76", "#14283E"]
# outside the ramp entirely, and WARM where the ramp is cool: an
# unvisited cell must not read as the faintest population, because
# "none" is not "a little", and two near-white greys of the same
# temperature are not told apart at this size
POP_EMPTY = "#F3F1EC"


def _cell_label(v):
    """A population as a bare number, in as few characters as fit a cell."""
    pct = v * 100.0
    if pct >= 10:
        return f"{pct:.0f}"
    if pct >= 1:
        return f"{pct:.1f}"
    if pct >= 0.01:
        return f"{pct:.2f}"
    return "0"


def draw_pop_key(ax, bands, band_colors, empty=None, fontsize=5.3,
                 title=None):
    """A stacked, outlined key: one boxed swatch per band, labels beside.

    The horizontal bar under a title is compact, but it can only carry
    as many numbers as its width allows, which is what forced the type
    down and the ladder short. Turned on its side the key has a whole
    panel height to spend, so EVERY boundary gets its number at a
    readable size and the ladder can be as fine as the data deserves --
    which is the point of this style: it is a look-up table, not a
    gradient, and it is read by matching a cell to a box.

    Each swatch is outlined, because adjacent bands of a sequential ramp
    differ by a few percent of lightness and an outline is what makes
    them count as separate entries rather than one smooth strip.
    """
    n = len(band_colors)
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    lo = -1.9 if empty else -0.1
    ax.set_ylim(lo, n + 0.1)
    w = 0.34
    for i, c in enumerate(band_colors):
        ax.add_patch(mpl.patches.Rectangle(
            (0.0, i), w, 1.0, facecolor=c, edgecolor="#1A1A1A",
            linewidth=0.5, clip_on=False))
    for i, b in enumerate(bands):
        ax.text(w + 0.10, i, f"{b * 100:g}%", ha="left", va="center",
                fontsize=fontsize, color=INK)
    if empty:
        # the blank colour belongs in the key, set apart by a gap: it is
        # not the bottom of the scale, it is off it
        ax.add_patch(mpl.patches.Rectangle(
            (0.0, -1.6), w, 1.0, facecolor=empty, edgecolor="#1A1A1A",
            linewidth=0.5, clip_on=False))
        ax.text(w + 0.10, -1.1, "none", ha="left", va="center",
                fontsize=fontsize, color=MUTED, style="italic")
    if title:
        ax.text(0.0, n + 0.55, title, ha="left", va="bottom",
                fontsize=FS["note"], color=MUTED)


def draw_population_heatmap(ax, cax, S, order, colors, names=None,
                            title=None, bands=None, band_colors=None,
                            show_xlabel=True, mark=None, label_every=None,
                            rest_row=False, annotate=False,
                            band_labels=None, scale="bands", cbar="top",
                            ticks=None, empty=None, true_axis=False,
                            label_step=None):
    """Populations as states x temperature, coloured by decade.

    The line version of this panel answers "how did THIS state change";
    the heat map answers "where is the ensemble at THIS temperature", and
    the two questions want different pictures. A row read left to right
    is one state's history; a column read top to bottom is the whole
    ensemble at one temperature, which the line panel cannot show because
    nine curves crossing a log axis have no readable vertical order.

    What it gives up is precision: a band says "between 1% and 10%", not
    "4.5%", and a state falling by a factor of three inside one decade
    does not change colour. That is why this is an alternative to the
    line panel and not a replacement for it.

    THE DOMINANT ROW IS WHERE THAT HURTS. S1 holds 87% of IN at the cold
    end and essentially all of it at the hot end, which is a real change
    -- the ensemble stops being a mixture -- and it happens entirely
    inside the top band, so the row is a flat black stripe. Three knobs
    address it, and they compose:

    `rest_row` adds a summary row for 1 - p(S1), the fraction NOT in the
    dominant state. It is the same quantity seen from the other side, and
    it moves three decades where S1 moves a tenth of one, so the same
    colour key that flattens S1 resolves it. This is the cheapest fix and
    usually the right one.

    `annotate` prints the value inside the cells of the dominant row (and
    the rest row), which restores exact numbers precisely where the
    colour has run out of range. Only at labelled columns, so the numbers
    thin out with the ticks rather than colliding.

    `bands` can be given a finer ladder above 10% -- 30, 50, 70, 90 --
    which makes the dominant row change colour at the cost of the bar no
    longer reading "one band, one decade".

    Columns are EQUAL WIDTH: every column is one simulation, so every
    column gets one box. Placing them at the real temperatures instead
    (`true_axis`) is the more honest axis -- it shows that the sampling
    is every 10 K below 340 K and every 20 K above -- but in a grid of
    squares it draws the hot cells twice the width of the cold ones, and
    that difference reads as importance rather than as spacing. The
    uneven sampling is left to the tick labels to say.
    """
    bands = list(bands or POP_BANDS)
    band_colors = list(band_colors or POP_COLORS)
    # the blank colour has to sit clear of the ramp's own low end, and
    # what that means depends on the ramp: against a dark-at-the-bottom
    # ramp an off-white blank is obvious, against one that STARTS at
    # white it is not, and a neutral grey is needed instead
    empty = empty or POP_EMPTY
    t = np.asarray(S["temps"], float)
    n = len(order)

    P = np.array([np.nan_to_num(S["per"][s]["pop"][0]) for s in order])
    # below the bottom band is "absent", drawn outside the ramp
    M = np.ma.masked_less(P, bands[0])

    # TWO WAYS TO MAP A POPULATION TO A COLOUR.
    #
    # "bands" cuts the range into steps at chosen boundaries, so a cell
    # is read back as a NUMBER -- "between 3 and 5%" -- and equal
    # colours mean equal classification. It is deliberately coarse, and
    # every boundary is a decision someone made.
    #
    # "log" is the continuous version: colour varies smoothly with
    # log(p), nothing is quantised, and no boundary has to be justified.
    # What it gives up is naming: a reader can see that one cell is
    # darker than another but cannot say by how much without going back
    # to the bar, and small differences inside a decade are visible as
    # tint changes that may or may not be significant. The same ramp
    # serves both -- in log mode the band colours are used as anchors of
    # a continuous map -- so the two versions look like the same figure.
    if scale in ("log", "logit"):
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            "pop_" + scale, band_colors)
        if scale == "log":
            norm = mpl.colors.LogNorm(vmin=bands[0], vmax=bands[-1])
        else:
            # LOGIT: log(p / (1 - p)). A log scale resolves how close a
            # population is to ZERO and compresses everything near one,
            # which is why the dominant row goes flat on it: 87% and
            # 100% are a hundredth of a decade apart. Logit is the
            # symmetric version -- it resolves how close p is to one
            # exactly as finely as how close it is to zero -- so the
            # same continuous ramp that separates 0.01% from 0.1% also
            # separates 87% from 99.9%. It is the natural scale for a
            # fraction, and it needs no hand-placed rungs at either end.
            # An empty state has population 0, so the transform sees
            # log(0) -> -inf. That is the right answer and the colour map
            # draws it as "none"; the warning is noise.
            def _logit(x):
                with np.errstate(divide="ignore", invalid="ignore"):
                    return np.log(x / (1.0 - x))

            def _expit(y):
                with np.errstate(over="ignore"):
                    return 1.0 / (1.0 + np.exp(-y))

            norm = mpl.colors.FuncNorm(
                (_logit, _expit), vmin=bands[0], vmax=LOGIT_MAX)
        cmap.set_over(band_colors[-1])
    else:
        cmap = mpl.colors.ListedColormap(band_colors)
        norm = mpl.colors.BoundaryNorm(bands, cmap.N)
    cmap.set_bad(empty)
    cmap.set_under(empty)

    # EQUAL-WIDTH COLUMNS. Placing the columns at the real temperatures
    # is the more honest axis -- it shows that the sampling is every
    # 10 K below 340 and every 20 K above -- but it also draws the hot
    # cells twice the width of the cold ones, and in a grid of squares
    # that difference reads as importance rather than as spacing. Every
    # column here is one simulation, so every column gets one box, and
    # the uneven sampling is left to the tick labels to say.
    # `pop_true_axis` puts the real axis back.
    if true_axis:
        edges = np.empty(len(t) + 1)
        edges[1:-1] = 0.5 * (t[1:] + t[:-1])
        edges[0] = t[0] - 0.5 * (t[1] - t[0])
        edges[-1] = t[-1] + 0.5 * (t[-1] - t[-2])
        xc = t
    else:
        edges = np.arange(len(t) + 1, dtype=float)
        xc = edges[:-1] + 0.5

    ax.pcolormesh(edges, np.arange(n + 1), M, cmap=cmap, norm=norm,
                  edgecolors="white", linewidth=0.6, zorder=2)

    # The remainder: everything that is NOT the dominant state. Set apart
    # by a gap and a rule, because it is not a state -- it is the rest of
    # the ensemble, and putting it flush with the state rows would invite
    # reading it as one.
    y_bot = n
    rest = None
    if rest_row:
        rest = 1.0 - P[0]
        gap = 0.45
        R = np.ma.masked_less(rest[None, :], bands[0])
        ax.pcolormesh(edges, np.array([n + gap, n + gap + 1.0]), R,
                      cmap=cmap, norm=norm, edgecolors="white",
                      linewidth=0.6, zorder=2)
        ax.axhline(n + gap / 2, color="#C9CFD6", lw=0.8, zorder=3)
        y_bot = n + gap + 1.0

    ax.set_ylim(y_bot, 0)                 # S1 at the top
    # NOT `ticks`: that name is the bar's, and shadowing it here silently
    # fed the row centres to the colour bar
    yticks = list(np.arange(n) + 0.5)
    labels = [names[s] if names else f"state {s}" for s in order]
    if rest_row:
        yticks.append(y_bot - 0.5)
        labels.append("rest")
    ax.set_yticks(yticks)
    ax.set_yticklabels(labels, fontsize=FS["tick"])
    for lab, s in zip(ax.get_yticklabels(), order):
        lab.set_color(colors[s])
        lab.set_fontweight("bold")
    if rest_row:
        ax.get_yticklabels()[-1].set_color(MUTED)
        ax.get_yticklabels()[-1].set_style("italic")
    ax.set_xlim(edges[0], edges[-1])

    # ticks at the TEMPERATURES THAT WERE RUN, not at the round numbers a
    # locator would choose: every column is a simulation, and a tick at
    # 275 K names a temperature that was never sampled. Labels thin out
    # when there are too many to fit; the ticks themselves do not.
    keep = temp_label_mask(t, label_every=label_every,
                           label_step=label_step)
    ax.set_xticks(xc)
    ax.set_xticklabels([f"{x:g}" if i in keep else ""
                        for i, x in enumerate(t)], fontsize=FS["tick"])
    _spines(ax, grid=None)
    ax.tick_params(axis="y", length=0, pad=3.0)
    for k in ("left", "bottom"):
        ax.spines[k].set_visible(False)
    if show_xlabel:
        ax.set_xlabel("Temperature (K)", fontsize=FS["axlabel"], labelpad=2)

    # the column the slice panel takes apart, outlined so the two panels
    # are visibly the same temperature rather than two claims a reader
    # has to match up by reading titles
    if mark is not None:
        ax.add_patch(mpl.patches.Rectangle(
            (edges[mark], 0), edges[mark + 1] - edges[mark], y_bot,
            facecolor="none", edgecolor="#1A1A1A", lw=1.0, zorder=5))
        for i, lab in enumerate(ax.get_xticklabels()):
            if i == mark:
                lab.set_fontweight("bold")

    # Numbers where the colour has run out of range: the dominant row
    # spends its whole history inside the top band, so its cells are the
    # one place in the map that a band cannot resolve. Only the labelled
    # columns carry a number -- at thirteen columns every cell would
    # collide -- and the text flips to white on the dark bands.
    if annotate:
        dark = set(band_colors[max(0, len(band_colors) - 2):])
        rows_to_label = [(0.5, P[0])]
        if rest_row:
            rows_to_label.append((y_bot - 0.5, rest))
        for yc, vals in rows_to_label:
            for i, v in enumerate(vals):
                if i not in keep or v < bands[0]:
                    continue
                if scale == "log":
                    light = float(norm(v)) < 0.55
                else:
                    j = int(np.searchsorted(bands, v, side="right")) - 1
                    light = band_colors[min(max(j, 0),
                                            len(band_colors) - 1)] not in dark
                ax.text(xc[i], yc, _cell_label(v), ha="center", va="center",
                        fontsize=FS["note"] - 1.6, zorder=6,
                        color=INK if light else "white")

    # the bar: one swatch per decade, labelled on its boundaries
    # the bar carries the BLANK colour as its under-wedge, so the cells
    # that are empty in the map are explained by the key rather than by
    # the caption
    if cbar == "right":
        # the stacked look-up key, in place of the bar above the map
        draw_pop_key(cax, bands, band_colors, empty=empty,
                     fontsize=FS["note"] - 1.6)
        if title:
            ax.set_title(title, fontsize=FS["panel"], fontweight="bold",
                         pad=4)
        return

    if scale in ("log", "logit"):
        # a continuous bar. The chosen band boundaries are NOT drawn on
        # it: in these versions they do not exist, and printing them
        # would promise steps the map does not have. Log is ticked at
        # the decades; logit is ticked at the decades going up as well,
        # since that is the half of the range it exists to show.
        if ticks is not None:
            # A CONTINUOUS BAR HAS NO BOUNDARIES, so its ticks are free
            # to be chosen -- and the useful places to put them are
            # where that system's populations actually sit: a tick at 90%
            # is an empty landmark for one system and the whole story
            # for another.
            marks = list(ticks)
        elif scale == "log":
            marks = [10.0 ** e for e in
                     range(int(np.floor(np.log10(bands[0]))), 1)]
        else:
            marks = [10.0 ** e for e in
                     range(int(np.floor(np.log10(bands[0]))), 0)]
            marks += [0.5, 0.9, 0.99, 0.999]
        cb = mpl.colorbar.ColorbarBase(
            cax, cmap=cmap, norm=norm, ticks=marks,
            orientation="horizontal", extend="min", extendfrac=0.05)
        ticklabels = [f"{m * 100:g}%" for m in marks]
    else:
        cb = mpl.colorbar.ColorbarBase(
            cax, cmap=cmap, norm=norm, boundaries=[bands[0] / 10] + bands,
            ticks=bands, orientation="horizontal", spacing="uniform",
            extend="min", extendfrac=0.05)
        ticklabels = [(_pct(b) if (band_labels is None or b in band_labels)
                       else "") for b in bands]
    cb.ax.xaxis.set_ticks_position("bottom")
    cb.ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    if scale in ("log", "logit"):
        # MINOR TICKS, unlabelled, at 2 3 4 ... 9 of every decade -- and
        # on the logit bar at their mirror images above 50% as well.
        # Nine labelled rungs say where the numbers are; the minors are
        # what make the SHAPE of the scale visible: they crowd together
        # as each decade closes, which is the whole character of a log
        # axis and is invisible from evenly spaced labels alone. They
        # also give the eye something to read a cell against between
        # two labels two and a half decades apart.
        minors = []
        for e in range(int(np.floor(np.log10(bands[0]))), 0):
            minors += [m * 10.0 ** e for m in range(2, 10)]
        top = LOGIT_MAX if scale == "logit" else bands[-1]
        if scale == "logit":
            minors += [1.0 - v for v in list(minors)]
        minors = sorted(v for v in minors if bands[0] < v < top)
        cb.ax.xaxis.set_minor_locator(mpl.ticker.FixedLocator(minors))
        cb.ax.tick_params(which="minor", length=1.8, width=0.5,
                          color="#4A4A4A")
    # EVERY boundary carries its number: a ladder whose cuts were chosen
    # for this system is only useful if the reader can see where they
    # are. The type shrinks with the number of bands instead -- ten
    # labels on a 2.8 in bar is 0.28 in each, which 5 pt clears.
    # `band_labels`, when given, still blanks the ones it leaves out.
    cb.ax.set_xticklabels(
        ticklabels,
        fontsize=FS["note"] - (0.2 if len(ticklabels) <= 7
                               else 0.7 if len(ticklabels) <= 9 else 1.4))
    # long enough to be seen as ticks rather than as artefacts of the
    # outline, and clearly longer than the minors between them
    cb.ax.tick_params(length=3.6, width=0.9, pad=1.6, color="#4A4A4A")
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#9AA3AB")
    # the bar sits ABOVE the map and carries the panel title, so the
    # column reads title -> key -> picture. A title on the map itself
    # would put a heading between the key and the thing it explains.
    if title:
        cax.set_title(title, fontsize=FS["panel"], fontweight="bold", pad=4)


def rank_states(S, states=None, ref=0, floor=1e-3):
    """Order the states by population at the REFERENCE temperature.

    The raw labels are cluster ids -- 46, 2, 6, 25 -- which carry no
    meaning and no order, so a reader has to hold an arbitrary lookup in
    their head while reading four panels. Renumbering by population at
    the coldest temperature gives S1, S2, S3 ... in the order they matter
    where the ensemble is most heterogeneous, and the raw id is kept in
    the label so nothing becomes untraceable.
    """
    states = list(states if states is not None else S["keep"])
    p0 = {s: np.nan_to_num(S["per"][s]["pop"][0])[ref] for s in states}
    order = sorted(states, key=lambda s: (-p0[s], s))
    return order, {s: f"S{i + 1}" for i, s in enumerate(order)}


def state_stats(S, s, obs=None):
    """A state's properties, averaged over every temperature it exists at.

    Averaged rather than quoted at one temperature because a state's
    geometry is nearly temperature-independent -- that is what makes it a
    state -- so the mean over where it is populated is both more robust
    than a single slice and available for states that are absent at the
    coldest one.

    NO POPULATION FLOOR. A state's geometry does not become less true
    because few frames visited it: the measurement is noisier, but it is
    a measurement of the same thing, and dropping the sparse
    temperatures would quote each state over a different, silently
    chosen set of slices -- and for the rarest states over one slice, or
    none. The floor belongs where a floor belongs, on the SLICE panel,
    where the question is what is trustworthy AT ONE TEMPERATURE and a
    withheld value can be marked as withheld. Here every temperature at
    which the state has frames counts once.
    """
    obs = obs or [o for o in S.get("observables", [])
                  if o != "pop"]
    pop = np.nan_to_num(S["per"][s]["pop"][0])
    ok = pop > 0
    out = {}
    for o in obs:
        v = S["per"][s][o][0]
        m = ok & np.isfinite(v)
        out[o] = float(np.mean(v[m])) if m.any() else float("nan")
        out[o + "_n"] = int(m.sum())
    out["pop_max"] = float(pop.max())
    return out


def hx_track_label(S):
    """The name of the helix track: f_alpha, plus its residue window.

    One function, because the label is set either on the axes or -- when
    the track is broken in two -- as a figure-level text centred across
    both halves, and two copies of the same string drift apart.
    """
    lab = "state $f_\\alpha$"
    rr = S.get("residue_range")
    if rr:
        off = S.get("residue_offset", 0)
        lab += f"\n({rr[0] + off}\u2013{rr[1] + off})"
    return lab


def draw_state_panel(ax_pop, ax_rg, hx_axes, S, order, colors, names,
                     hx_label_on_axes=True,
                     ti=0, floor=1e-3, rg_lim=None, hx_lim=None,
                     hx_hi_lim=None, pop_lim=None, title=None,
                     show_ylabel=True):
    """The ensemble at ONE temperature, taken apart: how much, and what.

    Three tracks sharing an x axis of states, so the multiplication the
    ensemble average performs can be done by eye. Read down a column:
    this state is 5% of the ensemble here (top), it is the compact one
    (middle) and the helical one (bottom) -- so it drags the mean down in
    Rg and up in helix by about five percent of the gap.

    Everything on the panel is AT `ti`, populations and properties alike.
    An earlier version paired two temperatures on one panel and had to
    average the properties over temperature to do it, which quietly mixed
    two temperatures into one row of markers. One temperature per panel
    costs a column and buys a panel that is true at face value.

    A state too rare to measure here is drawn as an open marker sitting
    on the floor line with no property markers at all: absent is not the
    same as zero, and a property computed from a handful of frames is not
    a measurement.
    """
    x = np.arange(len(order))
    temp = S["temps"][ti]

    # POPULATION AS THIN BARS. A lollipop puts the value in a marker and
    # the marker has area, so the eye reads the dot's centre, its edge
    # and the stem's alpha all at once; a bar has one edge and the value
    # is where it stops. Thin, because these are nine or ten categories
    # and not a histogram -- fat bars would claim the width means
    # something. A state below the floor keeps its bar but hollow, so
    # "too rare to measure" is visible as a difference in kind rather
    # than in height.
    lo = (pop_lim or (floor / 2.5, 2.0))[0]
    pops = {s: np.nan_to_num(S["per"][s]["pop"][0])[ti] for s in order}
    for s, xi in zip(order, x):
        # SOLID, IN THE STATE'S OWN COLOUR, whatever the population. A
        # hollow bar for the rare ones drew the eye to the two states
        # that matter least and made the row read as two kinds of
        # measurement; the height already says how rare they are.
        y = max(pops[s], lo * 1.35)
        ax_pop.bar(xi, y - lo, bottom=lo, width=0.26,
                   facecolor=colors[s], edgecolor=colors[s],
                   linewidth=0.9, zorder=3)
    ax_pop.set_yscale("log")
    ax_pop.set_ylim(*(pop_lim or (floor / 2.5, 2.0)))
    ax_pop.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=5))
    ax_pop.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_pop.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(_pct))
    ax_pop.set_ylabel("population" if show_ylabel else "",
                      fontsize=FS["axlabel"], labelpad=2)

    # The helix track may be BROKEN. In IN the states fall into two
    # groups -- a handful near 0.05 and two near 0.5 -- with nothing in
    # between, so one axis spends three quarters of its height on an
    # empty gap and squashes both groups into strips. Splitting it gives
    # each group room to be read, which is the difference between "some
    # states are helical" and knowing which ones and by how much.
    hx_axes = list(np.atleast_1d(hx_axes))
    ax_hx = hx_axes[0]
    hx_label = hx_track_label(S) if hx_label_on_axes else ""
    tracks = [(ax_rg, "rg", r"state $R_g$ (nm)", rg_lim),
              (ax_hx, "helix", hx_label, hx_lim)]
    if len(hx_axes) > 1:
        tracks.append((hx_axes[1], "helix", "", hx_hi_lim))
    for ax, obs, ylab, lim in tracks:
        # One rule per panel: the ensemble average AT THIS TEMPERATURE.
        # A second rule for the other temperature was tried and removed --
        # it put two references on an axis whose whole job is to be
        # compared against one.
        ax.axhline(S["ens"][obs][0][ti], color="0.38", lw=1.2, zorder=2,
                   linestyle=(0, (5.0, 2.4)))
        # EVERY STATE THAT HAS FRAMES GETS ITS MARKER, including the
        # ones under the floor. Withholding them said "not measured",
        # which was wrong: the value IS measured, from few frames, and
        # a reader comparing states wants to see where the rare ones
        # sit -- often the most interesting thing on the panel, since a
        # state can be both vanishing and structurally extreme. What
        # the floor governs is how the marker is drawn: hollow below
        # it, filled above, the same distinction the bars make.
        for s, xi in zip(order, x):
            v = S["per"][s][obs][0][ti]
            if not np.isfinite(v):
                continue
            # ONE MARK FOR EVERY STATE, solid and in the state's colour.
            # The hollow version meant "this value rests on few frames",
            # which was worth saying while the panel had a key to say
            # it in; with the key and the floor line gone it was a
            # distinction with nothing to decode it, and it made the
            # rarest states -- often the structurally most extreme --
            # look like a different kind of measurement. How few frames
            # a value rests on is already in the bar above it.
            ax.plot(xi, v, marker="o", ms=5.4, mew=1.1,
                    mfc=colors[s], mec=colors[s], zorder=4)
        # the hot panel keeps its tick labels: a panel a reader has to
        # look left to decode is a panel they will decode wrongly
        ax.set_ylabel(ylab if show_ylabel else "", fontsize=FS["axlabel"],
                      labelpad=2)
        if lim:
            ax.set_ylim(*lim)
        # three ticks, not whatever the locator picks: these tracks are
        # 0.55 in tall and a five-tick axis is a wall of numbers
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(
            3, steps=[1, 2, 2.5, 5, 10], prune=None))
        # an unbroken helix track can run to 0.8, where three ticks land
        # on 0.0 and 0.5 and leave the top third unlabelled. A step of
        # 0.4 reads no worse and puts a number near the tallest state.
        if obs == "helix" and lim and lim[1] - lim[0] > 0.6:
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(
                3, steps=[1, 2, 2.5, 4, 5, 10], prune=None))

    all_axes = [ax_pop, ax_rg] + hx_axes
    for ax in all_axes:
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_xticks(x)
        _spines(ax)
        ax.set_xticklabels([])
    # only the bottom-most axes carries the state names
    ax_hx.set_xticklabels([names[s] for s in order], fontsize=FS["tick"])
    for lab, s in zip(ax_hx.get_xticklabels(), order):
        lab.set_color(colors[s])
        lab.set_fontweight("bold")

    if len(hx_axes) > 1:
        hi = hx_axes[1]
        ax_hx.spines["top"].set_visible(False)
        hi.spines["bottom"].set_visible(False)
        hi.tick_params(axis="x", length=0)
        d = 0.6
        mk = dict(marker=[(-1, -d), (1, d)], markersize=5.0,
                  linestyle="none", color="0.30", mec="0.30", mew=1.0,
                  clip_on=False, zorder=10)
        hi.plot([0, 1], [0, 0], transform=hi.transAxes, **mk)
        ax_hx.plot([0, 1], [1, 1], transform=ax_hx.transAxes, **mk)

    top = hx_axes[-1] if len(hx_axes) > 1 else ax_pop
    ax_pop.set_title(title or f"states at {temp:g} K", fontsize=FS["panel"],
                     fontweight="bold", pad=4)


# =========================================================================== #
# the population ramp: white at the floor, dark red at saturation
# =========================================================================== #
# THE ALTERNATIVE MIDDLE COLUMN: populations as a states x temperature
# map. Everything else -- the summary, the ranking, the state colours,
# the structures -- is the same `rows` the cell above built, so the only
# thing that can differ between versions is the panel that is meant to
# differ. Run this cell on its own to rebuild it.
#
# THE LADDER IS NOT DECADES.
#
# Decades flatten the row that matters most. S1 holds 87% of IN at 280 K
# and essentially all of it at 460 K, and TDP43 CR's holds 78% then 97%
# -- the ensemble ceasing to be a mixture, which is the most
# consequential thing on the panel -- and on a decade ladder all of that
# happens inside the top band, so the row is a flat dark stripe.
#
# So the cuts are placed where the values are, and they are dense at
# BOTH ends of the range that carries the argument:
#
#   1, 3, 5, 10%       the intermediate states, where the
#                      redistribution happens; on pure decades a state
#                      falling from 8% to 2% moves one step
#   80, 90, 95%        the dominant state, which never leaves the top
#                      decade and so needs that decade subdivided
#   0.01, 0.1%         two rungs for the states that have LEFT the
#                      ensemble, enough to tell a trace from a state
#                      on its way out
#
# One ladder for every system, so two blocks can be read against each
# other and one bar serves both. Pass `bands` to give a system its own.
LADDER = [1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 1e-1, 0.8, 0.9, 0.95, 1.0]
# Cells below the bottom rung -- including a state never visited at that
# temperature -- are drawn in this instead, outside the ramp, and the
# bar shows it as the wedge on its left. "None" is not "a little", and
# the colour is kept off-white and slightly WARM so that blank never
# coincides with the ramp's own palest step.
POP_EMPTY = "#F3F1EC"
# THE RAMP, as ANCHORS rather than one colour per band. Ten bands is a
# lot to ask of one hue, so `deepsea` lets hue do half the work: cream
# through teal and blue to near-black. Defining it by anchors means the
# ladder above can gain or lose a rung without anyone having to
# hand-mix a replacement colour -- the ramp is resampled to fit.
def _LP(x, lo=1e-5, hi=None):
    """Where a population sits on the bar, under the logit scale.

    A colour stop written as a position -- 0.9 of the way along -- says
    nothing about what population it marks, and on a logit scale the
    answer is wildly non-linear: 0.9 of the way along is 99.7%. Stops
    that are meant to MEAN something are therefore written as the
    population they mark and converted here, so "red at 99%" is what
    the table says and what the bar does.
    """
    hi = LOGIT_MAX if hi is None else hi

    def f(v):
        return np.log(v / (1.0 - v))

    return float((f(x) - f(lo)) / (f(hi) - f(lo)))
RAMP_ANCHORS = {
    # THE RAMP THE FIGURE USES. White, pale blue, blue, deep teal,
    # green, yellow, orange, red, and on into dark red. Starting at the
    # page colour means an almost-empty cell is almost invisible, so
    # the ink lands only where a state has weight.
    #
    # Its anchors carry POSITIONS, not just colours: with even spacing
    # every stop would move whenever one was added, repainting the
    # whole map. The stops below yellow keep their original positions,
    # and the RED TAIL is given the last 15% of the range -- orange,
    # red, dark red, and finally an almost-black maroon at the very
    # top. That stretch is everything above roughly 30% on the logit
    # scale, which is where the dominant state lives and nowhere else
    # does, so the length is spent exactly where the figure needs it.
    "white_spectral": [(0.0000, "#FFFFFF"), (0.0909, "#DCEBF7"),
                       (0.1818, "#9CC9E8"), (0.2727, "#4A93CC"),
                       (0.3636, "#1F6E8C"), (0.4545, "#1C7A55"),
                       (0.5455, "#4FAE45"), (0.6364, "#B9D340"),
                       (0.7273, "#F6E340"), (0.7900, "#F2A030"),
                       (0.8500, "#E8632A"), (0.8950, "#D8301C"),
                       (0.9350, "#AE1411"), (0.9700, "#6E0A07"),
                       (1.0000, "#240302")],
    # THE SAME COLOURS, ANCHORED TO POPULATIONS RATHER THAN TO THE BAR.
    #
    # A stop written as a position -- 0.27 of the way along -- says
    # nothing about what it marks, and on a logit scale the answer is
    # wildly non-linear: in the ramp above, blue lands at 0.02% and the
    # darkest colours only appear past 99.9%. Here every stop is
    # written as the POPULATION it marks and converted by `_LP`, so the
    # table reads as a legend: blue at 0.1%, teal at 1%, green at 5%,
    # yellow at 60%, red at 99%, and the near-black maroon only where
    # a state really is the entire ensemble. There is a hue change at
    # every rung of the bar's own ruler, so no stretch of the bar is
    # one flat colour and no decade is left without a name.
    "dark99": [(0.0000, "#FFFFFF"),      # the floor, 0.001%
               (_LP(0.0001), "#D4E6F5"),  # 0.01%   pale blue
               (_LP(0.001),  "#5CA3D9"),  # 0.1%    blue
               (_LP(0.01),   "#2B8CA8"),  # 1%      teal
               (_LP(0.05),   "#2FA84F"),  # 5%      green
               (_LP(0.20),   "#9CC93E"),  # 20%     yellow-green
               (_LP(0.60),   "#EAD63A"),  # 60%     yellow
               (_LP(0.90),   "#F2AE2E"),  # 90%     amber
               (_LP(0.97),   "#EA7523"),  # 97%     orange
               (_LP(0.99),   "#D8301C"),  # 99%     red
               (_LP(0.997),  "#8E0F0C"),  # 99.7%   dark red
               (_LP(0.9995), "#3A0402"),  # 99.95%  very dark
               (1.0000,      "#120101")], # the top, almost black
# the top, almost black
}
# Which blank colour each ramp needs. A ramp that starts at white
# cannot also use an off-white blank -- "none" and "almost none" would
# be the same cell -- so it gets a neutral grey, which belongs to no
# part of the ramp.
RAMP_EMPTY = {"white_spectral": "#DCDCD8", "dark99": "#DCDCD8"}
# ramps that MUST fall monotonically in lightness; `spectral` is
# excluded by design, and the check below reports it rather than
# complaining about it
SEQUENTIAL = set()
RAMP = "white_spectral"   # used by the banded versions, if switched on
def _lightness(c):
    """CIE L* of a colour, 0 (black) to 100 (white)."""
    r, g, b = mpl.colors.to_rgb(c)

    def lin(u):
        return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4

    y = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    return 116 * (y ** (1 / 3) if y > 0.008856 else 7.787 * y + 16 / 116) - 16
def ramp_colors(name, n):
    """`n` band colours from a ramp's anchors, checked for monotonicity.

    A sequential ramp has exactly one rule: lightness must fall from one
    end to the other, or the order stops being readable in greyscale and
    under colour deficiency, and two bands can look equally dark. The
    check runs on every build rather than being asserted in a comment,
    because the ladder is edited often and the ramp is resampled to fit
    it each time.
    """
    # from_list takes either plain colours (spaced evenly) or
    # (position, colour) pairs, and the anchor tables use both
    cm = mpl.colors.LinearSegmentedColormap.from_list(
        name, RAMP_ANCHORS[name])
    cols = [mpl.colors.to_hex(cm((i + 0.5) / n)) for i in range(n)]
    ell = [_lightness(c) for c in cols]
    # Ties are fine and expected -- a 256-step ramp quantised to 8-bit
    # hex repeats a lightness value every few steps. So is a wobble of
    # under a unit: the interpolation between two anchors runs in RGB,
    # and between two colours that differ in hue as well as lightness
    # it can dip and recover by a fraction of an L* step without the
    # ramp being wrong anywhere a reader could see. Only a real
    # INCREASE, of more than a unit, counts as a failure.
    bad = [i for i in range(n - 1) if ell[i] < ell[i + 1] - 1.0]
    if bad and name in SEQUENTIAL:
        print(f"  ! {name}: lightness not monotone at bands {bad} "
              f"({[round(x) for x in ell]})")
    return cols
# TICKS FOR THE CONTINUOUS BARS, PER SYSTEM AND PER SCALE.
#
# A banded bar has no choice: its ticks are its boundaries. A
# continuous bar has nothing to mark, so the marks go where the
# populations actually are, which differs between systems -- a tick at
# 90% is the whole story for one and an empty landmark for another.
#
# On the LOG bar the top end is compressed (80% and 100% are a tenth of
# a decade apart), so one mark up there is enough and the rest are
# decades placed where the minor states live.
#
# On the LOGIT bar the top end is stretched, so three or four marks
# there can bracket the dominant state's range.
#
# `None` falls back to plain decades.
# ONE SET OF MARKS FOR BOTH SYSTEMS. The table is still per system, so
# a system can be given its own -- but the two blocks are read against
# each other, and a bar whose numbers move between them makes that a
# translation exercise. These six are spaced evenly along the logit
# scale and land on round percentages at both ends, which is as much as
# a 2.8 in bar can carry at a readable size.
# A RULER, NOT A SCATTER OF MARKS. On a logit scale these nine sit at
# equal distances along the bar -- each is one "logit decade" from the
# next, and the scale is symmetric, so 0.1% is as far from 1% as 99% is
# from 90%. Evenly spaced numbers are what make a bar read as a ruler
# rather than as a list, and they let a reader interpolate between them
# without thinking about the transform.
LOGIT_TICKS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 0.9, 0.99, 0.999]
LOG_TICKS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


# =========================================================================== #
# loading from a framework run directory
# =========================================================================== #
def load_states(gen_dir, seeds=(0, 42, 123), min_pop=0.0, data=None,
                residue_range=None, first_resid=1, which="IDPAnneal"):
    """Per-state and ensemble observables at every temperature.

    The pickles store raw DSSP codes and a `spib_label` key, so the
    fractions are derived here and returned in the structure the drawers
    expect.

    Observables per frame: rg, and the helix / beta / coil fraction of the
    residue range (the whole chain unless `residue_range` says otherwise).
    Per-residue arrays are averaged over residues FIRST, so every quantity
    is one number per frame before anything is averaged over frames --
    doing it the other way round only agrees when no selection is applied.

    `min_pop` keeps the states that reach it at some temperature; 0 keeps
    them all. A mean over a handful of frames is noisy, and the population
    track says which those are.

    `which` picks the ensemble: "IDPAnneal" (seeds as replicas), or
    "Training MD" / "Validation MD" (trajectories as replicas).
    """
    training, validation, idp = data if data else \
        H.load_run_dir(gen_dir, seeds=seeds)

    if which == "IDPAnneal":
        replicas_at = lambda T: [s[T] for s in idp if T in s]
        temps = sorted(idp[0].keys())
    else:
        src = training if which == "Training MD" else validation
        if src is None:
            raise SystemExit(f"ERROR: no {which} in {gen_dir}")
        replicas_at = lambda T: [src[T][i] for i in sorted(src[T])]
        temps = sorted(src.keys())

    def frame_values(block):
        """One number per frame for each observable."""
        out = {"rg": np.asarray(block["rg"], float).ravel()}
        dssp = np.asarray(block["dssp"])
        sl = (slice(None) if residue_range is None else
              slice(max(0, residue_range[0] - first_resid),
                    residue_range[1] - first_resid + 1))
        helix, alpha, coil, beta = H.dssp_to_fractions(dssp[:, sl])
        out["helix"] = helix.mean(axis=1)
        out["alpha"] = alpha.mean(axis=1)
        out["beta"] = beta.mean(axis=1)
        out["coil"] = coil.mean(axis=1)
        if "e2e" in block:
            out["ree"] = np.asarray(block["e2e"], float).ravel()
        return out

    obs, per, ens = None, {}, {}
    for T in temps:
        for block in replicas_at(T):
            vals = frame_values(block)
            obs = obs or list(vals)
            lab = np.asarray(block["spib_label"]).ravel()
            n = len(lab)
            ens.setdefault(T, []).append(
                {k: float(v.mean()) for k, v in vals.items()})
            for s in np.unique(lab):
                m = lab == s
                rec = {"pop": float(m.sum() / n)}
                rec.update({k: float(v[m].mean()) for k, v in vals.items()})
                per.setdefault((T, int(s)), []).append(rec)

    states = sorted({s for _, s in per})
    peak = {s: max((np.mean([r["pop"] for r in per[(T, s)]])
                    for T in temps if (T, s) in per), default=0.0)
            for s in states}
    keep = [s for s in states if peak[s] >= min_pop]

    def agg(rows, field):
        v = np.array([r[field] for r in rows], float)
        return (float(v.mean()),
                float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)

    out = {"system": which, "temps": temps, "states": states, "keep": keep,
           "residue_range": residue_range, "residue_offset": first_resid - 1,
           "helix_key": "dssp (H/G/I)", "peak": peak, "seeds": list(seeds),
           "observables": obs,
           "ens": {o: (np.array([agg(ens[T], o)[0] for T in temps]),
                       np.array([agg(ens[T], o)[1] for T in temps]))
                   for o in obs},
           "per": {}}
    for s in states:
        rec = {}
        for field in ["pop"] + obs:
            m = np.full(len(temps), np.nan)
            e = np.full(len(temps), np.nan)
            for i, T in enumerate(temps):
                if (T, s) in per:
                    m[i], e[i] = agg(per[(T, s)], field)
                elif field == "pop":
                    # absent IS zero population; for an observable it is
                    # NaN, since a state nobody visited has no mean Rg and
                    # zero would draw a line to the floor meaning "compact"
                    m[i], e[i] = 0.0, 0.0
            rec[field] = (m, e)
        out["per"][s] = rec
    return out


# =========================================================================== #
# the two figures
# =========================================================================== #
def _order_and_colors(S, ref=0, floor=0.001, states=None, dominant=None):
    """(order, names, colors) for the kept states.

    rank_states renumbers the raw cluster ids by population at the
    reference temperature, so the figures can say S1, S2 ... instead of
    74, 15 ...; it returns both the order and that naming, and the drawers
    want each separately."""
    order, names = rank_states(S, states=states or S["keep"], ref=ref,
                               floor=floor)
    return order, names, state_colors(order, dominant=dominant)


def figure_state_heatmap(gen_dir, label, seeds=(0, 42, 123), out=None,
                         data=None, summary=None, min_pop=0.0, ref=0,
                         figsize=(6.4, 3.4), annotate=False,
                         ramp="white_spectral", scale="logit", **kw):
    """Population of every state against temperature.

    States run down in population order at the reference temperature
    (`ref`, an index into the temperature list), temperature runs across.
    Colour runs white (0.001%) to dark red (99.9%) on a logit scale:
    populations span five decades at the bottom and saturate at the top,
    and a linear scale would show one dark row with the rest blank. White
    at the floor keeps an almost-empty state almost invisible, so the ink
    lands where a state has weight.
    """
    S = summary or load_states(gen_dir, seeds=seeds, min_pop=min_pop,
                               data=data)
    order, names, colors = _order_and_colors(S, ref=ref)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.08, 1.0], hspace=0.28)
    cax = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])
    kw.setdefault("bands", LADDER)
    kw.setdefault("band_colors", ramp_colors(ramp, len(LADDER) - 1))
    kw.setdefault("ticks", LOGIT_TICKS if scale == "logit" else LOG_TICKS)
    kw.setdefault("empty", RAMP_EMPTY.get(ramp, POP_EMPTY))
    draw_population_heatmap(ax, cax, S, order, colors, names=names,
                            title=f"{label} · state populations",
                            annotate=annotate, scale=scale, **kw)
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig, S


def _ss_track(ax, S, order, names, colors, obs, ti, ylabel, ylim=None,
              show_xlabel=False):
    """One secondary-structure fraction per state, at one temperature.

    A dot per state with its SEM, and the ensemble value as a dashed line
    across: the states are what the ensemble is made of, so the line says
    where the average sits among them rather than being a separate series.
    """
    xs = np.arange(len(order))
    m = [S["per"][st][obs][0][ti] for st in order]
    e = [S["per"][st][obs][1][ti] for st in order]
    ax.errorbar(xs, m, yerr=e, fmt="none", ecolor="0.55", elinewidth=0.9,
                capsize=2, zorder=2)
    ax.scatter(xs, m, c=[colors[st] for st in order], s=46,
               edgecolor="0.2", linewidth=0.5, zorder=3)
    ens = S["ens"][obs][0][ti]
    ax.axhline(ens, ls="--", lw=1.0, color="0.45", zorder=1)
    ax.set_ylabel(ylabel, fontsize=FS["axlabel"])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([names[st] for st in order] if show_xlabel else [],
                       fontsize=FS["tick"])
    if show_xlabel:
        for lab, st in zip(ax.get_xticklabels(), order):
            lab.set_color(colors[st])
            lab.set_fontweight("bold")
    if ylim is not None:
        ax.set_ylim(*ylim)
    # three ticks: these tracks are short, and a five-tick axis on one
    # is a wall of numbers
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(
        3, steps=[1, 2, 2.5, 5, 10], prune=None))
    _spines(ax)


def figure_state_panel(gen_dir, label, temp=None, seeds=(0, 42, 123),
                       out=None, data=None, summary=None, min_pop=0.0,
                       ref=0, figsize=(5.0, 8.2), rg_lim=None, hx_lim=None,
                       pop_lim=None, ss_lim=(0, 1),
                       tracks=(("helix", r"$f_H$"), ("coil", r"$f_{coil}$"),
                               ("beta", r"$f_\beta$"))):
    """The ensemble at one temperature, taken apart.

    Stacked tracks over one state axis: how much of the ensemble each
    state holds, how extended it is, and its secondary structure --
    helix (H/G/I), coil and beta by default. Reading down a column says
    what that state IS; reading across says how the ensemble is built
    from them.

    The three fractions are one decomposition of the same residues, so
    they are shown together: helix alone invites reading a low number as
    "no structure" when the beta track would say otherwise.
    """
    S = summary or load_states(gen_dir, seeds=seeds, min_pop=min_pop,
                               data=data)
    temp = S["temps"][ref] if temp is None else temp
    if temp not in S["temps"]:
        raise SystemExit(f"ERROR: no data at {temp} K. "
                         f"Available: {S['temps']}")
    ti = S["temps"].index(temp)
    order, names, colors = _order_and_colors(S, ref=ref)

    n_ss = len(tracks)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2 + n_ss, 1,
                          height_ratios=[1.0, 0.85] + [0.7] * n_ss,
                          hspace=0.28)
    ax_pop = fig.add_subplot(gs[0])
    ax_rg = fig.add_subplot(gs[1])
    ss_axes = [fig.add_subplot(gs[2 + i]) for i in range(n_ss)]

    # the first two tracks come from the notebook's drawer; the secondary
    # structure is drawn here because that one takes a single helix track
    draw_state_panel(ax_pop, ax_rg, [ss_axes[0]], S, order, colors,
                     names=names, ti=ti, rg_lim=rg_lim, hx_lim=hx_lim,
                     pop_lim=pop_lim,
                     title=f"{label} · states at {temp} K")
    for ax, (obs, lab) in zip(ss_axes, tracks):
        ax.clear()
        _ss_track(ax, S, order, names, colors, obs, ti, lab, ylim=ss_lim,
                  show_xlabel=(ax is ss_axes[-1]))
    if out:
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"[fig] wrote {out}")
    return fig, S
