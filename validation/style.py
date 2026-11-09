"""
validation/style.py -- one place for every colour, colormap and type size the
validation figures use, so panels stay consistent across figures.

  free energy   -> cm_fessa      (blue -> red sequential)
  temperature   -> cm_temp       (plasma; deliberately not fessa, so the two
                                  continuous scales are never confused)
  SPIB states   -> STATE_PALETTE (categorical, ranked by population)
  method        -> METHOD_COLORS (Training MD / IDPAnneal / Validation MD)

A figure that needs a variant overrides it locally rather than editing this
module, so one figure's tuning cannot silently change another's.
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

"""
Design system for the validation figures.

One place that defines every colour, colormap and type size used by the
figure, so panels A-D stay visually consistent:

  * free energy      -> `cm_fessa`  (blue -> red sequential)
  * temperature      -> `cm_temp`   (plasma; deliberately NOT fessa, so the
                        two continuous scales in the figure are never
                        mistaken for one another)
  * SPIB states      -> `STATE_PALETTE` (categorical, shown as a discrete
                        colorbar rather than per-cluster text labels)
  * method identity  -> `METHOD_COLORS` (Training MD / IDPAnneal /
                        Validation MD keep the same colour everywhere they
                        keep one colour wherever they appear)
"""


mpl.rcParams.update({
    "font.family": "sans-serif",
    # Arial first. Liberation Sans is metric-compatible with Arial and is
    # the usual Linux stand-in, so the layout is identical either way.
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    # Math text (SPIB_1, k_BT) in Arial too -- with the default
    # fontset it renders in DejaVu and visibly clashes with the surrounding
    # Arial in the same line of text.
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
    # --- Illustrator-friendly vector export ---
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "pdf.compression": 6,
})


# ---- continuous scales -------------------------------------------------

# free energy
cm_fessa = LinearSegmentedColormap.from_list(
    "fessa",
    ["#1F3B73", "#2F9294", "#50B28D", "#A7D655", "#FFE03E", "#FFA955", "#D6573B"],
)

# temperature — perceptually uniform, dark = cold / bright = hot, and
# built from hues (deep violet, magenta) that fessa never visits, so the
# two colorbars in the figure cannot be confused.
cm_temp = plt.cm.plasma


# ---- categorical: SPIB states -----------------------------------------

# Ordered so the sequence reads as a smooth cool -> warm -> purple sweep
# in the discrete colorbar, while neighbouring entries stay separable in
# the scatter. Every colour is mid-to-dark saturated: nothing pale enough
# to disappear against white at 2 pt marker size.
STATE_PALETTE = [
    "#2E5FA3",  # indigo blue
    "#5BA3D0",  # sky blue
    "#1B9E77",  # teal green
    "#66A61E",  # olive green
    "#C9A227",  # gold
    "#E08214",  # orange
    "#C0392B",  # brick red
    "#B2418A",  # magenta
    "#7B52AB",  # purple
    "#8C6D4F",  # brown
    "#D46A9F",  # pink
    "#4D4D4D",  # dark gray
]


# ---- categorical: method identity -------------------------------------

METHOD_COLORS = {
    "Training MD": "#2E6F9E",    # steel blue
    "IDPAnneal": "#D1651C",      # burnt orange  (the method on trial)
    "Validation MD": "#4F5D6B",  # slate         (the reference)
}

# ---- type scale --------------------------------------------------------
#
# These are FINAL, PHYSICAL point sizes: the figure is built at the size it
# is meant to be printed (US Letter landscape, ~8.3 x 7.3 in inside the
# margins), so nothing gets scaled down afterwards and a 6 pt label really
# is 6 pt on the page. Change sizes here, not at the call sites.

FS = {
    "letter": 13,        # panel letters A B C D
    "suptitle": 9.5,     # figure header
    "col_title": 8.5,    # column titles (Free energy / Training MD / ...)
    "method": 8.5,       # method names in the left gutter
    "sysname": 9.5,      # system name beside a panel
    "axlabel": 7.5,      # all axis labels
    "tick_a": 6.0,       # landscape ticks
    "tick_c": 6.0,       # parity ticks
    "stats": 5.6,        # per-panel stats box in C
    "inline": 5.6,       # "1:1 agreement"
    "cbar_label": 6.8,
    "cbar_tick": 5.8,
    "state_tick": 6.2,
    "bar_title": 8.0,
    "bar_tick": 7.0,
    "bar_value": 5.8,
    "legend": 6.4,
}

PANEL_LETTER = dict(fontsize=FS["letter"], fontweight="bold", color="0.05")

ZERO_COLOR = "#B3272D"   # exact-zero marker in the rare-state inset

# NOTE: SYSTEMS (which systems, in what order) is defined once, in the
# "Data location" cell below -- it used to be set here as well and the
# later definition silently won.

# Mathtext display name overrides, e.g. a subscript. Falls back to
# the plain display label if a system isn't listed here.
# How each system is LABELLED in the figure. The keys are the internal
__all__ = [n for n in dir() if not n.startswith("_")]
