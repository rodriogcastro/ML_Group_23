"""Shared plot colours of Group 23 (Notebooks 01-04).

Usage, in the first import cell of a notebook:

    from palette import *
    apply_style()
"""
import matplotlib as mpl
import seaborn as sns
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

__all__ = ["MAIN", "SECOND", "THIRD", "SLATE", "GRID", "TITLE", "SERIES",
           "SEQ_CMAP", "DIV_CMAP", "PLOT_BLUE", "PLOT_ORANGE", "apply_style"]

MAIN = "#1F3B5C"     # dark blue: 1st series, training, class 0, models in general
SECOND = "#B85C17"   # dark orange: 2nd series, validation, class 1, highlight (e.g. the chosen model)
THIRD = "#4F6F95"    # medium blue: only when there are 3 series
SLATE = "#6E7F8D"    # baseline, reference lines (0.5, means), secondary text
GRID = "#D5DADE"     # grid and outlines
TITLE = "#112C47"    # plot titles
SERIES = [MAIN, SECOND, THIRD, SLATE]   # fixed order, never recycled

AXIS_TEXT = "#33404C"   # axis labels and spines
TICK_TEXT = "#55626D"   # tick labels

# heatmaps of values >= 0
SEQ_CMAP = LinearSegmentedColormap.from_list("group23_seq", ["#F2F5F8", "#7FA3C8", MAIN, TITLE])
# correlations (-1 to 1): always use vmin=-1, vmax=1
DIV_CMAP = LinearSegmentedColormap.from_list("group23_div", [SECOND, "#EEF0F2", MAIN])

PLOT_BLUE, PLOT_ORANGE = MAIN, SECOND   # old names used in the notebooks

_RC = {
    "axes.prop_cycle": cycler(color=SERIES),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": AXIS_TEXT,
    "axes.labelcolor": AXIS_TEXT,
    "axes.titlecolor": TITLE,
    "axes.titleweight": "bold",
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TICK_TEXT,
    "ytick.color": TICK_TEXT,
    "text.color": AXIS_TEXT,
    "legend.frameon": False,
    "image.cmap": "group23_seq",
}


def apply_style():
    """Sets the shared colours and style for matplotlib and seaborn."""
    if "group23_seq" not in mpl.colormaps:
        mpl.colormaps.register(SEQ_CMAP)
    if "group23_div" not in mpl.colormaps:
        mpl.colormaps.register(DIV_CMAP)
    sns.set_theme(style="whitegrid", palette=SERIES, rc=_RC)
    mpl.rcParams.update(_RC)
