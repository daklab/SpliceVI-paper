"""Shared helper functions for the figures that compare the two atlases (Figure 1, Figure 2 and the UMAP supplementary
figures): the atlas names, the TMS and AB facets, cached table reading, colour tints and the Figure 1 input paths."""
import functools
import os

import pandas as pd
from matplotlib.colors import to_rgb

from figures.style import axes_in, container_mm, sub_slot

# The two atlases, in facet order, and the names printed in the main figures
DSETS = ("TMS", "Allen")
MAIN_LABEL = {"TMS": "TMS", "Allen": "AB"}


@functools.lru_cache(maxsize=None)
def read_table(path):
    """A tab-separated table, read once per path."""
    return pd.read_csv(path, sep="\t")


def tint(hex_color, f):
    """The colour mixed with white: f = 1 gives the colour, f = 0 white."""
    return tuple(f * c + (1 - f) for c in to_rgb(hex_color))


def fig1_input_path(cfg, name):
    """A file of the Figure 1 input folder."""
    return os.path.join(cfg["inputs"]["fig1"]["dir"], name)


def fig1_input(cfg, key):
    """The Figure 1 input file named by a key of inputs.fig1."""
    return fig1_input_path(cfg, cfg["inputs"]["fig1"][key])


def facets(cfg, fig, left_mm=9.5, bottom_mm=8.0, legend_mm=0.0, gap_mm=3.0, right_mm=2.0, top_mm=4.0, names=None):
    """TMS and AB facets side by side (shared y), plus an optional legend strip of height legend_mm at the bottom.
    Returns ([ax_tms, ax_ab], the legend axes or None)."""
    W, H = container_mm(fig)
    fw = (W - left_mm - right_mm - gap_mm) / 2

    # The two facets, sharing the y axis
    axes = [axes_in(sub_slot(fig, left_mm + i * (fw + gap_mm), legend_mm + bottom_mm, fw,
                             H - legend_mm - bottom_mm - top_mm), (0, 0, 0, 0))
            for i in range(2)]
    axes[1].sharey(axes[0])
    axes[1].tick_params(labelleft=False)

    # Facet strip labels (not panel titles)
    for ax, ds in zip(axes, DSETS):
        ax.text(0.5, 1.02, (names or MAIN_LABEL).get(ds, ds), transform=ax.transAxes, ha="center", va="bottom",
                fontsize=cfg["style"]["font"]["size_pt"])

    # The legend strip
    leg = None
    if legend_mm:
        leg = axes_in(sub_slot(fig, 0, 0, W, legend_mm), (0, 0, 0, 0))
        leg.set_axis_off()
    return axes, leg
