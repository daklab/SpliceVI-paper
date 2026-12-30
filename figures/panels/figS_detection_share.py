"""Supplementary figure on the detection share: how much of each splicing representation survives when junction usage
is destroyed.

Detection share = cross-validated R² of a model's real-data embedding predicted from its embedding of the same cells
with PSI resampled (ridge, GroupKFold(4) by animal, penalty chosen by inner grouped CV, all dimensions pooled). Rows =
models in Figure 1d's order with SpliceVI's raw-PSI variant after SpliceVI, TMS and AB side by side in each row in the
dataset colors (`data:` tms_data / allen_data).
Point = mean over replicates, bar = min-max over them (single fits: no bar).

Inputs: inputs.figS_detection_share (replicates, summary). Panel functions draw only. make_figures.py saves panels and
source data (SOURCE_DATA).
"""
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.style import axes_in, method_style, resolve_color

# Model name in the tables -> `methods:` style key (row label), rows in Figure 1d's order with the raw-PSI variant
# after SpliceVI
MODELS = {"SpliceVI (i′)": "splicevi",
          "SpliceVI raw-ψ (std)": "splicevi_raw_psi",
          "tuVI": "tuvi",
          "TRVI": "trvi",
          "LeafletFA live programs": "leafletfa",
          "scQuint": "scquint"}
DATASETS = {"TMS": "tms_data", "Allen": "allen_data"}
DODGE = 0.17   # rows: TMS above, AB below the row center


def _inp(cfg, key):
    """Path of one input file of this figure."""
    return os.path.join(cfg["inputs"]["figS_detection_share"]["dir"], cfg["inputs"]["figS_detection_share"][key])


def _table(cfg):
    """Mean, min, max and n over replicates per dataset x model, from the replicate rows, checked against the summary
    table."""
    replicates = pd.read_csv(_inp(cfg, "replicates"), sep="\t")
    grouped = replicates.groupby(["dataset", "model"], sort=False).detection_r2
    table = pd.DataFrame({"n_replicates": grouped.size(),
                          "mean": grouped.mean(),
                          "min": grouped.min(),
                          "max": grouped.max()}).reset_index()

    # The summary table must hold the same values
    summary = pd.read_csv(_inp(cfg, "summary"), sep="\t")
    check = table.merge(summary, on=["dataset", "model"], suffixes=("", "_summary"))

    assert len(check) == len(table) == len(summary) == 2 * len(MODELS), \
        "replicate and summary tables do not cover the same rows"
    for column in ("n_replicates", "mean", "min", "max"):
        assert np.allclose(check[column], check[column + "_summary"], atol=1e-12), \
            f"{column}: replicate rows disagree with the summary table"

    return table


def panel_plot(cfg, fig):
    """Detection share per model, TMS and AB in the dataset colors (mean, min-max over replicates).
    Input: inputs.figS_detection_share.replicates, summary."""
    table = _table(cfg)
    small, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    ax = axes_in(fig, (44.0, 10.0, 4.0, 7.5))
    rows = list(MODELS)

    # One row per model, TMS above and AB below its center
    for i, model in enumerate(rows):
        for j, (dataset, key) in enumerate(DATASETS.items()):
            row = table[(table.dataset == dataset) & (table.model == model)].iloc[0]
            style = method_style(cfg, key)
            y = i - DODGE + 2 * DODGE * j
            if row["n_replicates"] > 1:
                ax.plot([row["min"], row["max"]], [y, y], color=style["color"], lw=1.0, solid_capstyle="butt", zorder=2)
            ax.plot(row["mean"], y,
                    marker=style["marker"],
                    ms=4.0,
                    color=style["color"],
                    markerfacecolor=style["markerfacecolor"],
                    markeredgecolor=style["markeredgecolor"],
                    markeredgewidth=0.7,
                    linestyle="none",
                    zorder=3)

    # Row labels with the number of replicates
    n = table.groupby("model").n_replicates.max()
    ax.set_yticks(range(len(rows)), [f"{method_style(cfg, MODELS[model])['label']} (n = {n[model]})" for model in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(rows) - 0.5, -0.5)

    # x axis
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Detection share: R² of the real-data embedding predicted from the PSI-resampled embedding")

    # Dataset key above the axes, and the encoding note at the right
    handles = [Line2D([], [], linestyle="none", **{k: v for k, v in method_style(cfg, key).items() if k != "linestyle"})
               for key in DATASETS.values()]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=small, borderaxespad=0.3,
              handletextpad=0.3)
    ax.text(1.0, 1.02, "point = mean; bar = range over replicates", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=small, color=ink)


def _source(cfg):
    """Source data: the replicate rows and the plotted summary."""
    replicates = pd.read_csv(_inp(cfg, "replicates"), sep="\t")
    return {"FigS_detection_share_replicates": replicates, "FigS_detection_share_summary": _table(cfg)}


PANELS = {"S_detection_share_plot": panel_plot}
SOURCE_DATA = {"S_detection_share_plot": _source}
