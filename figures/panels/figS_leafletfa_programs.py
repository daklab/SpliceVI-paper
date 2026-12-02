"""Supplementary figure on LeafletFA's programs: LeafletFA with all 20 programs next to its live programs only (mean
TRAIN phi > 0.01, as in Figure 1), with SpliceVI for reference, in the synthetic PSI change test of panel 1c (a) and the
kNN presence-versus-content test of panel 1d (b). TMS and AB facets.

Inputs: inputs.fig1 (the same files as Figure 1). Panel functions draw only. make_figures.py saves panels and source
data (SOURCE_DATA).
"""
import pandas as pd
from matplotlib.lines import Line2D

from figures.panels.atlas_panels import DSETS, facets, fig1_input, read_table
from figures.panels.fig1 import DELTA_CHANCE, band, encoding_handles, knn_rows
from figures.style import method_style

FIG = "S_leafletfa_programs"
# Series shown -> `methods:` style key. The LeafletFA rows of the readout table are the all-20-programs embedding
SERIES = {"SpliceVI": "splicevi",
          "LeafletFA, live programs": "leafletfa",
          "LeafletFA, all 20 programs": "leafletfa_all_programs"}
READOUT_SERIES = {"LeafletFA": "LeafletFA, all 20 programs", "SpliceVI (i′)": "SpliceVI"}


def _style(cfg, series):
    """The method style of a series, labeled with the series name."""
    style = method_style(cfg, SERIES[series])
    style["label"] = series
    return style


def _a_table(cfg):
    """Panel a: the splicing-latent AUROC rows of the three series."""
    readout, live = read_table(fig1_input(cfg, "planted")), read_table(fig1_input(cfg, "planted_leafletfa_live")).copy()
    readout = readout[readout.embedding.eq("splicing")
                      & readout.cells.eq("all")
                      & readout.model.isin(list(READOUT_SERIES))].copy()
    readout["series"] = readout.model.map(READOUT_SERIES)
    live["series"] = "LeafletFA, live programs"
    return pd.concat([readout, live])


def panel_a(cfg, fig):
    """Synthetic PSI change AUROC against delta for the three embeddings (same test, interval and chance band as panel
    1c). Input: inputs.fig1.planted, planted_leafletfa_live."""
    table = _a_table(cfg)
    axes, legend = facets(cfg, fig, legend_mm=7.0)

    # One facet per atlas: chance band, then each series with its interval, slightly dodged
    for ax, dataset in zip(axes, DSETS):
        rows = table[table.dataset == dataset]
        band(cfg, ax, 0.5, rows[rows.delta == DELTA_CHANCE].chance95.max())
        for k, series in enumerate(SERIES):
            series_rows = rows[rows.series == series].sort_values("delta")
            ax.errorbar(series_rows.delta.values + (k - 1) * 0.003,
                        series_rows.auroc,
                        yerr=[series_rows.auroc - series_rows.ci_lo, series_rows.ci_hi - series_rows.auroc],
                        elinewidth=0.8,
                        capsize=0,
                        **_style(cfg, series))
        ax.set_xticks([0.05, 0.1, 0.2], ["0.05", "0.1", "0.2"])
        ax.set_xlim(0.03, 0.23)
        ax.set_xlabel("Shift in junction usage (δ)")

    axes[0].set_ylabel("AUROC, shifted vs other cells")
    legend.legend(handles=[Line2D([], [], **_style(cfg, series)) for series in SERIES], loc="center", ncol=3)


def _a_source(cfg):
    """Source data of panel a."""
    table = _a_table(cfg)
    columns = ["dataset", "series", "model", "delta", "auroc", "ci_lo", "ci_hi", "chance95"]
    return {"FigS_leafletfa_programs_a_leafletfa_auroc": table[columns].sort_values(["dataset", "series", "delta"])}


def _b_table(cfg):
    """Panel b: the splicing-latent kNN rows of the three series."""
    readout, live = read_table(fig1_input(cfg, "knn")), read_table(fig1_input(cfg, "knn_leafletfa_live")).copy()
    readout = readout[readout.embedding.eq("splicing")
                      & readout.cells.eq("all")
                      & readout.model.isin(list(READOUT_SERIES))].copy()
    readout["series"] = readout.model.map(READOUT_SERIES)
    live["series"] = "LeafletFA, live programs"
    return pd.concat([readout, live[readout.columns.drop("series").tolist() + ["series"]]])


def panel_b(cfg, fig):
    """Cell-type kNN accuracy of the three embeddings on real input (filled), PSI resampled (open) and exact average
    (bar), as panel 1d. Input: inputs.fig1.knn, knn_leafletfa_live."""
    table = _b_table(cfg)
    axes, legend = facets(cfg, fig, left_mm=27.0, legend_mm=7.0)
    for ax, dataset in zip(axes, DSETS):
        rows = table[table.dataset == dataset]
        knn_rows(cfg, ax, [(series, _style(cfg, series), rows[rows.series == series].iloc[0]) for series in SERIES])
        ax.set_ylim(-0.6, len(SERIES) - 0.4)
    legend.legend(handles=encoding_handles(cfg, "PSI resampled"), loc="center", ncol=3)


def _b_source(cfg):
    """Source data of panel b."""
    table = _b_table(cfg)
    columns = ["dataset", "series", "model", "n", "knn_real", "knn_contentonly", "knn_popavg", "drop_contentonly",
               "drop_popavg"]
    return {"FigS_leafletfa_programs_b_leafletfa_knn": table[columns].sort_values(["dataset", "series"])}


PANELS = {"S_leafletfa_programs_a": panel_a, "S_leafletfa_programs_b": panel_b}
SOURCE_DATA = {"S_leafletfa_programs_a": _a_source, "S_leafletfa_programs_b": _b_source}
