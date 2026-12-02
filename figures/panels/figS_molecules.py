"""Supplementary figure on how much a cell measures: ATSEs observed per cell (a), reads per observed ATSE (b),
effective molecules per ATSE (c) and per cell (d), and how ATSE detection depends on gene expression (e), in TMS and AB
TEST cells (EasySci for scale in a).

Inputs: inputs.figS_molecules. Datasets use their `data:` styles (TMS solid, AB dashed, EasySci gray). In c and d the
color is the rho estimate (teal = model-implied, from SpliceVI's fitted Dirichlet-multinomial concentration, ink =
data-measured) and the line style is the dataset. Panel functions draw only. make_figures.py saves panels and source
data (SOURCE_DATA).
"""
import functools
import os
import re

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from figures.style import axes_in, color, method_style, resolve_color

FIG = "S_molecules"
PAD = (9.5, 8.0, 2.0, 2.0)   # mm: left, bottom, right, top (58 x 45 mm panels)
N_EVENTS = 24475             # ATSEs in the model


def _shown(dataset):
    """Dataset name as printed: AB for the Allen Brain data."""
    return {"Allen": "AB"}.get(dataset, dataset)


def _plain_log(axis, every=1):
    """Decade ticks of a log axis as plain numbers (1, 10, 1,000): a 10^k label's exponent would print below the 6 pt
    floor. every=2 labels every other decade (ticks stay on all), where wide numbers would touch."""
    def fmt(v, _):
        """The tick label of value v."""
        if v <= 0 or round(np.log10(v)) % every:
            return ""
        return f"{v:,.0f}" if v >= 1 else f"{v:g}"
    axis.set_major_formatter(FuncFormatter(fmt))


def _inp(cfg, key):
    """Path of one input file of this figure."""
    return os.path.join(cfg["inputs"]["figS_molecules"]["dir"], cfg["inputs"]["figS_molecules"][key])


@functools.lru_cache(maxsize=None)
def _read(path):
    """A tab-separated table (read once)."""
    return pd.read_csv(path, sep="\t")


@functools.lru_cache(maxsize=None)
def _mice_file(path):
    """The animal of every TEST cell (read once)."""
    return np.load(path, allow_pickle=True)["mouse"].astype(str)


def _mice(cfg, dataset):
    """The animal of every TEST cell of an atlas."""
    return _mice_file(_inp(cfg, f"test_obs_{'AB' if dataset == 'Allen' else 'TMS'}"))


_ANIMAL = re.compile(r"_(3mo|6mo|21mo|5xFAD|APOE4_TREM2)_\d+_(male|female)_rep(\d)$")


def _es_animal(name):
    """The EasySci animal (condition, sex, replicate) of a nucleus or metacell name."""
    match = _ANIMAL.search(name)
    return f"{match.group(1)}_{match.group(2)}_rep{match.group(3)}" if match else "NA"


def _ecdf(values):
    """The empirical cumulative distribution: distinct values and the fraction at or below each."""
    values = np.sort(np.asarray(values, float))
    unique, counts = np.unique(values, return_counts=True)
    return unique, np.cumsum(counts) / len(values)


def _x_at(values, q):
    """The value where the ECDF of values reaches q."""
    return float(np.quantile(np.asarray(values, float), q))


def _ds(cfg, dataset):
    """`data:` style of a dataset name used in the tables."""
    return method_style(cfg, {"TMS": "tms_data", "Allen": "allen_data"}[dataset])


def _rho(cfg, estimate):
    """Color of a rho estimate: model-implied = SpliceVI (its fitted concentration), data-measured = ink."""
    return color(cfg, "splicevi") if estimate == "model-implied" else resolve_color(cfg, "ink")


def _1a_groups(cfg):
    """Panel a's groups: (name, ATSEs observed per cell, animal of each cell, `data:` style key)."""
    nuclei, metacells = _read(_inp(cfg, "easysci_v2_nucleus")), _read(_inp(cfg, "easysci_v2_metacell"))
    return [("TMS cells",
             _read(_inp(cfg, "counts_TMS_TEST")).events_ruleA_junction_sum.values,
             _mice(cfg, "TMS"),
             "tms_data"),
            ("AB cells",
             _read(_inp(cfg, "counts_AB_TEST")).events_ruleA_junction_sum.values,
             _mice(cfg, "Allen"),
             "allen_data"),
            ("EasySci nuclei",
             nuclei.events_observed.values,
             nuclei.unit.astype(str).map(_es_animal).values,
             "easysci_nuclei"),
            ("EasySci metacells",
             metacells.events_observed.values,
             metacells.unit.astype(str).map(_es_animal).values,
             "easysci_data")]


# Direct labels: (ECDF level, x factor, side, text)
S1A_LABELS = {"EasySci nuclei": (0.5, 1.4, "left", "EasySci\nnuclei"),
              "EasySci metacells": (0.85, 0.62, "right", "EasySci\nmetacells"),
              "TMS cells": (0.15, 0.8, "right", "TMS"),
              "AB cells": (0.5, 1.3, "left", "AB")}


def panel_a(cfg, fig):
    """ATSEs observed per cell (ATSE total >= 1 read), TMS and AB TEST cells, EasySci nuclei and metacells for scale.
    ECDF over cells, dot = median. Input: inputs.figS_molecules.counts_*_TEST, easysci_v2_*."""
    small = cfg["style"]["font"]["small_pt"]
    ax = axes_in(fig, PAD)

    # One ECDF per group, its median as a dot, and a direct label
    for group, values, _, key in _1a_groups(cfg):
        style = method_style(cfg, key)
        x, y = _ecdf(values)
        positive = x > 0
        ax.plot(x[positive], y[positive], color=style["color"], linestyle=style["linestyle"])

        median = float(np.median(values))
        ax.plot([max(median, 1)], [0.5], marker=style["marker"], color=style["color"], markersize=2.5, linestyle="none")

        q, factor, side, label = S1A_LABELS[group]
        ax.text(max(_x_at(values, q), 1) * factor, q, f"{label}\n{median:,.0f}", fontsize=small, color=style["color"],
                ha=side, va="center", linespacing=0.95)

    ax.set_xscale("log")
    _plain_log(ax.xaxis)
    ax.set_xlim(0.8, 1e5)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("ATSEs observed per cell (≥ 1 read)")
    ax.set_ylabel("Cumulative fraction of cells")


def _a_source(cfg):
    """Source data of panel a: the ECDFs and the medians per animal."""
    rows, animal_rows = [], []
    for group, values, animals, _ in _1a_groups(cfg):
        x, y = _ecdf(values)
        rows += [dict(group=group,
                      events_observed=a,
                      ecdf=b,
                      n_units=len(values),
                      share_zero=float((values == 0).mean()))
                 for a, b in zip(x, y)]
        animal_rows += [dict(group=group,
                             mouse=animal,
                             units=len(animal_values),
                             median_events_observed=float(np.median(animal_values)),
                             share_of_24475_events=float(np.median(animal_values)) / N_EVENTS)
                        for animal, animal_values in pd.Series(values).groupby(animals)]
    return {"FigS_molecules_a_events_per_cell": pd.DataFrame(rows),
            "FigS_molecules_a_events_per_cell_per_mouse": pd.DataFrame(animal_rows)}


def panel_b(cfg, fig):
    """Reads per observed (cell, ATSE), TMS and AB TEST cells. ECDF over cell-ATSE pairs, dot = median.
    Input: inputs.figS_molecules.reads_hist, reads_summary."""
    histogram, summary = _read(_inp(cfg, "reads_hist")), _read(_inp(cfg, "reads_summary"))
    small = cfg["style"]["font"]["small_pt"]
    ax = axes_in(fig, PAD)

    # One ECDF per atlas, its median as a dot, and a direct label (AB's in the empty upper-left corner)
    for dataset, factor, side, label_y in (("TMS", 1.4, "left", 0.5), ("Allen", 1.0, "left", 0.93)):
        rows, style = histogram[histogram.dataset == dataset], _ds(cfg, dataset)
        ax.plot(rows.reads, rows.ecdf, color=style["color"], linestyle=style["linestyle"], drawstyle="steps-post")

        row = summary[summary.dataset == dataset].iloc[0]
        ax.plot([row["median"]], [0.5], marker=style["marker"], color=style["color"], markersize=2.5, linestyle="none")

        label_x = row["median"] * factor if dataset == "TMS" else 1.15
        ax.text(label_x, label_y, f"{_shown(dataset)}\nmedian {row['median']:.0f}", fontsize=small,
                color=style["color"], ha=side, va="center")

    ax.set_xscale("log")
    _plain_log(ax.xaxis, every=2)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Reads on an observed ATSE in a cell")
    ax.set_ylabel("Cumulative fraction of pairs")


def _b_source(cfg):
    """Source data of panel b."""
    histogram, summary = _read(_inp(cfg, "reads_hist")), _read(_inp(cfg, "reads_summary"))
    return {"FigS_molecules_b_reads_per_event": histogram.merge(summary[["dataset", "median", "q25", "q75", "n"]],
                                                                on="dataset")}


def _S1c_tables(cfg):
    """Panel c's binned rows and the all-reads rows."""
    table = _read(_inp(cfg, "meff_per_event"))
    is_all = table.bin.astype(str).str.startswith("ALL")
    return table[~is_all], table[is_all]


def panel_c(cfg, fig):
    """Effective molecules per ATSE M_eff = n / (1 + (n - 1) rho) against reads n (bins), log-log, for the model-implied
    rho = 1 / (1 + phi_ATSE) (IQR band over cell-ATSE pairs) and the data-measured within-ATSE read correlation (one rho
    per bin, no band). Dashed gray: y = x (every read a molecule). Input: inputs.figS_molecules.meff_per_event."""
    table, _ = _S1c_tables(cfg)
    small, gray = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "gray")
    ax = axes_in(fig, PAD)

    # The y = x reference
    limits = [0.8, 300]
    ax.plot(limits, limits, color=gray, linestyle=method_style(cfg, "scvi")["linestyle"],
            lw=cfg["style"]["line"]["reference_pt"])
    ax.text(12, 22, "y = x", fontsize=small, color=gray, ha="right")

    # One line per atlas and rho estimate (band for the model-implied estimate), labeled at its end
    for dataset in ("TMS", "Allen"):
        for estimate in ("model-implied", "data-measured"):
            rows = table[(table.dataset == dataset) & table.estimate.str.startswith(estimate)].sort_values("n_median")
            line_color, line_style = _rho(cfg, estimate), _ds(cfg, dataset)["linestyle"]
            if rows.meff_q25.notna().all():
                ax.fill_between(rows.n_median, rows.meff_q25, rows.meff_q75, color=line_color, alpha=0.15, linewidth=0)
            ax.plot(rows.n_median, rows.meff_median,
                    color=line_color,
                    linestyle=line_style,
                    marker="o",
                    markersize=2.2,
                    markerfacecolor=line_color if estimate == "model-implied" else "white",
                    markeredgecolor=line_color,
                    markeredgewidth=0.6)
            ax.text(rows.n_median.iloc[-1] * 1.12, rows.meff_median.iloc[-1], _shown(dataset), fontsize=small,
                    color=line_color, va="center")

    ax.set_xscale("log")
    _plain_log(ax.xaxis)
    ax.set_yscale("log")
    _plain_log(ax.yaxis)
    ax.set_xlim(0.8, 600)
    ax.set_ylim(0.8, 300)
    ax.set_xlabel("Reads on the ATSE in the cell, n")
    ax.set_ylabel("$M_{\\mathrm{eff}}$ per ATSE")


def _c_source(cfg):
    """Source data of panel c."""
    binned, all_reads = _S1c_tables(cfg)
    return {"FigS_molecules_c_meff_per_event": pd.concat([binned, all_reads])}


def panel_d(cfg, fig):
    """Effective molecules per cell = sum of M_eff over the cell's observed ATSEs, both rho estimates (colors as c).
    Line = fraction of cells per log-spaced bin, triangle = median.
    Input: inputs.figS_molecules.meff_per_cell_hist, meff_per_cell_summary."""
    histogram, summary = _read(_inp(cfg, "meff_per_cell_hist")), _read(_inp(cfg, "meff_per_cell_summary"))
    small = cfg["style"]["font"]["small_pt"]
    ax = axes_in(fig, PAD)

    # One distribution per atlas and rho estimate, its median as a triangle above it, labeled at the triangle
    for dataset in ("TMS", "Allen"):
        for estimate in ("model-implied", "data-measured"):
            rows = histogram[(histogram.dataset == dataset) & histogram.estimate.str.startswith(estimate)]
            line_color, line_style = _rho(cfg, estimate), _ds(cfg, dataset)["linestyle"]
            ax.plot(np.sqrt(rows.bin_lo * rows.bin_hi), rows.fraction, color=line_color, linestyle=line_style)

            row = summary[(summary.dataset == dataset) & summary.estimate.str.startswith(estimate)].iloc[0]
            marker_y = rows.fraction.max() * 1.06
            ax.plot([row["median"]], [marker_y], marker="v", color=line_color, markersize=2.5, linestyle="none")

            right = estimate == "model-implied"   # teal labels to the right, ink to the left
            ax.text(row["median"] * (1.25 if right else 0.8), marker_y, _shown(dataset), fontsize=small,
                    color=line_color, ha="left" if right else "right", va="center")

    ax.set_xscale("log")
    _plain_log(ax.xaxis)
    ax.set_ylim(0, histogram.fraction.max() * 1.15)
    ax.set_xlabel("Effective molecules per cell")
    ax.set_ylabel("Fraction of cells")


def _d_source(cfg):
    """Source data of panel d."""
    return {"FigS_molecules_d_meff_per_cell": _read(_inp(cfg, "meff_per_cell_hist")),
            "FigS_molecules_d_meff_per_cell_summary": _read(_inp(cfg, "meff_per_cell_summary"))}


def panel_e(cfg, fig):
    """Probability that an ATSE is observed in a cell (ATSE total >= 1 read) against expression of its gene in that
    cell, log1p(CP10k) of raw counts over the 11,233 model genes, in 0.5-wide bins ("none" = 0 counts). Per cell: share
    of its ATSEs observed in the bin (cells with >= 20 ATSEs in the bin). Line = median over cells, band = IQR, bins
    with < 50 cells not drawn. Input: inputs.figS_molecules.detection (+ detection_percell_* for the per-animal source
    data)."""
    detection = _read(_inp(cfg, "detection"))
    small = cfg["style"]["font"]["small_pt"]
    ax = axes_in(fig, PAD)

    # One curve with its IQR band per atlas, labeled at its end (TMS) or above its peak (AB)
    for dataset in ("TMS", "Allen"):
        rows = detection[(detection.dataset == dataset) & (detection.cells >= 50)].sort_values("x_plot")
        style = _ds(cfg, dataset)
        ax.fill_between(rows.x_plot, rows.frac_q25, rows.frac_q75, color=style["color"], alpha=0.12, linewidth=0)
        ax.plot(rows.x_plot, rows.frac_median, color=style["color"], linestyle=style["linestyle"], marker="o",
                markersize=2.2)
        label_x, label_y = ((rows.x_plot.iloc[-1] + 0.2, rows.frac_median.iloc[-1]) if dataset == "TMS"
                            else (rows.x_plot.iloc[rows.frac_median.values.argmax()], rows.frac_median.max() + 0.06))
        ax.text(label_x, label_y, _shown(dataset), fontsize=small, color=style["color"], va="center",
                ha="left" if dataset == "TMS" else "center")

    ax.set_ylim(0, 1)
    ax.set_xticks([-0.25, 1, 2, 4, 6, 8], ["none", "1", "2", "4", "6", "8"])
    ax.set_xlabel("Gene expression, log1p(CP10k)")
    ax.set_ylabel("P(ATSE observed)")


def _e_source(cfg):
    """Source data of panel e: the curves and the medians per bin and animal."""
    animal_rows = []
    for dataset, key in (("TMS", "TMS"), ("Allen", "AB")):
        per_cell = _read(_inp(cfg, f"detection_percell_{key}")).copy()
        per_cell = per_cell[per_cell.n_events >= 20]
        per_cell["mouse"] = _mice(cfg, dataset)[per_cell.cell.values]
        animal_rows += [dict(dataset=dataset,
                             bin_idx=bin_index,
                             bin=group.bin.iloc[0],
                             mouse=animal,
                             cells=len(group),
                             median_frac_observed=float(group.frac_observed.median()))
                        for (bin_index, animal), group in per_cell.groupby(["bin_idx", "mouse"])]
    return {"FigS_molecules_e_detection_vs_expression": _read(_inp(cfg, "detection")),
            "FigS_molecules_e_detection_vs_expression_per_mouse": pd.DataFrame(animal_rows)}


def panel_key(cfg, fig):
    """Key shared by c and d: teal = model-implied rho, ink = data-measured rho, solid = TMS, dashed = AB."""
    ax = axes_in(fig, (0, 0, 0, 0))
    ax.set_axis_off()
    ink = resolve_color(cfg, "ink")
    handles = [Line2D([], [], color=_rho(cfg, "model-implied")),
               Line2D([], [], color=_rho(cfg, "data-measured")),
               Line2D([], [], color=ink, linestyle=_ds(cfg, "TMS")["linestyle"]),
               Line2D([], [], color=ink, linestyle=_ds(cfg, "Allen")["linestyle"])]
    ax.legend(handles=handles, labels=["model-implied ρ", "data-measured ρ", "TMS", "AB"], loc="center", ncol=2,
              handlelength=2.6)


PANELS = {"S_molecules_a": panel_a,
          "S_molecules_b": panel_b,
          "S_molecules_c": panel_c,
          "S_molecules_d": panel_d,
          "S_molecules_e": panel_e,
          "S_molecules_key": panel_key}
SOURCE_DATA = {"S_molecules_a": _a_source,
               "S_molecules_b": _b_source,
               "S_molecules_c": _c_source,
               "S_molecules_d": _d_source,
               "S_molecules_e": _e_source}
