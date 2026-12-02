"""Supplementary figure S_fdr_calibration: whether SpliceVI's posterior expected FDR behaves as an error rate.

a  share of the DS junctions at expected FDR 0.05 that are not validated, against the read-support minimum (0 to 20
   metacells with reads in both cell types): downsampled AB data against full-depth reads and against full-depth
   LeafCutter, EasySci against the unseen nuclei (DM posterior sample). Dashed = 0.05
b  reliability: the share validated against the mean probability of DS per bin (0.5-0.6 to > 0.99), all junctions and
   read support >= 3 or >= 10. Diagonal = calibrated
No number is printed in the panels.

Inputs: inputs.fdr_calibration (evaluate/fdr_calibration/calibration_tables.py: restore_support.tsv,
reliability_v2.tsv) in config/figure_inputs.yaml.
"""
import os

import pandas as pd

from figures.style import axes_in, color, reference_line, resolve_color

# Panel a's lines: (data, column, label, style key, line style)
LINES = [("downsampled AB", "false_B", "Downsampled AB, validated by full-depth reads", "splicevi", "-"),
         ("downsampled AB", "false_A", "Downsampled AB, DS by full-depth LeafCutter", "splicevi", (0, (3, 1.5))),
         ("EasySci", "false_B", "EasySci, validated by unseen nuclei", "transfer_finetuned_decoders", ":")]


def _t(cfg, key):
    """A calibration table (inputs.fdr_calibration)."""
    inputs = cfg["inputs"]["fdr_calibration"]
    return pd.read_csv(os.path.join(inputs["dir"], inputs[key]), sep="\t")


def _line_color(cfg, data, column):
    """Panel a's line colors: EasySci ochre, the downsampled AB data in SpliceVI's color (full-depth reads) or
    LeafCutter's (full-depth LeafCutter)."""
    if data == "EasySci":
        return resolve_color(cfg, "ochre")
    return color(cfg, "splicevi") if column == "false_B" else color(cfg, "leafcutter")


def panel_a(cfg, fig):
    """Share of the DS junctions at expected FDR 0.05 not validated, by read-support minimum (DM posterior sample).
    Input: inputs.fdr_calibration.restore_support."""
    d = _t(cfg, "restore_support")
    d = d[d.setting == "posterior sample"]
    ax = axes_in(fig, (10, 9, 2, 3))

    # One line per data set and reference
    for data, column, label, _, line_style in LINES:
        s = d[d.data == data].sort_values("support_min")
        if column in s and s[column].notna().any():
            ax.plot(s.support_min, s[column], color=_line_color(cfg, data, column), ls=line_style, lw=1.1,
                    marker="o", ms=2.2, label=label)

    reference_line(cfg, ax, y=0.05)
    ax.set_xlabel("Read support: metacells with reads in each cell type, at least")
    ax.set_ylabel("DS junctions not validated\n(expected FDR 0.05)", linespacing=1.0)
    ax.set_ylim(0, 0.7)
    ax.set_xlim(-0.5, 20.5)
    ax.set_xticks([0, 3, 5, 10, 15, 20])
    ax.legend(loc="upper right", frameon=False)


def panel_b(cfg, fig):
    """Reliability: share validated against the bin mean of the probability of DS (DM posterior sample), with the
    diagonal of a calibrated model. Input: inputs.fdr_calibration.reliability."""
    d = _t(cfg, "reliability")
    d = d[d.setting == "posterior sample"]
    ax = axes_in(fig, (10, 9, 2, 3))
    ax.plot([0.5, 1], [0.5, 1], color=color(cfg, "full_depth"), lw=cfg["style"]["line"]["reference_pt"],
            ls=(0, (3, 2)), zorder=0)

    # One line per data set and read-support minimum
    lines = (("downsampled AB", 0, "Downsampled AB, all junctions", color(cfg, "splicevi"), ":"),
             ("downsampled AB", 3, "Downsampled AB, read support ≥ 3", color(cfg, "splicevi"), "-"),
             ("downsampled AB", 10, "Downsampled AB, read support ≥ 10", resolve_color(cfg, "slate"), "-"),
             ("EasySci", 3, "EasySci, read support ≥ 3", resolve_color(cfg, "ochre"), (0, (3, 1.5))))
    for data, support, label, line_color, line_style in lines:
        s = d[(d.data == data) & (d.support_min == support)].sort_values("mean_p")
        ax.plot(s.mean_p, s.observed_true, color=line_color, ls=line_style, lw=1.1, marker="o", ms=2.2, label=label)

    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Model confidence, $p_{\\mathrm{DS}}$ (bin mean)")
    ax.set_ylabel("Share validated")
    # Lower right with tight pads, so the box stays below the dotted all-junctions curve
    ax.legend(loc="lower right", frameon=False, borderaxespad=0.0, labelspacing=0.2)


def _source_a(cfg):
    """Source data of panel a."""
    return {"FigS_fdr_calibration_by_support": _t(cfg, "restore_support")}


def _source_b(cfg):
    """Source data of panel b."""
    return {"FigS_fdr_calibration_reliability": _t(cfg, "reliability")}


PANELS = {"S_fdr_calibration_a": panel_a, "S_fdr_calibration_b": panel_b}
SOURCE_DATA = {"S_fdr_calibration_a": _source_a, "S_fdr_calibration_b": _source_b}
