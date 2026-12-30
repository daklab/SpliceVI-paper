"""Supplementary figure S_kappa: the PSI prior (strength kappa) improves ranking at sparse depth but reduces real
differences between cell types. One trained model per kappa.

a  no false DS junctions in the null test at any kappa, with the positive control beside it (models trained at full
   depth; evaluate/psi_prior/null_splits.py and positive_control.py)
b  the AB data downsampled to EasySci depth (models trained on the downsampled data), kappa 0 against 0.1, DM posterior
   sample: real DS junctions found at precision 0.7 when ranking, without and with the read-support filter (>= 3
   metacells with reads), and the DS junctions at FDR 0.05 with that filter (downsampled AB scoring tables)
c  between-type r of real differences by kappa at full depth (evaluate/psi_prior/between_type_differences.py). Points
   only, no trend line. The downsampled-cell rows stay in the source data

Inputs: inputs.figS_kappa in config/figure_inputs.yaml. Panel functions only draw; make_figures.py saves the panels and
the source data (SOURCE_DATA).
"""
import os

import pandas as pd
from matplotlib.lines import Line2D

from figures.style import axes_in, color, container_mm, method_style, reference_line, resolve_color, sub_slot

KAPPAS = [0.0, 0.02, 0.05, 0.1]
K_LABELS = ["0", "0.02", "0.05", "0.1"]
DELTA, FDR = 0.1, 0.05     # the null test's primary setting

# Setting name in the tables -> (style key, filled marker, legend label)
DEPTHS = {"TMS full depth": ("tms_data", True, "TMS"),
          "Allen full depth": ("allen_data", True, "AB"),
          "Allen thinned f 0.011": ("allen_data", False, "AB, downsampled cells")}

# The positive control's pairs of cell types: (type 1, type 2, label)
CONTROL_ROWS = [("Brain_Myeloid | MICROGLIA", "Marrow | B CELL", "Microglia vs Marrow B"),
                ("Marrow | HEMATOPOIETIC PROGENITOR", "Thymus | T CELL", "Marrow progenitor vs Thymus T"),
                ("Marrow | B CELL", "Marrow | HEMATOPOIETIC PROGENITOR", "Marrow B vs Marrow progenitor"),
                ("Brain_Isocortex_Association | EXCITATORY NEURON", "Brain_Isocortex_Visual | EXCITATORY NEURON",
                 "Excitatory, Association vs Visual"),
                ("Brain_Isocortex_Visual | EXCITATORY NEURON", "Brain_Isocortex_Visual | INHIBITORY NEURON",
                 "Visual, excitatory vs inhibitory"),
                ("Brain_Isocortex_Motor | EXCITATORY NEURON", "Brain_Isocortex_Motor | INHIBITORY NEURON",
                 "Motor, excitatory vs inhibitory")]
PRECISION_MARKERS = {0.7: "o", 0.8: "s", 0.9: "D"}

# The downsampled AB runs of panel b (DM posterior sample, kappa 0 / 0.1) and the read-support bins of >= 3 metacells
DOWNSAMPLED_RUNS = {0.0: "baseline_sample", 0.1: "prior0.1_sample"}
SUPPORT_BINS = ["3-9", "10-49", "50+"]
BOTTOM, LEGEND, TOP = 8.5, 5.0, 5.0     # mm: x axis, legend strip below it, title room above


def _read(cfg, key):
    """A table of panels a and c (inputs.figS_kappa)."""
    inputs = cfg["inputs"]["figS_kappa"]
    return pd.read_csv(os.path.join(inputs["dir"], inputs[key]), sep="\t")


def _read_downsampled(cfg, key):
    """A downsampled AB scoring table of panel b (inputs.figS_kappa, downsampled_dir)."""
    inputs = cfg["inputs"]["figS_kappa"]
    return pd.read_csv(os.path.join(inputs["downsampled_dir"], inputs[key]), sep="\t")


def _downsampled_tables(cfg):
    """Per kappa: real DS junctions at precision 0.7 (all junctions, >= 3 metacells), and the DS junctions at FDR 0.05
    with >= 3 metacells and their precision, from the downsampled AB scoring tables."""
    equal_precision = _read_downsampled(cfg, "downsampled_equal_precision").set_index("run")
    by_support = _read_downsampled(cfg, "downsampled_by_read_support")
    rows = []
    for kappa, run in DOWNSAMPLED_RUNS.items():
        supported = by_support[(by_support.run == run) & by_support.bin.isin(SUPPORT_BINS)]
        rows.append(dict(
            kappa=kappa,
            run=run,
            real_at_prec_0_7_all=int(equal_precision.loc[run, "real_at_prec_0.7"]),
            real_at_prec_0_7_support3=int(equal_precision.loc[run + "_obs3", "real_at_prec_0.7"]),
            calls_fdr05_support3=int(supported.calls.sum()),
            precision_fdr05_support3=float((supported.calls * supported.precision).sum() / supported.calls.sum()),
            bins_present=",".join(supported.bin)))
    return pd.DataFrame(rows)


def _depth_style(cfg, depth, ms=3.2):
    """Marker style of a setting: its dataset's color and marker, open for the downsampled cells."""
    key, filled, label = DEPTHS[depth]
    c = method_style(cfg, key)["color"]
    return dict(linestyle="none",
                marker=method_style(cfg, key)["marker"],
                color=c,
                markersize=ms,
                markeredgecolor=c,
                markeredgewidth=0.8,
                markerfacecolor=c if filled else "white",
                label=label)


def _kappa_axis(ax):
    """The kappa axis of panels a and c."""
    ax.set_xticks(range(len(KAPPAS)), K_LABELS)
    ax.set_xlim(-0.5, len(KAPPAS) - 0.5)
    ax.set_xlabel("κ")


def _legend_strip(cfg, fig, handles, **legend_kw):
    """A legend in the strip along the bottom of a panel."""
    width, _ = container_mm(fig)
    legend_ax = axes_in(sub_slot(fig, 0, 0, width, LEGEND), (0, 0, 0, 0))
    legend_ax.set_axis_off()
    legend_ax.legend(handles=handles, loc="center", **legend_kw)


def panel_a(cfg, fig):
    """Left: share of null runs (random splits of one cell type, balanced by animal) with a DS junction, at FDR 0.05,
    delta 0.1, with the Clopper-Pearson 95% upper limit as a bar. Right: DS junctions between different cell types, same
    code, kappa 0 only. Inputs: inputs.figS_kappa.null_calls, positive_control."""
    null_calls, control = _read(cfg, "null_calls"), _read(cfg, "positive_control")

    assert null_calls.runs_with_call.sum() == 0 and len(null_calls) == 144, \
        "panel a says no false DS junctions in any of the 144 rows"

    null_calls = null_calls[(null_calls.delta == DELTA) & (null_calls.nominal_fdr == FDR)]
    control = control[(control.delta == DELTA) & (control.nominal_fdr == FDR)]
    width, height = container_mm(fig)
    _null_axis(cfg, fig, null_calls, height)
    _control_axis(cfg, fig, control, width, height)
    _legend_strip(cfg, fig, [Line2D([], [], **_depth_style(cfg, d)) for d in DEPTHS], ncol=3, handletextpad=0.2,
                  columnspacing=1.2)


def _null_axis(cfg, fig, null_calls, height):
    """Panel a, left: the null test's false rate per setting and kappa, with its upper limit and the nominal FDR."""
    small, size = cfg["style"]["font"]["small_pt"], cfg["style"]["font"]["size_pt"]
    ax = axes_in(sub_slot(fig, 11.0, LEGEND + BOTTOM, 56.0, height - LEGEND - BOTTOM - TOP), (0, 0, 0, 0))
    for j, depth in enumerate(DEPTHS):
        t = null_calls[null_calls.depth == depth].set_index("kappa").loc[KAPPAS]
        style = _depth_style(cfg, depth)
        x = [i + (j - 1) * 0.24 for i in range(len(KAPPAS))]
        ax.vlines(x, t.false_rate, t.clopper_pearson_hi, color=style["color"], lw=0.8, zorder=2)
        ax.plot(x, t.false_rate, zorder=3, clip_on=False, **style)
    reference_line(cfg, ax, y=FDR)
    ax.text(len(KAPPAS) - 0.55, FDR + 0.001, "nominal FDR", ha="right", va="bottom", fontsize=small,
            color=color(cfg, "full_depth"))
    _kappa_axis(ax)
    ax.set_ylim(0, 0.065)
    ax.set_yticks([0, 0.02, 0.04, 0.06], ["0", "0.02", "0.04", "0.06"])
    ax.set_ylabel("Null runs with a DS junction")
    ax.set_title("Null splits: no DS junctions at any κ", fontsize=size, pad=3)


def _control_axis(cfg, fig, control, width, height):
    """Panel a, right: the positive control's DS junctions per pair of cell types and setting."""
    small, size = cfg["style"]["font"]["small_pt"], cfg["style"]["font"]["size_pt"]
    ink = resolve_color(cfg, "ink")
    left = 112.0
    ax = axes_in(sub_slot(fig, left, LEGEND + BOTTOM, width - left - 8.0, height - LEGEND - BOTTOM - TOP),
                 (0, 0, 0, 0))
    n = len(CONTROL_ROWS)
    for i, (type_1, type_2, _) in enumerate(CONTROL_ROWS):
        rows = control[(control.type1 == type_1) & (control.type2 == type_2)]
        for j, (depth, u) in enumerate(rows.set_index("depth").iterrows()):
            y = n - 1 - i + (0.17 - 0.34 * j if len(rows) > 1 else 0)
            ax.plot(u.calls, y, zorder=3, clip_on=False, **_depth_style(cfg, depth))
            ax.text(u.calls + 7, y, f"{int(u.calls)}", ha="left", va="center", fontsize=small, color=ink)
    ax.set_yticks(range(n), [r[2] for r in CONTROL_ROWS][::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, 320)
    ax.set_xlabel("DS junctions between two cell types")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Positive control (κ 0)", fontsize=size, pad=3)


def panel_b(cfg, fig):
    """The downsampled AB data, models trained on the downsampled data, kappa 0 against 0.1 (DM posterior sample). Left:
    real DS junctions found at precision 0.7 when every junction is ranked, all and with >= 3 metacells with reads.
    Right: DS junctions at FDR 0.05 with >= 3 metacells with reads (their precision beside the points). Inputs:
    inputs.figS_kappa.downsampled_equal_precision, downsampled_by_read_support."""
    table = _downsampled_tables(cfg)
    c = method_style(cfg, "allen_data")["color"]
    width, height = container_mm(fig)
    gap = 16.0
    w = (width - 13.0 - gap - 2.0) / 2
    h = height - LEGEND - BOTTOM - TOP
    styles = {"real_at_prec_0_7_all": dict(marker="o", markerfacecolor=c, label="all DS junctions"),
              "real_at_prec_0_7_support3": dict(marker="s", markerfacecolor="white",
                                                label="≥ 3 metacells with reads")}

    left = axes_in(sub_slot(fig, 13.0, LEGEND + BOTTOM, w, h), (0, 0, 0, 0))
    _ranking_axis(cfg, left, table, styles, c)
    right = axes_in(sub_slot(fig, 13.0 + w + gap, LEGEND + BOTTOM, w, h), (0, 0, 0, 0))
    _fdr_axis(cfg, right, table, c)

    # Both axes: kappa on x, the same title
    for ax in (left, right):
        ax.set_xticks(list(range(len(table))), [f"{k:g}" for k in table.kappa])
        ax.set_xlim(-0.5, len(table) - 0.5)
        ax.set_xlabel("κ")
        ax.set_title("Models trained on downsampled data", fontsize=cfg["style"]["font"]["small_pt"], pad=3)

    handles = [Line2D([], [], linestyle="none", color=c, markeredgecolor=c, markeredgewidth=0.8, markersize=3.4, **s)
               for s in styles.values()]
    _legend_strip(cfg, fig, handles, ncol=2, handletextpad=0.2, columnspacing=1.0, title=None)


def _ranking_axis(cfg, ax, table, styles, c):
    """Panel b, left: real DS junctions at precision 0.7 per kappa, with their values beside the points."""
    small, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    x = range(len(table))
    for column, style in styles.items():
        ax.plot(x, table[column], linestyle="none", color=c, markeredgecolor=c, markeredgewidth=0.8, markersize=3.4,
                zorder=3, clip_on=False, **style)
        for i, v in zip(x, table[column]):
            ax.text(i + 0.1, v, f"{v:,}", ha="left", va="center", fontsize=small, color=ink)
    ax.set_ylabel("Real DS junctions at precision 0.7")
    ax.set_ylim(0, 4800)
    ax.set_yticks([0, 2000, 4000], ["0", "2,000", "4,000"])


def _fdr_axis(cfg, ax, table, c):
    """Panel b, right: DS junctions at FDR 0.05 with >= 3 metacells per kappa, with their number and precision (above
    the point when the number is small)."""
    small, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    x = range(len(table))
    ax.plot(x, table.calls_fdr05_support3, linestyle="none", marker="s", color=c, markerfacecolor="white",
            markeredgecolor=c, markeredgewidth=0.8, markersize=3.4, zorder=3, clip_on=False)
    for i, (n, p) in enumerate(zip(table.calls_fdr05_support3, table.precision_fdr05_support3)):
        ax.text(i + 0.1, n, f"{n:,}", ha="left", va="center", fontsize=small, color=ink)
        ax.text(i + 0.1, n - 260 if n > 800 else n + 260, f"precision {p:.2f}", ha="left", va="center",
                fontsize=small, color=ink)
    ax.set_ylabel("DS junctions at FDR 0.05, ≥ 3 metacells")
    ax.set_ylim(0, 3200)
    ax.set_yticks([0, 1000, 2000, 3000], ["0", "1,000", "2,000", "3,000"])


def panel_c(cfg, fig):
    """Between-type r of the predicted cell-type PSI in cells without reads against the held-out pseudobulk, on the
    junctions with high between-type variance, full depth. One model per kappa, separate points, no trend line, level
    intervals not drawn. Input: inputs.figS_kappa.shrinkage."""
    table = _read(cfg, "shrinkage")
    table = table[table.primary_subset]
    width, height = container_mm(fig)
    ax = axes_in(sub_slot(fig, 11.0, LEGEND + BOTTOM, width - 11.0 - 3.0, height - LEGEND - BOTTOM - TOP),
                 (0, 0, 0, 0))

    # The full-depth settings only
    full = ("TMS full depth", "Allen full depth")
    for depth in full:
        t = table[table.depth == depth].set_index("kappa").loc[KAPPAS]
        ax.plot(range(len(KAPPAS)), t.between_type_r, zorder=3, **_depth_style(cfg, depth))
    _kappa_axis(ax)
    ax.set_ylim(0.4, 0.85)
    ax.set_yticks([0.4, 0.6, 0.8], ["0.4", "0.6", "0.8"])
    ax.set_ylabel("Between-type r")
    ax.set_title("Full depth", fontsize=cfg["style"]["font"]["size_pt"], pad=3)
    _legend_strip(cfg, fig, [Line2D([], [], **_depth_style(cfg, d)) for d in full], ncol=2, handletextpad=0.1,
                  columnspacing=0.8)


def _source_a(cfg):
    """Source data of panel a."""
    return {"FigS_kappa_a_null_calls": _read(cfg, "null_calls"),
            "FigS_kappa_a_positive_control": _read(cfg, "positive_control")}


def _source_b(cfg):
    """Source data of panel b."""
    return {"FigS_kappa_b_downsampled_summary": _downsampled_tables(cfg),
            "FigS_kappa_b_downsampled_equal_precision": _read_downsampled(cfg, "downsampled_equal_precision"),
            "FigS_kappa_b_downsampled_by_read_support": _read_downsampled(cfg, "downsampled_by_read_support")}


def _source_c(cfg):
    """Source data of panel c."""
    return {"FigS_kappa_c_shrinkage": _read(cfg, "shrinkage")}


PANELS = {"S_kappa_a": panel_a, "S_kappa_b": panel_b, "S_kappa_c": panel_c}
SOURCE_DATA = {"S_kappa_a": _source_a, "S_kappa_b": _source_b, "S_kappa_c": _source_c}
