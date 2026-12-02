"""Figure 3: SpliceVI stays accurate at the depth of a low-coverage atlas (AB data downsampled to EasySci depth, scored
against the same metacells at full depth), and a model trained on a deep reference transfers to a sparse nuclei atlas
once its decoders learn the new data (the transfer model with fine-tuned decoders).

Panel 3a is the downsampling schematic, drawn outside matplotlib (figures/schematics/fig3a.pdf). Every other panel reads
the evaluation outputs named in config/figure_inputs.yaml (inputs.thinning, inputs.transfer) and is saved at its final
printed size. This module also holds panels drawn in other figures: panel_3f (Figure 4a, decoded PSI closer to EasySci
than to AB) and panel_transfer_groups (the transfer panel of the EasySci validation figure).
"""
import os

import matplotlib.patches
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from common.celltypes import neuron_glia_pair_group
from figures.style import (axes_in, color, container_mm, method_style, pair_points, pair_points_key, plain_log,
                           reference_line, resolve_color, sub_slot)

FIG = "3"
GROUP_ORDER = ["neuron-neuron", "neuron-glia", "glia-glia"]
BINS = ["0", "1-2", "3-9", "10-49", "50+"]
TYPE_LABEL = {"DG_neurons": "Dentate gyrus neurons",
              "CA_SUB_neurons": "CA and subiculum neurons",
              "Excitatory_neurons": "Excitatory neurons",
              "Inhibitory_neurons": "Inhibitory neurons"}
FINE_TUNED = "transfer_finetuned_decoders"   # style key of the transfer model with fine-tuned decoders
EXAMPLE_XLIM, EXAMPLE_YLIM = (-0.55, 1.55), (-0.05, 1.05)   # panel f's PSI plot (the beeswarm widths use them)


# ----------------------------------------------------------------------------------------------------------------------
# Reading the inputs
# ----------------------------------------------------------------------------------------------------------------------

def _st(cfg, key, **over):
    """method_style() of a methods / data key, with panel-specific overrides (ls, ms and mew stand for linestyle,
    markersize and markeredgewidth)."""
    short_names = {"ls": "linestyle", "ms": "markersize", "mew": "markeredgewidth"}
    kw = method_style(cfg, key)
    kw.update({short_names.get(k, k): v for k, v in over.items()})
    return kw


def _thin(cfg, key):
    """A file of the downsampled AB evaluation (inputs.thinning), inside its run folder."""
    t = cfg["inputs"]["thinning"]
    return os.path.join(t["run_dir"], t[key])


def _example(cfg, key):
    """A file of the Figure 3f example (inputs.thinning.example), inside the downsampled AB run folder."""
    t = cfg["inputs"]["thinning"]
    return os.path.join(t["run_dir"], t["example"][key])


def _transfer(cfg, key):
    """A file of the transfer evaluation (inputs.transfer)."""
    return os.path.join(cfg["inputs"]["transfer"]["dir"], cfg["inputs"]["transfer"][key])


def _leafcutter_downsampled(cfg):
    """Pooled real DS junctions and precision of LeafCutter on the downsampled data (FDR 0.05, |dPSI| >= 0.1)."""
    real_calls = pd.read_csv(_thin(cfg, "ds_real_calls"), sep="\t")
    leafcutter = real_calls[real_calls.run == "LeafCutter thinned"]
    return int(leafcutter.real.sum()), leafcutter.real.sum() / max(leafcutter.tested.sum(), 1)


def _ranked_curve(path):
    """A ranked precision curve with the |dPSI| >= 0.1 filter, in curve order (equal real, more tested = a step)."""
    curve = pd.read_csv(path, sep="\t")
    curve = curve[curve.curve.str.contains("dPSI| >= 0.1", regex=False) & (curve.real > 0)]
    return curve.sort_values("calls", kind="stable")


# ----------------------------------------------------------------------------------------------------------------------
# Panels b to e: the downsampled AB data
# ----------------------------------------------------------------------------------------------------------------------

def panel_3b(cfg, fig):
    """Depth match: median junction reads per metacell by cell type, EasySci against the downsampled AB metacells (log
    scale). Input: inputs.thinning.sim_qc_by_type."""
    d = pd.read_csv(_thin(cfg, "sim_qc_by_type"), sep="\t", index_col=0)
    d = d.sort_values("EasySci junction reads")
    ax = axes_in(fig, (17, 8, 2, 2.5))
    y = np.arange(len(d))
    reads = d[["EasySci junction reads", "Allen thinned junction reads"]]

    # A connector per cell type, then the two depths
    ax.hlines(y, reads.min(1), reads.max(1), color=color(cfg, "connector"), lw=0.6)
    ax.plot(d["EasySci junction reads"], y,
            **_st(cfg, "easysci_data", ls="none", ms=4, label="EasySci training metacells"))
    ax.plot(d["Allen thinned junction reads"], y,
            **_st(cfg, "allen_data", ls="none", ms=4, mew=0.8, label="AB metacells, downsampled",
                  markerfacecolor="none"))

    # Log axis with plain tick labels
    ax.set_xscale("log")
    ticks = [t for t in (50, 100, 200, 400, 800) if d.values.min() * 0.7 <= t <= d.values.max() * 1.3]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(y, [s.replace("_", " ") for s in d.index])
    ax.set_xlabel("Junction reads per metacell (median)")
    ax.legend(loc="lower right", handletextpad=0.2)


def panel_3c(cfg, fig):
    """Standard pseudobulk tools at EasySci depth: share of their own full-depth DE genes and DS junctions that DESeq2
    and LeafCutter still find on the downsampled data, per cell-type pair (dots) and median (bar), by pair group
    (FDR 0.05). Input: inputs.thinning.scores."""
    scores = pd.read_csv(_thin(cfg, "scores"), sep="\t")
    scores = scores[scores.threshold == "FDR 0.05"].assign(grp=lambda x: x.pair.map(neuron_glia_pair_group))
    methods = [("DESeq2 thinned", "DE", "deseq2", "DESeq2 (genes)"),
               ("LeafCutter thinned", "DS", "leafcutter", "LeafCutter (junctions)")]
    ax = axes_in(fig, (9.5, 8, 2, 2.5))
    rng = np.random.default_rng(0)
    w = 0.36

    # Per method and pair group: the median as a bar, every pair as a dot (minimal jitter)
    n_pairs = {}
    for k, (method, kind, color_key, label) in enumerate(methods):
        for i, group in enumerate(GROUP_ORDER):
            v = scores[(scores.method == method) & (scores.kind == kind) & (scores.grp == group)].recall.dropna() * 100
            x = i + (k - 0.5) * w
            ax.bar(x, v.median(), width=w * 0.9, color=color(cfg, color_key), alpha=0.85,
                   label=label if i == 0 else None, lw=0)
            ax.scatter(x + rng.uniform(-w * 0.06, w * 0.06, len(v)), v, s=3, color="black", lw=0, zorder=3, alpha=0.7)
            n_pairs.setdefault(group, set()).add(len(v))

    # Pair group names, with the number of pairs under each pair of bars
    tick_labels = [cfg["labels"]["pair_groups"][g].replace("–", "–\n", 1) + "\n"
                   + "/".join(str(n) for n in sorted(n_pairs[g])) + " pairs"
                   for g in GROUP_ORDER]
    ax.set_xticks(range(len(GROUP_ORDER)), tick_labels, linespacing=1.0)
    ax.set_ylabel("Full-depth DE genes / DS junctions\nrecovered (%)", linespacing=1.0)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right")


def panel_3d(cfg, fig):
    """DS junctions are precise when the junction has reads: precision of SpliceVI's DS junctions on the downsampled
    data (DM posterior sample, FDR 0.05) against full-depth LeafCutter, by the number of metacells with reads in the
    less-observed cell type. Dashed = downsampled LeafCutter. An optional gray line shows SpliceVI trained and run at
    full depth (inputs.thinning.ds_full_depth_run, null = not drawn). The labels under the bins give the share of the
    downsampled model's DS junctions. Inputs: inputs.thinning.ds_by_read_support, ds_real_calls."""
    d = pd.read_csv(_thin(cfg, "ds_by_read_support"), sep="\t")
    run = cfg["inputs"]["thinning"]["ds_by_support_run"]
    full = cfg["inputs"]["thinning"]["ds_full_depth_run"]
    small = cfg["style"]["font"]["small_pt"]
    ax = axes_in(fig, (9.5, 10.5, 11, 2.5))
    x = np.arange(len(BINS))

    # Pooled precision by read support (the downsampled model, and the full-depth model when set)
    for r, color_key, label in ((run, "splicevi", "SpliceVI"), (full, "full_depth", "SpliceVI, full depth")):
        if r is None:
            continue
        s = d[d.run == r].set_index("bin").reindex(BINS)
        ax.plot(x, s.precision, **_st(cfg, color_key, label=label, ms=3.5))

    # Per-pair precision behind the pooled line (every pair with >= 1 DS junction LeafCutter could test)
    if cfg.get("show_pair_points"):
        by_pair = pd.read_csv(_thin(cfg, "ds_by_read_support_by_pair"), sep="\t")
        by_pair = by_pair[by_pair.run == run]
        pair_points(cfg, ax, by_pair["bin"].astype(str).map({b: i for i, b in enumerate(BINS)}), by_pair.precision,
                    by_pair.tested, method_style(cfg, "splicevi")["color"], np.random.default_rng(0), size=0.45,
                    alpha=0.15, min_n=1)

    # Downsampled LeafCutter as a reference line
    _, leafcutter_precision = _leafcutter_downsampled(cfg)
    reference_line(cfg, ax, y=leafcutter_precision, color=color(cfg, "leafcutter"))
    ax.text(x[-1] + 0.35, leafcutter_precision, "LeafCutter", color=color(cfg, "leafcutter"), va="center",
            ha="left", fontsize=small)

    # Bins with the share of DS junctions under each
    share = d[d.run == run].set_index("bin").reindex(BINS).share
    ax.set_xticks(x, [f"{b.replace('-', '–')}\n{_percent(s)}" for b, s in zip(BINS, share)])
    ax.set_xlabel("Metacells with reads (share of DS junctions)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-0.3, len(BINS) - 0.7)
    ax.legend(loc="lower right")

    # Size key of the pair points, right of the line legend and into the right margin
    if cfg.get("show_pair_points"):
        pair_points_key(cfg, ax, (10, 100, 1000),
                        "SpliceVI DS junctions\nper pair that full-depth\nLeafCutter could test", size=0.45,
                        loc="lower right", bbox_to_anchor=(1.2, 0.1), ncol=1, fontsize=small, title_fontsize=small)


def _percent(value):
    """A share as a whole percentage ("<1%" below 1%)."""
    return f"{value * 100:.0f}%" if value >= 0.01 else "<1%"


def panel_3e(cfg, fig):
    """More real DS junctions at the same precision: every junction ranked by proba_ds (pooled over the 45 pairs, no FDR
    cutoff, tied proba_ds taken together), precision against the number of real DS junctions found (full-depth
    LeafCutter). LeafCutter's downsampled tests ranked by cluster p.adjust give its curve, with its usual cutoff
    (p.adjust < 0.05) as a square on it. Optional: the pseudobulk count test, SpliceVI's operating point at expected FDR
    0.05 and a precision line. Inputs: inputs.thinning.ds_precision_curves, ds_real_calls, leafcutter_curve,
    count_test_curve."""
    curves = pd.read_csv(_thin(cfg, "ds_precision_curves"), sep="\t")
    figure_config = cfg["figures"]["3"]
    ax = axes_in(fig, (9.5, 8, 2, 2.5))

    # SpliceVI's curves (dense: line style only)
    for (label, run), color_key in zip(cfg["inputs"]["thinning"]["ds_runs"].items(), ("splicevi", "splicevi_variant")):
        c = curves[(curves.run == run) & (curves.real > 0)].sort_values("real")
        ax.plot(c.real, c.precision, **_st(cfg, color_key, label=label, marker=None))

    # LeafCutter: its ranked curve, and its usual cutoff as a square on it
    leafcutter_real, leafcutter_precision = _leafcutter_downsampled(cfg)
    leafcutter_curve = _ranked_curve(_thin(cfg, "leafcutter_curve"))
    leafcutter_style = _st(cfg, "leafcutter", marker=None)
    ax.plot(leafcutter_curve.real, leafcutter_curve.precision, **{**leafcutter_style, "label": None}, zorder=3)
    ax.plot(leafcutter_real, leafcutter_precision, **_st(cfg, "leafcutter", ls="none", ms=4, label=None), zorder=4)

    _count_test_curve(cfg, ax, figure_config)
    _operating_point(cfg, ax, figure_config)
    if figure_config.get("e_precision_line"):
        ax.axhline(figure_config["e_precision_line"], color=color(cfg, "connector"),
                   lw=cfg["style"]["line"]["reference_pt"], ls=(0, (3, 2)), zorder=0)

    # Legend: the curves, plus LeafCutter's line with its square (the square is explained in the caption)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [],
                          color=leafcutter_style["color"],
                          ls=leafcutter_style.get("ls", leafcutter_style.get("linestyle", "-")),
                          lw=leafcutter_style.get("lw", leafcutter_style.get("linewidth", 1.0)),
                          marker="s",
                          ms=4,
                          markerfacecolor=leafcutter_style["color"],
                          markeredgecolor=leafcutter_style["color"]))
    labels.append("LeafCutter")

    # Log x axis with plain numbers (an exponent would print below the size floor)
    ax.set_xscale("log")
    plain_log(ax.xaxis)
    ax.set_xlabel("Real DS junctions found (junction × cell-type pair)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.legend(handles, labels, loc="lower left")


def _count_test_curve(cfg, ax, figure_config):
    """Panel e: the pseudobulk count test's ranked curve (ranked by p, same scoring), when the figure asks for it."""
    path = cfg["inputs"]["thinning"].get("count_test_curve")
    if not (figure_config.get("e_count_test") and path):
        return
    curve = _ranked_curve(_thin(cfg, "count_test_curve"))
    ax.plot(curve.real, curve.precision,
            **_st(cfg, "count_test", marker=None, label="Quasi-binomial pseudobulk test"), zorder=2)


def _operating_point(cfg, ax, figure_config):
    """Panel e: SpliceVI's read-supported DS junctions at expected FDR 0.05, with a label below left of the point
    (in the empty space above the legend) and a leader line to it."""
    if not figure_config.get("e_operating_point"):
        return
    real_calls = pd.read_csv(_thin(cfg, "ds_real_calls"), sep="\t")
    real_calls = real_calls[real_calls.run == figure_config.get("e_operating_point_run", "baseline_sample >=3")]
    point = (real_calls.real.sum(), real_calls.real.sum() / real_calls.tested.sum())
    ax.plot(*point, **_st(cfg, "splicevi", ls="none", ms=5, label=None, markeredgecolor="black", mew=0.6), zorder=5)
    ax.annotate("expected\nFDR 0.05", xy=point, xytext=(-18, -34), textcoords="offset points",
                fontsize=cfg["style"]["font"]["small_pt"], ha="center", va="center", linespacing=1.0,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=color(cfg, "connector"), shrinkA=1.0, shrinkB=3.2,
                                relpos=(0.5, 1.0)))


# ----------------------------------------------------------------------------------------------------------------------
# Transfer panels drawn in other figures
# ----------------------------------------------------------------------------------------------------------------------

def panel_3f(cfg, fig):
    """No leakage from AB (drawn as Figure 4a): share of junctions where the transfer model's decoded cell-type PSI is
    closer to the raw EasySci PSI than to AB's, among junctions where AB and EasySci differ by >= 0.2, per cell type and
    overall, with 95% Wilson intervals. Input: inputs.transfer.leakage (transfer_closer_to_easysci.py)."""
    d = pd.read_csv(_transfer(cfg, "leakage"), sep="\t").set_index("group")
    types = [g for g in d.index if g != "all" and not g.startswith("Q")]
    types = sorted(types, key=lambda g: d.loc[g, "frac_closer_easysci"]) + ["all"]
    ax = axes_in(fig, (19, 8, 4, 3.5))
    y = np.arange(len(types))
    v = d.loc[types, "frac_closer_easysci"] * 100
    ax.hlines(y, 50, v, color=color(cfg, "connector"), lw=0.6)

    # 95% Wilson interval of each share (junction counts in column n), on top: some are narrower than the markers
    if cfg.get("show_pair_points"):
        p, n, z = d.loc[types, "frac_closer_easysci"].values, d.loc[types, "n"].values.astype(float), 1.96
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        ax.errorbar(v, y, xerr=[(p - (center - half)) * 100, ((center + half) - p) * 100], fmt="none",
                    ecolor=color(cfg, FINE_TUNED), elinewidth=0.7, capsize=1.5, zorder=4)

    # Cell types as circles, all junctions as a diamond
    ax.plot(v[:-1], y[:-1], "o", color=color(cfg, FINE_TUNED), ms=4)
    ax.plot(v[-1:], y[-1:], "D", color=color(cfg, FINE_TUNED), ms=3.2, mec="black", mew=0.5)
    ax.set_yticks(y, [t if t != "all" else "All junctions" for t in types])
    ax.set_xlabel("Junctions with decoded PSI closer\nto EasySci than to AB (%)", linespacing=1.0)
    ax.set_xlim(50, 100)
    ax.set_ylim(-0.6, len(types) - 0.1)


def rare_label(group):
    """A pair group as printed: rare (< 500 training metacells) and abundant cell types, and whether AB has them."""
    t = (group.replace("both large", "2 abundant")
         .replace("one small", "1 rare")
         .replace("both small", "2 rare")
         .replace("one in, one not", "one in AB, one not"))
    return t.replace(", one in AB, one not", ",\none in AB, one not").replace("in Allen", "in AB")


def panel_transfer_groups(cfg, fig, top=8, check="sign"):
    """Decoders that learn the new data make transfer work for cell types AB lacks: for DS junctions LeafCutter could
    not test, the sign agreement (check="sign") or the share validated at 0.1 (check="confirmed") on the unseen
    nuclei, for the transfer model with frozen decoders and the one with fine-tuned decoders, by cell-type pair group
    (DM posterior sample, FDR 0.05, median over pairs with >= 10 DS junctions entering validation; a group without such
    a pair for a model is marked n < 10). Input: inputs.transfer.group_ds or group_ds_confirmed."""
    confirmed = check == "confirmed"
    table_path = cfg["inputs"]["transfer"]["group_ds_confirmed"] if confirmed else _transfer(cfg, "group_ds")
    if confirmed:
        table_path = os.path.join(cfg["inputs"]["transfer"]["dir"], table_path)
    d = pd.read_csv(table_path, sep="\t")
    column = "DS untestable confirmed (DM sample)" if confirmed else "DS untestable sign (DM sample)"
    pair_column = "untestable_confirmed" if confirmed else "untestable_sign"
    groups = [g for g in d.group.unique() if g != "all pairs"]

    # Bottom margin for the two-line x label, right margin so points at 1.0 stay on the page, top for the legend
    ax = axes_in(fig, (30, 10, 5, top))
    y = np.arange(len(groups))[::-1]
    offset = 0.13   # frozen above, fine-tuned below the group's line, so both markers show when they tie

    # The table's model names (the original table names the fine-tuned model "v9"), with what each trains on EasySci
    fine_tuned_name = "v9" if (d.model == "v9").any() else "fine-tuned decoders"
    models = (("frozen-decoder transfer", "frozen_transfer", "Decoders frozen (AB),\nencoders fine-tuned", offset),
              (fine_tuned_name, FINE_TUNED, "Decoders fine-tuned,\nencoders frozen (AB)", -offset))
    values = {model: [_group_value(d, g, model, column) for g in groups] for model, *_ in models}

    _draw_group_medians(cfg, ax, y, models, values)
    low = 0.85
    if cfg.get("show_pair_points"):
        low = _draw_group_pairs(cfg, ax, table_path, groups, y, models, pair_column)
    low = min(low, np.floor((np.nanmin([v for model in values.values() for v in model]) - 0.01) * 20) / 20)

    # Axes, legend and the size key of the pair points
    ax.set_yticks(y, [rare_label(g) for g in groups], linespacing=1.0)
    ax.set_xlabel("DS junctions validated,\nunseen nuclei" if confirmed else "Sign agreement,\nunseen nuclei",
                  linespacing=1.1)
    ax.set_xlim(low, 1.015)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1)
    if cfg.get("show_pair_points"):
        small = cfg["style"]["font"]["small_pt"]
        pair_points_key(cfg, ax, (10, 50, 250), "Entered validation\nper pair", loc="center left",
                        bbox_to_anchor=(0.0, 0.45), ncol=1, fontsize=small, title_fontsize=small)


def _group_value(d, group, model, column):
    """One model's median of a pair group, or NaN when the table has no row for them."""
    rows = (d.group == group) & (d.model == model)
    return d[rows][column].iloc[0] if rows.any() else np.nan


def _draw_group_medians(cfg, ax, y, models, values):
    """The transfer panel's medians: a connector between the two models of each group, a marker per model, and "n < 10"
    where a model has no pair of the group with >= 10 DS junctions entering validation."""
    for i, yi in enumerate(y):
        a, b = values[models[0][0]][i], values[models[1][0]][i]
        if np.isfinite(a) and np.isfinite(b):
            ax.plot([a, b], [yi + models[0][3], yi + models[1][3]], color=color(cfg, "connector"), lw=1.0, zorder=1)
    for model, color_key, label, dy in models:
        v = np.array(values[model], float)
        ax.plot(v, y + dy, **_st(cfg, color_key, ls="none", ms=4, label=label), zorder=2)
        for i in np.where(~np.isfinite(v))[0]:
            ax.text(0.997, y[i] + dy, "n < 10", ha="right", va="center", fontsize=5.5, color=color(cfg, "connector"))


def _draw_group_pairs(cfg, ax, table_path, groups, y, models, pair_column):
    """The transfer panel's per-pair values behind each median (pairs with >= 10 DS junctions entering validation).
    Returns the lower x limit that keeps every point off the axis edge."""
    per_pair = pd.read_csv(table_path.replace(".tsv", "_per_pair.tsv"), sep="\t")
    per_pair = per_pair[(per_pair.option == "DM sample")
                        & per_pair.group.isin(groups)
                        & (per_pair.untestable_n_checkable >= 10)]
    group_y, rng = dict(zip(groups, y)), np.random.default_rng(0)
    for model, color_key, _, dy in models:
        s = per_pair[per_pair.model == model]
        pair_points(cfg, ax, s[pair_column], s.group.map(group_y) + dy, s.untestable_n_checkable,
                    method_style(cfg, color_key)["color"], rng, width=0.1, min_n=10, horizontal=True)
    return min(0.85, np.floor((per_pair[pair_column].min() - 0.01) * 20) / 20)


# ----------------------------------------------------------------------------------------------------------------------
# Panel f: one example junction
# ----------------------------------------------------------------------------------------------------------------------

def _locus(cfg, slot, structure, x0=8.0, nt_mm=0.055, gap_mm=17.0):
    """The ATSE as a genomic locus: genomic coordinates increase left to right, chevrons on the intron line point in the
    direction of transcription, exons and the intron between the two alternative exons are to scale (nt_mm mm per nt),
    and the long intron to the upstream exon is shortened to gap_mm with a break mark. Every number and name comes from
    inputs.thinning.example.structure (figure3_example.py locus)."""
    exons = structure[structure.element == "exon"].sort_values("start").reset_index(drop=True)
    junctions = structure[structure.element == "junction"]
    assert len(exons) == 3 and exons.name.tolist()[-1] == "upstream exon"   # two exons to scale, break, upstream exon

    left0, left1, right0 = exons.start[0], exons.end[1], exons.start[2]

    def gx(p):
        """Genomic position -> mm in the drawing (to scale, with the shortened intron)."""
        if p <= left1 + 30:
            return x0 + (p - left0) * nt_mm
        return x0 + (left1 + 30 - left0) * nt_mm + gap_mm + (p - (right0 - 30)) * nt_mm

    ax = axes_in(slot, (0, 0, 0, 0))
    ax.set_xlim(0, slot.w)
    ax.set_ylim(0, slot.h)
    ax.set_axis_off()
    yb = slot.h - 15.0   # intron line height (mm from the slot bottom): header above, arcs up to yb + 8.25

    _intron_line(cfg, ax, exons, structure, gx, yb, left0, left1, right0)
    _exons_and_arcs(cfg, ax, exons, junctions, gx, yb)
    _locus_labels(cfg, ax, structure, junctions, gx(left0), yb, slot.h, nt_mm)
    return ax


def _intron_line(cfg, ax, exons, structure, gx, yb, left0, left1, right0):
    """The locus' intron line with its break mark and the direction chevrons on the to-scale intron."""
    gray, ink = resolve_color(cfg, "gray"), "black"
    xa, xb = gx(left1 + 30), gx(right0 - 30)

    # The line on both sides of the break, the break mark (two slanted strokes) and the line after it
    ax.plot([gx(left0) - 2.0, xa], [yb, yb], color=gray, lw=0.6, zorder=0, solid_capstyle="butt")
    ax.plot([xb, gx(exons.end[2]) + 2.0], [yb, yb], color=gray, lw=0.6, zorder=0, solid_capstyle="butt")
    for dx in (0.0, 1.0):
        ax.plot([xa + 0.8 + dx - 0.5, xa + 0.8 + dx + 0.5], [yb - 1.1, yb + 1.1], color=ink, lw=0.6)
    ax.plot([xa + 2.3, xb], [yb, yb], color=gray, lw=0.6, zorder=0)

    # The direction of transcription on the to-scale intron
    chevron = "<" if structure.strand.iloc[0] == "-" else ">"
    for p in (exons.end[0] + (exons.start[1] - exons.end[0]) * f for f in (0.3, 0.7)):
        ax.plot(gx(p), yb, marker=chevron, ms=2.2, color=gray, mew=0, zorder=1)


def _exons_and_arcs(cfg, ax, exons, junctions, gx, yb):
    """The locus' exons (the exon the plotted junction joins filled, alternative exons outlined in the model color) and
    the junctions as arcs from the shared donor (the plotted one thicker)."""
    gray, ink = resolve_color(cfg, "gray"), "black"
    teal = method_style(cfg, "splicevi")["color"]
    small = cfg["style"]["font"]["small_pt"]
    target = junctions[junctions.plotted].name.iloc[0].split(" to ")[-1]

    # Exons with their names (coordinates are in the junction key)
    for _, exon in exons.iterrows():
        a, b = gx(exon.start), gx(exon.end + 1)
        alternative = exon["name"] != "upstream exon"
        ax.add_patch(matplotlib.patches.Rectangle((a, yb - 1.25), b - a, 2.5,
                                                  facecolor=teal if exon["name"] == target else "white",
                                                  edgecolor=teal if alternative else ink, lw=0.6, zorder=2))
        ax.text((a + b) / 2, yb - 1.8, exon["name"], ha="center", va="top", fontsize=small, color="black")

    # Arcs from the shared donor (the upstream exon's genomic left end, minus strand) to each acceptor side
    donor = gx(exons.start[2])
    for _, junction in junctions.sort_values("length").iterrows():
        acceptor = gx(junction.start)
        height = 3.0 + 4.0 * (junction.length == junctions.length.max())
        t = np.linspace(0, np.pi, 60)
        ax.plot(acceptor + (donor - acceptor) * (1 - np.cos(t)) / 2, yb + 1.25 + height * np.sin(t),
                color=teal if junction.plotted else gray, lw=1.2 if junction.plotted else 0.7, zorder=1)


def _locus_labels(cfg, ax, structure, junctions, sx, yb, height, nt_mm):
    """The locus' scale bar, header (gene, ATSE id, chromosome, strand) and junction key (small gray text)."""
    gray, ink = resolve_color(cfg, "gray"), "black"
    teal = method_style(cfg, "splicevi")["color"]
    small, size = cfg["style"]["font"]["small_pt"], cfg["style"]["font"]["size_pt"]
    chromosome = structure.chrom.iloc[0]

    # Scale bar of the to-scale parts, level with the PSI plot's x axis
    sy = yb - 13.0
    ax.plot([sx, sx + 100 * nt_mm], [sy, sy], color=ink, lw=0.6, solid_capstyle="butt")
    ax.text(sx + 100 * nt_mm + 1.0, sy, "100 nt", ha="left", va="center", fontsize=small, color=ink)

    # Header (the genome build is named in the caption)
    gene = cfg["inputs"]["thinning"]["example"]["gene"]
    ax.text(5.0, height - 0.3, f"$\\mathsf{{{gene}}}$ ATSE {structure.atse.iloc[0]}", ha="left", va="top",
            fontsize=size)
    sign = "−" if structure.strand.iloc[0] == "-" else "+"
    ax.text(5.0, height - 3.6, f"{chromosome}, {sign} strand", ha="left", va="top", fontsize=small, color=ink)

    # Junction key: the ATSE's two junctions with their intron coordinates, the plotted one first
    for key_y, (_, junction) in zip((yb - 6.9, yb - 9.1), junctions.sort_values("plotted", ascending=False).iterrows()):
        ax.plot([sx, sx + 2.5], [key_y, key_y], color=teal if junction.plotted else gray,
                lw=1.0 if junction.plotted else 0.6, solid_capstyle="butt")
        text = f"to {junction['name'].split(' to ')[-1]}: {chromosome}:{junction.start:,}–{junction.end:,}"
        ax.text(sx + 3.2, key_y, text + (" (plotted)" if junction.plotted else ""), ha="left", va="center",
                fontsize=small, color=gray)


def _swarm(y_mm, d_mm, half_mm, n_cand=81):
    """Deterministic beeswarm: x offsets (mm) for points at heights y_mm with diameters d_mm, within +-half_mm. Larger
    dots are placed first, each at the offset closest to the center that does not overlap a placed dot, else at the
    offset with the least overlap."""
    order = np.argsort(-d_mm, kind="stable")
    candidates = np.linspace(-half_mm, half_mm, n_cand)
    candidates = candidates[np.argsort(np.abs(candidates), kind="stable")]
    xs = np.zeros(len(y_mm))
    placed = []
    for i in order:
        if not placed:
            xs[i] = 0.0
            placed.append(i)
            continue

        # The first candidate offset without overlap, else the one with the least overlap
        placed_array = np.array(placed)
        best, best_overlap = 0.0, np.inf
        for c in candidates:
            distance = np.hypot(xs[placed_array] - c, y_mm[placed_array] - y_mm[i])
            overlap = np.max((d_mm[placed_array] + d_mm[i]) / 2 * 0.98 - distance)
            if overlap <= 0:
                best = c
                break
            if overlap < best_overlap - 1e-9:
                best, best_overlap = c, overlap
        xs[i] = best
        placed.append(i)
    return xs


def _psi_dot(reads):
    """Dot area (pt^2) for the reads of a donor group in panel f: a smaller scale than Figure 4's, so 20 donor groups at
    PSI 1 stay apart. The size key uses the same function."""
    return 1.0 + 1.7 * np.sqrt(reads)


def panel_example_junction(cfg, fig):
    """One DS junction of the downsampled AB data (Cacna1d): full-depth LeafCutter finds it, downsampled LeafCutter
    cannot test it, and SpliceVI finds it on the downsampled data with read support. Left: the ATSE as a genomic locus.
    Right: PSI per donor group in the full-depth (filled) and downsampled (open) metacells, dot area ~ ATSE reads, every
    donor group with reads drawn (beeswarm); bar = SpliceVI on the downsampled data (est_prob of its DS table). Inputs:
    inputs.thinning.example (units, structure, ds_run)."""
    example = cfg["inputs"]["thinning"]["example"]
    units = pd.read_csv(_example(cfg, "units"), sep="\t")
    units = units[units.junction_id == example["junction"]]
    structure = pd.read_csv(_example(cfg, "structure"), sep="\t")

    assert structure[structure.plotted == True].junction_id.tolist() == [example["junction"]]   # noqa: E712

    type_a, type_b = example["pair"].split("__vs__")
    ds = pd.read_csv(os.path.join(_example(cfg, "ds_run"), example["pair"], "DS.csv.gz"))
    row = ds[ds.junction_id == example["junction"]].iloc[0]

    # The locus drawing on the left, the PSI plot (running to the right margin) on the right
    width, height = container_mm(fig)
    locus_width = 80.0
    _locus(cfg, sub_slot(fig, 0.0, 0.0, locus_width, height), structure)
    plot_left, plot_bottom, plot_top = locus_width + 10.0, 8.5, 2.5
    plot_width = width - plot_left - 1.0
    plot_height = height - plot_bottom - plot_top
    ax = axes_in(sub_slot(fig, plot_left, plot_bottom, plot_width, plot_height), (0, 0, 0, 0))

    _donor_group_psi(cfg, ax, units, (type_a, type_b), row, plot_width, plot_height)
    _example_axes_and_keys(cfg, ax, (type_a, type_b))


def _donor_group_psi(cfg, ax, units, cell_types, row, plot_width, plot_height):
    """Panel f: the donor groups' PSI at full depth (filled) and downsampled (open) as beeswarms, and SpliceVI's PSI
    as a bar, per cell type."""
    allen = color(cfg, "allen_data")
    teal = method_style(cfg, "splicevi")["color"]
    xlim, ylim = EXAMPLE_XLIM, EXAMPLE_YLIM
    mm_per_x, mm_per_y = plot_width / (xlim[1] - xlim[0]), plot_height / (ylim[1] - ylim[0])
    for i, cell_type in enumerate(cell_types):
        groups = units[units.cell_type == cell_type].groupby("animal")[["K_full", "N_full", "K_thin", "N_thin"]].sum()
        for source, dx, filled in (("full", -0.23, True), ("thin", 0.23, False)):
            with_reads = groups[groups[f"N_{source}"] > 0]
            y = (with_reads[f"K_{source}"] / with_reads[f"N_{source}"]).values

            assert not ((y > 0.38) & (y < 0.8)).any(), "a donor group falls in the band that holds the keys"

            sizes = _psi_dot(with_reads[f"N_{source}"].values)
            offsets = _swarm(y * mm_per_y, np.sqrt(sizes) * 25.4 / 72 + 0.15, 0.21 * mm_per_x) / mm_per_x
            ax.scatter(i + dx + offsets, y, s=sizes,
                       facecolor=to_rgba(allen, 0.7) if filled else "none",
                       edgecolor="white" if filled else allen,
                       lw=0.35 if filled else 0.5,
                       zorder=2,
                       label=("Full depth" if filled else "Downsampled") if i == 0 else None)
        estimate = row.est_prob1 if i == 0 else row.est_prob2
        ax.plot([i - 0.48, i + 0.48], [estimate, estimate], color=teal, lw=1.4, zorder=3, solid_capstyle="butt",
                label="SpliceVI" if i == 0 else None)


def _example_axes_and_keys(cfg, ax, cell_types):
    """Panel f: the PSI plot's axes, and its two keys in the plot's empty band (PSI about 0.4 to 0.8)."""
    from figures.panels.fig4 import SIZE_KEYS
    small = cfg["style"]["font"]["small_pt"]
    allen = color(cfg, "allen_data")
    ax.set_xticks([0, 1], [TYPE_LABEL.get(t, t).replace(" ", "\n", 1) for t in cell_types], fontsize=small,
                  linespacing=1.0)
    ax.set_xlim(*EXAMPLE_XLIM)
    ax.set_ylim(*EXAMPLE_YLIM)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_ylabel("PSI per donor group", fontsize=small, labelpad=1.5)

    # The marker key, then the dot-size key beside it
    legend = ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.585), fontsize=small, handletextpad=0.3,
                       borderaxespad=0, labelspacing=0.3, handlelength=1.4, frameon=False)
    ax.add_artist(legend)
    sizes = [ax.scatter([], [], s=_psi_dot(n), facecolor="none", edgecolor=allen, lw=0.5) for n in SIZE_KEYS]
    ax.legend(sizes, [str(n) for n in SIZE_KEYS], title="Reads per donor group", title_fontsize=small,
              loc="center left", bbox_to_anchor=(0.55, 0.585), frameon=False, fontsize=small, handletextpad=0.2,
              borderaxespad=0, labelspacing=0.4, ncol=3, columnspacing=0.8, alignment="left")


PANELS = {"3b": panel_3b, "3c": panel_3c, "3d": panel_3d, "3e": panel_3e, "3f": panel_example_junction}
