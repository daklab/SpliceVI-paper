"""Supplementary figure S_slain1: the Slain1 cassette exon, four lettered panels, 178 mm wide, text at least 6 pt.

a  Gene view: the Slain1 locus on chr14 (+ strand), the four protein-coding transcripts (CDS thick, UTR thin, labeled
   by name in italics, as GENCODE vM19 tags none of them canonical), the 150-nt exon (exon 3 of Slain1-203, the only
   transcript that contains it) in SpliceVI's color with its coordinates. Below, the ATSE drawing as a zoom of exons 2-4
   (the skipping junction is the plotted junction, the inclusion junctions are gray).
b  AB (other mice), all cells: each group's ATSE reads split into the skipping junction and the two inclusion
   junctions (stacked fractions), with the skipping PSI and ATSE reads printed from the ledger.
c  EasySci: the four neuron-oligodendrocyte pairs that entered validation in unseen nuclei, as Figure 4f.
d  SpliceVI-imputed normalized expression of Slain1 per EasySci cell type (training metacells, the transfer model with
   fine-tuned decoders), with each type's observed pooled value as a marker.

Two further panels are kept but not drawn: panel_allen_imputed (the AB model's imputed expression, which misses the
small glial groups) and panel_e (AB skipping PSI by Slain1 expression third).

Inputs, in inputs.slain1.dir:
  slain1_gene_model.tsv                         GENCODE vM19 (GRCm38) protein-coding Slain1 transcripts, exons, CDS, UTR
  slain1_atse_diagram.json                      the ATSE drawing
  slain1_allen_groups_v2.tsv                    AB raw skipping PSI per group, all 54,571 cells
  slain1_junction_psi.tsv                       AB reads of the three junctions per group
  slain1_trace4.tsv                             per-mouse PSI of the skipping junction, training and unseen nuclei, the
                                                four pairs, SpliceVI estimate
  slain1_imputed_{easysci,allen,summary}.tsv    SpliceVI-imputed normalized expression of Slain1
  slain1_psi_by_expr_tertile.tsv                AB skipping PSI by expression third (panel_e only)
and the results ledger, inputs.ledger.results (relative to the repository).
"""
import json
import os

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch

from figures.panels.fig4 import DIAGRAM_H, atse_diagram, example_axis
from figures.style import axes_in, color, container_mm, gene, method_style, plain_log, resolve_color, sub_slot

J = "chr14_103657072_103685668_+"   # the skipping junction
EXON = (103684234, 103684383)        # the cassette exon
PAIRS = ["Cortical_projection_neurons__vs__Oligodendrocytes",
         "Oligodendrocytes__vs__Dentate_gyrus_neurons",
         "Oligodendrocytes__vs__Interbrain_and_midbrain_neurons",
         "Oligodendrocytes__vs__Cerebellum_granule_neurons"]

# (group in the tables, label on the figure, ledger macro prefix)
ALLEN = [("mature oligodendrocytes (clusters 371-375)", "Mature oligodendrocytes\n(clusters 371–375)",
          "SlainAllenMatureOligo"),
         ("OPCs (clusters 365-366)", "OPCs\n(clusters 365–366)", "SlainAllenOPC"),
         ("astrocytes", "Astrocytes", "SlainAllenAstro"),
         ("excitatory neurons", "Excitatory neurons", "SlainAllenExcAllCells"),
         ("inhibitory neurons", "Inhibitory neurons", "SlainAllenInh")]
TX_ORDER = ["Slain1-201", "Slain1-203", "Slain1-202", "Slain1-204"]


# ----------------------------------------------------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------------------------------------------------

def _dir(cfg):
    """The folder of the Slain1 tables, inputs.slain1.dir."""
    return cfg["inputs"]["slain1"]["dir"]


def _ledger(cfg):
    """The results ledger indexed by macro, every value as the text it holds."""
    path = os.path.join(cfg["_dir"], cfg["inputs"]["ledger"]["results"])
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).set_index("macro")


def _allen(cfg):
    """AB skipping PSI per group, checked against the ledger's values, with the ledger's printed text."""
    G = pd.read_csv(os.path.join(_dir(cfg), "slain1_allen_groups_v2.tsv"), sep="\t").set_index("group")
    L = _ledger(cfg)
    out = []
    for g, lab, m in ALLEN:
        psi, reads = L.loc[m + "Psi"], L.loc[m + "Reads"]

        assert abs(float(psi.value) - G.loc[g, "raw_skip_psi"]) < 1e-6, (g, psi.value)
        assert int(float(reads.value)) == G.loc[g, "event_reads"], (g, reads.value)

        out.append(dict(group=g,
                        label=lab,
                        psi=G.loc[g, "raw_skip_psi"],
                        psi_txt=psi.display,
                        reads_txt=reads.display))
    return pd.DataFrame(out)


def _six(ax, sm):
    """Sets the text example_axis (shared with Figure 4f) draws below 6 pt to 6 pt: ticks and legends, here only."""
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontsize(sm)
    leg = ax.get_legend()
    if leg:
        for t in leg.get_texts() + [leg.get_title()]:
            t.set_fontsize(sm)


# ----------------------------------------------------------------------------------------------------------------------
# Panel a: gene view and ATSE zoom
# ----------------------------------------------------------------------------------------------------------------------

def _transcripts(cfg, ax, T, tx, x0):
    """The four transcripts, one per row: the transcript line, UTRs thin, CDS thick (the cassette exon in SpliceVI's
    color), the name in italics on the left."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    teal, gray = method_style(cfg, "splicevi")["color"], resolve_color(cfg, "gray")
    for k, t in enumerate(TX_ORDER):
        y = len(TX_ORDER) - 1 - k
        u = T[T.transcript == t]
        ax.plot([tx.loc[t, "start"], tx.loc[t, "end"]], [y, y], color=gray, lw=0.5, zorder=1)

        # UTRs, then CDS
        for r in u[u.feature == "UTR"].itertuples():
            ax.add_patch(mpatches.Rectangle((r.start, y - 0.13), r.end - r.start + 1, 0.26, facecolor=gray,
                                            edgecolor="none", zorder=2))
        for r in u[u.feature == "CDS"].itertuples():
            alt = (r.start, r.end) == EXON
            ax.add_patch(mpatches.Rectangle((r.start, y - 0.27), r.end - r.start + 1, 0.54,
                                            facecolor=teal if alt else ink, edgecolor="none", zorder=3))
        ax.text(x0 - 300, y, t, ha="right", va="center", fontsize=sm, color=ink, fontstyle="italic")


def _exon_label(cfg, ax):
    """The band over the cassette exon and its label right of the band, above the top transcript: three pieces on one
    baseline (the transcript name in italics), the coordinates on the line below."""
    sm, teal = cfg["style"]["font"]["small_pt"], method_style(cfg, "splicevi")["color"]
    ax.axvspan(*EXON, color=teal, alpha=0.25, lw=0, zorder=0)
    t2 = ax.text(EXON[1] + 600, len(TX_ORDER) - 0.25, f"chr14:{EXON[0]:,}–{EXON[1]:,}", ha="left", va="bottom",
                 fontsize=sm, color=teal)
    t1 = ax.annotate("exon 3 of ", xy=(0, 1), xycoords=t2, ha="left", va="bottom", fontsize=sm, color=teal)
    t1b = ax.annotate("Slain1-203", xy=(1, 0), xycoords=t1, ha="left", va="bottom", fontsize=sm, color=teal,
                      fontstyle="italic")
    ax.annotate(", 150 nt", xy=(1, 0), xycoords=t1b, ha="left", va="bottom", fontsize=sm, color=teal)


def _locus_axes(cfg, ax, x0, x1):
    """The locus axes: genomic x axis in Mb, no y axis, the title at the top left."""
    sm, fs = cfg["style"]["font"]["small_pt"], cfg["style"]["font"]["size_pt"]
    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.6, len(TX_ORDER) + 0.75)   # room above the top transcript for the exon label
    ax.set_yticks([])
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)

    # Ticks every 10 kb, labeled in Mb
    ticks = np.arange(np.ceil(x0 / 1e4) * 1e4, x1, 1e4)
    ax.set_xticks(ticks, [f"{t / 1e6:.2f}" for t in ticks], fontsize=sm)
    ax.set_xlabel("chr14 (GRCm38), Mb; + strand  →", fontsize=sm, labelpad=1)
    ax.text(-0.13, 1.0, gene("Slain1") + " locus (GENCODE vM19)", transform=ax.transAxes, ha="left", va="top",
            fontsize=fs)


def _atse_zoom(cfg, fig, ax, left, W):
    """The ATSE (exons 2-4 of Slain1-203) drawn as in the examples, linked to its span on the locus, with its key."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    teal = method_style(cfg, "splicevi")["color"]
    gray, lg = resolve_color(cfg, "gray"), resolve_color(cfg, "light_gray")
    with open(os.path.join(_dir(cfg), "slain1_atse_diagram.json")) as f:
        d = json.load(f)[J]

    # The drawing
    dw = 52.0
    dia = axes_in(sub_slot(fig, left + 6.0, 1.0, dw, DIAGRAM_H), (0, 0, 0, 0))
    atse_diagram(cfg, dia, d, [J], names={1: "exon 3"})

    # Lines from below the axis labels to the drawing's corners
    a0, a1 = d["exons"][0][1], d["exons"][-1][2]
    for xa, xd in ((a0, 0.0), (a1, 1.0)):
        ax.figure.add_artist(ConnectionPatch(xyA=(xa, -0.36),
                                             coordsA=ax.get_xaxis_transform(),
                                             xyB=(xd, 1.0),
                                             coordsB=dia.transAxes,
                                             color=lg,
                                             lw=0.5,
                                             zorder=0))

    # Key right of the drawing
    key = axes_in(sub_slot(fig, left + 6.0 + dw + 3.0, 2.0, W - left - dw - 11.0, 10.0), (0, 0, 0, 0))
    key.set_axis_off()
    for k, (c, lw, lab) in enumerate(((teal, 1.1, "skipping junction (plotted in c)"),
                                      (gray, 0.6, "inclusion junctions"))):
        y = 0.75 - 0.45 * k
        key.plot([0.0, 0.08], [y, y], color=c, lw=lw, transform=key.transAxes)
        key.text(0.11, y, lab, transform=key.transAxes, ha="left", va="center", fontsize=sm, color=ink)


def panel_a(cfg, fig):
    """Gene view and the ATSE zoom. Inputs: slain1_gene_model.tsv, slain1_atse_diagram.json."""
    W, H = container_mm(fig)
    T = pd.read_csv(os.path.join(_dir(cfg), "slain1_gene_model.tsv"), sep="\t")
    tx = T[T.feature == "transcript"].set_index("transcript")
    x0, x1 = tx.start.min() - 800, tx.end.max() + 800

    # The locus above, the ATSE zoom below
    left = 17.0
    ax = axes_in(sub_slot(fig, left, 24.0, W - left - 1.0, H - 24.0 - 4.5), (0, 0, 0, 0))
    _transcripts(cfg, ax, T, tx, x0)
    _exon_label(cfg, ax)
    _locus_axes(cfg, ax, x0, x1)
    _atse_zoom(cfg, fig, ax, left, W)


# ----------------------------------------------------------------------------------------------------------------------
# Panel b: AB junction shares
# ----------------------------------------------------------------------------------------------------------------------

# (column suffix, legend label, palette token)
SEGS = [("skipping", "Skipping", "teal"),
        ("inclusion_upstream", "Upstream inclusion", "gray"),
        ("inclusion_downstream", "Downstream inclusion", "light_gray")]


def _allen_junctions(cfg):
    """AB reads of the three junctions per group, checked against the ledger's totals and panel b's skipping PSI."""
    P = pd.read_csv(os.path.join(_dir(cfg), "slain1_junction_psi.tsv"), sep="\t")
    P = P[P.dataset == "Allen, all cells"].set_index("group")
    Al = _allen(cfg).set_index("group")
    L = _ledger(cfg)
    for g, _, m in ALLEN:
        inclusion = P.loc[g, "inclusion_upstream_reads"] + P.loc[g, "inclusion_downstream_reads"]
        inclusion_macro = m.replace("ExcAllCells", "Exc") + "InclReads"

        assert int(P.loc[g, "event_reads"]) == int(float(L.loc[m + "Reads", "value"])), g
        assert int(inclusion) == int(float(L.loc[inclusion_macro, "value"])), g
        assert abs(P.loc[g, "psi_skipping"] - Al.loc[g, "psi"]) < 1e-9, g

    return P, Al


def panel_b(cfg, fig):
    """AB, all cells: each group's Slain1 ATSE reads split into the skipping junction and the two inclusion junctions
    (stacked fractions), with the skipping PSI and ATSE reads printed from the ledger. Inputs: slain1_junction_psi.tsv,
    slain1_allen_groups_v2.tsv, the ledger."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    P, Al = _allen_junctions(cfg)
    ax = axes_in(fig, (25.0, 9.0, 1.0, 10.0))   # 10 mm on top for the title and key

    # One stacked bar per group, its values inside the bar
    yy = np.arange(len(ALLEN))[::-1]
    for yi, (g, _, _) in zip(yy, ALLEN):
        x = 0.0
        for k, _, c in SEGS:
            w = P.loc[g, f"psi_{k}"]
            ax.barh(yi, w, 0.62, left=x, color=resolve_color(cfg, c), linewidth=0)
            x += w
        r = Al.loc[g]
        txt = f"{r.psi_txt} ({r.reads_txt} reads)"
        if r.psi > 0.6:
            ax.text(0.02, yi, txt, ha="left", va="center", fontsize=sm, color="white")
        else:
            ax.text(0.98, yi, txt, ha="right", va="center", fontsize=sm, color=ink)

    # Axes
    ax.set_yticks(yy, [lab for _, lab, _ in ALLEN], fontsize=sm, linespacing=1.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.tick_params(axis="x", labelsize=sm)
    ax.set_xlabel("Share of ATSE reads (skipping share = PSI)", labelpad=1, fontsize=sm)

    # Key and title above
    hs = [mpatches.Patch(color=resolve_color(cfg, c), lw=0) for _, _, c in SEGS]
    ax.legend(hs, [lab for _, lab, _ in SEGS],
              loc="lower left",
              bbox_to_anchor=(-0.62, 1.0),
              ncol=3,
              fontsize=sm,
              frameon=False,
              handlelength=0.9,
              handletextpad=0.3,
              columnspacing=0.7,
              borderaxespad=0.1)
    ax.set_title("AB (other mice), all cells", fontsize=sm, pad=10)


# ----------------------------------------------------------------------------------------------------------------------
# Panel c: EasySci pairs
# ----------------------------------------------------------------------------------------------------------------------

def panel_c(cfg, fig):
    """The four EasySci neuron-oligodendrocyte pairs that entered validation in unseen nuclei, as Figure 4f. Input:
    slain1_trace4.tsv."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    W, H = container_mm(fig)
    tr = pd.read_csv(os.path.join(_dir(cfg), "slain1_trace4.tsv"), sep="\t")
    tr = tr[tr.junction_id == J]

    # Four equal plots side by side
    l, gap = 10.0, 3.0
    w_e = (W - l - 1.0 - 3 * gap) / 4
    y0, top = 21.0, 5.0
    h_ax = H - y0 - top
    rng = np.random.default_rng(0)

    # One plot per pair, the neuron type first in every plot
    for k, pair in enumerate(PAIRS):
        t = tr[tr.pair == pair]
        neuron = [c for c in pair.split("__vs__") if c != "Oligodendrocytes"][0]
        t = pd.concat([t[t.cell_type == neuron], t[t.cell_type == "Oligodendrocytes"]])
        ax = axes_in(sub_slot(fig, l + k * (w_e + gap), y0, w_e, h_ax), (0, 0, 0, 0))
        legend = "below_marks" if k == 0 else "below_sizes" if k == 1 else False
        example_axis(cfg, ax, t, rng, title="", legend=legend, ylabel=k == 0)
        _six(ax, sm)

        # The first plot's y label, and its legend moved in (example_axis's -0.35 is off the page at this width)
        if k == 0:
            ax.set_ylabel("PSI, skipping junction", fontsize=sm)
            ax.get_legend().set_bbox_to_anchor((-0.2, -0.3), transform=ax.transAxes)

    # Heading over the four plots
    hd = axes_in(sub_slot(fig, l, y0 + h_ax + 0.8, 4 * w_e + 3 * gap, 3.0), (0, 0, 0, 0))
    hd.set_axis_off()
    hd.text(0.5, 0.0, "EasySci: the four neuron–oligodendrocyte pairs that entered validation in unseen nuclei",
            transform=hd.transAxes, ha="center", va="bottom", fontsize=sm, color=ink)


# ----------------------------------------------------------------------------------------------------------------------
# Panel d: imputed expression
# ----------------------------------------------------------------------------------------------------------------------

EXPR_ORDER = ["Cortical_projection_neurons", "Interneurons", "Dentate_gyrus_neurons",
              "Interbrain_and_midbrain_neurons", "Cerebellum_granule_neurons", "Purkinje_neurons", "Oligodendrocytes",
              "Astrocytes", "Bergmann_glia", "Microglia", "Endothelial_cells"]
EXPR_SHORT = {"Cortical_projection_neurons": "Cortical projection",
              "Dentate_gyrus_neurons": "Dentate gyrus",
              "Cerebellum_granule_neurons": "Cerebellar granule",
              "Interbrain_and_midbrain_neurons": "Interbrain, midbrain",
              "Purkinje_neurons": "Purkinje",
              "Endothelial_cells": "Endothelial",
              "Bergmann_glia": "Bergmann glia"}
ALLEN_ORDER = [("excitatory neurons", "Excitatory neurons"),
               ("inhibitory neurons", "Inhibitory neurons"),
               ("mature oligodendrocytes (clusters 371-375)", "Mature oligodendrocytes"),
               ("OPCs (clusters 365-366)", "OPCs"),
               ("astrocytes", "Astrocytes")]
FOCUS = {"Oligodendrocytes", "Astrocytes", "mature oligodendrocytes (clusters 371-375)", "OPCs (clusters 365-366)",
         "astrocytes"}
EXPR_UNIT = "SpliceVI normalized"
EXPR_SCALE = 1e4   # decoded expression is a fraction of the cell's expression, shown x 10,000 beside counts per 10,000


def _expr_axis(cfg, ax, groups, c, raw, ylabel, sm, ink):
    """One box per group (5-95% whiskers, focus groups filled and their labels bold), the observed pooled value as a
    diamond beside it, log y axis."""
    for i, (key, lab, v) in enumerate(groups):
        focus = key in FOCUS
        ax.boxplot([v],
                   positions=[i],
                   widths=0.6,
                   whis=(5, 95),
                   showfliers=False,
                   patch_artist=True,
                   boxprops=dict(facecolor=c if focus else "white", edgecolor=c, lw=0.6),
                   medianprops=dict(color="white" if focus else ink, lw=0.9),
                   whiskerprops=dict(color=c, lw=0.6),
                   capprops=dict(color=c, lw=0.6))
        if key in raw:
            ax.plot([i + 0.42], [raw[key]], marker="D", ms=2.6, color=ink, mew=0, zorder=4, linestyle="none")

    # Axes, the focus groups' labels bold
    ax.set_yscale("log")
    ax.set_xticks(range(len(groups)), [lab for _, lab, _ in groups], rotation=35, ha="right", rotation_mode="anchor",
                  fontsize=sm)
    for t, (key, _, _) in zip(ax.get_xticklabels(), groups):
        if key in FOCUS:
            t.set_fontweight("bold")
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.tick_params(axis="y", labelsize=sm)
    plain_log(ax.yaxis)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=sm, linespacing=1.0)


def _imputed(cfg):
    """The imputed-expression tables: EasySci per metacell, AB per cell, and the per-group summary."""
    E = pd.read_csv(os.path.join(_dir(cfg), "slain1_imputed_easysci.tsv"), sep="\t")
    A = pd.read_csv(os.path.join(_dir(cfg), "slain1_imputed_allen.tsv"), sep="\t")
    S = pd.read_csv(os.path.join(_dir(cfg), "slain1_imputed_summary.tsv"), sep="\t")
    return E, A, S


def _imputed_pending(cfg, fig):
    """A placeholder when the imputed-expression tables do not exist yet. Returns True if it drew one."""
    if os.path.exists(os.path.join(_dir(cfg), "slain1_imputed_summary.tsv")):
        return False
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    ax = axes_in(fig, (1, 1, 1, 1))
    ax.set_axis_off()
    ax.text(0.5, 0.5, "imputed expression: pending", ha="center", fontsize=sm, color=ink)
    return True


def panel_d(cfg, fig):
    """SpliceVI-imputed normalized expression of Slain1 per EasySci cell type (training metacells, the transfer model
    with fine-tuned decoders), each type's observed pooled value as a marker. Inputs: slain1_imputed_easysci.tsv,
    slain1_imputed_summary.tsv."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    if _imputed_pending(cfg, fig):
        return
    E, _, S = _imputed(cfg)
    raw = S[S.dataset.str.startswith("EasySci")].set_index("group").raw_pseudobulk_cp10k.to_dict()

    # The boxes
    ax = axes_in(fig, (14.0, 21.0, 1.0, 4.0))
    groups = [(c, EXPR_SHORT.get(c, c.replace("_", " ")), E.value[E.cell_type == c].values * EXPR_SCALE)
              for c in EXPR_ORDER]
    ylabel = gene("Slain1") + " expression\n(" + EXPR_UNIT + ", × 10,000)"
    _expr_axis(cfg, ax, groups, color(cfg, "easysci_data"), raw, ylabel, sm, ink)

    # Title and key
    ax.set_title("EasySci training metacells (fine-tuned model)", fontsize=sm, pad=2)
    ax.plot([], [], marker="D", ms=2.6, color=ink, linestyle="none", label="observed, pooled (counts per 10,000)")
    ax.legend(loc="upper left", fontsize=sm, frameon=False, handletextpad=0.3, borderaxespad=0.2)


def panel_allen_imputed(cfg, fig):
    """Not drawn: the AB model's imputed expression of Slain1 per AB group, the observed pooled value (length-normalized
    counts, the decoder's scale) as a marker. Inputs: slain1_imputed_allen.tsv, slain1_imputed_summary.tsv."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    if _imputed_pending(cfg, fig):
        return
    _, A, S = _imputed(cfg)
    raw = S[S.dataset.str.startswith("Allen")].set_index("group").regX_pseudobulk_cp10k.to_dict()

    # The boxes
    ax = axes_in(fig, (6.0, 21.0, 1.0, 4.0))
    groups = [(g, lab, A.value[A.group == g].values * EXPR_SCALE) for g, lab in ALLEN_ORDER]
    _expr_axis(cfg, ax, groups, color(cfg, "allen_data"), raw, None, sm, ink)

    # Title and key
    ax.set_title("AB test cells (AB model)", fontsize=sm, pad=2)
    ax.plot([], [], marker="D", ms=2.6, color=ink, linestyle="none", label="observed, pooled\n(length-normalized)")
    ax.legend(loc="upper left", fontsize=sm, frameon=False, handletextpad=0.3, borderaxespad=0.2)


# ----------------------------------------------------------------------------------------------------------------------
# PSI by expression third (not drawn)
# ----------------------------------------------------------------------------------------------------------------------

# (group, label, marker)
TERT = [("excitatory neurons", "Excitatory neurons", "o"),
        ("inhibitory neurons", "Inhibitory neurons", "s"),
        ("mature oligodendrocytes (clusters 371-375)", "Mature oligodendrocytes", "D")]


def _tertiles(cfg):
    """AB skipping PSI per third of Slain1 expression, all cells."""
    T = pd.read_csv(os.path.join(_dir(cfg), "slain1_psi_by_expr_tertile.tsv"), sep="\t")
    return T[T.dataset == "Allen, all cells"]


def panel_e(cfg, fig):
    """Not drawn: AB, all cells with at least 5 Slain1 ATSE reads, pooled skipping PSI in each third of Slain1
    expression (observed counts per 10,000) within excitatory neurons, inhibitory neurons and mature oligodendrocytes,
    x the third's median expression. Input: slain1_psi_by_expr_tertile.tsv."""
    sm = cfg["style"]["font"]["small_pt"]
    T = _tertiles(cfg)
    ax = axes_in(fig, (11.0, 21.0, 2.0, 4.0))

    # One line per group through its three thirds
    c = color(cfg, "allen_data")
    for g, lab, mk in TERT:
        t = T[T.group == g].set_index("tertile").loc[["low", "middle", "high"]]
        ax.plot(t.median_cp10k, t.pooled_psi, color=c, lw=0.8, marker=mk, ms=3.2, mew=0, label=lab)

    # Axes
    ax.set_xscale("log")
    plain_log(ax.xaxis)
    ax.set_xlim(0.4, 30)
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.tick_params(labelsize=sm)
    ax.set_xlabel(gene("Slain1") + " expression, median of each third\n(counts per 10,000)", fontsize=sm, labelpad=1,
                  linespacing=1.0)
    ax.set_ylabel("Pooled PSI, skipping junction", fontsize=sm)
    ax.set_title("AB: PSI by expression third", fontsize=sm, pad=2)
    ax.legend(loc="center right", fontsize=sm, frameon=False, handlelength=1.6, handletextpad=0.3, borderaxespad=0.2)


# ----------------------------------------------------------------------------------------------------------------------
# Source data
# ----------------------------------------------------------------------------------------------------------------------

def _source(cfg):
    """The source-data tables of the figure, by sheet name."""
    tr = pd.read_csv(os.path.join(_dir(cfg), "slain1_trace4.tsv"), sep="\t")
    out = {
        "FigS_slain1_gene_model": pd.read_csv(os.path.join(_dir(cfg), "slain1_gene_model.tsv"), sep="\t"),
        "FigS_slain1_allen_psi": _allen(cfg),
        "FigS_slain1_easysci_per_mouse": tr[tr.junction_id == J],
        "FigS_slain1_allen_junction_reads": _allen_junctions(cfg)[0].reset_index(),
    }
    if os.path.exists(os.path.join(_dir(cfg), "slain1_imputed_summary.tsv")):
        out["FigS_slain1_imputed_summary"] = _imputed(cfg)[2]
    return out


# panel_allen_imputed and panel_e are not drawn
PANELS = {"S_slain1_a": panel_a,
          "S_slain1_b": panel_b,
          "S_slain1_c": panel_c,
          "S_slain1_d": panel_d}
SOURCE_DATA = {"S_slain1_a": _source}
