"""Supplementary figure S_switch_classes: the known switches of Figure 2a by neuron class, per mouse and in single
cells. AB TEST cells, SpliceVI replicate 1, each ATSE hidden from the encoder (the Figure 2b input). Tables from
evaluate/known_switches/switch_summaries.py (class_*.tsv) and score_all_junctions.py (alljunc_*.tsv).

Boxes: median and quartiles, whiskers at the 5th and 95th percentiles, no points beyond them drawn. Star: the class (a)
or hippocampal group (b) the literature expects to be higher (SS4: inhibitory, DG. Gria2 flip: excitatory, CA3 over
CA1). Panel b titles give the scored junction (intron, 1-based, GRCm38).

    a  per mouse, excitatory against inhibitory neurons (cells with >= 1 read on the ATSE, >= 3 such cells of each class
       in the mouse): imputed = read-weighted mean of the decoder PSI, observed = read-pooled PSI. Boxes over mice, gray
       lines join one mouse's two classes. P = paired two-sided Wilcoxon signed-rank test across mice, Holm-adjusted
       over the 8 tests. Under each label, the cells behind that box (summed over the qualifying mice).
    b  single cells with >= 5 reads on the ATSE, by cell group (cluster names CA1, CA3, DG, "exc." = excitatory neurons
       outside them, inhibitory): imputed and observed PSI of the same cells, the number of cells under each group.
       Groups with fewer than 10 such cells are left out. No test: cells of one mouse are not independent, and the
       hippocampal regions are sampled in too few mice (2 to 7 with both regions) for a test by mouse.
    c  every junction of seven ATSEs, in the design of Figure 2a

Inputs: inputs.fig2 (switch_class_*, all_junctions_*). Panel functions draw only; make_figures.py saves the panels and
their source data (SOURCE_DATA).
"""
import os

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from figures.style import axes_in, container_mm, method_style, resolve_color, sub_slot

EVENTS = [("Nrxn1 SS4", r"$\mathsf{Nrxn1}$ SS4"),
          ("Nrxn2 SS4", r"$\mathsf{Nrxn2}$ SS4"),
          ("Nrxn3 SS4", r"$\mathsf{Nrxn3}$ SS4"),
          ("Gria2 flip/flop", r"$\mathsf{Gria2}$ flip")]
GROUPS = [("excitatory cortex", "exc."), ("CA1", "CA1"), ("CA3", "CA3"), ("DG", "DG"), ("inhibitory", "inh.")]
MIN_GROUP_CELLS = 10

# The scored junction of each ATSE (catalog intron, 1-based, GRCm38) and the class or group the literature expects to be
# higher (a star beside it). SS4: inhibitory > excitatory, DG high. Gria2 flip: excitatory > inhibitory, CA3 > CA1.
JUNCTION = {"Nrxn1 SS4": "chr17:90162434-90163791 (−)",
            "Nrxn2 SS4": "chr19:6509950-6513715 (+)",
            "Nrxn3 SS4": "chr12:90169092-90199146 (+)",
            "Gria2 flip/flop": "chr3:80689352-80690403 (−)"}
EXPECT_A = {"Nrxn1 SS4": "inhibitory",
            "Nrxn2 SS4": "inhibitory",
            "Nrxn3 SS4": "inhibitory",
            "Gria2 flip/flop": "excitatory"}
EXPECT_B = {"Nrxn1 SS4": "DG", "Nrxn2 SS4": "DG", "Nrxn3 SS4": "DG", "Gria2 flip/flop": "CA3"}


def _read(cfg, key):
    """The table of inputs.fig2 named by key."""
    return pd.read_csv(os.path.join(cfg["inputs"]["fig2"]["dir"], cfg["inputs"]["fig2"][key]), sep="\t")


def _ptex(p):
    """A P value as mathtext, in powers of ten below 0.001."""
    if p >= 0.001:
        return f"$P$ = {p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return rf"$P = {m} \times 10^{{{int(e)}}}$"


def _box(ax, v, x, w, c, filled):
    """One box at x: whiskers at the 5th and 95th percentiles, filled in a light tint or white."""
    ax.boxplot([v],
               positions=[x],
               widths=w,
               showfliers=False,
               patch_artist=True,
               whis=(5, 95),
               medianprops=dict(color=c, lw=1.0),
               whiskerprops=dict(color=c, lw=0.6),
               capprops=dict(color=c, lw=0.6),
               boxprops=dict(edgecolor=c, lw=0.6, facecolor=(*mcolors.to_rgb(c), 0.25) if filled else "white"),
               zorder=3)


def _columns(cfg, fig, top):
    """Four axes side by side, one per ATSE, top mm below the top of the panel."""
    W, H = container_mm(fig)
    gap, left, right = 6.0, 12.0, 2.0
    cw = (W - left - right - 3 * gap) / 4
    return [axes_in(sub_slot(fig, left + i * (cw + gap), 12.0, cw, H - 12.0 - top), (0, 0, 0, 0)) for i in range(4)]


def _legend(cfg, fig, extra=()):
    """The key along the top: imputed, observed, any extra handles and the expected-higher star."""
    W, H = container_mm(fig)
    c, ink = method_style(cfg, "splicevi")["color"], resolve_color(cfg, "ink")
    leg = axes_in(sub_slot(fig, 0, H - 4.5, W, 4.5), (0, 0, 0, 0))
    leg.set_axis_off()
    hs = ([Patch(facecolor=(*mcolors.to_rgb(c), 0.25), edgecolor=c, lw=0.6, label="imputed (SpliceVI, ATSE masked)"),
           Patch(facecolor="white", edgecolor=ink, lw=0.6, label="observed (reads)")]
          + list(extra)
          + [Line2D([], [], linestyle="none", marker="*", markersize=5, color=ink,
                    label="expected higher (literature)")])
    leg.legend(handles=hs, loc="center", ncol=len(hs), columnspacing=1.2, handletextpad=0.4)


def _star(ax, x, ink):
    """The expected-higher star under the x axis at x."""
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot(x, -0.215, marker="*", markersize=4.5, color=ink, linestyle="none", transform=tr, clip_on=False)


def _mouse_column(cfg, ax, v, t, ev):
    """One ATSE of panel a: the per-mouse lines and boxes of imputed and observed PSI, with the Holm P values."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    c, gray = method_style(cfg, "splicevi")["color"], resolve_color(cfg, "light_gray")
    for q, x0, col, filled in (("imputed", 0.0, c, True), ("observed", 2.6, ink, False)):
        w = v.pivot(index="mouse", columns="cls", values=q)

        # One line per mouse, then a box per class
        for _, u in w.iterrows():
            ax.plot([x0, x0 + 1], [u.excitatory, u.inhibitory], color=gray, lw=0.3, zorder=1, alpha=0.8)
        for j, cl in enumerate(("excitatory", "inhibitory")):
            _box(ax, w[cl].values, x0 + j, 0.55, col, filled)

        # The P value over the pair
        ax.plot([x0, x0 + 1], [0.7, 0.7], color=ink, lw=0.5)
        ax.text(x0 + 0.5, 0.72, _ptex(t[f"{q}_p_holm"]), ha="center", va="bottom", fontsize=sm, color=ink)

    # The expected-higher class, under both pairs
    for x0 in (0.0, 2.6):
        _star(ax, x0 + (1 if EXPECT_A[ev] == "inhibitory" else 0), ink)


def panel_a(cfg, fig):
    """Per mouse: excitatory against inhibitory neurons, imputed and observed PSI, paired Wilcoxon P (Holm). Input:
    inputs.fig2.switch_class_mouse_values, switch_class_tests."""
    V, T = _read(cfg, "switch_class_mouse_values"), _read(cfg, "switch_class_tests").set_index("event")
    gray = resolve_color(cfg, "light_gray")
    for k, (ax, (ev, title)) in enumerate(zip(_columns(cfg, fig, 13.0), EVENTS)):
        v = V[V.event == ev]
        _mouse_column(cfg, ax, v, T.loc[ev], ev)

        # Cells behind each box: cells with >= 1 read on the ATSE in the qualifying mice
        n = v.groupby("cls").cells.sum()
        ax.set_xticks([0, 1, 2.6, 3.6],
                      [f"{lab}\n{n[cl]:,}" for lab, cl in (("exc.", "excitatory"), ("inh.", "inhibitory"))] * 2,
                      linespacing=1.1)
        ax.tick_params(axis="x", length=0)

        # Axes (per-mouse values stay below 0.7)
        ax.set_xlim(-0.5, 4.1)
        ax.set_ylim(-0.02, 0.82)
        ax.set_yticks([0, 0.25, 0.5, 0.75], ["0", "0.25", "0.5", "0.75"])
        if k == 0:
            ax.set_ylabel("PSI, mean per mouse")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{title}, {int(T.loc[ev, 'n_mice'])} mice", fontsize=cfg["style"]["font"]["size_pt"], pad=3)
    _legend(cfg, fig, [Line2D([], [], color=gray, lw=0.6, label="one mouse")])


def panel_b(cfg, fig):
    """Single cells with >= 5 reads on the ATSE by cell group: imputed and observed PSI of the same cells, the number
    of cells below. Input: inputs.fig2.switch_class_cells."""
    C = _read(cfg, "switch_class_cells")
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    c = method_style(cfg, "splicevi")["color"]
    for k, (ax, (ev, title)) in enumerate(zip(_columns(cfg, fig, 9.0), EVENTS)):
        u = C[C.event == ev]

        # The groups with enough cells, imputed and observed side by side
        shown = [(g, lab) for g, lab in GROUPS if (u.group == g).sum() >= MIN_GROUP_CELLS]
        for i, (g, lab) in enumerate(shown):
            s = u[u.group == g]
            _box(ax, s.imputed.values, i - 0.18, 0.32, c, True)
            _box(ax, s.observed.values, i + 0.18, 0.32, ink, False)
        ax.set_xticks(range(len(shown)), [f"{lab}\n{(u.group == g).sum():,}" for g, lab in shown], linespacing=1.1)

        # The expected-higher group
        for i, (g, lab) in enumerate(shown):
            if g == EXPECT_B[ev]:
                _star(ax, i, ink)

        # Axes
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(shown) - 0.4)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        if k == 0:
            ax.set_ylabel("PSI per cell")
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=cfg["style"]["font"]["size_pt"], pad=9)
        ax.text(0.5, 1.03, f"junction {JUNCTION[ev]}", transform=ax.transAxes, ha="center", va="bottom", fontsize=sm,
                color=resolve_color(cfg, "gray"))


# ----------------------------------------------------------------------------------------------------------------------
# c every junction of each ATSE
# ----------------------------------------------------------------------------------------------------------------------

EVENTS_C = EVENTS + [("Grin1 exon 5", r"$\mathsf{Grin1}$ exon 5"),
                     ("Agrn z site", r"$\mathsf{Agrn}$ z site"),
                     ("Agrn y site", r"$\mathsf{Agrn}$ y site")]

# Colours by the junction's part in the ATSE (<= 5 series colours per panel): teal = the scored junction, indigo = the
# other junction of the scored exon, ochre = the competing path (the skipping junction, for Gria2 the two junctions of
# the flop exon), gray = other junctions of the ATSE. A second junction of the same colour gets the next marker.
ROLE_COLOR = {"scored inclusion": "splicevi", "other inclusion": "indigo", "skipping": "ochre", "other": "gray"}
ROLE_LABEL = {"scored inclusion": "scored", "other inclusion": "other side", "skipping": "skipping"}
MARKERS = ["o", "s", "^", "v", "D"]

# Gria2 (- strand, flip exon chr3:80690404-80690518, flop exon chr3:80691320-80691434). Upstream and downstream are in
# transcript direction. The two remaining junctions join a 41-nt exon (chr3:80691703-80691743) between the upstream exon
# and flop.
GRIA2 = {"chr3_80689351_80690403_-": ("scored (flip)", "scored inclusion"),
         "chr3_80690518_80692284_-": ("flip, up", "other inclusion"),
         "chr3_80689351_80691319_-": ("flop, down", "skipping"),
         "chr3_80691434_80692284_-": ("flop, up", "skipping"),
         "chr3_80690518_80691319_-": ("flop to flip", "other")}
ROLE_ORDER = ["scored inclusion", "other inclusion", "skipping", "other"]


def _junction_styles(cfg, R):
    """Per junction of one ATSE (rows of the all-junction r table without 'all'): label, colour and marker, in
    plotting and listing order."""
    out, used, k_other = [], {}, 0

    # Role order, then junction start
    R = R.assign(_r=[GRIA2.get(j, (None, ro))[1] for j, ro in zip(R.junction_id, R.role)])
    R = R.assign(_o=R._r.map(ROLE_ORDER.index),
                 _s=[int(j.rsplit("_", 3)[1]) for j in R.junction_id]).sort_values(["_o", "_s"])
    for _, u in R.iterrows():
        # The label: Gria2's own names, else the role (other junctions numbered)
        lab = GRIA2.get(u.junction_id, (None,))[0]
        if lab is None:
            if u._r == "other":
                k_other += 1
                lab = f"other {k_other}"
            else:
                lab = ROLE_LABEL[u._r]

        # The role's colour and the next free marker of that colour
        key = ROLE_COLOR[u._r]
        c = method_style(cfg, key)["color"] if key == "splicevi" else resolve_color(cfg, key)
        m = MARKERS[used.get(key, 0)]
        used[key] = used.get(key, 0) + 1
        out.append(dict(junction_id=u.junction_id,
                        label=lab,
                        color=c,
                        marker=m,
                        r=u.r_median,
                        scored=bool(u.scored)))
    return out


def _all_junctions_scatter(cfg, ax, g, sty, k):
    """One ATSE of panel c: imputed against observed PSI per junction and cell group, the scored junction on top."""
    ink = resolve_color(cfg, "ink")
    ax.plot([0, 1], [0, 1], color=resolve_color(cfg, "light_gray"), lw=cfg["style"]["line"]["reference_pt"], ls="--",
            zorder=0)
    for st in reversed(sty):
        u = g[g.junction_id == st["junction_id"]]
        ax.plot(u.observed, u.imputed, linestyle="none", marker=st["marker"], markersize=2.8 if st["scored"] else 2.0,
                color=st["color"], markeredgewidth=0.3 if st["scored"] else 0, markeredgecolor=ink, alpha=0.9,
                zorder=3 if st["scored"] else 2, clip_on=False)

    # Axes
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"] if k == 0 else [])
    if k == 0:
        ax.set_ylabel("Imputed PSI")
    ax.set_xlabel("Observed PSI", labelpad=1)


def _all_junctions_r(cfg, ax, r, sty):
    """The r list under one ATSE of panel c: over all points, then per junction with its marker."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    ra = float(r[r.junction_id == "all"].r_median.iloc[0])
    lines = [(None, f"$r$, all points {ra:.2f}")] + [
        (st, f"{st['label']} {st['r']:.2f}".replace("-", "−") if np.isfinite(st["r"]) else f"{st['label']} n/a")
        for st in sty]
    for i, (st, txt) in enumerate(lines):
        yy = -0.36 - i * 0.115
        if st is not None:
            ax.plot(0.03, yy, marker=st["marker"], markersize=2.4, color=st["color"], linestyle="none",
                    transform=ax.transAxes, clip_on=False, markeredgewidth=0.4 if st["scored"] else 0,
                    markeredgecolor=ink)
        ax.text(0.09 if st is not None else 0.0, yy, txt, transform=ax.transAxes, ha="left", va="center", fontsize=sm,
                color=ink if st is None else (st["color"] if st["color"] != resolve_color(cfg, "gray") else ink))


def panel_c(cfg, fig):
    """Every junction of the seven ATSEs, in the design of Figure 2a: per cell group, imputed PSI from donor half A
    (read-weighted mean decoder PSI with the ATSE hidden) against observed PSI in donor half B (read-pooled), medians
    over the 20 donor splits (groups qualifying in >= 10). r below each plot: per split across groups, median over
    splits, over all junction x group points, then per junction. Replicate 1. Input: inputs.fig2.all_junctions_groups,
    all_junctions_r."""
    G, R = _read(cfg, "all_junctions_groups"), _read(cfg, "all_junctions_r")
    fs = cfg["style"]["font"]["size_pt"]
    W, H = container_mm(fig)

    # Seven square axes in a row
    left, right, gap, top = 10.0, 1.0, 4.2, 9.5
    cw = (W - left - right - 6 * gap) / 7
    y0 = H - top - cw
    for k, (ev, title) in enumerate(EVENTS_C):
        ax = axes_in(sub_slot(fig, left + k * (cw + gap), y0, cw, cw), (0, 0, 0, 0))
        g, r = G[G.event == ev], R[R.event == ev]
        sty = _junction_styles(cfg, r[r.junction_id != "all"])
        _all_junctions_scatter(cfg, ax, g, sty, k)
        ax.set_title(f"{title}\n{g.group.nunique()} cell groups", fontsize=fs, pad=2, linespacing=1.1)
        _all_junctions_r(cfg, ax, r, sty)


def _source(cfg):
    """Source data of panels a and b."""
    return {"FigS_switch_classes_mouse_values": _read(cfg, "switch_class_mouse_values"),
            "FigS_switch_classes_tests": _read(cfg, "switch_class_tests"),
            "FigS_switch_classes_cells": _read(cfg, "switch_class_cells")}


def _source_c(cfg):
    """Source data of panel c."""
    return {"FigS_switch_classes_alljunc_groups": _read(cfg, "all_junctions_groups"),
            "FigS_switch_classes_alljunc_r": _read(cfg, "all_junctions_r")}


PANELS = {"S_switch_classes_a": panel_a, "S_switch_classes_b": panel_b, "S_switch_classes_c": panel_c}
SOURCE_DATA = {"S_switch_classes_a": _source, "S_switch_classes_c": _source_c}
