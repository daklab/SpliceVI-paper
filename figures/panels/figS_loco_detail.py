"""Supplementary figure S_loco_detail: what the decoder gets right for the tissue-cell types held out of training
(Figure 2c), per junction. Tables from evaluate/held_out_populations/score_random_cell.py (loco_perjunction_*,
loco_null_*). Seed 1 is drawn, r for all three seeds is in the source data.

Rows: SpliceVI trained without the type (decoder, every ATSE hidden from the encoder), the best pseudobulk from other
types (the comparator of Figure 2c for that type and seed), and the null (each held-out cell decoded from the latent of
a random training cell). Columns: the four held-out types, in the order of Figure 2c (smallest to largest mean gain).
Each point is one junction with >= 20 test reads in the type: x = observed PSI of the type's pooled test reads minus the
type's PSI in the training cells (p_bar), y = predicted PSI minus p_bar, so r in each panel is the r of Figure 2c.
Labelled: the junctions where SpliceVI's absolute error is smaller than the best pseudobulk's by the largest margin (one
per gene, top LABEL_N), marked in all three rows.

Inputs: inputs.fig2 (loco_null_scores, loco_null_per_junction). Panel functions draw only; make_figures.py saves the
panels and their source data (SOURCE_DATA).
"""
import os

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.style import axes_in, container_mm, method_style, resolve_color, sub_slot

KEYS = {"spleenB": "Spleen B cells",
        "heartEndo": "Heart endothelial cells",
        "diaphMuscle": "Diaphragm satellite cells",
        "tongueKera": "Tongue keratinocytes"}
SEEDS = ("rep1", "rep2", "rep3")
LABEL_N = 4
# The key writes numbers below 10 as words
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
LIM = 0.85                 # the pseudobulk outliers reach 0.8
# Labelled junctions: observed PSI at least this far from p_bar (a real departure of the type)
MIN_DEPARTURE = 0.2
# TMS SKELETAL MUSCLE CELL are satellite cells (as in the Diaphragm column title)
STAND_IN_LABELS = {("Limb_Muscle", "SKELETAL MUSCLE CELL"): "Limb muscle\nsatellite cells"}


def _input(cfg, name, key, seed):
    """An input file of inputs.fig2 for one held-out type and seed."""
    return os.path.join(cfg["inputs"]["fig2"]["dir"], cfg["inputs"]["fig2"][name].format(key=key, seed=seed))


def _pj(cfg, key, seed="rep1"):
    """The per-junction table of one held-out type and seed."""
    return pd.read_csv(_input(cfg, "loco_null_per_junction", key, seed), sep="\t")


def _scores(cfg):
    """The r of every predictor, held-out type and seed."""
    return pd.concat([pd.read_csv(_input(cfg, "loco_null_scores", k, s), sep="\t") for k in KEYS for s in SEEDS])


def _order(cfg):
    """The order of Figure 2c: the mean over seeds of the held-out decoder minus the best comparator (ATSE bootstrap
    point estimate), smallest first."""
    S = _scores(cfg)
    r = S[(S.kind == "r") & (S.bootstrap == "event")]
    loco = r[r.predictor == "LOCO decoder"].set_index(["key", "seed"]).value
    best = r[r.predictor.str.startswith("best comparator")].set_index(["key", "seed"]).value
    return list((loco - best).groupby("key").mean().sort_values().index)


def _top(P):
    """The labelled junctions: the largest gain in absolute error over the best pseudobulk, one per gene."""
    g = (P.truth - P.best_comparator).abs() - (P.truth - P.loco_decoder).abs()
    Q = P.assign(gain=g)
    Q = Q[(Q.truth - Q.pbar).abs() >= MIN_DEPARTURE]
    return Q.sort_values("gain", ascending=False).drop_duplicates("gene").head(LABEL_N)


def _spread(ys, gap=0.14):
    """Label heights: the points' y, pushed apart so neighbouring labels are >= gap apart (in data coordinates)."""
    o = np.argsort(ys)
    out = np.array(ys, float)
    for i in range(1, len(o)):
        if out[o[i]] - out[o[i - 1]] < gap:
            out[o[i]] = out[o[i - 1]] + gap
    return out


def _best_name(s):
    """The best comparator's name, on two lines."""
    s = s.split(": ", 1)[1] if s.startswith("best comparator: ") else s
    if s.startswith("sibling pool"):
        return "same cell type,\nother tissues"
    t = s[s.index("(") + 1: -1].split(" | ")
    if tuple(t) in STAND_IN_LABELS:
        return STAND_IN_LABELS[tuple(t)]
    return f"{t[0].replace('_', ' ')}\n{t[1].lower()}s"


def _label_genes(cfg, ax, tx, ty, top_):
    """The gene names of the labelled junctions, beside their points (the top row only)."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    for xi, yi, yl, gname in zip(tx, ty, _spread(ty.values), top_.gene):
        # To the right of the point unless it is near the right edge
        right = xi < 0.25
        ax.annotate(f"$\\mathsf{{{gname}}}$", xy=(xi, yi), xytext=(xi + (0.06 if right else -0.06), yl),
                    textcoords="data", fontsize=sm, color=ink, va="center", ha="left" if right else "right", zorder=5,
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")],
                    arrowprops=dict(arrowstyle="-", lw=0.3, color=ink, shrinkA=0, shrinkB=1.5)
                    if abs(yl - yi) > 0.02 else None)


def _cell_scatter(cfg, ax, P, x, top_, col, colr, k):
    """One cell of the grid: predicted against observed departure from p_bar, the labelled junctions circled."""
    ink, light = resolve_color(cfg, "ink"), resolve_color(cfg, "light_gray")
    y = P[col] - P.pbar

    # Reference lines, the junctions, the labelled junctions
    ax.axhline(0, color=light, lw=0.4, zorder=0)
    ax.axvline(0, color=light, lw=0.4, zorder=0)
    ax.plot([-LIM, LIM], [-LIM, LIM], color=light, lw=0.5, ls="--", zorder=0)
    ax.scatter(x, y, s=0.6, color=colr, alpha=0.35, linewidths=0, rasterized=True, zorder=1)
    tx, ty = top_.truth - top_.pbar, top_[col] - top_.pbar
    ax.scatter(tx, ty, s=9, facecolors="none", edgecolors=ink, linewidths=0.5, zorder=3)
    if k == 0:
        _label_genes(cfg, ax, tx, ty, top_)


def _cell_text(cfg, ax, S, P, key, col, k, c, rlab):
    """The axes, the seed-1 r and the labels of one cell of the grid."""
    sm, fs, ink = cfg["style"]["font"]["small_pt"], cfg["style"]["font"]["size_pt"], resolve_color(cfg, "ink")
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"] if k == 2 else [])
    ax.set_yticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"] if c == 0 else [])

    # The r of this predictor, seed 1
    r = S[(S.key == key) & (S.seed == "rep1") & (S.kind == "r") & (S.bootstrap == "event")]
    pname = {"loco_decoder": "LOCO decoder", "null": "null (random training cell)"}.get(col)
    rv = (r[r.predictor == pname].value.iloc[0] if pname
          else r[r.predictor.str.startswith("best comparator")].value.iloc[0])
    ax.text(0.04, 0.96, f"$r$ {rv:.2f}".replace("-", "−"), transform=ax.transAxes, ha="left", va="top", fontsize=sm,
            color=ink)

    # The best comparator's name
    if col == "best_comparator":
        ax.text(0.97, 0.04, _best_name(P.best_comparator_name.iloc[0]), transform=ax.transAxes, ha="right",
                va="bottom", fontsize=sm, color=resolve_color(cfg, "gray"), linespacing=1.0, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))

    # Column titles, row labels and the x label
    if k == 0:
        ax.set_title(f"{KEYS[key]}\n{len(P):,} junctions", fontsize=fs, pad=2, linespacing=1.1)
    if c == 0:
        ax.set_ylabel(rlab, linespacing=1.0, fontsize=fs)
    if k == 2:
        ax.set_xlabel("Observed PSI $-\\ \\bar{\\psi}$", labelpad=1)


def _key(cfg, fig, W):
    """The key at the bottom: what the circled junctions are."""
    ink = resolve_color(cfg, "ink")
    key_ax = axes_in(sub_slot(fig, 0, 0, W, 4.0), (0, 0, 0, 0))
    key_ax.set_axis_off()
    text = (f"the {NUMBER_WORDS[LABEL_N]} junctions (one per gene, observed PSI at least {MIN_DEPARTURE} from "
            f"$\\bar{{\\psi}}$) where "
            f"SpliceVI's error is smallest relative to the best pseudobulk")
    key_ax.legend(handles=[Line2D([], [], linestyle="none", marker="o", markersize=3.5, markerfacecolor="none",
                                  markeredgecolor=ink, markeredgewidth=0.5, label=text)],
                  loc="center", frameon=False)


def panel_a(cfg, fig):
    """Per junction, the four held-out types (columns) by three predictors (rows), seed 1. Input: inputs.fig2
    (loco_null_per_junction, loco_null_scores)."""
    W, H = container_mm(fig)

    # Rose = null controls (the palette's key `null` would read as None in YAML)
    rows = [("loco_decoder", "SpliceVI,\ntissue-cell type held out", method_style(cfg, "splicevi")["color"]),
            ("best_comparator", "Best pseudobulk from\nother populations", resolve_color(cfg, "gray")),
            ("null", "Null: latent of a\nrandom training cell", resolve_color(cfg, "rose"))]
    order = _order(cfg)

    # Square cells: four columns, three rows
    left, top, gap_x, gap_y, bottom = 17.0, 8.0, 5.0, 9.5, 9.0
    side = min((W - left - 1.0 - 3 * gap_x) / 4, (H - top - bottom - 2 * gap_y) / 3)
    S = _scores(cfg)
    for c, key in enumerate(order):
        P = _pj(cfg, key)
        x = P.truth - P.pbar
        top_ = _top(P)
        for k, (col, rlab, colr) in enumerate(rows):
            ax = axes_in(sub_slot(fig, left + c * (side + gap_x), H - top - (k + 1) * side - k * gap_y, side, side),
                         (0, 0, 0, 0))
            _cell_scatter(cfg, ax, P, x, top_, col, colr, k)
            _cell_text(cfg, ax, S, P, key, col, k, c, rlab)
    _key(cfg, fig, W)


def _source(cfg):
    """Source data: the scores, the labelled junctions and the per-junction tables of every seed."""
    S = _scores(cfg)
    P = pd.concat([_pj(cfg, k, s) for k in KEYS for s in SEEDS])
    L = pd.concat([_top(_pj(cfg, k)).assign(key=k) for k in KEYS])
    return {"FigS_loco_detail_scores": S, "FigS_loco_detail_labeled": L, "FigS_loco_detail_perjunction": P}


PANELS = {"S_loco_detail_a": panel_a}
SOURCE_DATA = {"S_loco_detail_a": _source}
