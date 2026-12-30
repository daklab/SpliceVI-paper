"""Supplementary figure S_impute_all: the check of Figure 2a on every junction of every ATSE in the AB test cells, not
only the seven positive-control exons.

    a  distribution of the per-junction Pearson r across cell groups for the junctions whose observed PSI varies across
       cell groups (SD >= 0.05): SpliceVI filled, pseudobulk outline, dashed lines = medians. The seven positive-control
       exons (four are shown in Figure 2a) as labeled ticks along the top (Agrn y site dashed gray: its PSI does not
       vary, it is below the filter and not in the histogram).
    b  median per-junction r by SD bin of the observed PSI (0.05 to 0.1, 0.1 to 0.2, above 0.2), SpliceVI against
       pseudobulk.

No number is printed in either panel (the caption takes them from the ledger). Input: inputs.impute_all, from
evaluate/known_switches/score_every_atse.py: per_junction (r_imputed = SpliceVI with the ATSE masked from the encoder,
the median over 20 donor splits x 3 replicates. r_ceiling = pseudobulk of half A of the mice, the median over 20 splits.
sd_observed_median = SD of observed PSI across cell groups) and controls (the seven positive-control exons). Panel
functions draw only; make_figures.py saves the panels and their source data (SOURCE_DATA).
"""
import os

import numpy as np
import pandas as pd

from common.config import setting
from evaluate.known_switches.switches import sd_bins
from figures.style import axes_in, container_mm, gene, method_style

# A junction varies across cell groups from this SD of its observed PSI, the first edge of the SD bins (panel b)
VARY = setting("evaluation.known_switches.every_atse.min_sd_observed")
SD_BIN_EDGES = setting("evaluation.known_switches.every_atse.sd_bin_edges")
BOTTOM, TOP = 10.0, 16.5   # mm, both panels, so their axes align
EXON_LABEL = {"Nrxn1 SS4": (gene("Nrxn1") + " SS4"),
              "Nrxn2 SS4": (gene("Nrxn2") + " SS4"),
              "Nrxn3 SS4": (gene("Nrxn3") + " SS4"),
              "Gria2 flip/flop": (gene("Gria2") + " flip"),
              "Grin1 exon 5": (gene("Grin1") + " exon 5"),
              "Agrn z site": (gene("Agrn") + " z"),
              "Agrn y site": (gene("Agrn") + " y")}
HIST = np.linspace(-1, 1, 41)


def _inp(cfg, key):
    """An input file of inputs.impute_all."""
    b = cfg["inputs"]["impute_all"]
    return os.path.join(b["dir"], b[key])


def _junctions(cfg):
    """The scored junctions."""
    P = pd.read_csv(_inp(cfg, "per_junction"), sep="\t")
    return P[P.scored]


def _varying(cfg):
    """The scored junctions whose observed PSI varies across cell groups."""
    P = _junctions(cfg)
    V = P[P.sd_observed_median >= VARY]

    assert V.r_ceiling.notna().all() and V.r_imputed.notna().all()

    return V


def _controls(cfg):
    """The seven positive-control exons."""
    return pd.read_csv(_inp(cfg, "controls"), sep="\t")


def _bin_label(lo, hi):
    """The tick label of an SD bin: "0.05–" over "0.1", or ">0.2" for the last bin."""
    return f"{lo:g}–\n{hi:g}" if hi else f">{lo:g}"


def _bins(cfg):
    """The median r of SpliceVI and the pseudobulk per SD bin of the observed PSI."""
    rows = []
    for _, lo, hi, d in sd_bins(_junctions(cfg), VARY, SD_BIN_EDGES):
        rows.append(dict(sd_bin=_bin_label(lo, hi).replace("\n", ""),
                         sd_lo=lo,
                         sd_hi=hi if hi else np.inf,
                         junctions=len(d),
                         splicevi_median_r=d.r_imputed.median(),
                         pseudobulk_median_r=d.r_ceiling.median()))
    return pd.DataFrame(rows)


def _styles(cfg):
    """The styles of SpliceVI and the pseudobulk."""
    return method_style(cfg, "splicevi"), method_style(cfg, "pseudobulk")


def _exon_ticks(cfg, fig, ax):
    """The positive-control exons: ticks on the top edge, labels in the strip above (heights in mm above the axes),
    leaders kept from crossing."""
    sm, ink = cfg["style"]["font"]["small_pt"], cfg["palette"]["ink"]
    C = _controls(cfg).set_index("event")
    tr = ax.get_xaxis_transform()

    # 1 mm in axes fraction
    f = 1.0 / (container_mm(fig)[1] - BOTTOM - TOP)
    tick = dict(color=ink, lw=0.7, clip_on=False, transform=tr, solid_capstyle="butt")

    # Descending r, top to bottom, with leaders to a label column
    top = ["Nrxn3 SS4", "Gria2 flip/flop", "Nrxn1 SS4", "Grin1 exon 5", "Nrxn2 SS4"]
    lx = 0.80
    for i, ev in enumerate(top):
        x, y = C.loc[ev, "r_imputed"], 1 + (14.5 - 2.5 * i) * f
        ax.plot([x, x], [1.0, 1 + 1.0 * f], **tick)
        ax.plot([lx + 0.02, x], [y, 1 + 1.0 * f], color=ink, lw=0.35, clip_on=False, transform=tr)
        ax.text(lx, y, EXON_LABEL[ev], ha="right", va="center", fontsize=sm, color=ink, transform=tr)

    # The two Agrn sites, labeled over their ticks (y site dashed gray)
    for ev, open_ in (("Agrn z site", False), ("Agrn y site", True)):
        x, c = C.loc[ev, "r_imputed"], cfg["palette"]["gray"] if open_ else ink
        ax.plot([x, x], [1.0, 1 + 1.0 * f], **{**tick, "color": c, "ls": (0, (1.5, 1)) if open_ else "-"})
        ax.text(x, 1 + 1.3 * f, EXON_LABEL[ev], ha="center", va="bottom", fontsize=sm, color=c, transform=tr)
    ax.text(-1.0, 1 + 14.5 * f, "Positive-control exons", ha="left", va="center", fontsize=sm, color=ink, transform=tr)


def panel_a(cfg, fig):
    """Histograms of the per-junction r of SpliceVI and the pseudobulk, with the positive-control exons along the
    top."""
    sm = cfg["style"]["font"]["small_pt"]

    # TOP mm above for the exon labels
    ax = axes_in(fig, (9.0, BOTTOM, 1.5, TOP))
    V = _varying(cfg)
    sv, pb = _styles(cfg)

    # The two histograms and their medians
    ax.hist(V.r_imputed, bins=HIST, density=True, color=sv["color"], alpha=0.55, lw=0, label="SpliceVI, ATSE masked",
            zorder=1)
    ax.hist(V.r_ceiling, bins=HIST, density=True, histtype="step", color=pb["color"], lw=0.9, label="Pseudobulk",
            zorder=2)
    for v, st in ((V.r_imputed.median(), sv), (V.r_ceiling.median(), pb)):
        ax.axvline(v, color=st["color"], lw=0.8, ls=(0, (3, 2)), zorder=3)

    # Axes, with headroom for the key clear of the bars
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    hmax = max(np.histogram(V[c], bins=HIST, density=True)[0].max() for c in ("r_imputed", "r_ceiling"))
    ax.set_ylim(0, 1.45 * hmax)
    ax.set_xlabel("Pearson $r$ across cell groups, per junction")
    ax.set_ylabel("Density of junctions")
    ax.legend(loc="upper left", frameon=False, handlelength=1.2, handletextpad=0.4, borderaxespad=0.2, fontsize=sm)
    _exon_ticks(cfg, fig, ax)


def panel_b(cfg, fig):
    """The median per-junction r by SD bin of the observed PSI, SpliceVI against the pseudobulk."""
    ax = axes_in(fig, (8.5, BOTTOM, 1.5, TOP))
    B = _bins(cfg)
    sv, pb = _styles(cfg)

    # One point per method and bin
    x = np.arange(len(B))
    ax.plot(x - 0.12, B.splicevi_median_r, ls="none",
            **{k: v for k, v in sv.items() if k not in ("linestyle", "label")})
    ax.plot(x + 0.12, B.pseudobulk_median_r, ls="none",
            **{k: v for k, v in pb.items() if k not in ("linestyle", "label")})

    # Axes
    ax.set_xticks(x)
    labels = [_bin_label(lo, hi if np.isfinite(hi) else None) for lo, hi in zip(B.sd_lo, B.sd_hi)]
    ax.set_xticklabels(labels, linespacing=0.9)
    ax.set_xlim(-0.55, len(B) - 0.45)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("SD of observed PSI")
    ax.set_ylabel("Median $r$")


def _source(cfg):
    """Source data of panel a: the varying junctions and the seven exons."""
    V = _varying(cfg)[["junction_id", "event_id", "r_imputed", "r_ceiling", "sd_observed_median", "groups_median"]]
    V = V.rename(columns={"r_imputed": "r_splicevi",
                          "r_ceiling": "r_pseudobulk",
                          "sd_observed_median": "sd_observed_psi",
                          "groups_median": "cell_groups_median"})
    C = _controls(cfg).rename(columns={"r_imputed": "r_splicevi", "r_ceiling": "r_pseudobulk"})
    exon_columns = ["event", "junction_id", "r_splicevi", "r_pseudobulk", "sd_observed", "varies",
                    "percentile_among_varying"]
    return {"FigS_impute_all_per_junction": V, "FigS_impute_all_exons": C[exon_columns]}


def _source_b(cfg):
    """Source data of panel b."""
    return {"FigS_impute_all_sd_bins": _bins(cfg)}


PANELS = {"S_impute_all_a": panel_a, "S_impute_all_b": panel_b}
SOURCE_DATA = {"S_impute_all_a": _source, "S_impute_all_b": _source_b}
