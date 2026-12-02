"""Figure 1: the SpliceVI model (logo and model diagram) and the presence-versus-content tests of what each embedding
reads.

Panel functions draw only. make_figures.py sizes and saves them and writes the source data from SOURCE_DATA. Colors,
text and geometry of the logo: `logo:` in config/figure_style.yaml. Colors and line weights of the diagram: `diagram:`,
its positions and wording: LAYOUT below. Panel 1b (cartoon): `presence_cartoon:`. Data panels c-e: inputs.fig1. Panel
sizes: figures."1". Color rule for logo and diagram: teal = SpliceVI joint (`splicevi`), indigo = gene expression
(`splicevi_expression`), yellow = splicing (`splicevi_splicing`). Models in c, d and e use their `methods:` styles.
Panel f shows UMAPs (inputs.figS_umaps), panel g the per-type kNN drawn by Figure 2's code.
"""
import functools
import os
from types import SimpleNamespace

import matplotlib
import matplotlib.patheffects as patheffects
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.textpath import TextPath

from figures.panels.atlas_panels import DSETS, MAIN_LABEL, facets, fig1_input, fig1_input_path, read_table, tint
from figures.style import axes_in, color, container_mm, method_style, resolve_color, sub_slot

FIG = "1"
LOGO_BOX = (2000, 889)   # the logo's own coordinate box (units), x right, y down


def _units_axes(fig, box):
    """Axes filling the panel, in the drawing's own units (x right, y down). Returns (ax, points per unit)."""
    width, height = box
    ax = axes_in(fig, (0, 0, 0, 0))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_axis_off()
    canvas = getattr(fig, "page", fig).canvas
    return ax, ax.get_window_extent().width / canvas.figure.dpi * 72 / width


def panel_1logo(cfg, fig):
    """SpliceVI logo: four exons, two dashed splice junctions and the name, positioned in logo units from `logo:`."""
    logo = cfg["logo"]
    colors = {key: resolve_color(cfg, value) for key, value in logo["colors"].items()}
    ax, unit_pt = _units_axes(fig, LOGO_BOX)

    # Exons
    for name, (x0, y0, x1, y1) in logo["exons"].items():
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=colors[name], lw=0))

    # Introns as dashed lines (logo units, round caps add one width to every dash)
    width = logo["intron_width"]
    dash, gap = logo["intron_dash"]
    for points in logo["introns"]:
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=colors["intron"], lw=width * unit_pt, dash_capstyle="round",
                linestyle=(0, (dash / width, gap / width)))

    # The name, fitted to text_box (left, cap top, right, baseline) by measuring a first rendering
    left, _, right, base = logo["text_box"]
    text = ax.text(left, base, logo["text"], fontweight=logo["font_weight"], color=colors["text"],
                   ha="left", va="baseline", fontsize=100)
    getattr(fig, "page", fig).canvas.draw()
    extent = text.get_window_extent().transformed(ax.transData.inverted())
    text.set_fontsize(100 * (right - left) / extent.width)


# Diagram layout in millimeters at the printed size (figures."1".panels.1a, x right, y down). Boxes are
# (x0, y0, x1, y1). Color roles are keys of `diagram.colors`. "fill" boxes are tinted, "edge" boxes are outlined.
# Callouts (numbered circles) mark the four design choices: 1 deviation input, 2 Dirichlet-multinomial per ATSE, 3 depth
# only in the decoders, 4 fixed equal mixing.
AS, GE = 16.5, 40.5        # column centers: splicing, expression
JOINT = (28.5, 53.5)       # center of the joint latent
LAYOUT = {
    "titles": [(AS, 2.2, r"$\mathbf{X}_{\mathbf{AS}}$"), (GE, 2.2, r"$\mathbf{X}_{\mathbf{GE}}$"), (53.75, 2.2, "S")],
    "mudata": (2.3, 8.5, "MuData"),
    "fill_boxes": [   # role, box, text
        ("splicing", (6, 4.2, 27, 12.8), r"$\mathrm{PSI}_{cj} = Y_{cj}\,/\,T_{cj}$"),
        # Text of the expression box: labels (x_cg at math_pt, words at small)
        ("expression", (30, 4.2, 51, 12.8), ""),
        ("covariates", (52.5, 4.2, 55, 12.8), ""),
        ("splicing", (7, 20.5, 26, 24.0), r"$d_{cj} = \psi_{cj} - \bar{\psi}_j$"),        # deviation input
        ("splicing", (6, 72, 27, 78.3), "Denoised AS"),
        ("expression", (30, 72, 51, 78.3), "Denoised GE"),
    ],
    "edge_boxes": [
        # Partial encoder (outer), then its inner boxes top to bottom (two lines: one at math_pt is wider than the box)
        ("splicing", (6, 17.5, 27, 37.4), ""),
        ("splicing", (7, 24.9, 26, 32.1), "$h(d_{cj},\\, d_{cj} e_j)$\n$-\\, h(0)$"),
        ("splicing", (7, 32.8, 26, 36.6), "Pooling → MLP"),
        ("expression", (30, 22.0, 51, 33.0), "GE encoder"),
        ("splicing", (9, 64.5, 24, 69.5), "AS decoder"),
        ("expression", (33, 64.5, 48, 69.5), "GE decoder"),
    ],
    "labels": [   # x, y, text, size ("size" or "small"), rotation, bold
        (57.3, 8.5, "Cells", "small", 270, False), (53.75, 75.2, "Cells", "small", 270, False),
        (AS, 14.4, "Junctions", "small", 0, False), (GE, 14.4, "Genes", "small", 0, False),
        (GE, 6.3, "$x_{cg}$ =", "small", 0, False), (GE, 10.3, "length-normalized\ngene counts", "small", 0, False),
        (AS, 19.1, "Partial encoder", "small", 0, True),
        (AS, 47.6, r"$q(Z_{AS} \mid X_{AS}, S)$", "size", 0, False),
        (GE, 47.6, r"$q(Z_{GE} \mid X_{GE}, S)$", "size", 0, False),
        (19.6, 52.1, "½", "small", 0, False), (37.4, 52.1, "½", "small", 0, False),            # fixed equal weights
        (JOINT[0], 59.6, r"$q(Z_{joint} \mid X_{AS}, X_{GE}, S)$", "size", 0, False),
        (3.4, 67.0, "depth", "small", 0, False), (53.6, 67.0, "depth", "small", 0, False),
        (AS, 81.4, r"$Y_{cj} \sim \mathrm{DM}$", "size", 0, False),
        (GE, 81.4, r"$x_{cg} \sim \mathrm{ZINB}$", "size", 0, False),
    ],
    "arrows": [   # polylines, arrowhead at the last point
        [(AS, 15.4), (AS, 17.4)], [(GE, 15.4), (GE, 21.9)],
        [(AS, 37.4), (AS, 39.4)], [(GE, 33.0), (GE, 39.4)],
        [(AS, 49.3), (AS, JOINT[1]), (22.6, JOINT[1])], [(GE, 49.3), (GE, JOINT[1]), (34.4, JOINT[1])],
        [(AS, 62.0), (AS, 64.4)], [(GE, 62.0), (GE, 64.4)],      # same 2.4 mm drop as the arrows below
        [(AS, 69.5), (AS, 71.9)], [(GE, 69.5), (GE, 71.9)],
        [(6.3, 67.0), (8.9, 67.0)], [(50.7, 67.0), (48.1, 67.0)],  # depth -> decoders only
    ],
    "lines": [[(JOINT[0], 61.0), (JOINT[0], 62.0)], [(AS, 62.0), (GE, 62.0)]],
    "clouds": [("splicing", (AS, 42.6), (7.5, 2.9), "ellipse"), ("expression", (GE, 42.6), (7.5, 2.9), "ellipse"),
               ("joint", JOINT, (5.2, 4.2), "diamond")],
    "callouts": [(4.3, 22.4, "1"), (8.6, 81.4, "2"), (3.4, 64.6, "3"), (JOINT[0], 48.0, "4")],
}

# Cluster centers for k clusters, as fractions of a cloud's half-widths (x right, y down)
CLUSTER_CENTERS = {1: [(0, 0)],
                   2: [(-0.5, 0), (0.5, 0)],
                   3: [(-0.5, 0.35), (0.5, 0.35), (0, -0.4)],
                   4: [(-0.5, -0.35), (0.5, -0.35), (-0.5, 0.35), (0.5, 0.35)]}


def _cloud(rng, n, center, size, shape, k, spread, separation):
    """n points in k Gaussian clusters (within: sd = `spread` x half-width, between: CLUSTER_CENTERS x `separation`),
    kept inside an ellipse or diamond of half-widths `size` around `center`."""
    points = []
    centers = [(cu * separation, cv * separation) for cu, cv in CLUSTER_CENTERS[k]]
    while len(points) < n:
        cu, cv = centers[len(points) % k]
        u, v = rng.normal(cu, spread), rng.normal(cv, spread)
        if (u * u + v * v if shape == "ellipse" else abs(u) + abs(v)) <= 1:
            points.append((center[0] + u * size[0], center[1] + v * size[1]))
    return np.array(points)


def _draw_in_rc(draw, rc, renderer):
    """Calls a text's draw method inside an rc_context."""
    with matplotlib.rc_context(rc):
        draw(renderer)


def _in_font(ax, family):
    """Every text of ax in `family`, math included. Math fonts are read from rcParams when a text is drawn, so each text
    draws inside an rc_context naming the family. Parsed math is cached per font, so the other panels' math is
    unaffected."""
    rc = {"mathtext.fontset": "custom",
          "mathtext.rm": family,
          "mathtext.it": family + ":italic",
          "mathtext.bf": family + ":bold"}
    for text in ax.texts:
        text.set_fontfamily(family)
        text.draw = functools.partial(_draw_in_rc, text.draw, rc)


def _diagram_boxes_and_text(ax, diagram, colors, sizes, point_size):
    """Diagram panel: titles, the MuData label, outlined and tinted boxes, and the labels."""
    def box(x0, y0, x1, y1, face, edge, text=""):
        """A rounded box, with its text centered."""
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor=face, edgecolor=edge, lw=diagram["stroke_pt"] if edge != "none" else 0))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
                    fontsize=point_size(text, sizes["small"]), color=colors["text"],
                    linespacing=1.0 if "$" in text else 1.2)

    # Titles at one size for X_AS, X_GE and S
    title_pt = max(point_size(text, diagram["title_pt"]) for *_, text in LAYOUT["titles"])
    for x, y, text in LAYOUT["titles"]:
        ax.text(x, y, text, ha="center", va="center", fontsize=title_pt, fontweight="bold", color=colors["text"])

    # The MuData label
    x, y, text = LAYOUT["mudata"]
    ax.text(x, y, text, ha="center", va="center", rotation=90, fontsize=diagram["title_pt"], fontweight="bold",
            color=colors["text"])

    # Outlined, then tinted boxes
    for role, corners, text in LAYOUT["edge_boxes"]:
        box(*corners, face="white", edge=colors[role], text=text)
    for role, corners, text in LAYOUT["fill_boxes"]:
        box(*corners, face=tint(colors[role], diagram["fill_tint"]), edge="none", text=text)

    # Labels
    for x, y, text, size, rotation, bold in LAYOUT["labels"]:
        ax.text(x, y, text, ha="center", va="center", fontsize=point_size(text, sizes[size]), rotation=rotation,
                color=colors["text"], fontweight="bold" if bold else "normal")


def _diagram_lines_and_marks(ax, diagram, colors):
    """Diagram panel: connecting lines, arrows, the numbered callouts and the latent point clouds."""
    # Lines, then arrows (arrowhead at the last point)
    for points in LAYOUT["lines"]:
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=colors["line"], lw=diagram["arrow_pt"], solid_capstyle="projecting")
    for points in LAYOUT["arrows"]:
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=colors["line"], lw=diagram["arrow_pt"], solid_capstyle="butt")
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15",
                                    color=colors["line"],
                                    lw=diagram["arrow_pt"],
                                    shrinkA=0,
                                    shrinkB=0))

    # Numbered callouts
    for x, y, text in LAYOUT["callouts"]:
        ax.add_patch(Circle((x, y), diagram["callout_radius_mm"], facecolor=colors["callout"], edgecolor="none",
                            zorder=5))
        ax.text(x, y, text, ha="center", va="center_baseline", fontsize=diagram["callout_pt"], fontweight="bold",
                color="white", zorder=6)

    # The latent point clouds (fixed seed)
    rng = np.random.default_rng(0)
    for role, center, size, shape in LAYOUT["clouds"]:
        points = _cloud(rng,
                        diagram["n_latent_points"],
                        center,
                        size,
                        shape,
                        diagram["latent_clusters"][role],
                        diagram["cluster_spread"],
                        diagram["cluster_separation"])
        ax.plot(points[:, 0], points[:, 1], "o", ms=diagram["latent_dot_pt"], mew=0, color=colors[role])


def panel_1a(cfg, fig):
    """Model diagram: MuData inputs -> partial (splicing, deviation input) and expression encoders -> modality
    latents -> equal-weight joint latent -> decoders (with depth) -> denoised outputs and likelihoods, with numbered
    design-choice callouts."""
    diagram, style = cfg["diagram"], cfg["style"]
    colors = {key: resolve_color(cfg, value) for key, value in diagram["colors"].items()}
    sizes = {"size": style["font"]["size_pt"], "small": style["font"]["small_pt"]}
    size = cfg["figures"][FIG]["panels"]["1a"]
    ax, _ = _units_axes(fig, (size["w"], size["h"]))   # units = mm at the printed size

    def point_size(text, default):
        """Text with subscripts at math_pt, other text at its default size."""
        return diagram["math_pt"] if "$" in text and "_" in text else default

    _diagram_boxes_and_text(ax, diagram, colors, sizes, point_size)
    _diagram_lines_and_marks(ax, diagram, colors)
    _in_font(ax, diagram["font_family"])


# ----------------------------------------------------------------------------------------------------------------------
# Data panels c-e: the presence-versus-content tests and the synthetic PSI change test (inputs.fig1). Each panel has a
# TMS facet and an AB facet. LeafletFA = its live programs (mean TRAIN phi > 0.01), the all-20-programs version is the
# supplementary figure figS_leafletfa_programs.
# ----------------------------------------------------------------------------------------------------------------------

# Model names in the readout tables -> the readout's model keys (kept in the source data)
READOUT_NAME = {"LeafletFA (live programs)": "leafletfa",
                "SpliceVI (i′)": "devp",
                "SpliceVI std (raw ψ)": "std",
                "Crecerelle tuVI": "tuvi",
                "Crecerelle TRVI": "trvi",
                "LeafletFA": "leafletfa",
                "scQuint": "scquint",
                "scVI (expression)": "scvi"}
# Same model order in every panel (no raw-PSI ablation)
MODEL_ORDER = ["devp", "tuvi", "trvi", "leafletfa", "scquint", "scvi"]
STYLE_KEY = {"devp": "splicevi",
             "std": "splicevi_raw_psi",
             "tuvi": "tuvi",
             "trvi": "trvi",
             "leafletfa": "leafletfa",
             "scquint": "scquint",
             "scvi": "scvi"}   # readout model key -> `methods:` style key
IN_INPUT = {"tuvi", "trvi"}   # drawn in c only from the test on the ATSEs inside their input (c_tuvi = input)
IN_INPUT_LS = (0, (3, 1.5))   # dashed: tested on the ATSEs inside tuVI / TRVI's input (open markers)
DELTA_CHANCE = 0.1   # chance band = largest 95th percentile of the permuted-label runs at this delta, over the models
CI_METHOD = "1,000 mouse bootstrap resamples, 2.5 / 97.5 percentiles"
LEAFLETFA_EMBEDDING = "live programs (mean TRAIN phi > 0.01)"
IN_INPUT_ATSES = "ATSEs inside tuVI / TRVI input"


def _v2(cfg):
    """Layout v2: stacked model key right of c (no direct model labels in c and e, no bottom key row), less text in d
    and e, g's key beside its scatter. Off unless figures."1".layout_v2 is set."""
    return bool(cfg["figures"][FIG].get("layout_v2", False))


def _in_input(cfg):
    """The synthetic PSI change test with the shifted ATSEs inside tuVI / TRVI's junction input (inputs.tuvi_input),
    splicing latents, as model_key x dataset x delta with auroc / ci_lo / ci_hi (single fits, interval = 95 %
    mouse-bootstrap interval)."""
    inputs = cfg["inputs"]["tuvi_input"]
    table = pd.read_csv(os.path.join(inputs["dir"], inputs["table"]), sep="\t")
    if cfg["figures"][FIG].get("c_input_more") and inputs.get("table_more"):   # scQuint / LeafletFA on the same ATSEs
        table = pd.concat([table, pd.read_csv(os.path.join(inputs["dir"], inputs["table_more"]), sep="\t")],
                          ignore_index=True)
    table = table[table.embedding == "splicing"].copy()
    table["model_key"] = table.model.map(READOUT_NAME)
    return table.rename(columns={"auroc_tu_events": "auroc",
                                 "ci_lo_tu_events": "ci_lo",
                                 "ci_hi_tu_events": "ci_hi",
                                 "chance95_tu_events": "chance95"})


def _live(cfg, key, same_columns=True):
    """A readout table with LeafletFA replaced by its live-programs rows (restricted to the readout's columns unless
    same_columns=False, as the per-mouse source data of panel c keeps every column)."""
    table = read_table(fig1_input(cfg, key))
    table = table[table.model != "LeafletFA"]
    live = read_table(fig1_input(cfg, key + "_leafletfa_live"))
    return pd.concat([table, live[table.columns] if same_columns else live])


def _primary(table):
    """Splicing embedding of each model (scVI: its expression latent, a reference). tuVI and TRVI embed only cells of
    types with >= 100 TRAIN cells, so they are scored on those cells, every other model on all TEST cells."""
    table = table.copy()
    table["model_key"] = table.model.map(READOUT_NAME)
    restricted = table.model_key.isin(["tuvi", "trvi"])
    keep = (table.embedding.isin(["splicing", "expression"])
            & ((restricted & (table.cells == "crec_cells")) | (~restricted & (table.cells == "all"))))
    return table[keep]


def band(cfg, ax, lo, hi, which="chance"):
    """A shaded horizontal band (chance or region)."""
    ax.axhspan(lo, hi, color=color(cfg, "band"), alpha=cfg["band_alpha"][which], linewidth=0, zorder=0)


# Replicates. Panels c, d and e draw one point per model = the mean over its replicates, with a min-max range when it
# has >= 2. A model with one fit is a point without a range and no mark in the legend. Replicate rows come from the
# optional tables inputs.fig1.replicates.{planted,knn}: the columns of the readout tables plus `replicate`, holding
# every replicate of each model they list (the readout fit included). Models not listed there, or all models while the
# files do not exist, are their readout row (SpliceVI replicate 1, LeafletFA seed 0 live programs, single fits for the
# rest).
REP_VALUES = {"planted": ["auroc", "ci_lo", "ci_hi", "chance95", "chance_mean"],
              "knn": ["knn_real", "knn_contentonly", "knn_popavg", "drop_contentonly", "drop_popavg"]}


def _replicates(cfg, kind):
    """Replicate rows of `kind` ("planted" or "knn"), filtered like the readout. None while the file does not exist."""
    name = (cfg["inputs"]["fig1"].get("replicates") or {}).get(kind)
    path = fig1_input_path(cfg, name) if name else None
    if not path or not os.path.exists(path):
        return None
    rows = _primary(read_table(path))
    return rows if "replicate" in rows else rows.assign(replicate=np.arange(len(rows)))


def _replicate_rows(cfg, kind):
    """One row per fit: the replicate rows of every model in the replicate table, the readout row of every other."""
    record = (_1c_table(cfg) if kind == "planted" else _1d_table(cfg)).assign(replicate="record")
    replicates = _replicates(cfg, kind)
    if replicates is not None and len(replicates):
        listed = set(zip(replicates.dataset, replicates.model_key))
        unlisted = [(d, m) not in listed for d, m in zip(record.dataset, record.model_key)]
        record = pd.concat([record[unlisted], replicates])
    return record


def _summary(cfg, kind):
    """Per dataset x model (x delta): mean, min and max over replicates and n_rep (1 = single fit)."""
    record = _replicate_rows(cfg, kind)
    keys = ["dataset", "model", "model_key"] + (["delta"] if kind == "planted" else [])
    grouped = record.groupby(keys, sort=False)
    out = grouped[REP_VALUES[kind]].mean()
    for value in REP_VALUES[kind]:
        out[value + "_min"], out[value + "_max"] = grouped[value].min(), grouped[value].max()
    out["n_rep"] = grouped.size()
    return out.reset_index()


def _has_replicates(cfg):
    """Whether any replicate table exists."""
    return any(_replicates(cfg, kind) is not None for kind in REP_VALUES)


def _style1(cfg, key):
    """`method_style` with Figure 1's own labels (`figures."1".labels`, e.g. SpliceVI = its splicing latent here,
    where Figure 2 shows the joint latent under the same style key)."""
    style = method_style(cfg, key)
    style["label"] = cfg["figures"][FIG].get("labels", {}).get(key, style["label"])
    return style


def _short(label):
    """Two-line form of a long label for tight spots (line ends, point labels, UMAP titles)."""
    return label.replace(" splicing latent", "\nsplicing latent")


def _model_label(cfg, model_key, summary):
    """Legend label: the model name, with the number of replicates appended ("(n = 3)") when there are several. Single
    fits get no mark."""
    label = _style1(cfg, STYLE_KEY[model_key])["label"]
    n = summary[summary.model_key == model_key].n_rep
    if len(n) == 0 or n.max() <= 1:
        return label
    return f"{label} (n = {n.min()})" if n.min() == n.max() else f"{label} (n = {n.min()}-{n.max()})"


def _reference_style(cfg, style, label):
    """The scVI reference line's legend style: its color and dash at the reference line width."""
    return dict(color=style["color"],
                linestyle=style["linestyle"],
                lw=cfg["style"]["line"]["reference_pt"],
                label=label)


def _model_handles(cfg, summary, with_n=True, two_line=False):
    """One handle per model of the page (panels c, d, e), scVI as its reference line. with_n appends the replicate
    count."""
    handles = []
    for model_key in MODEL_ORDER:
        if model_key not in set(summary.model_key):
            continue
        style = _style1(cfg, STYLE_KEY[model_key])
        label = _model_label(cfg, model_key, summary) if with_n else style["label"]
        style = dict(style, label=_short(label) if two_line else label)
        if model_key == "scvi":
            style = _reference_style(cfg, style, "scVI\n(expression only)" if two_line else style["label"])
        handles.append(Line2D([], [], **style))
    return handles


def _yerr(cfg, rows, value):
    """Vertical bar for `value` of summary rows: min-max over replicates when n_rep >= 2. For single fits none, or the
    95 % mouse-bootstrap interval if figures."1".replicates.single_fit_interval is "ci95" (AUROC only)."""
    many = rows.n_rep.values > 1
    lo = np.where(many, rows[value] - rows[value + "_min"], 0.0)
    hi = np.where(many, rows[value + "_max"] - rows[value], 0.0)
    if cfg["figures"]["1"].get("replicates", {}).get("single_fit_interval") == "ci95" and value == "auroc":
        lo = np.where(many, lo, rows[value] - rows["ci_lo"])
        hi = np.where(many, hi, rows["ci_hi"] - rows[value])
    return np.vstack([lo, hi])


def _end_labels(ax, ends, fontsize, min_gap):
    """Direct labels at the right end of the lines (outside the axes), nudged apart vertically by at least min_gap
    (data units) per line of text. A short leader joins a nudged label to its line end."""
    ends = sorted(ends)
    ys = [y for y, _, _ in ends]
    gap = [min_gap * (ends[k][1].count("\n") + ends[k - 1][1].count("\n") + 2) / 2
           for k in range(len(ends))]   # gap[k]: between k - 1 and k

    # Push up from the bottom, then shift down if the top label left the axes
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + gap[k])
    top = ax.get_ylim()[1]
    if ys and ys[-1] > top:
        shift = ys[-1] - top
        ys = [y - shift for y in ys]
        for k in range(len(ys) - 2, -1, -1):
            ys[k] = min(ys[k], ys[k + 1] - gap[k + 1])

    # The labels, with a leader ending at the label's left edge when nudged
    transform = ax.get_yaxis_transform()
    for (y0, label, label_color), y in zip(ends, ys):
        leader = None
        if abs(y - y0) > 1e-9:
            leader = dict(arrowstyle="-", color=label_color, lw=0.4, shrinkA=0, shrinkB=0, relpos=(0, 0.5))
        ax.annotate(label,
                    xy=(1.0, y0),
                    xycoords=transform,
                    xytext=(1.06, y),
                    textcoords=transform,
                    fontsize=fontsize,
                    color=label_color,
                    ha="left",
                    va="center",
                    annotation_clip=False,
                    arrowprops=leader)


# Axis labels of c and e in plain words ("found", not "detected", which panel b uses for reads on an ATSE)
AXIS_LABELS = {"shift": "Shift in junction usage (δ)", "auroc": "Shifted cells found (AUROC)"}


def _test_tag(cfg, ax, text, dx_mm=0.0):
    """Bold tag naming the test a panel shows ("Test 1", "Test 2"), above the left facet, dx_mm left of its left
    edge."""
    ax.annotate(text,
                xy=(0.0, 1.02),
                xycoords="axes fraction",
                xytext=(-dx_mm * 72 / 25.4, 0),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=cfg["style"]["font"]["size_pt"],
                fontweight="bold",
                color=resolve_color(cfg, "ink"),
                annotation_clip=False)


# ----------------------------------------------------------------------------------------------------------------------
# Panel c: the synthetic PSI change test
# ----------------------------------------------------------------------------------------------------------------------

def _1c_table(cfg):
    """Panel c's rows: the synthetic PSI change test, LeafletFA as its live programs."""
    return _primary(_live(cfg, "planted", same_columns=False))


def _1c_in_input_curve(ax, in_input, dataset, model_key, i, style):
    """Panel c: one model's AUROC on the ATSEs inside tuVI / TRVI's input (same color, open marker, dashed, 95 %
    interval). Returns its AUROC at the largest delta."""
    rows = in_input[(in_input.dataset == dataset) & (in_input.model_key == model_key)].sort_values("delta")
    x = rows.delta.values + (i - 3) * 0.0025 + (0.0015 if model_key in ("devp", "leafletfa", "scquint") else 0.0)
    ax.errorbar(x,
                rows.auroc,
                yerr=np.vstack([rows.auroc - rows.ci_lo, rows.ci_hi - rows.auroc]),
                elinewidth=0.8,
                capsize=0,
                zorder=3,
                **dict(style, linestyle=IN_INPUT_LS, markerfacecolor="white"))
    return float(rows.auroc.iloc[-1])


def _1c_facet(cfg, ax, rows, dataset, deltas, in_input, ends):
    """Panel c, one atlas: chance band, each model's AUROC against delta and scVI as a reference line. For the right
    facet `ends` collects (AUROC at the largest delta, label, color) for the direct labels, else it is None."""
    options = cfg["figures"][FIG]
    small, gray = cfg["style"]["font"]["small_pt"], color(cfg, "scvi")
    c_tuvi = options.get("c_tuvi", "hide")   # tuVI / TRVI in c: hide | input (in-input test, open markers, dashed)
    splicevi_in_input = options.get("c_splicevi_input", False)

    # Chance band
    chance = rows[rows.delta == DELTA_CHANCE].chance95_max.max()
    band(cfg, ax, 0.5, chance)
    ax.text(deltas[-1] + 0.012, chance + 0.002, "chance", fontsize=small, color=gray, va="bottom")

    for i, model_key in enumerate(MODEL_ORDER):
        model_rows = rows[rows.model_key == model_key].sort_values("delta")
        if len(model_rows) == 0 or (model_key in IN_INPUT and c_tuvi != "input"):
            continue
        style = _style1(cfg, STYLE_KEY[model_key])

        # The test on the ATSEs inside tuVI / TRVI's input (tuVI and TRVI are drawn only from it)
        more = options.get("c_input_more") and model_key in ("leafletfa", "scquint")
        if model_key in IN_INPUT or (model_key == "devp" and splicevi_in_input) or more:
            end = _1c_in_input_curve(ax, in_input, dataset, model_key, i, style)
            if model_key in IN_INPUT:
                if ends is not None:
                    ends.append((end, _short(style["label"]), style["color"]))
                continue

        # scVI: a reference line (its interval and replicates are in the source data)
        if model_key == "scvi":
            ax.plot(deltas, [model_rows.auroc.mean()] * len(deltas), color=style["color"],
                    linestyle=style["linestyle"], lw=cfg["style"]["line"]["reference_pt"])
            if not _v2(cfg):   # v2: scVI is in the stacked key
                ax.text(deltas[-1] + 0.012, model_rows.auroc.mean() - 0.014, "scVI", fontsize=small, color=gray,
                        va="top")
            continue

        # The model on the record ATSEs, slightly dodged so ranges do not overlap, SpliceVI on top
        ax.errorbar(model_rows.delta.values + (i - 3) * 0.0025,
                    model_rows.auroc,
                    yerr=_yerr(cfg, model_rows, "auroc"),
                    elinewidth=0.8,
                    capsize=0,
                    zorder=4 if model_key == "devp" else 3,
                    **style)
        if ends is not None:
            ends.append((float(model_rows.auroc.iloc[-1]), _short(style["label"]), style["color"]))

    ax.set_xticks(deltas, [f"{d:g}" for d in deltas])
    ax.set_xlim(deltas[0] - 0.02, deltas[-1] + 0.04)
    ax.set_xlabel(AXIS_LABELS["shift"])


def panel_1c(cfg, fig):
    """Synthetic PSI change test: AUROC (shifted vs other cells, mouse-grouped 4-fold logistic regression on each
    model's splicing embedding) against the shift delta. Point = mean over the model's replicates, bar = min-max over
    them (single fits: no bar, their 95 % mouse-bootstrap interval is in the source data). Band = chance (95th
    percentile of 100 within-group label permutations at delta 0.1), dashed line = scVI (expression). Input:
    inputs.fig1.planted (+ _leafletfa_live, + replicates.planted when it exists)."""
    options = cfg["figures"][FIG]
    summary = _summary(cfg, "planted")
    deltas = sorted(summary.delta.unique())
    small, gray = cfg["style"]["font"]["small_pt"], color(cfg, "scvi")
    v2 = _v2(cfg)
    c_tuvi = options.get("c_tuvi", "hide")
    needs_in_input = c_tuvi == "input" or options.get("c_splicevi_input", False) or options.get("c_input_more")
    in_input = _in_input(cfg) if needs_in_input else None

    # Facets (right margin: the stacked model key in v2, else the direct model labels)
    axes, _ = facets(cfg, fig, right_mm=24.0 if v2 else 17.5, names=MAIN_LABEL)
    ends = []
    for ax, dataset in zip(axes, DSETS):
        _1c_facet(cfg, ax, summary[summary.dataset == dataset], dataset, deltas, in_input,
                  ends if ax is axes[-1] else None)
    axes[0].set_ylim(0.44, 1.02)

    # One line of small text in data units, from the facet's printed height (labels must not touch)
    right = axes[-1]
    getattr(fig, "page", fig).canvas.draw()
    height_pt = right.get_window_extent().height / getattr(fig, "page", fig).canvas.figure.dpi * 72

    # v2: one model per line right of the AB facet, then the in-input coding. Else direct labels at the line ends
    if v2:
        handles = _model_handles(cfg, summary, with_n=False, two_line=True)
        if c_tuvi == "input":
            handles.append(Line2D([], [], color=gray, linestyle=IN_INPUT_LS, marker="o", markerfacecolor="white",
                                  label="ATSEs inside\ntuVI / TRVI input"))
        right.legend(handles=handles,
                     loc="upper left",
                     bbox_to_anchor=(1.03, 1.04),
                     fontsize=small,
                     handlelength=2.4,
                     handletextpad=0.4,
                     labelspacing=0.28,
                     borderaxespad=0,
                     frameon=False)
    else:
        y_range = right.get_ylim()[1] - right.get_ylim()[0]
        _end_labels(right, ends, small, min_gap=1.25 * small * y_range / height_pt)

    axes[0].set_ylabel(AXIS_LABELS["auroc"])
    _test_tag(cfg, axes[0], "Test 1")


def _1c_source(cfg):
    """Source data of panel c: the plotted rows, the per-mouse rows, the in-input test and the replicate summary."""
    columns = ["dataset", "model", "model_key", "embedding", "cells", "delta", "auroc", "ci_lo", "ci_hi", "chance95"]
    out = _1c_table(cfg)[columns + ["chance_mean"]].copy()
    out["ci_method"] = CI_METHOD
    out["leafletfa_embedding"] = LEAFLETFA_EMBEDDING
    tables = {"Fig1c_planted_signal": out,
              "Fig1c_planted_signal_per_mouse": _primary(_live(cfg, "planted_per_mouse", same_columns=False))}

    # tuVI / TRVI as drawn in c: the in-input test (open markers, dashed)
    if cfg["figures"][FIG].get("c_tuvi", "hide") == "input":
        in_input = _in_input(cfg)
        keep = ["tuvi", "trvi"] + (["devp"] if cfg["figures"][FIG].get("c_splicevi_input", False) else [])
        in_input = in_input[in_input.model_key.isin(keep)][columns].copy()
        in_input["atse_set"] = IN_INPUT_ATSES
        in_input["ci_method"] = CI_METHOD
        tables["Fig1c_planted_signal_in_input"] = in_input

    # Mean / min / max / n_rep per model as plotted (only once replicate tables exist)
    if _has_replicates(cfg):
        tables["Fig1c_planted_signal_replicate_summary"] = _summary(cfg, "planted")
    return tables


def panel_1key(cfg, fig):
    """The one model key of the page, for panels c, d and e, with the number of replicates per model when there are
    several."""
    ax = axes_in(fig, (0, 0, 0, 0))
    ax.set_axis_off()
    summary = _summary(cfg, "planted")
    handles = []
    for model_key in MODEL_ORDER:
        if model_key not in set(summary.model_key):
            continue
        style = dict(_style1(cfg, STYLE_KEY[model_key]), label=_model_label(cfg, model_key, summary))
        if model_key == "scvi":
            style = _reference_style(cfg, style, style["label"])
        handles.append(Line2D([], [], **style))

    # One line under the whole figure, long handles so dashed styles show as dashed
    ax.legend(handles=handles, loc="center", ncol=len(handles), columnspacing=1.2, handlelength=2.6)


# ----------------------------------------------------------------------------------------------------------------------
# Panel b: the presence-versus-content cartoon
# ----------------------------------------------------------------------------------------------------------------------

def _width_mm(text, size_pt, bold=False):
    """Printed width of text at size_pt, in mm."""
    path = TextPath((0, 0), text, size=size_pt, prop=FontProperties(weight="bold" if bold else "normal"))
    return path.get_extents().width * 25.4 / 72


def _wrap_mm(text, size_pt, width_mm):
    """Greedy word wrap of text at size_pt to lines no wider than width_mm."""
    lines, current = [], ""
    for word in text.split():
        candidate = (current + " " + word).strip()
        if current and _width_mm(candidate, size_pt) > width_mm:
            lines.append(current)
            candidate = word
        current = candidate
    return "\n".join(lines + [current])


def _cartoon_usage(cfg):
    """Per block, per cell: (junction-1 reads, total reads, psi) or None (not detected). Reads are None in the
    exact-average block. Population psi = read-weighted over block 1, block 2 redraws junction-1 reads
    Binomial(total, population psi)."""
    cartoon = cfg["presence_cartoon"]
    real = [None if c is None else (int(c[0]), int(c[1]), c[0] / c[1])
            for group in cartoon["reads_real"] for c in group]
    observed = [c for c in real if c is not None]
    average = sum(c[0] for c in observed) / sum(c[1] for c in observed)

    # Block 2: junction-1 reads redrawn at the population psi, same totals
    rng = np.random.default_rng(cartoon["redraw_seed"])
    redrawn = []
    for c in real:
        if c is None:
            redrawn.append(None)
            continue
        k = int(rng.binomial(c[1], average))
        redrawn.append((k, c[1], k / c[1]))

    exact = [None if c is None else (None, None, average) for c in real]
    return {"real": real, "contentonly": redrawn, "popavg": exact}, average


def _1b_geometry(width, height, n_per):
    """Panel b's layout in mm: block positions and sizes, header and title heights, row heights."""
    x0, block_gap = 16.0, 2.0                              # left edge of block 1 (row-group labels to its left)
    block_width = (width - x0 - 1.0 - 2 * block_gap) / 3   # bar + label to its right
    y_title = height - 19.0
    y_top = y_title - 1.6
    row_height = (y_top - 0.5) / (2 * n_per + 0.4)
    return SimpleNamespace(x0=x0,
                           block_gap=block_gap,
                           block_width=block_width,
                           bar_width=0.46 * block_width,
                           y_header=height - 0.8,
                           y_title=y_title,
                           y_top=y_top,
                           row_height=row_height,
                           bar_height=0.5 * row_height,
                           group_gap=0.4 * row_height,
                           n_per=n_per)


def _row_top(geo, r):
    """Top of row r of panel b's blocks (a gap between the two cell types)."""
    return geo.y_top - r * geo.row_height - (geo.group_gap if r >= geo.n_per else 0)


def _1b_atse_drawing(cfg, ax, geo, height, colors):
    """Panel b, header left: one ATSE drawn as three exons, junction 1 (exon 1 to 2) and junction 2 (exon 1 to 3) as
    arcs in their colors, with a key to the right."""
    cartoon, small = cfg["presence_cartoon"], cfg["style"]["font"]["small_pt"]
    ax.text(geo.x0, geo.y_header, cartoon["event_label"], ha="left", va="top", fontsize=small, color=colors.ink)

    # Exons and introns
    exon_y, exon_h, exon_w = height - 12.0, 2.0, 5.0
    exon_x = [geo.x0, geo.x0 + 13.0, geo.x0 + 26.0]
    ax.plot([exon_x[0] + exon_w, exon_x[2]], [exon_y + exon_h / 2] * 2, color=colors.outline, lw=0.6, zorder=1)
    for x in exon_x:
        ax.add_patch(Rectangle((x, exon_y), exon_w, exon_h, facecolor="white", edgecolor=colors.gray, lw=0.5, zorder=2))

    # The two junctions as arcs
    theta = np.linspace(0, np.pi, 60)
    top = exon_y + exon_h
    arcs = (((exon_x[0] + exon_w, exon_x[1]), 3.0, colors.junctions[0]),
            ((exon_x[0] + exon_w, exon_x[2]), 5.8, colors.junctions[1]))
    for (x0, x1), arc_height, arc_color in arcs:
        ax.plot((x0 + x1) / 2 - (x1 - x0) / 2 * np.cos(theta), top + arc_height * np.sin(theta), color=arc_color,
                lw=1.4, solid_capstyle="butt", zorder=3)

    # Key right of the drawing, in the order of the arcs (2 above 1)
    for j, (junction_color, label) in enumerate(zip(colors.junctions, cartoon["junction_labels"])):
        y = top + (1.6 if j == 0 else 4.6)
        ax.plot([exon_x[2] + exon_w + 1.5, exon_x[2] + exon_w + 4.0], [y, y], color=junction_color, lw=1.4,
                solid_capstyle="butt")
        ax.text(exon_x[2] + exon_w + 4.8, y, label, ha="left", va="center", fontsize=small, color=colors.ink)


def _1b_test_lines(cfg, ax, geo, width, height, colors):
    """Panel b, header: Test 1 right of the drawing (name, then its line wrapped to the space), Test 2 on one line over
    the three blocks it shows."""
    size, small = cfg["style"]["font"]["size_pt"], cfg["style"]["font"]["small_pt"]
    (name1, line1), (name2, line2) = cfg["presence_cartoon"]["tests"]

    x = geo.x0 + 50.0
    ax.text(x, geo.y_header, name1, ha="left", va="top", fontsize=size, color=colors.ink, fontweight="bold")
    ax.text(x, geo.y_header - 3.0, _wrap_mm(line1, small, width - x - 0.5), ha="left", va="top", fontsize=small,
            color=colors.ink, linespacing=1.1)

    y = height - 13.6
    ax.text(geo.x0, y, name2, ha="left", va="top", fontsize=size, color=colors.ink, fontweight="bold")
    ax.text(geo.x0 + _width_mm(name2, size, bold=True) + 1.5, y - 0.3, line2, ha="left", va="top", fontsize=small,
            color=colors.ink)


def _1b_blocks(cfg, ax, geo, usage, colors):
    """Panel b: the three blocks (real, resampled, average), one bar of junction shares per cell with its reads and psi
    to the right."""
    size, small = cfg["style"]["font"]["size_pt"], cfg["style"]["font"]["small_pt"]
    titles = [("real", "Real"), ("contentonly", "Resampled"), ("popavg", "Average")]
    for block_index, (block, title) in enumerate(titles):
        bx = geo.x0 + block_index * (geo.block_width + geo.block_gap)

        # Block title, the two nulls underlined
        ax.text(bx, geo.y_title, title, ha="left", va="bottom", fontsize=size, color=colors.ink)
        if block != "real":
            ax.plot([bx, bx + geo.block_width - 1.0], [geo.y_title - 0.5, geo.y_title - 0.5], color=colors.rule,
                    linewidth=0.75, solid_capstyle="butt")

        # One bar per cell: outlined if not detected, else split into the two junctions' shares
        for r, cell in enumerate(usage[block]):
            y0 = _row_top(geo, r) - geo.bar_height
            label_x, label_y = bx + geo.bar_width + 1.0, y0 + geo.bar_height / 2
            if cell is None:
                ax.add_patch(Rectangle((bx, y0), geo.bar_width, geo.bar_height, facecolor="none",
                                       edgecolor=colors.outline, linewidth=0.6))
                ax.text(label_x, label_y, "not detected", ha="left", va="center", fontsize=small, color=colors.gray)
                continue
            k, n, psi = cell
            ax.add_patch(Rectangle((bx, y0), geo.bar_width * psi, geo.bar_height, facecolor=colors.junctions[0],
                                   edgecolor="white", linewidth=0.3))
            ax.add_patch(Rectangle((bx + geo.bar_width * psi, y0), geo.bar_width * (1 - psi), geo.bar_height,
                                   facecolor=colors.junctions[1], edgecolor="white", linewidth=0.3))
            label = f"ψ {psi:.2f}" if k is None else f"{k}/{n} · ψ {psi:.2f}"
            ax.text(label_x, label_y, label, ha="left", va="center", fontsize=small, color=colors.ink)


def panel_1b(cfg, fig):
    """Presence versus content, as a compact cartoon at realistic sparsity: one ATSE with two junctions, two cell types
    (two detecting cells and one not-detecting cell each), 1-5 reads per detecting cell. Real, Resampled (same
    detecting cells and read totals, junction reads redrawn from the population psi) and Average (every detecting cell
    at the population psi). Thin bars = junction shares, reads and psi to the right of each bar. Style and values:
    `presence_cartoon:`."""
    cartoon = cfg["presence_cartoon"]
    colors = SimpleNamespace(junctions=[resolve_color(cfg, c) for c in cartoon["junction_colors"]],
                             outline=resolve_color(cfg, cartoon["outline"]),
                             rule=resolve_color(cfg, cartoon["null_rule"]),
                             ink=resolve_color(cfg, cartoon["text"]),
                             gray=resolve_color(cfg, "gray"))
    usage, _ = _cartoon_usage(cfg)

    # Axes in mm
    width, height = container_mm(fig)
    ax = axes_in(fig, (0, 0, 0, 0))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    geo = _1b_geometry(width, height, len(cartoon["reads_real"][0]))

    _1b_atse_drawing(cfg, ax, geo, height, colors)
    _1b_test_lines(cfg, ax, geo, width, height, colors)
    _1b_blocks(cfg, ax, geo, usage, colors)

    # Cell-type labels left of each group of rows
    for g, name in enumerate(cartoon["cell_types"]):
        r0 = g * geo.n_per
        y = (_row_top(geo, r0) + _row_top(geo, r0 + geo.n_per - 1) - geo.bar_height) / 2
        ax.text(geo.x0 - 1.2, y, name, ha="right", va="center", fontsize=cfg["style"]["font"]["small_pt"],
                color=colors.ink)


def _1b_source(cfg):
    """Source data of panel b: one row per block and cell."""
    cartoon = cfg["presence_cartoon"]
    usage, average = _cartoon_usage(cfg)
    n_per = len(cartoon["reads_real"][0])
    rows = [dict(block=block,
                 cell_type=cartoon["cell_types"][r // n_per],
                 cell=r % n_per + 1,
                 detected=cell is not None,
                 junction1_reads=None if cell is None else cell[0],
                 total_reads=None if cell is None else cell[1],
                 psi=None if cell is None else cell[2],
                 population_psi=average,
                 redraw_seed=cartoon["redraw_seed"])
            for block, cells in usage.items() for r, cell in enumerate(cells)]
    return {"Fig1b_presence_content_cartoon": pd.DataFrame(rows)}


# ----------------------------------------------------------------------------------------------------------------------
# Panel d: the kNN presence-versus-content test
# ----------------------------------------------------------------------------------------------------------------------

D_LABEL = "Cell-type accuracy lost\nwhen PSI is resampled"   # what the drop column is
D_NOTE = "larger drop → depends on junction usage"


def _1d_table(cfg):
    """Panel d's rows: the kNN test, LeafletFA as its live programs."""
    return _primary(_live(cfg, "knn"))


def encoding_handles(cfg, open_label="ratios redrawn"):
    """Legend for the kNN encoding shared by panel 1d and figS_leafletfa_programs b: filled = real, open = resampled
    (open_label), bar = exact average."""
    ink = resolve_color(cfg, "ink")
    return [Line2D([], [], marker="o", color=ink, linestyle="none", label="real"),
            Line2D([], [], marker="o", color=ink, markerfacecolor="white", linestyle="none", label=open_label),
            Line2D([], [], marker="|", color=ink, markersize=5, linestyle="none", label="exact average")]


def knn_rows(cfg, ax, rows):
    """One row per (label, method style, table row): range bar, real (filled), ratios redrawn (open), exact average
    (bar). If the row has n_rep >= 2 (a replicate summary), each mark also gets a thin min-max whisker. Shared with
    figS_leafletfa_programs b."""
    for i, (_, style, row) in enumerate(rows):
        y, row_color, marker = len(rows) - 1 - i, style["color"], style["marker"] or "o"
        values = (row.knn_contentonly, row.knn_popavg, row.knn_real)

        # Range bar, then replicate whiskers
        ax.plot([min(values), max(values)], [y, y], color=color(cfg, "connector"), linewidth=2.2, zorder=1,
                solid_capstyle="butt")
        if getattr(row, "n_rep", 1) > 1:
            for value in ("knn_real", "knn_contentonly", "knn_popavg"):
                ax.plot([row[value + "_min"], row[value + "_max"]], [y, y], color=row_color, linewidth=0.7, zorder=2,
                        solid_capstyle="butt")

        # Real (filled), resampled (open), exact average (bar)
        ax.plot(row.knn_real, y, marker=marker, color=row_color, markerfacecolor=row_color, markersize=3.8,
                linestyle="none", zorder=3)
        ax.plot(row.knn_contentonly, y, marker=marker, color=row_color, markerfacecolor="white", markeredgewidth=0.8,
                markersize=3.8, linestyle="none", zorder=3)
        ax.plot(row.knn_popavg, y, marker="|", color=row_color, markersize=5, markeredgewidth=1.0, linestyle="none",
                zorder=3)

    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlabel("Cell-type kNN accuracy")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _1d_scvi_same_cells(cfg, ax, rows, keys, scvi_same_cells, scvi_all):
    """Panel d: a short dashed tick on the tuVI and TRVI rows = scVI on the same cells, labeled on the first of them,
    left of the tick, the row's markers and the dashed all-cells scVI line."""
    small, gray = cfg["style"]["font"]["small_pt"], color(cfg, "scvi")
    first = True
    for i, key in enumerate(keys):
        if key not in ("tuvi", "trvi") or not len(scvi_same_cells):
            continue
        y, x = len(rows) - 1 - i, scvi_same_cells.knn_real.iloc[0]
        ax.plot([x, x], [y - 0.32, y + 0.32], color=gray, linestyle=(0, (2, 1.5)), lw=0.8, zorder=2)
        if first:
            row = rows[i][2]
            x_label = min([x, float(row.knn_real), float(row.knn_contentonly)]
                          + ([float(scvi_all.iloc[0])] if len(scvi_all) else []))
            ax.annotate("scVI,\nsame cells", xy=(x_label, y), xytext=(-4.0, 0), textcoords="offset points",
                        fontsize=small, color=gray, va="center", ha="right", linespacing=0.9)
            first = False


def _1d_facet(cfg, ax, summary, readout, dataset, keys, is_last):
    """Panel d, one atlas: the kNN rows, the drop column, the scVI marks and the axis limits."""
    small, gray, ink = cfg["style"]["font"]["small_pt"], color(cfg, "scvi"), resolve_color(cfg, "ink")
    v2 = _v2(cfg)
    here = summary[summary.dataset == dataset]
    rows = [(_style1(cfg, STYLE_KEY[k])["label"], _style1(cfg, STYLE_KEY[k]), here[here.model_key == k].iloc[0])
            for k in keys]
    knn_rows(cfg, ax, rows)

    # Label the top row's (SpliceVI's) exact-average tick, at the far left (v2: the key says "exact average")
    top = rows[0][2]
    if not v2:
        ax.annotate("exact\navg.",
                    xy=(top.knn_popavg, len(rows) - 1 + 0.12),
                    xytext=(top.knn_popavg, len(rows) - 1 + 0.42),
                    ha="left",
                    va="bottom",
                    fontsize=small,
                    color=gray,
                    linespacing=0.9,
                    arrowprops=dict(arrowstyle="-", color=gray, lw=0.5, shrinkA=0, shrinkB=0))

    # The drop column right of the facet, and in the right facet what it is (v2: in the caption)
    for i, (_, _, row) in enumerate(rows):
        ax.text(1.06, len(rows) - 1 - i, f"{round(row.drop_contentonly, 2) + 0.0:.2f}".replace("-", "−"),
                transform=ax.get_yaxis_transform(), fontsize=small, color=ink, va="center", ha="left")
    ax.text(1.06, len(rows) - 0.45, "drop", transform=ax.get_yaxis_transform(), fontsize=small, color=gray,
            va="bottom", ha="left")
    if is_last and not v2:
        ax.annotate(D_LABEL, xy=(1.0, 0.5), xycoords="axes fraction", xytext=(10.6 * 72 / 25.4, 0),
                    textcoords="offset points", rotation=270, ha="center", va="center", fontsize=small, color=ink,
                    linespacing=1.0, annotation_clip=False)

    # scVI on the cells tuVI and TRVI embed (off with figures."1".d_scvi_same_cells: false)
    scvi_same_cells = readout[(readout.dataset == dataset)
                              & (readout.model == "scVI (expression)")
                              & (readout.cells == "crec_cells")]
    if not cfg["figures"][FIG].get("d_scvi_same_cells", True):
        scvi_same_cells = scvi_same_cells.iloc[:0]
    _1d_scvi_same_cells(cfg, ax, rows, keys, scvi_same_cells, here[here.model_key == "scvi"].knn_real)

    # scVI on all TEST cells: a dashed line, labeled clear of the last row's drop value
    scvi = here[here.model_key == "scvi"]
    if len(scvi):
        ax.axvline(scvi.knn_real.iloc[0], color=gray, linestyle=method_style(cfg, "scvi")["linestyle"],
                   lw=cfg["style"]["line"]["reference_pt"])
        ax.text(scvi.knn_real.iloc[0], -0.82, " scVI", fontsize=small, color=gray, va="bottom")

    # Narrow facets: three x ticks at most
    ax.set_ylim(-0.87, len(rows) + 0.25)
    ax.set_xticks([tick for tick in (0.2, 0.5, 0.8) if ax.get_xlim()[0] <= tick <= ax.get_xlim()[1]])


def panel_1d(cfg, fig):
    """What each embedding reads: cell-type kNN accuracy (k 15, mouse-grouped 4-fold, label = tissue | broad cell type)
    on the real TEST input (filled), with ratios redrawn from population PSI (open) and with every observed ratio at its
    population PSI (bar), detection and read totals kept in both nulls. Point = mean of 4 folds, averaged over the
    model's replicates (thin whiskers = min-max over replicates, none for single fits). Right column = mean drop (real -
    ratios redrawn). Dashed line = scVI on expression, all TEST cells. tuVI and TRVI are scored on the cells of types
    they were trained on, optionally marked with scVI on those same cells (figures."1".d_scvi_same_cells). Input:
    inputs.fig1.knn (+ _leafletfa_live, + replicates.knn when it exists)."""
    summary, readout = _summary(cfg, "knn"), _live(cfg, "knn")
    small, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    keys = [k for k in MODEL_ORDER if k != "scvi" and k in set(summary.model_key)]
    v2 = _v2(cfg)

    # Facets (right margin: the drop label, none in v2)
    axes, legend = facets(cfg, fig, left_mm=33.0, legend_mm=5.0, right_mm=8.0 if v2 else 14.0, gap_mm=9.0,
                          names=MAIN_LABEL)
    for ax, dataset in zip(axes, DSETS):
        _1d_facet(cfg, ax, summary, readout, dataset, keys, ax is axes[-1])

    # Encoding key, and what a larger drop means (v2: in the caption)
    legend.legend(handles=encoding_handles(cfg, "PSI resampled"), loc="center left", ncol=3, borderaxespad=0.2)
    if not v2:
        legend.text(1.0, 0.5, D_NOTE, transform=legend.transAxes, ha="right", va="center", fontsize=small, color=ink)
    _test_tag(cfg, axes[0], "Test 2", dx_mm=27.0)


def _1d_source(cfg):
    """Source data of panel d: the plotted rows, the per-fold rows and the replicate summary."""
    columns = ["dataset", "model", "model_key", "embedding", "cells", "n", "knn_real", "knn_contentonly", "knn_popavg",
               "drop_contentonly", "drop_popavg"]
    out = _1d_table(cfg)[columns].copy()
    out["leafletfa_embedding"] = LEAFLETFA_EMBEDDING
    tables = {"Fig1d_knn_presence_content": out,
              "Fig1d_knn_presence_content_per_fold": _primary(_live(cfg, "knn_folds"))}
    if _has_replicates(cfg):
        tables["Fig1d_knn_presence_content_replicate_summary"] = _summary(cfg, "knn")
    return tables


# ----------------------------------------------------------------------------------------------------------------------
# Panel e: the two tests together
# ----------------------------------------------------------------------------------------------------------------------

E_NOTE = "shift δ = 0.1 (10% of an ATSE's usage moved)"
E_LABELED = {"devp", "leafletfa"}   # points labeled directly
# Pre-registered: a model reads splicing if its kNN drop >= 0.10 and its AUROC interval lies above chance
DROP_THRESHOLD = 0.10
TUVI_READOUT_NAME = {"tuvi": "Crecerelle tuVI", "trvi": "Crecerelle TRVI"}


def _1e_table(cfg):
    """Panel e's readout rows: the kNN rows joined to the delta-0.1 AUROC rows (scVI left out), and the AUROC rows."""
    knn, planted = _1d_table(cfg), _1c_table(cfg)
    planted = planted[planted.delta == DELTA_CHANCE]
    joined = knn.merge(planted[["dataset", "model_key", "auroc", "ci_lo", "ci_hi", "chance95"]],
                       on=["dataset", "model_key"])
    return joined[joined.model_key != "scvi"], planted


def _1e_summary(cfg):
    """Panel e as plotted: mean / min / max of the kNN drop and of the delta-0.1 AUROC per model and dataset."""
    knn = _summary(cfg, "knn")
    planted = _summary(cfg, "planted")
    planted = planted[planted.delta == DELTA_CHANCE].drop(columns=["model", "delta"])
    joined = knn.merge(planted, on=["dataset", "model_key"], suffixes=("_knn", "_planted"))
    return joined[joined.model_key != "scvi"], planted


def _1e_in_input_point(cfg, point, dataset, model_key):
    """Panel e: a tuVI or TRVI point moved to its AUROC on the ATSEs inside its input (shift 0.1, splicing latent)."""
    inputs = cfg["inputs"]["tuvi_input"]
    table = pd.read_csv(os.path.join(inputs["dir"], inputs["table"]), sep="\t")
    row = table[(table.dataset == dataset)
                & (table.model == TUVI_READOUT_NAME[model_key])
                & (table.embedding == "splicing")
                & (table.delta == 0.1)].iloc[0]
    return point.assign(auroc=float(row.auroc_tu_events),
                        auroc_min=float(row.auroc_tu_events),
                        auroc_max=float(row.auroc_tu_events),
                        ci_lo=float(row.ci_lo_tu_events),
                        ci_hi=float(row.ci_hi_tu_events))


def _1e_point(cfg, ax, point, model_key, open_marker):
    """Panel e: one model's point with its replicate ranges, labeled directly for E_LABELED outside v2."""
    small = cfg["style"]["font"]["small_pt"]
    many_knn, many_planted = point.n_rep_knn.values > 1, point.n_rep_planted.values > 1
    xerr = np.vstack([np.where(many_knn, point.drop_contentonly - point.drop_contentonly_min, 0.0),
                      np.where(many_knn, point.drop_contentonly_max - point.drop_contentonly, 0.0)])
    yerr = _yerr(cfg, point.rename(columns={"n_rep_planted": "n_rep"}), "auroc")
    style = dict(_style1(cfg, STYLE_KEY[model_key]), linestyle="none")
    if open_marker:
        style["markerfacecolor"] = "white"
    ax.errorbar(point.drop_contentonly,
                point.auroc,
                xerr=xerr if many_knn.any() else None,
                yerr=yerr if (many_planted.any() or yerr.any()) else None,
                elinewidth=0.8,
                capsize=0,
                zorder=3,
                **style)

    # Direct label next to the point (left of it near the right edge, LeafletFA below-right of its error bars)
    if model_key in E_LABELED and not _v2(cfg):
        x, y = float(point.drop_contentonly.iloc[0]), float(point.auroc.iloc[0])
        right = x > 0.33
        below = model_key == "leafletfa"
        ax.annotate(_short(style["label"]),
                    xy=(x, y),
                    xytext=((-4 if right else 4), -4 if below else 0),
                    textcoords="offset points",
                    fontsize=small,
                    color=style["color"],
                    ha="right" if right else "left",
                    va="top" if below else "center")


def _1e_facet(cfg, ax, points, chance, dataset):
    """Panel e, one atlas: threshold lines, one point per model and the shaded region of models that encode junction
    usage."""
    small, gray = cfg["style"]["font"]["small_pt"], color(cfg, "scvi")
    e_tuvi = cfg["figures"][FIG].get("e_tuvi", "record")   # tuVI / TRVI: record | input (open marker) | hide

    # Threshold lines
    ax.axvline(DROP_THRESHOLD, color=color(cfg, "connector"), linewidth=0.8, zorder=0)
    ax.axhline(chance, color=color(cfg, "connector"), linewidth=0.8, zorder=0)

    # One point per model
    for model_key in MODEL_ORDER:
        point = points[points.model_key == model_key]
        if len(point) == 0 or (model_key in IN_INPUT and e_tuvi == "hide"):
            continue
        open_marker = model_key in IN_INPUT and e_tuvi == "input"
        if open_marker:
            point = _1e_in_input_point(cfg, point, dataset, model_key)
        _1e_point(cfg, ax, point, model_key, open_marker)

    # The region of models that encode junction usage
    ax.fill_between([DROP_THRESHOLD, 0.5], chance, 1.03, color=color(cfg, "band"), alpha=cfg["band_alpha"]["region"],
                    linewidth=0, zorder=-1)
    ax.text(0.49, chance + 0.012, "encodes junction usage", ha="right", va="bottom", fontsize=small, color=gray)
    ax.set_xlim(-0.05, 0.5)
    ax.set_xlabel("kNN drop, real − PSI resampled")


def panel_1e(cfg, fig):
    """The two pre-registered tests together: x = kNN drop (real - ratios redrawn, panel d), y = AUROC at delta 0.1
    (panel c). Point = mean over the model's replicates, bars = min-max over them (single fits: point only). Lines =
    the thresholds (drop 0.10, chance). A model reads splicing if it lies in the shaded top-right region (the verdict
    per fit is in the source data). scVI (expression only) is a reference in c and d, not a point here. Inputs: as c
    and d."""
    points, planted = _1e_summary(cfg)

    # Facets, with a strip at the bottom (level with d's key) spelling out the shift
    axes, legend = facets(cfg, fig, legend_mm=5.0, names=MAIN_LABEL)
    for ax, dataset in zip(axes, DSETS):
        chance = planted[planted.dataset == dataset].chance95_max.max()
        _1e_facet(cfg, ax, points[points.dataset == dataset], chance, dataset)

    axes[0].set_ylim(0.45, 1.03)
    axes[0].set_ylabel("Shifted cells found\n(AUROC), δ = 0.1")   # short first line: clear of the panel letter
    if not _v2(cfg):   # v2: in the caption (the strip stays, so e's axes line up with d's)
        legend.text(0.5, 0.5, E_NOTE, transform=legend.transAxes, ha="center", va="center",
                    fontsize=cfg["style"]["font"]["small_pt"], color=resolve_color(cfg, "ink"))


def _1e_source(cfg):
    """Source data of panel e: the verdict per model on the readout fit, and per replicate when replicate tables
    exist."""
    joined, planted = _1e_table(cfg)
    out = joined[["dataset", "model", "model_key", "embedding", "cells", "knn_real", "knn_contentonly",
                  "drop_contentonly", "auroc", "ci_lo", "ci_hi", "chance95"]].copy()
    out["chance_line"] = out.dataset.map(planted.groupby("dataset").chance95.max())
    out["drop_threshold"] = DROP_THRESHOLD
    out["atse_set"] = "Figure 1c record ATSEs"

    # tuVI / TRVI at their in-input AUROC (shift 0.1), as plotted
    if cfg["figures"][FIG].get("e_tuvi", "record") == "input":
        in_input = _in_input(cfg)
        in_input = in_input[in_input.delta == DELTA_CHANCE].set_index(["dataset", "model_key"])
        for r in out.index[out.model_key.isin(IN_INPUT)]:
            key = (out.at[r, "dataset"], out.at[r, "model_key"])
            for column in ("auroc", "ci_lo", "ci_hi", "chance95"):
                out.at[r, column] = float(in_input.at[key, column])
            out.at[r, "atse_set"] = IN_INPUT_ATSES

    out["reads_splicing"] = (out.drop_contentonly >= DROP_THRESHOLD) & (out.ci_lo > out.chance_line)
    tables = {"Fig1e_reads_splicing_summary": out}
    if _has_replicates(cfg):
        tables["Fig1e_reads_splicing_replicates"], summary = _1e_replicate_calls(cfg)
        tables["Fig1e_reads_splicing_replicate_summary"] = summary
    return tables


def _1e_replicate_calls(cfg):
    """The pre-registered replicate rule: a model reads splicing only if every replicate passes (kNN drop >= 0.10 and
    delta-0.1 AUROC interval lower bound above chance), chance = per dataset, the largest chance95 at delta 0.1 over all
    models' replicates. Returns (one row per fit, the plotted summary with the verdict)."""
    knn = _replicate_rows(cfg, "knn")
    planted = _replicate_rows(cfg, "planted")
    planted = planted[planted.delta == DELTA_CHANCE]
    chance = planted.groupby("dataset").chance95.max()

    fits = knn[["dataset", "model", "model_key", "replicate", "drop_contentonly"]].merge(
        planted[["dataset", "model_key", "replicate", "auroc", "ci_lo", "ci_hi", "chance95"]],
        on=["dataset", "model_key", "replicate"],
        how="outer")
    fits = fits[fits.model_key != "scvi"].copy()
    fits["chance_line"] = fits.dataset.map(chance)
    fits["drop_threshold"] = DROP_THRESHOLD
    fits["passes"] = (fits.drop_contentonly >= DROP_THRESHOLD) & (fits.ci_lo > fits.chance_line)

    verdicts = fits.groupby(["dataset", "model_key"]).agg(n_fits=("passes", "size"),
                                                       n_pass=("passes", "sum"),
                                                       reads_splicing_every_replicate=("passes", "all")).reset_index()
    return fits, _1e_summary(cfg)[0].merge(verdicts, on=["dataset", "model_key"], how="left")


# ----------------------------------------------------------------------------------------------------------------------
# Panels f and g: UMAPs of the presence-versus-content test, per-type kNN
# ----------------------------------------------------------------------------------------------------------------------

# Resampled-PSI column of panel f: SpliceVI's clusters dissolve (expected), tuVI's remain (not)
F_MARKS = {"splicevi": "check", "tuvi": "cross"}
MARK_COLORS = {"check": "#009E73", "cross": "#D55E00"}   # Okabe-Ito bluish green and vermillion (colorblind-safe pair)


def _outcome_mark(cfg, ax, kind, side_mm):
    """A check or a cross in the top-right corner of a UMAP, drawn as strokes (no glyph font needed), as tall as the
    panel letters, with a white halo so it reads over points."""
    h = cfg["style"]["font"]["panel_label_pt"] / 72 * 25.4 * 0.75 / side_mm   # panel letter cap height, axes fraction
    x1, y1 = 0.96, 0.96
    x0, y0 = x1 - h, y1 - h
    if kind == "check":
        strokes = [[(x0, y0 + 0.45 * h), (x0 + 0.38 * h, y0), (x1, y1)]]
    else:
        strokes = [[(x0, y0), (x1, y1)], [(x0, y1), (x1, y0)]]
    for points in strokes:
        xs, ys = zip(*points)
        ax.plot(xs, ys,
                transform=ax.transAxes,
                color=MARK_COLORS[kind],
                lw=1.6,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=10,
                clip_on=False,
                path_effects=[patheffects.Stroke(linewidth=3.0, foreground="white"), patheffects.Normal()])


def _cell_type_label(label):
    """A cell-type key label in plain form ("Brain_Myeloid | MICROGLIA" -> "Brain Myeloid: Microglia")."""
    if " | " not in label:
        return label
    parts = label.split(" | ")
    return ": ".join([parts[0].replace("_", " "), parts[1].capitalize()])


def _1f_key(cfg, fig, width, y_mm, height_mm, type_colors, other):
    """Panel f: the cell-type key in three columns under the maps."""
    legend = axes_in(sub_slot(fig, 0.0, y_mm, width, height_mm), (0, 0, 0, 0))
    legend.set_axis_off()
    handles = [Line2D([], [], marker="o", linestyle="none", color=c, markersize=3, label=_cell_type_label(label))
               for label, c in type_colors.items()]
    handles.append(Line2D([], [], marker="o", linestyle="none", color=other, markersize=3, label="other cell types"))
    legend.legend(handles=handles,
                  loc="center left",
                  ncol=3,
                  fontsize=cfg["style"]["font"]["small_pt"],
                  handletextpad=0.2,
                  labelspacing=0.2,
                  columnspacing=0.8,
                  borderaxespad=0)


def panel_1f(cfg, fig):
    """The presence-versus-content test in UMAPs for two models (umap_presence_content.figure1: TMS, SpliceVI and
    tuVI): real data and ratios redrawn, each UMAP fitted separately (supplementary figure figS_umaps), cells colored by
    the dataset's 8 largest cell types (key under the maps), corner = kNN accuracy (d). One strip of four panels. Input:
    inputs.figS_umaps."""
    # Imported here so this module loads without the UMAP figure's module
    from figures.panels.figS_umaps import _coords, _inp as _umaps_inp, _knn, _type_colors, _umap

    umaps = cfg["umap_presence_content"]
    dataset, models = umaps["figure1"]["dataset"], umaps["figure1"]["models"]
    small = cfg["style"]["font"]["small_pt"]
    ink, other = resolve_color(cfg, "ink"), resolve_color(cfg, umaps["other"])
    coords = _coords(_umaps_inp(cfg, "coords"))
    coords = coords[coords.dataset == dataset]
    type_colors = _type_colors(cfg, dataset)

    # Map side: four maps across, with a title strip above and the key below
    width, height = container_mm(fig)
    title_h, gap, key_h = 8.0, 2.0, 8.5
    side = min((width - 3 * gap - 1.5) / 4, height - title_h - key_h - 0.5)

    for mi, key in enumerate(models):
        for ci, (inp, column_title) in enumerate((("real", "real"), ("contentonly", "PSI resampled"))):
            x = (2 * mi + ci) * (side + gap) + (1.5 if mi else 0.0)   # small extra gap between the two models

            # Title strip
            title = axes_in(sub_slot(fig, x, height - title_h, side, title_h), (0, 0, 0, 0))
            title.set_axis_off()
            title.text(0.5, 0.1, f"{_short(_style1(cfg, key)['label'])},\n{column_title}", ha="center", va="bottom",
                       fontsize=small, color=ink, transform=title.transAxes, linespacing=1.0)

            # The map, its kNN accuracy and, under resampled PSI, the expected outcome (check = clusters dissolve)
            ax = axes_in(sub_slot(fig, x, height - title_h - side, side, side), (0, 0, 0, 0))
            _umap(cfg, ax, coords[(coords.model == key) & (coords.input == inp)], type_colors, other, 0.15)
            ax.text(0.04, 0.96, f"kNN {_knn(cfg, dataset, key, inp):.2f}", ha="left", va="top", fontsize=small,
                    color=ink, transform=ax.transAxes,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8))
            if inp == "contentonly" and key in F_MARKS:
                _outcome_mark(cfg, ax, F_MARKS[key], side)

    _1f_key(cfg, fig, width, height - title_h - side - key_h, key_h, type_colors, other)


def panel_1g(cfg, fig):
    """Per-type kNN in SpliceVI's joint latent against the matched scVI latent, drawn by fig2.panel_knn."""
    from figures.panels.fig2 import panel_knn
    panel_knn(cfg, fig, key_right=_v2(cfg))


def _1g_source(cfg):
    """Source data of panel g: Figure 2's per-type kNN tables under Figure 1 names."""
    from figures.panels.fig2 import _knn_source
    return {name.replace("Fig2d", "Fig1g"): table for name, table in _knn_source(cfg).items()}


PANELS = {"1logo": panel_1logo,
          "1a": panel_1a,
          "1b": panel_1b,
          "1c": panel_1c,
          "1d": panel_1d,
          "1e": panel_1e,
          "1f": panel_1f,
          "1g": panel_1g,
          "1key": panel_1key}
SOURCE_DATA = {"1b": _1b_source,
               "1c": _1c_source,
               "1d": _1d_source,
               "1e": _1e_source,
               "1g": _1g_source}
