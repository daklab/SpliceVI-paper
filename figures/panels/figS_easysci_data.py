"""Two supplementary figures, one page each (numbered in their captions).

S_easysci_data: the EasySci data behind Figure 4 (how the unseen nuclei are made, nuclei per cell type, the latent-space
UMAPs, reads per animal), and how SpliceVI and LeafCutter compare with the unseen reads where LeafCutter can test (e, f;
g = Figure 4c with the DS posterior sample).

S_easysci_validation, in the order Figure 4 cites the panels: the read-support and DS-setting detail (a, b), the
transfer model with fine-tuned decoders beside the joint and EasySci-only models (c), the other views of the Figure 4e
count-test comparison (d: all DS junctions, e and f: DS posterior mean), more examples (g), and the transfer models by
pair group (h, drawn by fig3.panel_transfer_groups).

Panel a of S_easysci_data (each metacell's nuclei split 80 / 20, the models train on the 80%, the 20% are pseudobulked
separately for validation) is a schematic drawn outside matplotlib. Inputs: inputs.easysci_v2 in
config/figure_inputs.yaml.
"""
import os

import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.panels.fig4 import (CHECK_LABEL, DIAGRAM_H, DS_SETTINGS, MIN_IN_VALIDATION, OBS_BINS, _diagrams, _heldout,
                                 atse_diagram, count_test_scatter, example_axis, sign_by_group, vs_raw)
from figures.style import (MM, Slot, axes_in, color, container_mm, gene, method_style, pair_points, pair_points_key,
                           resolve_color, strip, sub_slot)

FIG = "S_easysci_data"           # first page
FIG_VAL = "S_easysci_validation"  # second page
GROUPS = [("abundant, in AB", False, True),
          ("rare *", True, True),
          ("not in AB †", False, False),
          ("rare, not in AB * †", True, False)]   # (label, rare, in AB); rare = < 500 training metacells


# ----------------------------------------------------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------------------------------------------------

def _check(cfg, fig_id):
    """What the unseen-nuclei panels of a figure plot: figures.<fig>.unseen_check = confirmed (the validated share) or
    sign (sign agreement)."""
    return cfg["figures"][fig_id].get("unseen_check", "sign")


def _es(cfg, key):
    """The path of an inputs.easysci_v2 file."""
    e = cfg["inputs"]["easysci_v2"]
    return os.path.join(e["dir"], e[key])


def _type_label(t, in_allen=True, small=False):
    """Display name of an EasySci cell type with the marks of panel b (* rare, † not in AB)."""
    name = t.replace("Interbrain_and_midbrain", "Interbrain/midbrain").replace("_", " ")
    return name + (" †" if not in_allen else "") + (" *" if small else "")


def _groups(cfg):
    """{cell type: display name with marks} for every EasySci cell type."""
    g = pd.read_csv(_es(cfg, "cell_type_groups"), sep="\t").set_index("cell_type")
    return {t: _type_label(t, r.in_allen, r["size"] == "small") for t, r in g.iterrows()}


def _main(cfg):
    """The paper's EasySci model (a style key), inputs.easysci_v2.main_model."""
    return cfg["inputs"]["easysci_v2"].get("main_model", "joint")


# ----------------------------------------------------------------------------------------------------------------------
# S_easysci_data
# ----------------------------------------------------------------------------------------------------------------------

def panel_b(cfg, fig):
    """Nuclei per cell type in the training and unseen nuclei, 20 animals each; labels mark rare types (< 500
    metacells) and types AB lacks. Inputs: inputs.easysci_v2.cell_type_counts, cell_type_groups."""
    c = (pd.read_csv(_es(cfg, "cell_type_counts"), sep="\t")
         .merge(pd.read_csv(_es(cfg, "cell_type_groups"), sep="\t"), on="cell_type"))
    c = c.sort_values("nuclei_training")
    ax = axes_in(fig, (31, 8, 2, 2.5))

    # Training nuclei filled, unseen nuclei open
    y = np.arange(len(c))
    ax.barh(y + 0.18, c.nuclei_training, height=0.36, color=color(cfg, "easysci_data"), label="Training nuclei")
    ax.barh(y - 0.18, c.nuclei_validation, height=0.36, facecolor="none", edgecolor=color(cfg, "easysci_data"),
            lw=0.6, label="Unseen nuclei")

    # Axes
    lab = [_type_label(t, a, s == "small") for t, a, s in zip(c.cell_type, c.in_allen, c["size"])]
    ax.set_yticks(y, lab, fontsize=cfg["style"]["font"]["small_pt"] - 0.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Nuclei\n(* rare cell type: < 500 metacells; † not in AB)", linespacing=1.0)
    ax.legend(loc="lower right", handlelength=1)


def _size_mm(container):
    """(w, h) in mm of the panel as drawn: the slot on the assembled page, or the standalone figure."""
    if isinstance(container, Slot):
        return container.w, container.h
    return tuple(container.get_size_inches() / MM)


def _umap_axes(cfg, fig, pad):
    """A square UMAP frame without ticks, light gray spines, UMAP units equal on both axes."""
    ax = axes_in(fig, pad)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(cfg["style"]["line"]["axes_pt"])
        spine.set_color(resolve_color(cfg, "light_gray"))
    ax.set_box_aspect(1)
    ax.set_aspect("equal", adjustable="datalim")

    fs = cfg["style"]["font"]["small_pt"] - 0.5
    ax.set_xlabel("UMAP 1, SpliceVI joint latent", fontsize=fs, labelpad=1)
    ax.set_ylabel("UMAP 2, SpliceVI joint latent", fontsize=fs, labelpad=1)
    return ax


def _umap_points(cfg):
    """The UMAP coordinates in a random drawing order, so no group hides another."""
    u = pd.read_csv(_es(cfg, "joint_umap"), sep="\t")
    return u.sample(frac=1.0, random_state=0)


def panel_c(cfg, fig):
    """EasySci training metacells in the model's latent space (UMAP fit on the metacells alone), colored by the groups
    of Figure 4: rare cell types (< 500 metacells, *) and types AB lacks (†), other EasySci types in gray. Inputs:
    inputs.easysci_v2.joint_umap (easysci_umap.py), cell_type_groups."""
    u = _umap_points(cfg)
    u = u[u.dataset == "EasySci"]
    uc = cfg["joint_umap"]

    # Each metacell's group: rare or not, in AB or not (types without a group are "other")
    g = pd.read_csv(_es(cfg, "cell_type_groups"), sep="\t").set_index("cell_type")
    small = u.cell_type.map(g["size"]).eq("small")
    in_allen = u.cell_type.map(g["in_allen"]).astype("boolean")

    # The map, the same size as panel d
    w, h = _size_mm(fig)
    m = cfg["joint_umap"]["map_mm"]
    ax = _umap_axes(cfg, fig, (5, 5, w - 5 - m, h - 5 - m))

    # Other types first (underneath), then the four groups
    other = in_allen.isna()
    ax.scatter(u.umap1[other], u.umap2[other], s=uc["point_size"], lw=0, rasterized=True,
               c=resolve_color(cfg, uc["other_colors"]["Other EasySci types"]))
    h = []
    for (lab, sm, ia), col in zip(GROUPS, uc["group_colors"]):
        m = (~other) & (small == sm) & (in_allen == ia)
        ax.scatter(u.umap1[m], u.umap2[m], s=uc["point_size"], lw=0, rasterized=True, c=col)
        h.append(Line2D([], [], marker="o", ls="none", ms=3, color=col, label=f"{lab} ({int(m.sum()):,})"))

    # Legend above the map
    h.append(Line2D([], [], marker="o", ls="none", ms=3,
                    color=resolve_color(cfg, uc["other_colors"]["Other EasySci types"]),
                    label=f"Other types ({int(other.sum()):,})"))
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2, handletextpad=0.1,
              columnspacing=0.5, fontsize=cfg["style"]["font"]["small_pt"] - 0.5)


def panel_d(cfg, fig):
    """The same UMAP colored by EasySci cell type, other EasySci types in gray drawn underneath; key marks as panel b
    (* rare, † not in AB). Input: inputs.easysci_v2.joint_umap."""
    u = _umap_points(cfg)
    u = u[u.dataset == "EasySci"]
    uc = cfg["joint_umap"]
    colors = uc["cell_type_colors"]
    others = {k: resolve_color(cfg, v) for k, v in uc["other_colors"].items()}

    # The map, the same size as panel c, key at the right
    w, h = _size_mm(fig)
    m = cfg["joint_umap"]["map_mm"]
    b = (h - m) / 2
    ax = _umap_axes(cfg, fig, (5, b, w - 5 - m, h - b - m))

    # Types without a color first, then the colored types
    rest = u[~u.cell_type.isin(colors)]
    ax.scatter(rest.umap1, rest.umap2, s=uc["point_size"], lw=0, rasterized=True,
               c=rest.cell_type.map(others).fillna(resolve_color(cfg, "light_gray")))
    top = u[u.cell_type.isin(colors)]
    ax.scatter(top.umap1, top.umap2, s=uc["point_size"], lw=0, rasterized=True, c=top.cell_type.map(colors))

    # Key right of the map
    names = _groups(cfg)
    h = [Line2D([], [], marker="o", ls="none", ms=3, color=c, label=names.get(t, t.replace("_", " ")))
         for t, c in colors.items()]
    h += [Line2D([], [], marker="o", ls="none", ms=3, color=c, label=t)
          for t, c in others.items() if (u.cell_type == t).any()]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0, handletextpad=0.1,
              fontsize=cfg["style"]["font"]["small_pt"] - 0.5, title="* rare, † not in AB",
              title_fontsize=cfg["style"]["font"]["small_pt"] - 0.5, alignment="left")


def panel_e(cfg, fig):
    """Where LeafCutter can test (the detail behind Figure 4c): SpliceVI's dPSI (main model, DS posterior mean, FDR
    0.05) against LeafCutter's deltapsi (p.adjust < 0.05 and |deltapsi| >= 0.1) for every intron LeafCutter tested,
    colored by which method finds it DS; counts and Pearson r in the corner. Input:
    inputs.easysci_v2.leafcutter_vs_splicevi."""
    d = pd.read_csv(_es(cfg, "leafcutter_vs_splicevi"), sep="\t")
    ax = axes_in(fig, (10, 8, 2, 2.5))

    # One scatter per group
    sets = [("Neither", ~d.splicevi_call & ~d.leafcutter_call, "connector", 1.5),
            ("LeafCutter only", ~d.splicevi_call & d.leafcutter_call, "leafcutter", 3),
            ("SpliceVI only", d.splicevi_call & ~d.leafcutter_call, "splicevi_only", 5),
            ("Both", d.splicevi_call & d.leafcutter_call, "significant_in_both", 3)]
    for lab, m, key, sz in sets:
        ax.scatter(d.leafcutter_dpsi[m], d.splicevi_dpsi[m], s=sz, lw=0, alpha=0.6, color=color(cfg, key),
                   label=f"{lab} ({int(m.sum()):,})", rasterized=True)

    # r over all introns in the corner
    r = np.corrcoef(d.leafcutter_dpsi, d.splicevi_dpsi)[0, 1]
    ax.text(0.03, 0.97, f"r = {r:.2f}, {d.pair.nunique()} pairs", transform=ax.transAxes, va="top",
            fontsize=cfg["style"]["font"]["small_pt"])

    # Diagonal and square axes
    ax.axline((0, 0), slope=1, color=color(cfg, "full_depth"), lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.set_xlabel("LeafCutter ΔPSI")
    ax.set_ylabel("SpliceVI ΔPSI")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ticks = [-1, -0.5, 0, 0.5, 1]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right", fontsize=cfg["style"]["font"]["small_pt"] - 1, handletextpad=0.1, markerscale=2)


def panel_f(cfg, fig):
    """LeafCutter against the unseen reads: as Figure 4c, with LeafCutter's deltapsi. Its estimate for the
    SpliceVI-only introns sits near 0 although the unseen reads show the shift. Input:
    inputs.easysci_v2.leafcutter_vs_splicevi."""
    vs_raw(cfg, fig, "leafcutter", "LeafCutter", check=_check(cfg, FIG))


def panel_n(cfg, fig):
    """Panel g: Figure 4c with the DM posterior sample (the DS setting's sensitivity check), SpliceVI's dPSI against the
    pooled raw dPSI of the unseen nuclei for introns LeafCutter tested. Input:
    inputs.easysci_v2.leafcutter_vs_splicevi_dmsample."""
    vs_raw(cfg, fig, "splicevi", "SpliceVI", table="leafcutter_vs_splicevi_dmsample", title="Posterior sample",
           check=_check(cfg, FIG))


def panel_sparsity(cfg, fig):
    """Panel h: EasySci sparsity, reads per animal and cell type per gene (gene counts) and per ATSE (junction reads),
    training nuclei, 11 cell types, log scale, median printed. Input: inputs.easysci_v2.sparsity."""
    sp = pd.read_csv(_es(cfg, "sparsity"), sep="\t")
    ax = axes_in(fig, (11, 11, 2, 3))
    rng = np.random.default_rng(0)
    fs = cfg["style"]["font"]["small_pt"]

    # One strip per measure, its median beside it
    for i, col in enumerate(("reads_per_gene", "reads_per_event")):
        v = sp[col].replace(0, np.nan)
        strip(cfg, ax, i, v, "easysci_data", rng)
        median = np.nanmedian(v)
        ax.text(i + 0.3, median, (f"{median:.0f}" if median >= 10 else f"{median:.2f}"), ha="left", va="center",
                fontsize=fs - 0.5)

    # Axes
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks([0, 1], ["Per\ngene", "Per\nATSE"])
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylabel("Reads per mouse and cell type")


# ----------------------------------------------------------------------------------------------------------------------
# S_easysci_validation
# ----------------------------------------------------------------------------------------------------------------------

def _by_read_support(cfg, ax, check):
    """Panel a's lines (one per DS setting) and per-pair points: the agreement pooled over pairs per bin of metacells
    with reads. Returns each setting's share of DS junctions per bin, the lowest pooled value and the lowest per-pair
    value."""
    x = np.arange(len(OBS_BINS))
    lo_pts, lo_line, shares = np.inf, [], []
    for setting in DS_SETTINGS:
        d = _heldout(cfg, "ds_heldout_by_obs", _main(cfg), setting, check=check)
        d = d.assign(agree_n=d.sign_agree.fillna(0) * d.n_checkable)

        # Pooled over pairs per bin (bins with at least 20 DS junctions entering validation)
        g = (d.groupby("obs_bin")
             .agg(calls=("n_called", "sum"), checkable=("n_checkable", "sum"), agree=("agree_n", "sum"))
             .reindex(OBS_BINS))
        sign = (g.agree / g.checkable.replace(0, np.nan)).where(g.checkable >= 20)
        lo_line.append(np.nanmin(sign.values))
        ax.plot(x, sign, **{**method_style(cfg, setting), "markersize": 3.5})
        shares.append(g.calls / g.calls.sum())

        # Per pair, in the drawn bins only (every pair with at least 1 DS junction entering validation)
        if cfg.get("show_pair_points"):
            off = -0.12 if setting == "dm_posterior_mean" else 0.12
            drawn = [b for b in OBS_BINS if np.isfinite(sign.get(b, np.nan))]
            dp = d[d.obs_bin.astype(str).isin(drawn)]
            pair_points(cfg, ax, dp.obs_bin.astype(str).map({b: i + off for i, b in enumerate(OBS_BINS)}),
                        dp.sign_agree, dp.n_checkable, method_style(cfg, setting)["color"], np.random.default_rng(0),
                        width=0.18, min_n=1, size=0.45, alpha=0.15)
            lo_pts = min(lo_pts, dp.sign_agree[dp.n_checkable >= 1].min())
    return shares, lo_line, lo_pts


def _percent(v):
    """A share as a whole-number percentage, without the sign."""
    return f"{v * 100:.0f}"


def panel_g(cfg, fig):
    """Panel a: DS junctions need reads. The agreement on the unseen nuclei of the main model's DS junctions (FDR 0.05,
    pooled over pairs) by metacells with reads in the less-observed cell type, DS posterior mean against posterior
    sample; tick labels give each bin's share of DS junctions (mean / sample); DS junctions with 0 metacells with reads
    can never enter validation. Input: inputs.easysci_v2.ds_heldout_by_obs."""
    ax = axes_in(fig, (13, 16, 2, 3))   # 16 mm below for the shares and the two-line label, 13 mm left for the y label
    chk = _check(cfg, FIG_VAL)
    shares, lo_line, lo_pts = _by_read_support(cfg, ax, chk)

    # Axes: the shares under each bin, the lower limit widened only if a per-pair point falls below 0.5
    x = np.arange(len(OBS_BINS))
    ax.set_xticks(x, [f"{b.replace('-', '–')}\n{_percent(a)}/{_percent(b_)}%" for b, a, b_ in zip(OBS_BINS, *shares)],
                  fontsize=cfg["style"]["font"]["small_pt"] - 0.5)
    ax.set_xlabel("Metacells with reads\n(share of DS junctions: mean / sample)", linespacing=1.1)
    ax.set_ylabel(f"{CHECK_LABEL[chk]},\nunseen nuclei", linespacing=1.1)
    ax.set_ylim(min(0.5, np.floor(min(lo_pts, np.nanmin(lo_line)) * 10) / 10), 1.02)
    ax.set_xlim(-0.3, len(OBS_BINS) - 0.7)
    ax.legend(loc="lower right")

    # Size key of the per-pair points
    if cfg.get("show_pair_points"):
        pair_points_key(cfg, ax, (10, 100, 1000), "Entered validation\nper pair", size=0.45, loc="lower left", ncol=1,
                        fontsize=cfg["style"]["font"]["small_pt"], title_fontsize=cfg["style"]["font"]["small_pt"])


def panel_h(cfg, fig):
    """Panel b: sensitive against conservative. Per pair, the read-supported DS junctions (at least 3 metacells) against
    their agreement on the unseen nuclei (DS junctions LeafCutter could not test), main model, DS posterior mean
    against posterior sample; gray lines join the same pair. Input: inputs.easysci_v2.ds_heldout_support3."""
    ax = axes_in(fig, (10, 11, 2, 3))
    chk = _check(cfg, FIG_VAL)

    # The pairs both settings have, with enough DS junctions entering validation in each
    d = {s: _heldout(cfg, "ds_heldout_support3", _main(cfg), s, check=chk).set_index("pair") for s in DS_SETTINGS}
    both = d["dm_posterior_mean"].index.intersection(d["dm_posterior_sample"].index)
    ok = [p for p in both if min(d[s].loc[p, "untestable_n_checkable"] for s in DS_SETTINGS) >= MIN_IN_VALIDATION]

    # Lines joining each pair's two settings, then the points
    for p in ok:
        ax.plot([d[s].loc[p, "n_called"] for s in DS_SETTINGS],
                [d[s].loc[p, "untestable_sign_agree"] for s in DS_SETTINGS],
                color=color(cfg, "connector"), lw=0.4, zorder=1)
    for s in DS_SETTINGS:
        st = method_style(cfg, s)
        ax.plot(d[s].loc[ok, "n_called"], d[s].loc[ok, "untestable_sign_agree"], ls="none", marker=st["marker"],
                ms=2.5, color=st["color"], mew=0, alpha=0.8, label=st["label"], zorder=2)

    # Axes
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Read-supported DS junctions per pair")
    ax.set_ylabel(f"{CHECK_LABEL[chk]},\nunseen nuclei", linespacing=1.1)
    low = min(d[s].loc[ok, "untestable_sign_agree"].min() for s in DS_SETTINGS)
    ax.set_ylim(min(0.5, np.floor((low - 0.02) * 10) / 10), 1.02)
    ax.legend(loc="lower left", handletextpad=0.2)


def panel_j(cfg, fig):
    """Panel c: the transfer model with fine-tuned decoders (AB model, decoders fine-tuned on EasySci) beside the joint
    and EasySci-only models, as Figure 4d by cell-type pair group. Models without results are left out. Inputs:
    inputs.easysci_v2.ds_heldout_support3, pair_groups."""
    sign_by_group(cfg, fig, FIG_VAL, "S_easysci_validation_c", ["transfer_finetuned_decoders", "joint", "easysci_only"],
                  check=_check(cfg, FIG_VAL))


def panel_k(cfg, fig):
    """Panel d: Figure 4e for every DS junction (no read-support filter), the same k per pair and DS setting
    (figures."4" count_test_setting); the other view of Figure 4e."""
    f4 = cfg["figures"]["4"]
    other = "all" if f4.get("count_test_view", "support3") == "support3" else "support3"
    count_test_scatter(cfg, fig, other, f4.get("count_test_setting", "dm_posterior_mean"), check=_check(cfg, FIG_VAL),
                       anchor=(0.15, 0.5))


def _count_test_mean(cfg, fig, view):
    """Figure 4e with the DM posterior mean as both methods' DS setting (k = SpliceVI's posterior-mean DS junctions per
    pair), the sensitivity check of the DS setting. The lower axis limit is figures.S_easysci_validation
    count_test_mean_axis_min(_confirmed). The axes sit left in their slot, so the legend above stays on the page."""
    chk = _check(cfg, FIG_VAL)
    key = "count_test_mean_axis_min" if chk == "sign" else "count_test_mean_axis_min_confirmed"
    lo = cfg["figures"][FIG_VAL].get(key, 0.5)
    count_test_scatter(cfg, fig, view, "dm_posterior_mean", axis_min=lo, title_suffix=",\nposterior mean", check=chk,
                       anchor=(0.15, 0.5))


def panel_l(cfg, fig):
    """Panel e: Figure 4e, read-supported DS junctions, DS posterior mean."""
    _count_test_mean(cfg, fig, "support3")


def panel_m(cfg, fig):
    """Panel f: Figure 4e, all DS junctions, DS posterior mean."""
    _count_test_mean(cfg, fig, "all")


def panel_i(cfg, fig):
    """Panel g: more examples, one junction of each ATSE LeafCutter could not test, as in Figure 4f, each with its ATSE
    drawn above. Inputs: inputs.easysci_v2.example_trace, example_diagrams."""
    tr = pd.read_csv(_es(cfg, "example_trace"), sep="\t")
    tr = tr[~tr.junction_id.isin(list(cfg["inputs"]["easysci_v2"]["example_labels"]))]   # Figure 4f's junctions
    first = tr.drop_duplicates(["pair", "gene_name"])[["pair", "junction_id", "gene_name"]]

    # Equal widths for the examples across the panel
    w = cfg["figures"][FIG_VAL]["panels"]["S_easysci_validation_g"]["w"]
    n = len(first)
    l, r, gap = 10, 2, 6
    width = (w - l - r - gap * (n - 1)) / n
    rng = np.random.default_rng(0)
    dg = _diagrams(cfg)
    H = container_mm(fig)[1]

    # One plot per example, its ATSE drawn above
    for k, (_, row) in enumerate(first.iterrows()):
        x0 = l + k * (width + gap)
        ax = axes_in(fig, (x0, 15, w - x0 - width, 5 + (DIAGRAM_H + 2 if dg else 0)))
        if row.junction_id in dg:
            drawing = axes_in(sub_slot(fig, x0 - 2, H - DIAGRAM_H - 1, width + 4, DIAGRAM_H), (0, 0, 0, 0))
            atse_diagram(cfg, drawing, dg[row.junction_id], [row.junction_id])
        example_axis(cfg, ax, tr[(tr.pair == row.pair) & (tr.junction_id == row.junction_id)], rng,
                     title=gene(row.gene_name), legend="below" if k == 0 else False, ylabel=k == 0, ncol=6)


def panel_transfer_groups(cfg, fig):
    """Panel h: the transfer model with frozen decoders against fine-tuned decoders, the agreement with the unseen
    nuclei by cell-type pair group, drawn by fig3.panel_transfer_groups (first row of the page: the legend above the
    axes stays inside the panel)."""
    from figures.panels.fig3 import panel_transfer_groups as draw
    draw(cfg, fig, top=14, check=_check(cfg, FIG_VAL))


# Panel ids are the printed letters; the functions keep their earlier names (each panel's docstring gives its letter)
FIGURES = {
    FIG: {"S_easysci_data_b": panel_b,
          "S_easysci_data_c": panel_c,
          "S_easysci_data_d": panel_d,
          "S_easysci_data_e": panel_e,
          "S_easysci_data_f": panel_f,
          "S_easysci_data_g": panel_n,
          "S_easysci_data_h": panel_sparsity},
    FIG_VAL: {"S_easysci_validation_a": panel_g,
              "S_easysci_validation_b": panel_h,
              "S_easysci_validation_c": panel_j,
              "S_easysci_validation_d": panel_k,
              "S_easysci_validation_e": panel_l,
              "S_easysci_validation_f": panel_m,
              "S_easysci_validation_g": panel_i,
              "S_easysci_validation_h": panel_transfer_groups},
}
PANELS = FIGURES[FIG]
