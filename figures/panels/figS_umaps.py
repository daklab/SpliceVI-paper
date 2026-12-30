"""Supplementary figures S_umaps_tms and S_umaps_allen: UMAPs of the presence-versus-content test (an illustration, the
test itself is Figure 1d).

One page-sized file per atlas (figure S_umaps_tms, panel S_umaps_tms_a. Figure S_umaps_allen, panel S_umaps_allen_b.
One caption). Rows = models (umap_presence_content.models), columns = the real TEST embedding and the embedding with the
ratios redrawn (content-only null), each UMAP fitted separately with identical settings (nothing projected). Cells
colored by the 8 largest cell types of the atlas (fixed rule, umap_presence_content), other cells underneath in light
gray. Corner text = the panel's cell-type kNN accuracy from the readout of Figure 1d. Rows in Figure 1d's order,
raw-PSI variant after SpliceVI.
scVI sees no splicing input, so its embedding is unchanged by the null: one smaller panel (real data) at the bottom.
tuVI and TRVI on the cell types they were trained on.

Inputs: inputs.figS_umaps (coords, meta), inputs.fig1 (knn, knn_leafletfa_live). Panel functions draw only;
make_figures.py saves the panels and their source data (SOURCE_DATA).
"""
import functools
import json
import os
import textwrap

import pandas as pd
from matplotlib.lines import Line2D

from figures.panels.atlas_panels import fig1_input, read_table
from figures.style import axes_in, container_mm, method_style, resolve_color, sub_slot

COLUMNS = [("real", "Real data"), ("contentonly", "PSI resampled")]

# The readout row behind each panel's kNN number: (model name in the table, embedding, cells)
KNN_ROW = {"splicevi": ("SpliceVI (i′)", "splicing", "all"),
           "splicevi_raw_psi": ("SpliceVI std (raw ψ)", "splicing", "all"),
           "tuvi": ("Crecerelle tuVI", "splicing", "crec_cells"),
           "trvi": ("Crecerelle TRVI", "splicing", "crec_cells"),
           "leafletfa": ("LeafletFA (live programs)", "splicing", "all"),
           "scquint": ("scQuint", "splicing", "all"),
           "scvi": ("scVI (expression)", "expression", "all")}

# Page layout in mm (SMALL = the size of the scVI panel relative to a model panel)
LEFT, TOP, GAP, SMALL, SETGAP = 30.0, 6.0, 2.5, 0.6, 6.0


def _inp(cfg, key):
    """An input file of inputs.figS_umaps."""
    return os.path.join(cfg["inputs"]["figS_umaps"]["dir"], cfg["inputs"]["figS_umaps"][key])


@functools.lru_cache(maxsize=None)
def _coords(path):
    """The UMAP coordinates of every panel, read once."""
    return pd.read_csv(path, sep="\t", dtype={"cell": str})


def _meta(cfg):
    """The UMAP settings, cell counts and selected cell types."""
    with open(_inp(cfg, "meta")) as fh:
        return json.load(fh)


def _knn(cfg, ds, key, inp):
    """The cell-type kNN accuracy of a panel from the readout (the numbers of Figure 1d)."""
    name, emb, cells = KNN_ROW[key]
    T = pd.concat([read_table(fig1_input(cfg, "knn")), read_table(fig1_input(cfg, "knn_leafletfa_live"))])
    r = T[(T.dataset == ds) & (T.model == name) & (T.embedding == emb) & (T.cells == cells)]
    return float(r["knn_real" if inp == "real" else "knn_contentonly"].iloc[0])


def _type_colors(cfg, ds):
    """The color of each of the atlas's 8 largest cell types."""
    uc = cfg["umap_presence_content"]
    return {t["label"]: uc["cell_type_colors"][t["rank"] - 1] for t in _meta(cfg)["cell_types"][ds]}


def _umap(cfg, ax, P, tc, other, ps):
    """One UMAP: other cells underneath, then each colored type, in a light frame."""
    rest = P[~P.label.isin(tc)]
    ax.scatter(rest.umap1, rest.umap2, s=ps, c=other, linewidths=0, rasterized=True)
    for lab_, col in tc.items():
        q = P[P.label == lab_]
        ax.scatter(q.umap1, q.umap2, s=ps, c=col, linewidths=0, rasterized=True)

    # No ticks, a light frame
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(True)
        sp_.set_linewidth(cfg["style"]["line"]["axes_pt"])
        sp_.set_color(resolve_color(cfg, "light_gray"))


def _broad(cfg, labels):
    """The broad class of each 'tissue | broad type' label (umap_presence_content.allen_broad_class)."""
    bc = cfg["umap_presence_content"]["allen_broad_class"]
    return labels.str.split(" | ", regex=False).str[1].map(bc["classes"]).fillna(bc["other_class"])


def _text_at(cfg, fig, x, y, w, h, txt, **kw):
    """Text in an empty box of the page, at (tx, ty) in the box's axes fraction."""
    t = axes_in(sub_slot(fig, x, y, w, h), (0, 0, 0, 0))
    t.set_axis_off()
    t.text(kw.pop("tx", 0.5), kw.pop("ty", 0.3), txt, transform=t.transAxes, color=resolve_color(cfg, "ink"), **kw)


def _panel_sets(cfg, C, ds, broad):
    """The panel sets of a page: the 8 largest cell types, and with broad the broad-class view to its right."""
    uc = cfg["umap_presence_content"]
    sets = [dict(tc=_type_colors(cfg, ds),
                 data=C,
                 legend=f"{ {'Allen': 'AB'}.get(ds, ds)}: 8 largest cell types",
                 other="other cell types",
                 title=None)]
    if broad:
        bc = uc["allen_broad_class"]
        sets[0]["title"] = bc["preregistered_title"]
        sets.append(dict(tc=bc["colors"],
                         data=C.assign(label=_broad(cfg, C.label)),
                         legend="Broad class",
                         other=None,
                         title=bc["title"]))
    return sets


def _set_titles(cfg, fig, L, sets):
    """The title of each panel set and its column titles."""
    fs, sm = cfg["style"]["font"]["size_pt"], cfg["style"]["font"]["small_pt"]
    for k, S in enumerate(sets):
        if S["title"]:
            _text_at(cfg, fig, L.x0[k], L.H - L.TITLE, 2 * L.side + GAP, L.TITLE,
                     "\n".join(textwrap.wrap(S["title"], 52)), ha="left", va="bottom", tx=0.0, ty=0.1, fontsize=sm,
                     linespacing=1.1)
        for ci, (inp, title) in enumerate(COLUMNS):
            _text_at(cfg, fig, L.x0[k] + ci * (L.side + GAP), L.ytop, L.side, TOP, title, ha="center", va="bottom",
                     fontsize=fs)


def _model_rows(cfg, fig, L, sets, rows, ds, other):
    """One row per model: its name, then the real and the null UMAP of every set with the kNN accuracy."""
    uc = cfg["umap_presence_content"]
    fs, sm, ink = cfg["style"]["font"]["size_pt"], cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    for ri, key in enumerate(rows):
        y = L.ytop - (ri + 1) * L.side - ri * GAP
        _text_at(cfg, fig, 0, y, LEFT - 2.0, L.side, method_style(cfg, key)["label"].replace(", raw", ",\nraw"),
                 ha="right", va="center", tx=1.0, ty=0.5, fontsize=fs)
        for k, S in enumerate(sets):
            for ci, (inp, _) in enumerate(COLUMNS):
                ax = axes_in(sub_slot(fig, L.x0[k] + ci * (L.side + GAP), y, L.side, L.side), (0, 0, 0, 0))
                D = S["data"]
                _umap(cfg, ax, D[(D.model == key) & (D.input == inp)], S["tc"], other, uc["point_size"])
                ax.text(0.03, 0.97, f"kNN {_knn(cfg, ds, key, inp):.2f}", ha="left", va="top", fontsize=sm, color=ink,
                        transform=ax.transAxes, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))


def _scvi_row(cfg, fig, L, sets, n, ds, other):
    """One smaller panel per set for scVI (its input is unchanged by the null)."""
    uc = cfg["umap_presence_content"]
    fs, sm, ink = cfg["style"]["font"]["size_pt"], cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    s_ = SMALL * L.side
    ysc = L.ytop - n * (L.side + GAP) - s_
    if "scvi" not in uc["models"]:
        return
    _text_at(cfg, fig, 0, ysc, LEFT - 2.0, s_, method_style(cfg, "scvi")["label"].replace(" (", "\n("), ha="right",
             va="center", tx=1.0, ty=0.5, fontsize=fs)
    for k, S in enumerate(sets):
        ax = axes_in(sub_slot(fig, L.x0[k] + (L.side - s_) / 2, ysc, s_, s_), (0, 0, 0, 0))
        D = S["data"]
        _umap(cfg, ax, D[(D.model == "scvi") & (D.input == "real")], S["tc"], other, uc["point_size"] * 0.6)
        ax.text(1.04, 0.5, f"real data, unchanged by the null\nkNN {_knn(cfg, ds, 'scvi', 'real'):.2f}", ha="left",
                va="center", fontsize=sm, color=ink, transform=ax.transAxes)


def _legends(cfg, fig, L, sets, n, other, two):
    """The legend of each set: under the panels with two sets, beside them with one."""
    sm = cfg["style"]["font"]["small_pt"]
    for k, S in enumerate(sets):
        if two:
            # The broad-class legend under its own set, clear of the long fine-type labels
            lx = L.x0[0] if k == 0 else L.x0[1] + L.side + GAP
            leg = axes_in(sub_slot(fig, lx, 0.5, (2 * L.side + GAP) if k == 0 else 31.0, L.LEGH - 1.0), (0, 0, 0, 0))
        else:
            leg = axes_in(sub_slot(fig, LEFT + 2 * L.side + GAP + 4.0, L.ytop - n * L.side - (n - 1) * GAP, L.LEG - 4.0,
                                   n * L.side), (0, 0, 0, 0))
        leg.set_axis_off()

        # One marker per color, then the other cells
        h = [Line2D([], [], marker="o", linestyle="none", color=c, markersize=4, label=lab)
             for lab, c in S["tc"].items()]
        if S["other"]:
            h.append(Line2D([], [], marker="o", linestyle="none", color=other, markersize=4, label=S["other"]))
        leg.legend(handles=h, loc="upper left", title=S["legend"], alignment="left", fontsize=sm if two else None)


def _page(cfg, fig, ds, broad=False):
    """One atlas's page. broad=True adds a second panel set (the broad-class view, not pre-registered) to the right of
    the pre-registered set. Each set then has its own title row and its legend underneath."""
    uc = cfg["umap_presence_content"]
    other = resolve_color(cfg, uc["other"])
    C = _coords(_inp(cfg, "coords"))
    C = C[C.dataset == ds]
    sets = _panel_sets(cfg, C, ds, broad)
    two = len(sets) > 1

    # The page's geometry: room for set titles and legends underneath (two sets) or a legend column (one set)
    W, H = container_mm(fig)
    TITLE, LEGH, LEG = (11.0, 33.0, 0.0) if two else (0.0, 0.0, 62.0)
    rows = [k for k in uc["models"] if k != "scvi"]
    n = len(rows)
    ns = len(sets)
    side = min((W - LEFT - LEG - ns * GAP - (ns - 1) * SETGAP) / (2 * ns),
               (H - TITLE - TOP - 2.0 - n * GAP - LEGH) / (n + SMALL))
    L = dict(H=H,
             TITLE=TITLE,
             LEGH=LEGH,
             LEG=LEG,
             side=side,
             x0=[LEFT + k * (2 * side + GAP + SETGAP) for k in range(ns)],
             ytop=H - TITLE - TOP)
    L = type("PageLayout", (), L)

    # Titles, the model rows, the scVI row and the legends
    _set_titles(cfg, fig, L, sets)
    _model_rows(cfg, fig, L, sets, rows, ds, other)
    _scvi_row(cfg, fig, L, sets, n, ds, other)
    _legends(cfg, fig, L, sets, n, other, two)


def panel_a(cfg, fig):
    """TMS: UMAPs of each model's real and ratios-redrawn embeddings (separate fits), cells colored by the 8 largest
    cell types, corner = cell-type kNN accuracy (Figure 1d). Input: inputs.figS_umaps.coords, meta, inputs.fig1.knn."""
    _page(cfg, fig, "TMS")


def panel_b(cfg, fig):
    """AB: as S_umaps_tms_a, plus (to the right) the added view, not pre-registered: the same UMAP coordinates colored
    by broad class (umap_presence_content.allen_broad_class). The kNN numbers are the fine-type accuracies of the
    readout."""
    _page(cfg, fig, "Allen", broad="allen_broad_class" in cfg["umap_presence_content"])


def _source(cfg, ds):
    """One row per UMAP of the page (atlas, model, input, cells, kNN accuracy), plus the selected cell types. The
    coordinates are inputs.figS_umaps.coords (one row per cell and panel)."""
    meta = _meta(cfg)
    rows = []
    for key in cfg["umap_presence_content"]["models"]:
        for inp, _ in (COLUMNS[:1] if key == "scvi" else COLUMNS):
            rows.append(dict(dataset=ds,
                             model=key,
                             column=inp,
                             umap_fitted_on=inp,
                             cells=meta["n_cells"][f"{ds}/{key}/{inp}"],
                             knn_accuracy=_knn(cfg, ds, key, inp),
                             umap_settings=json.dumps(meta["umap_settings"])))
    types = pd.DataFrame([dict(dataset=ds, **t) for t in meta["cell_types"][ds]])
    tag = f"FigS_umaps_{ds.lower()}"
    out = {f"{tag}_umap_panels": pd.DataFrame(rows), f"{tag}_cell_types": types}

    # The added view (not pre-registered): label to broad class, cells per class
    if ds == "Allen" and "allen_broad_class" in cfg["umap_presence_content"]:
        C = _coords(_inp(cfg, "coords"))
        C = C[(C.dataset == "Allen") & (C.model == "splicevi") & (C.input == "real")]
        out[f"{tag}_added_view_broad_class"] = (C.assign(broad_class=_broad(cfg, C.label))
                                                .groupby(["label", "broad_class"]).size()
                                                .rename("cells").reset_index()
                                                .assign(view="added, not pre-registered"))
    return out


def _source_tms(cfg):
    """Source data of the TMS page."""
    return _source(cfg, "TMS")


def _source_allen(cfg):
    """Source data of the AB page."""
    return _source(cfg, "Allen")


FIGURES = {"S_umaps_tms": {"S_umaps_tms_a": panel_a}, "S_umaps_allen": {"S_umaps_allen_b": panel_b}}
PANELS = {**FIGURES["S_umaps_tms"], **FIGURES["S_umaps_allen"]}
SOURCE_DATA = {"S_umaps_tms_a": _source_tms, "S_umaps_allen_b": _source_allen}
