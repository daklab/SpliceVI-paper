"""Figure 2: SpliceVI predicts junction usage across cell groups, in cell types held out of training and in single
cells. SpliceVI is the main model, replicate 1, unless a panel says otherwise.

    2a  known neuronal switches across AB cell groups (cluster names): the decoder's prediction from one half of the
        donors against the junction usage observed in the other half (replicates 1-3)
    2b  one ATSE in single cells: Gria2 flip, the observed departure from the cell group's mean against the decoder's
        predicted departure
    2c  tissue-cell types held out of training (TMS): SpliceVI against the best pseudobulk from other types, three seeds

Also drawn here, for other figures: the within-type prediction (supplementary figure S_within_type) and the per-type
kNN of the joint latent (Figure 1g).

Inputs: inputs.fig2. Styles from figure_style.yaml (`methods:`, `data:`). Panel functions draw only; make_figures.py
saves the panels and their source data (SOURCE_DATA).
"""
import functools
import os
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.transforms import blended_transform_factory

from common.config import setting
from evaluate.known_switches.switches import single_cell_departures
from figures.panels.atlas_panels import DSETS, MAIN_LABEL, facets, read_table, tint
from figures.style import axes_in, color, container_mm, method_style, resolve_color, sub_slot

F_EVENTS = ["Nrxn1 SS4", "Nrxn2 SS4", "Nrxn3 SS4", "Gria2 flip/flop"]
F_MIN_SPLITS = 30          # a group is drawn for an ATSE when it qualifies in >= 30 of the 60 donor splits x replicates
CLASS_OF = {"EXCITATORY NEURON": "excitatory", "HIPPOCAMPAL NEURON": "excitatory",
            "INHIBITORY NEURON": "inhibitory"}   # else non-neuronal
B_EVENT = setting("evaluation.known_switches.single_cell_atse")             # the ATSE of panel b
B_MIN_READS = setting("evaluation.known_switches.min_reads_per_cell")      # its cells: at least this many reads
DS_FILE = {"TMS": "TMS", "Allen": "AB"}
MARKER_KEYS = ("color", "marker", "markersize", "markeredgecolor", "markeredgewidth", "markerfacecolor")


def _inp(cfg, key, **kw):
    """An input file of inputs.fig2, with its {placeholders} filled in."""
    return os.path.join(cfg["inputs"]["fig2"]["dir"], cfg["inputs"]["fig2"][key].format(**kw))


def _row(T, predictor, level="type", subset="all", col="subset"):
    """The one row of a scoring table for a predictor, level and subset."""
    r = T[(T.level == level) & (T.predictor == predictor) & (T[col] == subset)]
    assert len(r) == 1, (predictor, len(r))

    return r.iloc[0]


def _style(cfg, key, label=None, filled=None):
    """A method's plot style, with an optional label and filled or open marker."""
    st = method_style(cfg, key)
    if label:
        st["label"] = label
    if filled is not None:
        st["markerfacecolor"] = st["color"] if filled else "white"
    return st


def _dot_rows(cfg, ax, rows, xlabel):
    """Horizontal dot rows: (label, style, value, lo, hi), the top row first."""
    for i, (lab, st, v, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        if np.isfinite(lo):
            ax.plot([lo, hi], [y, y], color=st["color"], linewidth=0.8, zorder=2, solid_capstyle="butt")
        ax.plot(v, y, linestyle="none", zorder=3, **{k: st[k] for k in MARKER_KEYS})

    # Row labels instead of a y axis
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(xlabel)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _shared_xlabel(axes, text):
    """One x label centered under both facets (facet labels would collide)."""
    for ax in axes:
        ax.set_xlabel("")
    b0, b1 = axes[0].get_position(), axes[1].get_position()
    axes[0].set_xlabel(text)

    # 6.5 mm below the axes, under the tick labels
    h_mm = axes[0].bbox.height / axes[0].figure.dpi * 25.4
    axes[0].xaxis.set_label_coords(((b1.x1 + b0.x0) / 2 - b0.x0) / b0.width, -6.5 / h_mm)


# ----------------------------------------------------------------------------------------------------------------------
# Within-type prediction (supplementary figure S_within_type)
# ----------------------------------------------------------------------------------------------------------------------

# One metric for every row: within-type r, partial on the per-cell quality covariates
A_ROWS = [("SpliceVI", "splicevi", "SpliceVI (i'): joint, partial on QC"),
          ("Ridge on scVI latent", "ridge_scvi",
           "ridge on matched scVI latent (lambda=10000, CV on TRAIN donors), partial on QC"),
          ("Expression neighbors, 50", "expr_neighbors",
           "expression neighbours (scVI, k=50,kappa=5, fixed), partial on QC"),
          ("Expression neighbors, CV k", "expr_neighbors", "expression neighbours (scVI, k=")]


def _within_type_table(cfg):
    """Per atlas: the within-type r of each row with its interval, and the paired differences."""
    out = []
    for ds in DSETS:
        t = read_table(_inp(cfg, "within_partialqc", ds=DS_FILE[ds]))
        t = t[t.level == "type"]

        # The value of each row (the cross-validated neighbor count differs by atlas)
        for lab, key, pred in A_ROWS:
            if pred.endswith("k="):
                p = t[t.predictor.str.startswith(pred)
                      & t.predictor.str.endswith("CV on TRAIN donors), partial on QC")].predictor.unique()
                assert len(p) == 1

                pred = p[0]
            r = _row(t, pred)
            out.append(dict(dataset=ds,
                            row=lab,
                            style_key=key,
                            predictor=pred,
                            kind="value",
                            r=r.r,
                            ci_lo=r.ci_lo,
                            ci_hi=r.ci_hi,
                            n_entries=r.n_entries))

        # The paired mouse-bootstrap differences
        for d in t[t.predictor.str.startswith("DIFF") & (t.subset == "all")].itertuples():
            out.append(dict(dataset=ds,
                            row="",
                            style_key="",
                            predictor=d.predictor,
                            kind="paired difference",
                            r=d.r,
                            ci_lo=d.ci_lo,
                            ci_hi=d.ci_hi,
                            n_entries=np.nan))
    return pd.DataFrame(out)


def panel_within_type(cfg, fig):
    """Within-type residual r, partial on the per-cell quality covariates (ATSEs hidden, type level, leave-one-out type
    means): SpliceVI against predictions from expression alone. Points = pooled r, bars = 95% mouse bootstrap.
    Input: inputs.fig2.within_partialqc."""
    T = _within_type_table(cfg)
    T = T[T.kind == "value"]

    # Facets TMS | AB, with room for the shared x label
    axes, _ = facets(cfg, fig, left_mm=36.0, bottom_mm=10.5, names=MAIN_LABEL)
    for ax, ds in zip(axes, DSETS):
        t = T[T.dataset == ds].set_index("row")
        _dot_rows(cfg, ax, [(lab, _style(cfg, key), t.loc[lab, "r"], t.loc[lab, "ci_lo"], t.loc[lab, "ci_hi"])
                            for lab, key, _ in A_ROWS],
                  "Within-type r, controlling for QC")
        ax.set_xlim(0, None)
        ax.axvline(0, color=color(cfg, "connector"), lw=cfg["style"]["line"]["reference_pt"])
    _shared_xlabel(axes, "Within-type r, controlling for QC")


def _within_type_source(cfg):
    """Source data of the within-type panel."""
    return {"FigS_within_type_a_within_type_r": _within_type_table(cfg)}


# ----------------------------------------------------------------------------------------------------------------------
# 2c tissue-cell types held out of training
# ----------------------------------------------------------------------------------------------------------------------

NON_ORACLE = ("nearest type, LOCO expression latent", "nearest type, matched scVI", "sibling pool", "named sibling")
SEED_MARKERS = {"rep1": "o", "rep2": "s", "rep3": "D"}


def _loco_table(cfg):
    """One row per held-out type and seed from the reading of the held-out test (best non-oracle pseudobulk, SpliceVI
    minus it with ATSE and cell bootstraps), with the seed's r of SpliceVI, the best comparator and the oracle."""
    R = read_table(_inp(cfg, "loco_reading"))
    names = cfg["inputs"]["fig2"]["loco_types"]
    rows = []

    # Attribute access without pandas method names (diff)
    for u in (SimpleNamespace(**r) for r in R.to_dict("records")):
        E = read_table(_inp(cfg, "loco", type=u.type) if u.seed == "rep1"
                       else _inp(cfg, "loco_seed", type=u.type, rep=u.seed[-1]))
        E = E[E.junctions == "all junctions"]

        def val(p, E=E):
            """The r of one predictor for this type and seed."""
            return E[E.predictor == p].r_junction.iloc[0]

        # The best comparator must be the one the reading names
        best = max(((p, val(p)) for pre in NON_ORACLE for p in E.predictor if p.startswith(pre)), key=lambda c: c[1])
        assert best[0] == u.best_comparator, (u.seed, u.type, best[0])

        rows.append(dict(seed=u.seed,
                         type=u.type,
                         label=names[u.type],
                         held_out=u.heldout,
                         best_comparator=u.best_comparator,
                         loco_splicevi=val("LOCO decoder"),
                         best_comparator_r=best[1],
                         oracle_own_type_pseudobulk=val("oracle: held-out type's own TRAIN pseudobulk"),
                         diff=u.diff,
                         ci_lo_event=u.ci_lo,
                         ci_hi_event=u.ci_hi,
                         beats_event=u.beats,
                         diff_cell=u.cell_diff,
                         ci_lo_cell=u.cell_ci_lo,
                         ci_hi_cell=u.cell_ci_hi,
                         beats_cell=u.cell_beats,
                         point_ahead=u.point_ahead))
    return pd.DataFrame(rows)


def _unseen_rows(cfg, ax, T, labels, c):
    """One row per held-out type: a point per seed with its interval, the mean over seeds, and the type's label."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    gray = resolve_color(cfg, "gray")
    n_test = read_table(_inp(cfg, "loco_counts")).set_index("key").test_cells
    yax = blended_transform_factory(ax.transAxes, ax.transData)
    for i, lab in enumerate(labels):
        y0 = len(labels) - 1 - i

        # The seeds, filled when the interval excludes 0
        for j, s in enumerate(SEED_MARKERS):
            u = T[(T.label == lab) & (T.seed == s)].iloc[0]
            y = y0 + (1 - j) * 0.22
            ax.plot([u.ci_lo_event, u.ci_hi_event], [y, y], color=c, lw=0.8, zorder=2)
            ax.plot(u["diff"], y, linestyle="none", marker=SEED_MARKERS[s], color=c, markersize=3.2, markeredgecolor=c,
                    markeredgewidth=0.7, markerfacecolor=c if u.beats_event else "white", zorder=3)

        # The mean over the three seeds
        m = T[T.label == lab]["diff"].mean()
        ax.plot([m, m], [y0 - 0.36, y0 + 0.36], color=ink, lw=1.0, zorder=4, solid_capstyle="butt")

        # The type's name and its test cells
        key = T[T.label == lab].type.iloc[0]
        ax.text(-0.03, y0 + 0.13, lab, transform=yax, ha="right", va="center", fontsize=cfg["style"]["font"]["size_pt"],
                color=ink)
        ax.text(-0.03, y0 - 0.2, f"{int(n_test[key]):,} test cells", transform=yax, ha="right", va="center",
                fontsize=sm, color=gray)


def _unseen_legend(cfg, fig, W, c):
    """The key of panel 2c: the seed markers, the mean and the open marker."""
    ink = resolve_color(cfg, "ink")
    leg = axes_in(sub_slot(fig, 0, 0, W, 9.0), (0, 0, 0, 0))
    leg.set_axis_off()
    hs = [Line2D([], [], linestyle="none", marker=m, color=c, markersize=3.2, label=f"seed {k + 1}")
          for k, m in enumerate(SEED_MARKERS.values())]
    hs.append(Line2D([], [], linestyle="none", marker="|", color=ink, markersize=6, markeredgewidth=1.0, label="mean"))
    hs.append(Line2D([], [], linestyle="none", marker="o", color=c, markerfacecolor="white", markersize=3.2,
                     label="interval includes 0"))
    leg.legend(handles=hs, loc="center", ncol=5, columnspacing=0.8, handletextpad=0.2)


def panel_unseen(cfg, fig):
    """Tissue-cell types held out of training (TMS, one model per held-out type and seed): SpliceVI minus the best
    pseudobulk built from other types (junction-level r with the held-out type's TEST pseudobulk), one point per seed
    with its 95% ATSE bootstrap. Input: inputs.fig2.loco_reading (loco, loco_seed for the source data)."""
    T = _loco_table(cfg)
    W, H = container_mm(fig)

    # 35 mm on the left for the longest type name
    ax = axes_in(sub_slot(fig, 35.0, 19.5, W - 35.0 - 3.0, H - 19.5 - 5.0), (0, 0, 0, 0))

    # Top to bottom from the smallest to the largest mean gain over seeds
    labels = list(T.groupby("label")["diff"].mean().sort_values().index)
    c = method_style(cfg, "splicevi")["color"]
    _unseen_rows(cfg, ax, T, labels, c)

    # Axes
    ax.axvline(0, color=color(cfg, "connector"), lw=cfg["style"]["line"]["reference_pt"], zorder=1)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel("Gain in $r$ over the best pseudobulk\nfrom other tissue-cell types", linespacing=1.0)
    ax.set_title("Tissue-cell types held out of training", fontsize=cfg["style"]["font"]["size_pt"], pad=3)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _unseen_legend(cfg, fig, W, c)


def _unseen_source(cfg):
    """Source data of panel 2c."""
    return {"Fig2c_unseen_cell_types": _loco_table(cfg)}


# ----------------------------------------------------------------------------------------------------------------------
# 2a known switches: r across cell groups
# ----------------------------------------------------------------------------------------------------------------------

def _switch_r_all(cfg):
    """The r across cell groups of every ATSE, split and method, replicates 1-3."""
    return pd.concat([read_table(_inp(cfg, "switches", rep=r)) for r in (1, 2, 3)])


def _switch_r_table(cfg):
    """Per ATSE and method: the median r over splits x replicates and its quartiles (primary ATSE set)."""
    S = _switch_r_all(cfg)
    S = S[S.set == "primary"]
    g = S.groupby(["event", "method"], sort=False).r_across_subclasses
    out = g.median().rename("median_r").to_frame()
    out["q25"], out["q75"], out["n_splits_x_reps"] = g.quantile(0.25), g.quantile(0.75), g.size()
    return out.reset_index()


def _switch_r_source(cfg):
    """Source data of the r values of panel 2a."""
    S = _switch_r_all(cfg)
    return {"Fig2a_switch_r": _switch_r_table(cfg),
            "Fig2a_switch_r_per_split": S[["rep", "set", "event", "split", "method", "n_subclasses",
                                           "r_across_subclasses"]]}


# ----------------------------------------------------------------------------------------------------------------------
# Per-type kNN (drawn as Figure 1g)
# ----------------------------------------------------------------------------------------------------------------------

KNN_MODEL, KNN_SCVI = "SpliceVI (i′)", "scVI (expression)"
KNN_MIN_CELLS, KNN_TIE = 30, 0.01
KNN_KEYS = {"TMS": ("knn_per_type", "knn_per_type_summary"),
          "Allen": ("knn_per_type_allen", "knn_per_type_allen_summary")}


def _knn_table(cfg, ds="TMS"):
    """Per cell type of one atlas: the 3-replicate mean kNN accuracy of SpliceVI's joint latent and of Figure 1's scVI,
    their difference and the comparison (tie = |difference| <= 0.01). The counts must equal the summary table's."""
    K = read_table(_inp(cfg, KNN_KEYS[ds][0]))

    # Per model and type: mean, range and replicates
    g = K.groupby(["model", "type"]).agg(knn=("knn", "mean"),
                                         knn_min=("knn", "min"),
                                         knn_max=("knn", "max"),
                                         n_cells=("n_cells", "first"),
                                         replicates=("knn", "size"))

    # SpliceVI against scVI, types with enough test cells
    T = (g.loc[KNN_MODEL].join(g.loc[KNN_SCVI][["knn", "knn_min", "knn_max"]], rsuffix="_scvi").reset_index()
         .rename(columns={"type": "cell_type"}))
    T = T[T.n_cells >= KNN_MIN_CELLS].rename(columns={"knn": "model", "knn_scvi": "scvi"})
    T["diff"] = T.model - T.scvi
    T["call"] = np.where(T["diff"] > KNN_TIE, "higher", np.where(T["diff"] < -KNN_TIE, "lower", "tied"))

    # Check: the counts of the summary table
    s = read_table(_inp(cfg, KNN_KEYS[ds][1])).set_index("model").loc[KNN_MODEL]
    c = T.call.value_counts()
    assert (len(T), c.get("higher", 0), c.get("lower", 0), c.get("tied", 0), int((T["diff"] > 0).sum())) == \
        (s.types, s.higher, s.lower, s.tied, s.higher_strict), f"Figure 1g counts differ from the {ds} summary table"

    return T.assign(dataset=ds)


def _knn_source(cfg):
    """Source data of the per-type kNN panel."""
    return {"Fig1g_knn_per_type": _knn_table(cfg).drop(columns="dataset"),
            "Fig1g_knn_per_type_per_replicate": read_table(_inp(cfg, "knn_per_type")),
            "Fig1g_knn_per_type_counts": read_table(_inp(cfg, "knn_per_type_summary")),
            "Fig1g_knn_per_type_allen": _knn_table(cfg, "Allen").drop(columns="dataset"),
            "Fig1g_knn_per_type_allen_per_replicate": read_table(_inp(cfg, "knn_per_type_allen")),
            "Fig1g_knn_per_type_allen_counts": read_table(_inp(cfg, "knn_per_type_allen_summary"))}


def _knn_key(cfg, fig, lines, side, W, H, key_right):
    """The key of the kNN panel: higher / lower / within 0.01 per atlas, beside the scatter or above it."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    if key_right:
        key = axes_in(sub_slot(fig, 14.5 + side + 2.5, 12.0 + side - 12.0, W - 14.5 - side - 2.5, 12.0), (0, 0, 0, 0))
        key.set_axis_off()
        key.text(0.0, 0.98, "cell types higher /\nlower / within 0.01", transform=key.transAxes, ha="left", va="top",
                 fontsize=sm, color=ink, linespacing=1.0)
        for k, (txt, st) in enumerate(lines):
            y = 0.38 - 0.3 * k
            key.plot([0.03], [y], marker=st["marker"], markersize=2.6, color=st["color"], markeredgewidth=0,
                     transform=key.transAxes, clip_on=False)
            key.text(0.09, y, txt, transform=key.transAxes, ha="left", va="center", fontsize=sm, color=ink)
        return

    # Above the scatter, from 10 mm (clear of the rotated y label)
    key = axes_in(sub_slot(fig, 10.0, 12.0 + side + 0.8, W - 10.0, H - 12.0 - side - 0.8), (0, 0, 0, 0))
    key.set_axis_off()
    key.text(0.0, 0.95, "cell types higher / lower / within 0.01", transform=key.transAxes, ha="left", va="top",
             fontsize=sm, color=ink)
    for k, (txt, st) in enumerate(lines):
        y = 0.5 - 0.33 * k
        key.plot([0.02], [y], marker=st["marker"], markersize=2.6, color=st["color"], markeredgewidth=0,
                 transform=key.transAxes, clip_on=False)
        key.text(0.06, y, txt, transform=key.transAxes, ha="left", va="center", fontsize=sm, color=ink)


def panel_knn(cfg, fig, key_right=False):
    """Per-type kNN, compact: SpliceVI's joint latent against Figure 1's scVI, cell types with >= 30 test cells, TMS
    and AB in the atlas colors (`data:`); band = within 0.01. key_right puts the key beside the scatter."""
    W, H = container_mm(fig)
    KW = 27.0 if key_right else 0.0

    # A square scatter with two-line axis labels, and room for the key
    side = min(W - 14.5 - 2.0 - KW, H - 12.0 - (2.0 if key_right else 9.5))
    ax = axes_in(sub_slot(fig, 14.5, 12.0, side, side), (0, 0, 0, 0))
    T = {ds: _knn_table(cfg, ds) for ds in DSETS}

    # The tie band and the identity line, from the next 0.1 below the smallest accuracy
    lo = np.floor(min(min(K.scvi.min(), K.model.min()) for K in T.values()) * 10) / 10
    xs = np.array([lo, 1.0])
    ax.fill_between(xs, xs - KNN_TIE, xs + KNN_TIE, color=color(cfg, "band"), alpha=cfg["band_alpha"]["chance"],
                    linewidth=0, zorder=0)
    ax.plot(xs, xs, color=color(cfg, "connector"), lw=cfg["style"]["line"]["reference_pt"], zorder=1)

    # One point per cell type and atlas, and the counts for the key
    lines = []
    for z, (ds, key) in enumerate((("TMS", "tms_data"), ("Allen", "allen_data"))):
        K, st = T[ds], method_style(cfg, key)
        ax.plot(K.scvi, K.model, linestyle="none", marker=st["marker"], markersize=2.2, color=st["color"],
                markeredgewidth=0, zorder=2 + z)
        c = K.call.value_counts()
        lines.append((f"{MAIN_LABEL[ds]}: {c.get('higher', 0)} / {c.get('lower', 0)} / {c.get('tied', 0)} of {len(K)}",
                      st))

    # Axes
    ax.set_xlim(lo, 1.0)
    ax.set_ylim(lo, 1.0)
    ax.set_aspect("equal")
    ticks = [lo, (lo + 1) / 2, 1.0]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_xlabel("Cell-type accuracy,\nscVI latent", linespacing=1.0)
    ax.set_ylabel("Cell-type accuracy,\nSpliceVI joint latent", linespacing=1.0)
    _knn_key(cfg, fig, lines, side, W, H, key_right)


# ----------------------------------------------------------------------------------------------------------------------
# 2b one ATSE in single cells
# ----------------------------------------------------------------------------------------------------------------------

def _cells(cfg):
    """The per-cell reads and decoded PSI of the switch ATSEs (replicate 1)."""
    return np.load(_inp(cfg, "switch_cells"), allow_pickle=True)


def _gria2_cells(cfg):
    """Per cell (replicate 1, >= 5 reads on the ATSE, a group with other reads): the observed departure from the
    leave-one-out group mean (read-pooled) and the decoder's predicted departure from its group's mean prediction."""
    df = single_cell_departures(_cells(cfg), B_EVENT, B_MIN_READS)

    # Deciles of the predicted departure
    df["decile"] = pd.qcut(df.predicted_departure.rank(method="first"), 10, labels=False) + 1
    return df


def _gria2_deciles(df):
    """Per decile of the predicted departure: mean prediction, mean observed departure and its 95% interval."""
    q = df.groupby("decile").agg(predicted=("predicted_departure", "mean"),
                                 observed=("observed_departure", "mean"),
                                 sem=("observed_departure", "sem"),
                                 cells=("observed_departure", "size")).reset_index()
    q["ci_lo"], q["ci_hi"] = q.observed - 1.96 * q["sem"], q.observed + 1.96 * q["sem"]
    return q


def panel_gria2(cfg, fig):
    """Gria2 flip in single cells (AB, replicate 1, ATSE hidden from the encoder): the observed departure from the cell
    group's mean against the decoder's predicted departure, deciles of the prediction (mean, 95% interval); dashed = the
    leave-one-out read-pooled PSI of the cell's group (pseudobulk)."""
    df = _gria2_cells(cfg)
    q = _gria2_deciles(df)
    sm, fs, ink = cfg["style"]["font"]["small_pt"], cfg["style"]["font"]["size_pt"], resolve_color(cfg, "ink")
    W, H = container_mm(fig)

    # A square axes with two-line axis labels
    side = min(W - 14.5 - 2.0, H - 12.0 - 6.0)
    ax = axes_in(sub_slot(fig, 14.5, 12.0, side, side), (0, 0, 0, 0))
    lim = 0.14

    # The identity line, the pseudobulk line and the deciles
    ax.plot([-lim, lim], [-lim, lim], color=color(cfg, "connector"), lw=cfg["style"]["line"]["reference_pt"], zorder=1)
    ax.axhline(0, color=color(cfg, "scvi"), lw=cfg["style"]["line"]["reference_pt"], ls=(0, (3, 2)), zorder=1)
    st = method_style(cfg, "splicevi")
    ax.vlines(q.predicted, q.ci_lo, q.ci_hi, color=st["color"], lw=0.8, zorder=2)
    ax.plot(q.predicted, q.observed, color=st["color"], marker="o", markersize=2.6, lw=0.8, zorder=3)

    # Axes
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ticks = [-0.1, 0, 0.1]
    ax.set_xticks(ticks, ["−0.1", "0", "0.1"])
    ax.set_yticks(ticks, ["−0.1", "0", "0.1"])
    ax.set_xlabel("Imputed PSI −\ncell-group mean", linespacing=1.0)
    ax.set_ylabel("Observed PSI −\ncell-group pseudobulk", linespacing=1.0)
    _italic(cfg, ax.set_title(f"{_gene('Gria2')} flip, single cells", fontsize=fs, pad=3))

    # Cells, the within-group r and the pseudobulk label
    r = np.corrcoef(df.predicted_departure, df.observed_departure)[0, 1]
    ax.text(0.04, 0.96, f"{len(df):,} cells\nwithin-group $r$ {r:.2f}", transform=ax.transAxes, ha="left", va="top",
            fontsize=sm, color=ink, linespacing=1.1)
    ax.text(lim, -0.006, "pseudobulk", ha="right", va="top", fontsize=sm, color=color(cfg, "scvi"))


def _gria2_source(cfg):
    """Source data of panel 2b."""
    df = _gria2_cells(cfg)
    return {"Fig2b_gria2_cells": df.drop(columns=["k"]).rename(columns={"n": "reads"}),
            "Fig2b_gria2_deciles": _gria2_deciles(df)}


# ----------------------------------------------------------------------------------------------------------------------
# 2a known switches across cell groups
# ----------------------------------------------------------------------------------------------------------------------

def _group_class(cfg):
    """The class of each AB cell group (cluster name): the majority broad cell type of its TEST cells."""
    z = _cells(cfg)
    broad = pd.Series(z["typ"]).str.split(" | ", regex=False).str[1].map(CLASS_OF).fillna("non-neuronal")
    t = pd.DataFrame({"group": z["sub"], "cls": broad.values})
    g = t.groupby("group").cls.agg(lambda s: s.value_counts().index[0])
    n = t.groupby("group").size()
    share = t.groupby("group").cls.agg(lambda s: s.value_counts().iloc[0] / len(s))
    return pd.DataFrame({"class": g, "test_cells": n, "class_share": share})


def _switch_groups(cfg):
    """Per ATSE and cell group: the median over donor splits x replicates of the decoder's half-A group prediction, the
    raw half-A pseudobulk and the half-B observed junction usage, for groups that qualify (>= 10 observing cells in both
    halves) in >= 30 of the 60 splits."""
    V = pd.concat([read_table(_inp(cfg, "switch_values", rep=r)) for r in (1, 2, 3)])
    V = V[V.event.isin(F_EVENTS) & (V.set == "primary")]
    g = V.groupby(["event", "sub"])
    T = (g[["dec", "raw", "truth"]].median().join(g.size().rename("splits")).reset_index()
         .rename(columns={"sub": "group"}))
    T = T[T.splits >= F_MIN_SPLITS]
    return T.merge(_group_class(cfg), left_on="group", right_index=True, how="left")


# The column blocks (the inhibitory block also holds hippocampal groups)
BLOCKS = ["excitatory, cortex", "hippocampus", "inhibitory", "non-neuronal"]
BLOCK_LABEL = {"hippocampus": "excitatory, hippocampus"}


def _block(gname, cls):
    """The column block of a cell group: excitatory groups split into cortex and hippocampus (CA*, DG)."""
    if cls == "excitatory":
        return "hippocampus" if gname.startswith("CA") or gname == "DG" else "excitatory, cortex"
    return cls


def _switch_order(T):
    """The columns: blocks, then within a block by the mean observed usage over the ATSEs."""
    m = T.groupby(["class", "group"]).truth.mean().reset_index()
    m["c"] = [BLOCKS.index(_block(g_, c_)) for g_, c_ in zip(m.group, m["class"])]
    return list(m.sort_values(["c", "truth"]).group)


MM_PT = 72 / 25.4
# Row labels name the junction each row plots: the inclusion junction of the exon. Nrxn2 / Nrxn3 SS4 (+ strand):
# upstream exon to SS4. Nrxn1 SS4 (- strand): SS4 to the downstream exon. Gria2 (- strand): chr3_80689351_80690403, from
# the 3' exon of the 115-nt mutually exclusive pair (chr3:80690404-80690518) to the next exon, in a 7-junction ATSE.
# That exon is flip (its translation is TPVNLAVLKLSEQGVLDKLKNKWWYDKGECGAKDSGSK); the 5' exon (chr3:80691320-80691434)
# is flop (NAVN...GSGGGDSK).
ROW_LABEL = {"Nrxn1 SS4": "$\\mathsf{Nrxn1}$ SS4\ninclusion", "Nrxn2 SS4": "$\\mathsf{Nrxn2}$ SS4\ninclusion",
             "Nrxn3 SS4": "$\\mathsf{Nrxn3}$ SS4\ninclusion", "Gria2 flip/flop": "$\\mathsf{Gria2}$ flip"}


def _gene(g):
    """A gene symbol in italics (mathtext, drawn in the figure's own font by _italic)."""
    return f"$\\mathsf{{{g}}}$"


def _italic(cfg, t):
    """Draw text t (with $\\mathsf{...}$ gene symbols) with mathtext set to the figure's font, so the symbol is the same
    face in italics. rm is italic too: the digits of a symbol (Nrxn1) are drawn from rm."""
    fam = FontProperties(family=cfg["style"]["font"]["family"]).get_name()
    rc = {"mathtext.fontset": "custom", "mathtext.rm": fam + ":italic", "mathtext.it": fam + ":italic",
          "mathtext.bf": fam + ":bold"}

    def draw(orig, renderer):
        """The text's own draw, inside the italic mathtext settings."""
        with matplotlib.rc_context(rc):
            orig(renderer)
    t.draw = functools.partial(draw, t.draw)
    return t


def _arc(ax, t_, xa, xb, base, height, **kw):
    """A junction arc from xa to xb, above (height > 0) or below (height < 0) the exon boxes."""
    ax.plot((xa + xb) / 2 - (xb - xa) / 2 * np.cos(t_), base + height * np.sin(t_), solid_capstyle="butt", **kw)


def _exons(cfg, ax, ex, y0, h):
    """Exon boxes (start, end, fill, label) on an intron line."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    gray, light = resolve_color(cfg, "gray"), resolve_color(cfg, "light_gray")
    ax.plot([ex[0][1], ex[-1][0]], [y0 + h / 2] * 2, color=light, lw=0.6, zorder=1)
    for a, b, fc, t in ex:
        ax.add_patch(Rectangle((a, y0), b - a, h, facecolor=fc, edgecolor=gray, lw=0.5, zorder=2))
        if t:
            ax.text((a + b) / 2, y0 + h / 2, t, ha="center", va="center", fontsize=sm, color=ink, zorder=3)


def _cartoon_text(cfg, ax, x, y, s_, **kw):
    """Small text of the ATSE drawing, gene symbols in italics."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    return _italic(cfg, ax.text(x, y, s_, fontsize=sm, color=kw.pop("color", ink), **kw))


def _nrxn_cartoon(cfg, ax, t_, y0, h, alt):
    """The Nrxn SS4 ATSE: upstream exon, the 90-nt SS4 exon and the downstream exon, the inclusion junctions above
    (labeled with the rows that plot them) and the skipping junction below."""
    ink, gray = resolve_color(cfg, "ink"), resolve_color(cfg, "gray")
    light = resolve_color(cfg, "light_gray")
    ex = [(2.0, 10.0, "white", ""), (21.0, 28.0, alt, "SS4"), (39.0, 47.0, "white", "")]
    _exons(cfg, ax, ex, y0, h)
    _cartoon_text(cfg, ax, 0.5, 20.6, f"{_gene('Nrxn1')}, {_gene('Nrxn2')}, {_gene('Nrxn3')} SS4: same structure",
                  ha="left", va="top")

    # Inclusion junctions (upstream and downstream side) above, skipping below
    _arc(ax, t_, ex[0][1], ex[1][0], y0 + h, 4.2, color=ink, lw=1.4, zorder=3)
    _arc(ax, t_, ex[1][1], ex[2][0], y0 + h, 4.2, color=ink, lw=1.4, zorder=3)
    _arc(ax, t_, ex[0][1], ex[2][0], y0, -3.6, color=light, lw=1.0, zorder=3)

    # Every paralog has all three junctions: the labels say which inclusion junction each row plots
    _cartoon_text(cfg, ax, (ex[0][1] + ex[1][0]) / 2, y0 + h + 4.7, f"plotted for\n{_gene('Nrxn2')}, {_gene('Nrxn3')}",
                  ha="center", va="bottom", linespacing=1.3)
    _cartoon_text(cfg, ax, (ex[1][1] + ex[2][0]) / 2, y0 + h + 4.7, f"plotted for\n{_gene('Nrxn1')}", ha="center",
                  va="bottom", linespacing=1.3)
    _cartoon_text(cfg, ax, (ex[0][1] + ex[2][0]) / 2, y0 - 3.9, "skipping", ha="center", va="top", color=gray)


def _gria2_cartoon(cfg, ax, t_, y0, h, alt):
    """The Gria2 flip/flop ATSE: seven junctions on five exons (upstream exon, a 41-nt exon, flop, flip, downstream
    exon), the plotted junction (flip to the downstream exon) thick."""
    ink, light = resolve_color(cfg, "ink"), resolve_color(cfg, "light_gray")
    U, X, FL, FI, D = (56.0, 62.0), (67.0, 69.0), (74.0, 80.5), (86.0, 92.5), (99.5, 105.5)
    _exons(cfg, ax, [(*U, "white", ""), (*X, "white", ""), (*FL, alt, "flop"), (*FI, alt, "flip"), (*D, "white", "")],
           y0, h)
    _cartoon_text(cfg, ax, 55.0, 20.6, f"{_gene('Gria2')} flip/flop: one ATSE, seven junctions", ha="left", va="top")

    # From the upstream exon, above
    for xb, hgt in ((X[0], 2.0), (FL[0], 3.6), (FI[0], 5.6)):
        _arc(ax, t_, U[1], xb, y0 + h, hgt, color=light, lw=0.8, zorder=3)

    # Below
    for xa, xb, hgt in ((X[1], FL[0], -2.0), (FL[1], FI[0], -2.0), (FL[1], D[0], -3.8)):
        _arc(ax, t_, xa, xb, y0, hgt, color=light, lw=0.8, zorder=3)

    # The plotted junction: flip to the downstream exon
    _arc(ax, t_, FI[1], D[0], y0 + h, 3.4, color=ink, lw=1.4, zorder=4)
    _cartoon_text(cfg, ax, (FI[1] + D[0]) / 2, y0 + h + 3.9, f"plotted for\n{_gene('Gria2')}", ha="center",
                  va="bottom", linespacing=1.3)


def _atse_cartoon(cfg, ax):
    """The two ATSEs of panel 2a, in transcript order (5' left): Nrxn SS4 and Gria2 flip/flop. Coordinates in mm
    of a 108 x 21 mm box."""
    alt = tint(resolve_color(cfg, "yellow"), 0.45)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 21)
    ax.set_axis_off()

    # Exon boxes 6 mm up (room for two-line arc labels)
    y0, h = 6.0, 2.6
    t_ = np.linspace(0, np.pi, 60)
    _nrxn_cartoon(cfg, ax, t_, y0, h, alt)
    _gria2_cartoon(cfg, ax, t_, y0, h, alt)


def _split_arrow(ax, x0, x1, y, gray):
    """A thin arrow of the donor-split drawing."""
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12", color=gray, lw=0.6,
                                shrinkA=0, shrinkB=0))


def _split_donors(cfg, ax, yA, yB):
    """The two donor halves, the test cells of one cell group and the 20 random splits."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    gray, light = resolve_color(cfg, "gray"), resolve_color(cfg, "light_gray")
    for y, half in ((yA, "half A"), (yB, "half B")):
        # Donors (mice)
        for k in range(3):
            ax.add_patch(Circle((1.6 + 2.6 * k, y), 0.9, facecolor=light, edgecolor="none"))
        ax.text(0.4, y + 1.6 if y == yA else y - 1.6, half, ha="left", va="bottom" if y == yA else "top", fontsize=sm,
                color=ink)

        # Test cells of one cell group
        for k, (dx, dy) in enumerate(((0, 0.6), (0.9, -0.5), (1.8, 0.4))):
            ax.add_patch(Circle((13.0 + dx, y + dy), 0.45, facecolor=gray, edgecolor="none"))
        _split_arrow(ax, 8.6, 12.0, y, gray)
    ax.plot([0.2, 8.4], [(yA + yB) / 2] * 2, color=gray, lw=0.6, ls=(0, (2, 1.5)))
    ax.text(0.4, 0.3, "20 random donor splits", ha="left", va="bottom", fontsize=sm, color=ink)
    ax.text(10.6, (yA + yB) / 2, "one cell group", ha="left", va="center", fontsize=sm, color=gray)


def _split_schematic(cfg, ax, dec_color, obs_color):
    """The donor-split design of panel 2a, drawn with the panel's own markers so it is also the key. Half A: test cells
    of one cell group, SpliceVI with the ATSE hidden from the encoder, decoded PSI per cell, read-weighted mean per
    group (filled point). Half B: the same group's test cells, reads pooled, observed PSI (open point). The two are
    compared across cell groups (r), over 20 random donor splits. Coordinates in mm of a 64 x 27 mm box."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    gray, light = resolve_color(cfg, "gray"), resolve_color(cfg, "light_gray")
    ax.set_xlim(0, 64)
    ax.set_ylim(0, 27)
    ax.set_axis_off()
    yA, yB = 19.5, 8.0
    _split_donors(cfg, ax, yA, yB)

    # Half A: SpliceVI with the ATSE hidden from the encoder, decoded PSI per cell, read-weighted mean per group
    _split_arrow(ax, 15.6, 18.6, yA, gray)
    ax.add_patch(FancyBboxPatch((18.6, yA - 1.8), 10.0, 3.6, boxstyle="round,pad=0,rounding_size=0.5",
                                facecolor="white", edgecolor=dec_color, lw=0.6))
    ax.text(23.6, yA, "SpliceVI", ha="center", va="center", fontsize=sm, color=ink)
    ax.text(23.6, yA + 2.3, "ATSE masked from encoder", ha="center", va="bottom", fontsize=sm, color=gray)
    _split_arrow(ax, 28.6, 39.0, yA, gray)
    ax.text(29.4, yA - 0.6, "PSI per cell", ha="left", va="top", fontsize=sm, color=gray)
    ax.plot([40.0], [yA], linestyle="none", marker="o", markersize=2.2, color=dec_color, markeredgewidth=0)
    ax.text(41.6, yA, "mean per cell group\n(read-weighted)", ha="left", va="center", fontsize=sm, color=ink,
            linespacing=1.0)

    # Half B: reads pooled, observed PSI
    _split_arrow(ax, 15.6, 39.0, yB, gray)
    ax.text(27.0, yB + 0.6, "reads pooled", ha="center", va="bottom", fontsize=sm, color=gray)
    ax.plot([40.0], [yB], linestyle="none", marker="o", markersize=3.0, markerfacecolor="white",
            markeredgecolor=obs_color, markeredgewidth=0.6)
    ax.text(41.6, yB, "observed PSI", ha="left", va="center", fontsize=sm, color=ink)

    # Compared across cell groups
    ax.plot([40.0, 40.0], [yB + 1.2, yA - 1.2], color=light, lw=0.5)
    ax.text(41.6, (yA + yB) / 2, "Pearson $r$ across\ncell groups", ha="left", va="center", fontsize=sm, color=ink,
            linespacing=1.0)


def _switch_row(cfg, ax, t, x, order, cls, dec, obs, last):
    """One ATSE's row: half-B observed (open) and half-A decoder (filled) per cell group, joined by a line, with the
    block separators."""
    xs = t.group.map(x).values
    ax.vlines(xs, np.minimum(t.dec, t.truth), np.maximum(t.dec, t.truth), color=color(cfg, "connector"), lw=0.5,
              zorder=1)
    ax.plot(xs, t.truth, linestyle="none", marker="o", markersize=3.0, markerfacecolor="white", markeredgecolor=obs,
            markeredgewidth=0.6, zorder=2, clip_on=False)
    ax.plot(xs, t.dec, linestyle="none", marker="o", markersize=2.2, color=dec["color"], markeredgewidth=0, zorder=3,
            clip_on=False)

    # Axes, with headroom so markers at 0 are not cut
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(-0.07, 0.72)
    ax.set_yticks([0, 0.5], ["0", "0.5"])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(last)

    # Block separators
    for b in range(1, len(BLOCKS)):
        edge = [i for i, gname in enumerate(order) if cls[gname] == BLOCKS[b]]
        if edge:
            ax.axvline(edge[0] - 0.5, color=color(cfg, "connector"), lw=cfg["style"]["line"]["reference_pt"], zorder=0)


def _switch_row_labels(cfg, ax, ev, r, dec):
    """The row's ATSE label, its PSI axis label and the decoder's r on the right."""
    sm, fs, ink = cfg["style"]["font"]["small_pt"], cfg["style"]["font"]["size_pt"], resolve_color(cfg, "ink")
    _italic(cfg, ax.annotate(ROW_LABEL[ev], xy=(0, 0.5), xycoords="axes fraction", xytext=(-9.0 * MM_PT, 0),
                             textcoords="offset points", ha="right", va="center", fontsize=fs, color=ink,
                             linespacing=1.0))
    ax.annotate("PSI", xy=(0, 0.5), xycoords="axes fraction", xytext=(-6.6 * MM_PT, 0), textcoords="offset points",
                ha="center", va="center", rotation=90, fontsize=sm, color=ink)
    ax.text(1.01, 0.5, f"$r$ {r:.2f}", transform=ax.transAxes, ha="left", va="center", fontsize=sm, color=dec["color"])


def _block_labels(cfg, top, order, cls):
    """The block labels above the top row (a block of a few columns is labeled from its right edge)."""
    sm, ink = cfg["style"]["font"]["small_pt"], resolve_color(cfg, "ink")
    for c in BLOCKS:
        idx = [i for i, gname in enumerate(order) if cls[gname] == c]
        if idx:
            wide = len(idx) >= 4
            top.text((idx[0] + idx[-1]) / 2 if wide else idx[-1] + 0.3, 1.12, f"{BLOCK_LABEL.get(c, c)} ({len(idx)})",
                     ha="center" if wide else "right", va="bottom", fontsize=sm, color=ink,
                     transform=top.get_xaxis_transform())
            top.plot([idx[0] - 0.3, idx[-1] + 0.3], [1.08, 1.08], color=ink, lw=0.5,
                     transform=top.get_xaxis_transform(), clip_on=False)


def panel_switches(cfg, fig):
    """Known neuronal switches across AB cell groups (cluster names): the decoder from donor half A (filled) and the
    observed usage in donor half B (open), medians over 20 donor splits x 3 replicates; r = across groups, the median
    over splits x replicates."""
    T = _switch_groups(cfg)
    order = _switch_order(T)
    R = _switch_r_table(cfg).set_index(["event", "method"])
    sm = cfg["style"]["font"]["small_pt"]
    W, H = container_mm(fig)

    # TOP: the ATSE drawings and the donor-split schematic, then the class labels
    LEFT, RIGHT, LABELS, TOP, GAP = 25.0, 11.0, 23.0, 31.0, 1.4
    sh = (H - LABELS - TOP - GAP * (len(F_EVENTS) - 1)) / len(F_EVENTS)
    x = {gname: i for i, gname in enumerate(order)}
    dec, obs = method_style(cfg, "splicevi"), resolve_color(cfg, "ink")
    cls = T.drop_duplicates("group").set_index("group")["class"]
    cls = pd.Series({g_: _block(g_, c_) for g_, c_ in cls.items()})

    # One row per ATSE
    axes = []
    for k, ev in enumerate(F_EVENTS):
        y0 = H - TOP - (k + 1) * sh - k * GAP
        ax = axes_in(sub_slot(fig, LEFT, y0, W - LEFT - RIGHT, sh), (0, 0, 0, 0))
        axes.append(ax)
        _switch_row(cfg, ax, T[T.event == ev], x, order, cls, dec, obs, k == len(F_EVENTS) - 1)
        _switch_row_labels(cfg, ax, ev, R.loc[(ev, "decoder"), "median_r"], dec)

    # The cell-group names under the last row, the block labels above the first
    axes[-1].set_xticks(range(len(order)), order, rotation=90, fontsize=sm)
    axes[-1].tick_params(axis="x", length=1.5, pad=1)
    _block_labels(cfg, axes[0], order, cls)

    # The donor-split schematic (the key) and the ATSE drawings (4.5 mm from the left: clear of the panel letter)
    _split_schematic(cfg, axes_in(sub_slot(fig, 114.0, H - 27.0, W - 114.0, 27.0), (0, 0, 0, 0)), dec["color"], obs)
    _atse_cartoon(cfg, axes_in(sub_slot(fig, 4.5, H - 21.0, 108.0, 21.0), (0, 0, 0, 0)))


def _switches_source(cfg):
    """Source data of panel 2a."""
    T = _switch_groups(cfg)
    return {"Fig2a_switch_groups": T.assign(column=T.group.map({g_: i for i, g_ in enumerate(_switch_order(T))}))
            .sort_values(["event", "column"]),
            "Fig2a_group_class": _group_class(cfg).reset_index(),
            **_switch_r_source(cfg)}


PANELS = {"2a": panel_switches, "2b": panel_gria2, "2c": panel_unseen}
SOURCE_DATA = {"2a": _switches_source, "2b": _gria2_source, "2c": _unseen_source}
