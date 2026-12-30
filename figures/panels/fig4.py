"""Figure 4: cell-type splicing in a sparse nuclei atlas (EasySci). SpliceVI's DS junctions between 11 EasySci cell
types (55 pairs) are checked on nuclei no model saw (the unseen nuclei), mostly where LeafCutter cannot test.

Panels: a, the transfer model's decoded PSI closer to EasySci than to AB (drawn by fig3.panel_closer_to_easysci); b,
the ATSEs LeafCutter can test per pair; c, SpliceVI's dPSI against the unseen nuclei's raw dPSI; d, the DS junctions
LeafCutter could not test, validated by the unseen nuclei; e, SpliceVI against a quasi-binomial pseudobulk test at the
same number of DS junctions per pair; f, the Prkg1 example. DS junctions are counted with read support (at least 3
metacells with reads in both cell types).

The functions shared with the EasySci supplementary figures (figS_easysci_data.py, figS_slain1.py) and with Figure 3
and S_dsde_settings live here: the validation table reader (_heldout), the pair-group scatter (sign_by_group), the
dPSI-against-raw scatter (vs_raw), the count-test scatter (count_test_scatter), the per-animal example plot
(example_axis) and the ATSE drawing (atse_diagram). Inputs: inputs.easysci in config/figure_inputs.yaml.
"""
import json
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from evaluate.easysci.validation_tables import entered_share
from figures.style import (axes_in, color, container_mm, gene, method_style, reference_line, resolve_color, strip,
                           sub_slot, two_axes)

FIG = "4"
THRESHOLD = "FDR 0.05"
DS_SETTINGS = ("dm_posterior_mean", "dm_posterior_sample")   # in panel order, run folders in inputs.easysci.ds_runs
MIN_IN_VALIDATION = 10   # pairs with fewer DS junctions entering validation are too noisy to show
SIZE_GROUPS = {"both large": "2 abundant types", "one small": "1 rare type", "both small": "2 rare types"}
SIZE_SHORT = {"both large": "2 abundant", "one small": "1 rare", "both small": "2 rare"}   # narrow panels
SIZE_TITLE = "Cell types in pair\n(rare: < 500 metacells)"   # what rare means, on every panel with size groups
OBS_BINS = ["0", "1-2", "3-9", "10+"]
CHECK_LABEL = {"sign": "Sign agreement", "confirmed": "DS junctions validated"}   # check -> axis wording (the data key
                                                                                 # stays "confirmed")
# The groups of vs_raw (Figure 4c, S_easysci_data f, g), drawn in this order
CALL_GROUPS = [("Neither", "connector", 1.5),
               ("LeafCutter only", "leafcutter", 3),
               ("Both", "significant_in_both", 3),
               ("SpliceVI only", "splicevi_only", 7)]
SIZE_KEYS = (1, 10, 100)   # ATSE reads per animal shown in the dot-size key
DIAGRAM_H = 13.0   # mm above an example's axes for its ATSE drawing
CELL_TYPE_SHORT = {"Cortical_projection_neurons": "Cortical\nprojection",
                   "Cerebellum_granule_neurons": "Cerebellum\ngranule",
                   "Dentate_gyrus_neurons": "Dentate\ngyrus",
                   "Interbrain_and_midbrain_neurons": "Interbrain,\nmidbrain"}


# ----------------------------------------------------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------------------------------------------------

def _es(cfg, key, model=None, run=None):
    """The path of an inputs.easysci file, with {model} and {run} filled in when a model is given."""
    e = cfg["inputs"]["easysci"]
    return os.path.join(e["dir"], e[key].format(model=model, run=run) if model else e[key])


def _heldout(cfg, key, model, setting, check="sign"):
    """A validation table (validate_ds_junctions.py) of a model and DS setting, at FDR 0.05. With check="confirmed",
    the table of the run that also wrote the validated shares (inputs.easysci.confirmed_dir) is read and the
    validated shares are put in the sign-agreement columns, so every panel reads one column name for either measure."""
    e = cfg["inputs"]["easysci"]
    if check == "confirmed":
        path = os.path.join(e["confirmed_dir"], e[key].format(model=e["models"][model], run=e["ds_runs"][setting]))
        table = pd.read_csv(path, sep="\t")

        # The validated share of each group goes into that group's sign-agreement column
        confirmed = [c for c in table.columns
                     if c.split("_")[0] in ("testable", "untestable", "baseline", "all") and c.endswith("_confirmed")]
        for c in confirmed:
            table[c[:-len("_confirmed")] + "_sign_agree"] = table[c]
        if "confirmed" in table.columns:   # the table by read support
            table["sign_agree"] = table["confirmed"]
    else:
        table = pd.read_csv(_es(cfg, key, e["models"][model], e["ds_runs"][setting]), sep="\t")
    return table[table.threshold == THRESHOLD]


def _size(group):
    """both large / one small / both small, from a pair group of figure4_tables.py."""
    return "both large" if group == "both large" else ("one small" if group.startswith("one small") else "both small")


def _diagrams(cfg):
    """The ATSE drawings of the examples (example_atse_diagrams.py), or {} when the input is not set."""
    e = cfg["inputs"]["easysci"]
    name = e.get("example_diagrams")
    if not name:
        return {}
    with open(os.path.join(e["dir"], name)) as handle:
        return json.load(handle)


# ----------------------------------------------------------------------------------------------------------------------
# Panels b and d: LeafCutter's coverage and the DS junctions it could not test
# ----------------------------------------------------------------------------------------------------------------------

def panel_4a(cfg, fig):
    """Panel b: the ATSEs LeafCutter could test per cell-type pair (training nuclei), by how many of the two cell types
    are rare (< 500 training metacells), symlog axis, median printed. Input: inputs.easysci.leafcutter_by_pair."""
    lc = pd.read_csv(_es(cfg, "leafcutter_by_pair"), sep="\t")
    lc["size"] = lc.group.map(_size)
    ax = axes_in(fig, (15, 13, 2, 3))
    rng = np.random.default_rng(0)
    fs = cfg["style"]["font"]["small_pt"]

    # One strip per size group, with its median printed beside it
    for i, g in enumerate(SIZE_GROUPS):
        v = lc[lc["size"] == g].events_tested
        strip(cfg, ax, i, v, "leafcutter", rng)
        ax.text(i + 0.3, np.median(v), f"{np.median(v):g}", ha="left", va="center", fontsize=fs)

    # Axes
    ax.set_yscale("symlog", linthresh=1, linscale=0.5)
    ax.set_yticks([0, 1, 10, 100, 1000], ["0", "1", "10", "100", "1,000"])
    ax.set_ylim(-0.1, 4000)
    ax.set_xticks(range(len(SIZE_SHORT)), [v.replace(" ", "\n") for v in SIZE_SHORT.values()], linespacing=1.0)
    ax.set_xlim(-0.5, len(SIZE_GROUPS) - 0.3)
    ax.set_xlabel(SIZE_TITLE, linespacing=1.0)
    ax.set_ylabel("ATSEs LeafCutter\ncan test per pair", linespacing=1.0)


def sign_by_group(cfg, fig, fig_id, pid, models, check="sign"):
    """Sign agreement (or the validated share) on the unseen nuclei by cell-type pair group, one strip per model (dots =
    pairs with at least MIN_IN_VALIDATION DS junctions entering validation, bar = median) beside its depth-matched
    baseline of junctions not DS. Left the DS posterior mean, right the posterior sample. models = style keys of
    inputs.easysci.models, models without results are left out."""
    pg = pd.read_csv(_es(cfg, "pair_groups"), sep="\t")[["pair", "group"]]
    groups = list(cfg["labels"]["easysci_pair_groups"])
    folders, runs = cfg["inputs"]["easysci"]["models"], cfg["inputs"]["easysci"]["ds_runs"]
    models = [m for m in models
              if os.path.exists(_es(cfg, "ds_heldout_support3", folders[m], runs["dm_posterior_mean"]))]
    fs = cfg["style"]["font"]["small_pt"]
    axes = two_axes(cfg, fig, fig_id, pid, gap_mm=6, pad=(12.5, 15, 2, 6))
    w = 0.76 / len(models)

    for k, (ax, setting) in enumerate(zip(axes, DS_SETTINGS)):
        rng = np.random.default_rng(0)

        # Per model and pair group, the baseline strip and the model's strip
        for j, m in enumerate(models):
            d = _heldout(cfg, "ds_heldout_support3", m, setting, check=check).merge(pg, on="pair")
            d = d[d.untestable_n_checkable >= MIN_IN_VALIDATION]
            for i, g in enumerate(groups):
                s = d[d.group == g]
                x = i + (j - (len(models) - 1) / 2) * w
                strip(cfg, ax, x, s.baseline_sign_agree, "baseline", rng, width=w * 0.84,
                      label="Not DS, depth-matched" if i == 0 and j == 0 and k == 0 else None)
                strip(cfg, ax, x, s.untestable_sign_agree, m, rng, width=w * 0.84,
                      label=method_style(cfg, m)["label"] if i == 0 and k == 0 else None)

        # Chance for sign agreement (the validated share has no simple chance level)
        if check == "sign":
            reference_line(cfg, ax, y=0.5)

        # Axes
        ax.set_xticks(range(len(groups)),
                      [cfg["labels"]["easysci_pair_groups"][g].replace("\n", " ") for g in groups],
                      fontsize=fs, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(0.3 if check == "sign" else 0, 1.02)
        ax.set_title(method_style(cfg, setting)["label"], fontsize=fs, pad=2)
        if k == 0:
            ax.set_ylabel(f"{CHECK_LABEL[check]},\nunseen nuclei", linespacing=1.1)
        else:
            ax.set_yticklabels([])

    axes[0].legend(loc="lower left", fontsize=fs, handlelength=0.8, ncol=len(models) + 1, bbox_to_anchor=(0, 1.07),
                   borderaxespad=0, columnspacing=0.8)


def _untestable_values(cfg, d):
    """The values panel d plots per pair: the sign agreement of the validation table, or (untestable_metric
    "confirmed") the validated shares of figure4_confirmed.py for the same pairs."""
    metric = cfg["figures"][FIG].get("untestable_metric", "sign")
    if metric != "confirmed":
        return d, metric

    # The validated shares, for the same pairs and with the same sign agreement as the validation table
    c = pd.read_csv(_es(cfg, "untestable_confirmed"), sep="\t").set_index("pair")
    assert set(c.index) == set(d.pair)
    assert np.allclose(c.loc[d.pair, "sign_calls"].values, d.untestable_sign_agree.values)

    d = d.assign(untestable_sign_agree=c.loc[d.pair, "conf10_calls"].values,
                 baseline_sign_agree=c.loc[d.pair, "conf10_uncalled"].values)
    return d, metric


def panel_4b(cfg, fig):
    """Panel d: SpliceVI (the main model, DM posterior sample, FDR 0.05) on the unseen nuclei. Per cell-type pair
    with at least 10 DS junctions entering validation, the validated share of its read-supported DS junctions LeafCutter
    could not test, joined by a thin line to the same pair's junctions not DS of the same read depth (gray); short
    ticks = medians; pairs grouped by how many of the two cell types are rare. Inputs: inputs.easysci
    ds_heldout_support3, pair_groups, untestable_confirmed."""
    pg = pd.read_csv(_es(cfg, "pair_groups"), sep="\t")[["pair", "group"]]
    model = cfg["figures"][FIG].get("models", ["transfer_finetuned_decoders"])[0]
    d = _heldout(cfg, "ds_heldout_support3", model, "dm_posterior_sample").merge(pg, on="pair")
    d = d[d.untestable_n_checkable >= MIN_IN_VALIDATION].assign(size=lambda x: x.group.map(_size))
    d, metric = _untestable_values(cfg, d)

    fs = cfg["style"]["font"]["small_pt"]
    ax = axes_in(fig, (11, 13, 2, 8))
    gray, teal, link = resolve_color(cfg, "gray"), color(cfg, model), resolve_color(cfg, "light_gray")
    rng = np.random.default_rng(0)

    # Per size group: each pair's baseline and DS junctions joined by a line, and the two medians
    for i, g in enumerate(SIZE_GROUPS):
        s = d[d["size"] == g]
        j = rng.uniform(-0.06, 0.06, len(s))
        xb, xs = i - 0.18 + j, i + 0.18 + j
        for a, b, y0, y1 in zip(xb, xs, s.baseline_sign_agree, s.untestable_sign_agree):
            ax.plot([a, b], [y0, y1], color=link, lw=0.4, zorder=1)
        for x, v, c in ((xb, s.baseline_sign_agree, gray), (xs, s.untestable_sign_agree, teal)):
            ax.scatter(x, v, s=5, color=c, lw=0, zorder=4)
            ax.plot([x.mean() - 0.13, x.mean() + 0.13] if len(x) else [],
                    [np.median(v)] * 2 if len(x) else [],
                    color=c, lw=1.2, zorder=3, solid_capstyle="butt")

    # Chance for sign agreement (the validated share has no simple chance level)
    if metric == "sign":
        reference_line(cfg, ax, y=0.5)

    # Axes
    n = d["size"].value_counts()
    ax.set_xticks(range(len(SIZE_GROUPS)), [f"{lab}\n{n.get(g, 0)} pairs" for g, lab in SIZE_SHORT.items()],
                  linespacing=1.0)
    ax.set_xlim(-0.55, len(SIZE_GROUPS) - 0.45)
    lo = np.floor((min(d.baseline_sign_agree.min(), d.untestable_sign_agree.min()) - 0.02) * 10) / 10
    ax.set_ylim(lo, 1.04)
    ax.set_xlabel(SIZE_TITLE.replace("\n", " "))
    ax.set_ylabel("DS junctions validated\nby unseen nuclei" if metric == "confirmed"
                  else "Sign agreement\nwith unseen nuclei", linespacing=1.0)

    # Legend above the axes
    handles = [Line2D([], [], ls="none", marker="o", ms=2.5, color=teal,
                      label="SpliceVI DS junctions LeafCutter could not test"),
               Line2D([], [], ls="none", marker="o", ms=2.5, color=gray, label="Junctions not DS, same read depth")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0, fontsize=fs,
              handletextpad=0.2, ncol=1)


# ----------------------------------------------------------------------------------------------------------------------
# Panel c: dPSI against the unseen nuclei's raw dPSI
# ----------------------------------------------------------------------------------------------------------------------

def _call_group(d):
    """Which method finds each intron DS: Both, SpliceVI only, LeafCutter only or Neither."""
    sv, lc = d.splicevi_call.astype(bool), d.leafcutter_call.astype(bool)
    return np.select([sv & lc, sv & ~lc, ~sv & lc], ["Both", "SpliceVI only", "LeafCutter only"], "Neither")


def vs_raw(cfg, fig, method, lab, table="leafcutter_vs_splicevi", title=None, check="sign"):
    """A method's dPSI against the pooled raw dPSI, for introns LeafCutter tested with enough raw reads in both cell
    types, colored by which method finds the intron DS; per group the r and the sign agreement (or the validated share)
    with the raw reads. table = the inputs.easysci key of the comparison table (leafcutter_vs_splicevi: DS posterior
    mean, _dmsample: posterior sample)."""
    fc = cfg["inputs"]["easysci"]
    src = fc.get("raw_reads", "unseen")
    min_reads = fc.get("min_raw_reads", 5)
    d = pd.read_csv(_es(cfg, table), sep="\t")
    d = d[(d[f"reads_A_{src}"] >= min_reads) & (d[f"reads_B_{src}"] >= min_reads)]
    d = d.assign(grp=_call_group(d), x=d[f"raw_dpsi_{src}"], y=d[f"{method}_dpsi"])
    ax = axes_in(fig, (10, 8, 2, 2.5))

    # One scatter per group, and its r and agreement for the corner text
    lines = []
    for g, key, sz in CALL_GROUPS:
        s = d[d.grp == g]
        edge = dict(edgecolor="white", lw=0.3, alpha=0.9) if g == "SpliceVI only" else dict(lw=0, alpha=0.6)
        ax.scatter(s.x, s.y, s=sz, color=color(cfg, key), label=f"{g} ({len(s):,})", rasterized=True, **edge)
        if g != "Neither" and len(s) > 2:
            if check == "confirmed":   # the unseen dPSI is at least 0.1 in the estimate's direction
                share = (np.sign(s.y) * s.x >= 0.1).mean()
            else:
                share = (np.sign(s.x) == np.sign(s.y)).mean()
            measure = "validated" if check == "confirmed" else "sign"
            lines.append(f"{g}: r {np.corrcoef(s.x, s.y)[0, 1]:.2f}, {measure} {share * 100:.0f}%")
    ax.text(0.03, 0.97, "\n".join(lines[::-1]), transform=ax.transAxes, va="top",
            fontsize=cfg["style"]["font"]["small_pt"])

    # Diagonal and square axes
    ax.axline((0, 0), slope=1, color=color(cfg, "full_depth"), lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.set_xlabel(f"Raw ΔPSI, {'unseen' if src == 'unseen' else 'training'} nuclei")
    ax.set_ylabel(f"{lab} ΔPSI")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ticks = [-1, -0.5, 0, 0.5, 1]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right", fontsize=cfg["style"]["font"]["small_pt"], handletextpad=0.1, markerscale=2)
    if title:
        ax.set_title(title, fontsize=cfg["style"]["font"]["small_pt"], pad=2)


def panel_4c(cfg, fig):
    """Panel c: SpliceVI against reads it never saw. SpliceVI's dPSI (main model, DS posterior mean) against the pooled
    raw dPSI of the unseen nuclei, for introns LeafCutter tested with at least 5 raw ATSE reads in each cell type,
    colored by which method finds the intron DS, with r and the validated share per group. Input:
    inputs.easysci.leafcutter_vs_splicevi (raw source and read minimum: raw_reads, min_raw_reads)."""
    vs_raw(cfg, fig, "splicevi", "SpliceVI", check=cfg["figures"][FIG].get("c_check", "sign"))


# ----------------------------------------------------------------------------------------------------------------------
# Panel e: SpliceVI against the pseudobulk count test
# ----------------------------------------------------------------------------------------------------------------------

def _validation_sign(d):
    """Per pair, the sign agreement over every DS junction entering validation (LeafCutter-testable or not), and their
    number."""
    entered = entered_share(d, "sign_agree")
    return pd.DataFrame({"pair": d.pair.values, "n": entered.entered.values, "sign": entered.share.values})


def panel_4d(cfg, fig):
    """Panel e: SpliceVI against a quasi-binomial pseudobulk test per junction (count_test.py) at the same number of DS
    junctions per pair (k = SpliceVI's DS junctions at FDR 0.05): per pair, the validated share of each method's DS
    junctions entering validation; diagonal = equal. View, DS setting and labels: figures."4" count_test_view,
    count_test_setting, count_test_metric, count_test_labels(_confirmed); the other view is S_easysci_validation d."""
    f4 = cfg["figures"][FIG]
    metric = f4.get("count_test_metric", "sign")
    count_test_scatter(cfg, fig,
                       f4.get("count_test_view", "support3"),
                       f4.get("count_test_setting", "dm_posterior_mean"),
                       labels=f4.get("count_test_labels_confirmed" if metric == "confirmed" else "count_test_labels"),
                       metric=metric,
                       axis_min=f4.get("count_test_confirmed_axis_min") if metric == "confirmed" else None)


def _count_test_pairs(cfg, key, main, view, setting, metric, check):
    """Per pair with enough DS junctions entering validation for both methods: SpliceVI's (sign_s) and the count
    test's (sign_c) sign agreement, or with metric "confirmed" their validated shares (figure4_confirmed.py)."""
    splicevi = _validation_sign(_heldout(cfg, key, main, setting, check=check))
    count_test = _validation_sign(_heldout(cfg, key, "count_test", setting, check=check))
    m = splicevi.merge(count_test, on="pair", suffixes=("_s", "_c"))
    m = m[(m.n_s >= MIN_IN_VALIDATION) & (m.n_c >= MIN_IN_VALIDATION)]
    if metric != "confirmed":
        return m

    # The validated shares, computed for the Figure 4e population only, for the same pairs and sign agreement
    assert view == "support3" and setting == "dm_posterior_sample", \
        "confirmed is computed for the Figure 4e population only"

    c = pd.read_csv(_es(cfg, "count_test_confirmed"), sep="\t")
    assert set(c.pair) == set(m.pair)
    assert np.allclose(c.set_index("pair").loc[m.pair, "sign_splicevi"].values, m.sign_s.values)

    m = m.merge(c[["pair", "conf10_splicevi", "conf10_count_test"]], on="pair")
    m["sign_s"], m["sign_c"] = m.conf10_splicevi, m.conf10_count_test
    return m


def count_test_scatter(cfg, fig, view, setting, axis_min=None, title_suffix="", labels=None, metric="sign",
                       check="sign", anchor=None):
    """The Figure 4e scatter for one view (support3 | all) and DS setting. Both axes start just below the lowest point
    (a multiple of 0.05) unless axis_min is given; the legend sits above the axes. labels = {pair: [text, x, y]}: pairs
    named in the plot, the text at (x, y) in data units with a leader line. anchor places the square axes in their slot
    (default centered)."""
    key = "ds_heldout_support3" if view == "support3" else "ds_heldout"
    main = cfg["inputs"]["easysci"].get("main_model", "joint")
    m = _count_test_pairs(cfg, key, main, view, setting, metric, check)
    fs = cfg["style"]["font"]["small_pt"]
    ax = axes_in(fig, (10, 8, 2, 13))

    # The diagonal from the lower axis limit
    lo = axis_min if axis_min is not None else np.floor((min(m.sign_c.min(), m.sign_s.min()) - 0.005) / 0.05) * 0.05
    hi = 1.005
    ax.plot([lo, hi], [lo, hi], color=color(cfg, "full_depth"), lw=cfg["style"]["line"]["reference_pt"],
            ls=(0, (3, 2)), zorder=1)

    # Pairs colored by how many of their cell types are rare
    st = method_style(cfg, main)
    pg = pd.read_csv(_es(cfg, "pair_groups"), sep="\t").set_index("pair").group
    size = m.pair.map(pg).str.extract(r"^(both large|one small|both small)")[0]
    for g, col in cfg["figures"][FIG]["count_test_size_colors"].items():
        s = m[size.values == g]
        ax.plot(s.sign_c, s.sign_s, ls="none", marker=st["marker"], ms=3, color=col, mew=0, alpha=0.9, zorder=2,
                label=f"{SIZE_SHORT[g]} ({len(s)})")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=fs, handletextpad=0.05, borderaxespad=0, ncol=3,
              columnspacing=0.6, title=SIZE_TITLE.replace("\n", " "), title_fontsize=fs, alignment="left")

    # Named pairs with leader lines
    for pair, (text, tx, ty) in (labels or {}).items():
        r = m[m.pair == pair]
        if len(r):
            ax.annotate(text, xy=(r.sign_c.iloc[0], r.sign_s.iloc[0]), xytext=(tx, ty), textcoords="data", fontsize=fs,
                        ha="left", va="top", linespacing=1.0, zorder=5,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=color(cfg, "connector"), shrinkA=0, shrinkB=2))

    # Square axes with the same ticks
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    step = 0.05 if 1 - lo <= 0.25 else 0.1
    ticks = np.round(np.arange(np.ceil(lo / step) * step, 1.0001, step), 2)
    tick_labels = [f"{t:.2f}" if step < 0.1 else f"{t:.1f}" for t in ticks]
    ax.set_xticks(ticks, tick_labels)
    ax.set_yticks(ticks, tick_labels)
    ax.set_aspect("equal", "box")
    if anchor:
        ax.set_anchor(anchor)

    # Labels and the title above the legend
    what = "DS junctions validated" if "confirmed" in (metric, check) else "sign agreement"
    ax.set_xlabel(f"Quasi-binomial pseudobulk test,\n{what}", linespacing=1.0)
    ax.set_ylabel(f"SpliceVI,\n{what}", linespacing=1.0)
    view = "read-supported DS junctions" if key == "ds_heldout_support3" else "all DS junctions"
    ax.annotate(f"Unseen nuclei, {view}{title_suffix}", xy=(0, 1), xycoords="axes fraction", xytext=(0, 17),
                textcoords="offset points", ha="left", va="bottom", fontsize=fs, linespacing=1.0)


# ----------------------------------------------------------------------------------------------------------------------
# Panel f: the example, and the ATSE drawing
# ----------------------------------------------------------------------------------------------------------------------

def _dot_size(reads):
    """Dot area for an animal's ATSE reads."""
    return 4 + 6 * np.sqrt(reads)


def _size_key(cfg, ax):
    """Empty scatters at the key's read counts, the same scale as the data (handles of a size legend)."""
    c = color(cfg, "easysci_data")
    return [ax.scatter([], [], s=_dot_size(n), facecolor="none", edgecolor=c, lw=0.5) for n in SIZE_KEYS]


def _example_legend(cfg, ax, legend, ncol, n_units):
    """The legend of example_axis: False, True (inside, left), "below" (under the axes, ncol columns), "right" (marks
    and a size key right of the axes), or "below_marks" / "below_sizes" (Figure 4f: the marks under the left plot, the
    size key under the right)."""
    fs = cfg["style"]["font"]["small_pt"]

    # Figure 4f: what the marks are under the left plot, the size key under the right
    if legend in ("below_marks", "below_sizes"):
        yb = -0.3 - (0.11 if n_units is not None else 0.0)   # one more tick-label line ("n = ...") above the legends
        if legend == "below_marks":
            ax.legend(loc="upper left", bbox_to_anchor=(-0.35, yb), fontsize=fs, handletextpad=0.2, borderaxespad=0,
                      labelspacing=0.4)
        else:
            ax.legend(_size_key(cfg, ax), [str(n) for n in SIZE_KEYS], title="Reads per mouse", title_fontsize=fs,
                      loc="upper left", bbox_to_anchor=(0.15, yb), fontsize=fs, handletextpad=0.2, borderaxespad=0,
                      labelspacing=0.5, ncol=3, columnspacing=0.8, alignment="left")
        return

    # Right of the axes: what the marks are, then the size key
    if legend == "right":
        leg = ax.legend(loc="upper left", bbox_to_anchor=(1.04, 1.0), fontsize=fs, handletextpad=0.2, borderaxespad=0,
                        labelspacing=0.5)
        ax.add_artist(leg)
        ax.legend(_size_key(cfg, ax), [str(n) for n in SIZE_KEYS], title="Reads per mouse", title_fontsize=fs,
                  loc="lower left", bbox_to_anchor=(1.04, 0.0), fontsize=fs, handletextpad=0.2, borderaxespad=0,
                  labelspacing=0.5, ncol=3, columnspacing=0.8, alignment="left")
        return

    # Inside or below: the size key joins the marks in one legend
    if legend:
        for n in SIZE_KEYS:
            ax.scatter([], [], s=_dot_size(n), facecolor="none", edgecolor=color(cfg, "easysci_data"), lw=0.5,
                       label=f"{n} read{'s' if n > 1 else ''} / mouse")
    if legend == "below":
        ax.legend(loc="upper left", fontsize=fs, handletextpad=0.1, borderaxespad=0, bbox_to_anchor=(0.0, -0.3),
                  ncol=ncol, columnspacing=1.2)
    elif legend:
        ax.legend(loc="center left", fontsize=fs, handletextpad=0.1, borderaxespad=0, bbox_to_anchor=(0.0, 0.5))


def example_axis(cfg, ax, t, rng, title="", legend=False, ylabel=True, ncol=3, n_units=None):
    """One junction of an example: PSI per animal in the training nuclei (filled) and the unseen nuclei (open) of the
    two cell types, dot area ~ ATSE reads, bar = SpliceVI's PSI. t = the junction's rows of the example trace table.
    legend: see _example_legend. n_units = {cell type: training metacells}, printed under each cell-type label."""
    fs = cfg["style"]["font"]["small_pt"]
    t = t[t.event_reads > 0]
    cts = list(dict.fromkeys(t.cell_type))
    main = cfg["inputs"]["easysci"].get("main_model", "joint")

    # Per cell type: the animals' PSI in both read sets, and SpliceVI's PSI as a bar
    for i, ct in enumerate(cts):
        for src, dx, filled in (("training nuclei", -0.17, True), ("unseen nuclei", 0.17, False)):
            s = t[(t.cell_type == ct) & (t.source == src)]
            ax.scatter(i + dx + rng.uniform(-0.07, 0.07, len(s)), s.psi, s=_dot_size(s.event_reads),
                       facecolor=color(cfg, "easysci_data") if filled else "none", edgecolor=color(cfg, "easysci_data"),
                       lw=0.5, alpha=0.75, zorder=2, label=f"EasySci, {src}" if i == 0 and legend else None)
        psi = t[t.cell_type == ct].splicevi_psi.iloc[0]
        ax.plot([i - 0.38, i + 0.38], [psi, psi], color=color(cfg, main), lw=1.6, zorder=3, solid_capstyle="butt",
                label="SpliceVI" if i == 0 and legend else None)

    # Cell-type labels (with the metacell numbers when given) and axes
    names = [CELL_TYPE_SHORT.get(c, c.replace("_neurons", "").replace("_", " "))
             + (f"\nn = {int(n_units[c]):,}" if n_units is not None else "") for c in cts]
    ax.set_xticks(range(len(cts)), names, fontsize=fs)
    ax.set_xlim(-0.6, len(cts) - 0.4)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title, fontsize=fs, pad=2)
    if ylabel:
        ax.set_ylabel("PSI")
    else:
        ax.set_yticklabels([])

    _example_legend(cfg, ax, legend, ncol, n_units)


def _exon_label(cfg, d, i, a, b, ln, names):
    """The label under an exon of an ATSE drawing: a given name, the annotation's name for its coordinates, A / B for
    two alternative exons, or its length; "" for exons that are not alternative."""
    if i not in d["alternative"]:
        return (names or {}).get(i, "")
    multi = len(d["alternative"]) > 1   # two alternative exons (e.g. mutually exclusive): A, B in transcript order
    named = cfg["inputs"]["easysci"].get("exon_names_by_coord", {}).get(f"{a}-{b}")
    default = named or ("AB"[d["alternative"].index(i)] if multi and len(d["alternative"]) == 2 else f"{ln}-nt exon")
    return (names or {}).get(i, default)


def atse_diagram(cfg, ax, d, plotted, names=None):
    """A small ATSE drawing: exons as boxes in transcript direction (not to scale), the ATSE's junctions as arcs, the
    plotted junction(s) in SpliceVI's color, the alternative exon(s) outlined in that color and named (names = {exon
    index: label}, default its length, e.g. "27-nt exon"). d = one entry of the example ATSE drawings
    (example_atse_diagrams.py, GENCODE vM19)."""
    import matplotlib.patches

    sm, ink = cfg["style"]["font"]["small_pt"], color(cfg, "connector")
    teal = method_style(cfg, "splicevi")["color"]
    gray = resolve_color(cfg, "gray")
    n = len(d["exons"])

    # The intron line and the exons
    ax.plot([-0.5, 2.0 * (n - 1) + 0.5], [0, 0], color=resolve_color(cfg, "light_gray"), lw=0.6, zorder=0)
    used = {x for a in d["arcs"] if a[2] in plotted for x in a[:2]}
    for k, (i, a, b, ln, _) in enumerate(d["exons"]):
        alt = i in d["alternative"]
        ax.add_patch(matplotlib.patches.Rectangle((2.0 * k - 0.42, -0.25), 0.84, 0.5,
                                                  facecolor=teal if (alt and i in used) else "white",
                                                  edgecolor=teal if alt else ink, lw=0.6, zorder=2))
        lab = _exon_label(cfg, d, i, a, b, ln, names)
        if lab:
            ax.text(2.0 * k, -0.45, lab, ha="center", va="top", fontsize=sm, color="black", linespacing=1.0)

    # The junctions as arcs, the plotted ones highlighted
    for f_, t_, jid in d["arcs"]:
        x0, x1 = 2.0 * f_ + 0.42, 2.0 * t_ - 0.42
        on = jid in plotted
        tt = np.linspace(0, np.pi, 40)
        h = 0.35 + 0.22 * (x1 - x0)
        ax.plot(x0 + (x1 - x0) * (1 - np.cos(tt)) / 2, 0.25 + h * np.sin(tt), color=teal if on else gray,
                lw=1.1 if on else 0.6, zorder=3 if on else 1)

    ax.set_xlim(-0.7, 2.0 * (n - 1) + 0.7)
    ax.set_ylim(-1.3, 2.3)
    ax.set_axis_off()


def panel_4e(cfg, fig):
    """Panel f: the example, Prkg1's alternative first exons in cortical projection against Purkinje neurons, an ATSE
    LeafCutter could not test. One plot per junction (exon 1 (Iα) -> exon 3, exon 2 (Iβ) -> exon 3, the ATSE's two
    junctions), the ATSE drawn above both; per animal, PSI in the training nuclei (filled) and the unseen nuclei
    (open), dot area ~ ATSE reads; line = SpliceVI (the main model, DM posterior sample, est_prob of its DS table);
    cell-type labels carry the training metacells. Inputs: inputs.easysci.example_trace, example_diagrams,
    cell_type_groups."""
    tr = pd.read_csv(_es(cfg, "example_trace"), sep="\t")
    tr = tr[tr.pair == cfg["inputs"]["easysci"]["example_pair"]]
    labels = cfg["inputs"]["easysci"]["example_labels"]
    rng = np.random.default_rng(0)
    training_metacells = pd.read_csv(_es(cfg, "cell_type_groups"), sep="\t").set_index("cell_type").units
    dg = _diagrams(cfg)
    W, H = container_mm(fig)
    l, r, top = 10.0, 2.0, 4.0

    # One drawing of the ATSE above both axes (both plotted junctions highlighted), the gene above it
    if dg:
        dia = axes_in(sub_slot(fig, l, H - top - DIAGRAM_H - 1.0, W - l - r, DIAGRAM_H), (0, 0, 0, 0))
        names = {int(k): v for k, v in cfg["inputs"]["easysci"].get("example_diagram_names", {}).items()}
        atse_diagram(cfg, dia, dg[list(labels)[0]], list(labels), names=names)
        dia.text(0.0, 1.0, gene(tr.gene_name.iloc[0]), transform=dia.transAxes, ha="left", va="bottom",
                 fontsize=cfg["style"]["font"]["size_pt"])

    # One plot per junction
    pad = (l, 21, r, 5 + top + (DIAGRAM_H + 2 if dg else 0))
    for k, (ax, j) in enumerate(zip(two_axes(cfg, fig, FIG, "4f", gap_mm=4, pad=pad), labels)):
        example_axis(cfg, ax, tr[tr.junction_id == j], rng, title=labels[j],
                     legend="below_marks" if k == 0 else "below_sizes", ylabel=k == 0, n_units=training_metacells)


# ----------------------------------------------------------------------------------------------------------------------
# Panel a
# ----------------------------------------------------------------------------------------------------------------------

def panel_transfer_leakage(cfg, fig):
    """Panel a: the transfer model's decoded PSI closer to EasySci than to AB, drawn by fig3.panel_closer_to_easysci."""
    from figures.panels.fig3 import panel_closer_to_easysci
    panel_closer_to_easysci(cfg, fig)


# Panel ids are the printed letters; the functions keep their earlier names (each panel's docstring gives its letter)
PANELS = {"4a": panel_transfer_leakage,
          "4b": panel_4a,
          "4c": panel_4c,
          "4d": panel_4b,
          "4e": panel_4d,
          "4f": panel_4e}
