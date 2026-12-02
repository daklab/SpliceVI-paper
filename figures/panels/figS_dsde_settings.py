"""Supplementary figure S_dsde_settings: what each DE and DS setting of SpliceVI trades off.

For expression (DE) and splicing (DS) alike, the posterior mean or expected value gives more DE genes or DS junctions,
and the posterior sample gives fewer but more precise ones. For DE, the ZINB expected expression also undoes the
fold-change shrinkage of the decoder output. Rows: DE on the downsampled AB data (truth = full depth), DS on the
downsampled AB data, and both on EasySci checked against the unseen nuclei. The paper's settings are DE zinb_expected
and DS dm_posterior_sample.

Inputs: inputs.thinning (scores, de_fold_changes, ds_precision_curves, ds_by_read_support, ds_real_calls,
leafcutter_curve) and inputs.easysci_v2 in config/figure_inputs.yaml. The setting names on the axes come from
labels.de_settings and labels.ds_settings in config/figure_style.yaml.
"""
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.style import axes_in, color, method_style, pair_points, pair_points_key, reference_line, strip, two_axes

FIG = "S_dsde_settings"
GROUP_ORDER = ["neuron-neuron", "neuron-glia", "glia-glia"]
GROUP_MARKERS = {"neuron-neuron": "o", "neuron-glia": "s", "glia-glia": "^"}
BINS = ["0", "1-2", "3-9", "10-49", "50+"]
THRESHOLD = "FDR 0.05"

# Each DE setting's names in the tables: downsampled scoring method, fold-change method (the EasySci run folders are
# inputs.easysci_v2.de_runs)
DE_RUNS = {"decoder": ("SpliceVI thinned_default", "SpliceVI decoder"),
           "zinb_expected": ("SpliceVI thinned_zinbexpected", "SpliceVI zinb_expected"),
           "zinb_posterior_mean": ("SpliceVI thinned_zinbmean_dmsample", "SpliceVI zinb_posterior_mean"),
           "zinb_posterior_sample": ("SpliceVI thinned_zinbsample", "SpliceVI zinb_posterior_sample")}

# Each DS setting's run label in the downsampled AB tables (the EasySci run folders are inputs.easysci_v2.ds_runs)
DS_RUNS = {"dm_posterior_mean": "baseline_mean",
           "dm_posterior_sample": "baseline_sample"}
MIN_IN_VALIDATION = 10   # EasySci DS: pairs with fewer DS junctions entering validation are too noisy to show

DOWN = "\n(downsampled)"                    # the method, then "(downsampled)" below it
A_POS = [-0.5, 1, 2, 3, 4]                  # a: DESeq2 0.5 further left, so "(downsampled)" clears "Decoder output"
B_POS = [0, 1.6, 2.9, 3.9, 4.9, 5.9]        # b: raw means and DESeq2 spaced for the wider labels


def _thin(cfg, key):
    """A file of the downsampled AB evaluation (inputs.thinning), inside its run folder."""
    t = cfg["inputs"]["thinning"]
    return os.path.join(t["run_dir"], t[key])


def _es(cfg, key, model, run):
    """An EasySci validation table (inputs.easysci_v2) of one model and DE / DS run."""
    e = cfg["inputs"]["easysci_v2"]
    return os.path.join(e["dir"], e[key].format(model=e["models"][model], run=run))


def _setting_ticks(cfg, ax, keys, extra=(), pos=None):
    """Setting names as x tick labels (5 pt, the theme floor), with optional reference methods first."""
    labels = list(extra) + [cfg["labels"]["de_settings"].get(k, cfg["labels"]["ds_settings"].get(k, k)) for k in keys]
    pos = list(range(len(labels))) if pos is None else list(pos)
    ax.set_xticks(pos, labels, fontsize=cfg["style"]["font"]["small_pt"] - 1)
    ax.set_xlim(pos[0] - 0.6, pos[-1] + 0.6)


def _models(cfg):
    """The models of the EasySci rows (figures.S_dsde_settings.models; the paper shows the transfer model with
    fine-tuned decoders only)."""
    return cfg["figures"][FIG].get("models", ["transfer_finetuned_decoders"])


def panel_a(cfg, fig):
    """DE on the downsampled AB data: precision and recall of each setting's DE genes against full-depth DESeq2, per
    cell-type pair (dots) and median (bar), with downsampled DESeq2 for reference (FDR 0.05). Input:
    inputs.thinning.scores."""
    scores = pd.read_csv(_thin(cfg, "scores"), sep="\t")
    scores = scores[(scores.kind == "DE") & (scores.threshold == THRESHOLD)]
    keys = list(cfg["labels"]["de_settings"])
    axes = two_axes(cfg, fig, FIG, "S_dsde_settings_a")
    for ax, metric, ylabel in zip(axes, ("precision", "recall"),
                                  ("Precision (vs full depth)", "Recall of full-depth DE genes")):
        rng = np.random.default_rng(0)
        strip(cfg, ax, A_POS[0], scores[scores.method == "DESeq2 thinned"][metric], "deseq2", rng)
        for i, k in enumerate(keys, start=1):
            strip(cfg, ax, A_POS[i], scores[scores.method == DE_RUNS[k][0]][metric], "splicevi", rng)
        _setting_ticks(cfg, ax, keys, extra=["DESeq2" + DOWN], pos=A_POS)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.02)


def panel_b(cfg, fig):
    """DE fold-change shrinkage: slope of each setting's log2 fold changes on the full-depth pooled raw log2 fold change
    (1 = true scale, dashed), per pair (marker = pair group) and median, with the raw group means of the downsampled
    metacells and downsampled DESeq2 for reference. Input: inputs.thinning.de_fold_changes."""
    d = pd.read_csv(_thin(cfg, "de_fold_changes"), sep="\t")
    keys = list(cfg["labels"]["de_settings"])
    columns = ([("Raw group means", "full_depth"), ("DESeq2 thinned", "deseq2")]
               + [(DE_RUNS[k][1], "splicevi") for k in keys])
    ax = axes_in(fig, (10, 11, 2, 3))
    rng = np.random.default_rng(0)

    # Per method: every pair (open marker by pair group) and the median as a bar
    for i, (method, key) in zip(B_POS, columns):
        sub = d[d.method == method]
        c = method_style(cfg, key)["color"]
        for group in GROUP_ORDER:
            v = sub[sub.grp == group].slope
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=4, marker=GROUP_MARKERS[group], facecolor="none",
                       edgecolor=c, lw=0.5, alpha=0.7, zorder=2)
        ax.plot([i - 0.25, i + 0.25], [sub.slope.median()] * 2, color=c, lw=1.6, zorder=3, solid_capstyle="butt")

    # The true scale, and a legend of the pair-group markers
    reference_line(cfg, ax, y=1)
    for group in GROUP_ORDER:
        ax.scatter([], [], s=6, marker=GROUP_MARKERS[group], facecolor="none", edgecolor=color(cfg, "allen_data"),
                   lw=0.6, label=cfg["labels"]["pair_groups"][group])
    _setting_ticks(cfg, ax, keys, extra=["Raw means" + DOWN, "DESeq2" + DOWN], pos=B_POS)
    ax.set_ylabel("Fold-change slope vs full depth")
    ax.set_ylim(0, max(1.6, d[d.method.isin([m for m, _ in columns])].slope.quantile(0.98) * 1.05))
    ax.legend(loc="upper right", handletextpad=0.1, borderaxespad=0)


def panel_c(cfg, fig):
    """DS on the downsampled AB data: precision against real DS junctions found (full-depth LeafCutter), every junction
    ranked by proba_ds (no FDR cutoff), posterior mean against posterior sample, each without (solid) and with (dashed)
    the read-support filter (>= 10 / >= 3 metacells with reads). Downsampled LeafCutter is a curve too (ranked by
    cluster p.adjust, |dPSI| >= 0.1, as Figure 3e), with its FDR 0.05 point on it. Inputs:
    inputs.thinning.ds_precision_curves, ds_real_calls, leafcutter_curve."""
    curves = pd.read_csv(_thin(cfg, "ds_precision_curves"), sep="\t")
    ax = axes_in(fig, (10, 11, 2, 3))

    # SpliceVI's curves
    settings = [("baseline_mean", "dm_posterior_mean", "-", "Posterior mean"),
                ("baseline_mean_obs10", "dm_posterior_mean", "--", "Posterior mean, ≥ 10 metacells with reads"),
                ("baseline_sample", "dm_posterior_sample", "-", "Posterior sample"),
                ("baseline_sample_obs3", "dm_posterior_sample", "--", "Posterior sample, ≥ 3 metacells with reads")]
    for run, key, line_style, label in settings:
        c = curves[(curves.run == run) & (curves.real > 0)].sort_values("real")
        ax.plot(c.real, c.precision, color=method_style(cfg, key)["color"], ls=line_style, label=label)

    # Downsampled LeafCutter: its ranked curve and its usual cutoff (which lies on the curve)
    real_calls = pd.read_csv(_thin(cfg, "ds_real_calls"), sep="\t")
    leafcutter = real_calls[real_calls.run == "LeafCutter thinned"]
    style = method_style(cfg, "leafcutter")
    curve = pd.read_csv(_thin(cfg, "leafcutter_curve"), sep="\t")
    curve = curve[curve.curve.str.contains("dPSI| >= 0.1", regex=False) & (curve.real > 0)]
    curve = curve.sort_values("calls", kind="stable")
    ax.plot(curve.real, curve.precision, **{**style, "marker": None, "label": None}, zorder=3)
    ax.plot(leafcutter.real.sum(), leafcutter.real.sum() / max(leafcutter.tested.sum(), 1),
            **{**style, "linestyle": "none", "markersize": 4, "label": None}, zorder=4)

    # Legend with a LeafCutter entry (line and point), nudged right, clear of the LeafCutter curve's start
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], **{**style, "markersize": 4, "label": "LeafCutter, downsampled"}))
    labels.append("LeafCutter, downsampled")
    ax.set_xscale("log")
    ax.set_xlabel("Real DS junctions found")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.06, 0.0),
              fontsize=cfg["style"]["font"]["small_pt"] - 0.5)


def panel_d(cfg, fig):
    """DS on the downsampled AB data: precision of the DS junctions (FDR 0.05) by read support (metacells with reads in
    the less-observed cell type), posterior mean against posterior sample. The labels under the bins give the share of
    each setting's DS junctions (mean / sample). Input: inputs.thinning.ds_by_read_support."""
    d = pd.read_csv(_thin(cfg, "ds_by_read_support"), sep="\t")
    small = cfg["style"]["font"]["small_pt"]
    ax = axes_in(fig, (10, 13, 2, 3))
    x = np.arange(len(BINS))

    # Per setting: pooled precision, and per-pair precision behind it (every pair with >= 1 DS junction LeafCutter
    # could test)
    shares = []
    for key, run in DS_RUNS.items():
        s = d[d.run == run].set_index("bin").reindex(BINS)
        ax.plot(x, s.precision, **{**method_style(cfg, key), "markersize": 3.5})
        shares.append(s.share)
        if cfg.get("show_pair_points"):
            by_pair = pd.read_csv(_thin(cfg, "ds_by_read_support_by_pair"), sep="\t")
            by_pair = by_pair[by_pair.run == run]
            offset = -0.12 if key == "dm_posterior_mean" else 0.12
            pair_points(cfg, ax, by_pair["bin"].astype(str).map({b: i + offset for i, b in enumerate(BINS)}),
                        by_pair.precision, by_pair.tested, method_style(cfg, key)["color"],
                        np.random.default_rng(0), width=0.18, size=0.45, alpha=0.15, min_n=1)

    # Bins with both settings' shares under each
    ax.set_xticks(x, [f"{b.replace('-', '–')}\n{_percent(a)} / {_percent(b_)}%" for b, a, b_ in zip(BINS, *shares)])
    ax.set_xlabel("Metacells with reads (share of DS junctions: mean / sample)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    if cfg.get("show_pair_points"):
        pair_points_key(cfg, ax, (10, 100, 1000),
                        "SpliceVI DS junctions\nper pair that full-depth\nLeafCutter could test", size=0.45,
                        loc="upper left", ncol=3, fontsize=small, title_fontsize=small)


def _percent(value):
    """A share as a whole percentage without the sign ("<1" below 1%)."""
    return f"{value * 100:.0f}" if value >= 0.01 else "<1"


def panel_e(cfg, fig):
    """DE on EasySci, checked on the unseen nuclei: share of each setting's DE genes that DESeq2 also finds on the
    unseen-nuclei pseudobulk (left), and share of those DESeq2 genes that SpliceVI finds (right), per pair and median,
    for the models in figures.S_dsde_settings.models (FDR 0.05). Input: inputs.easysci_v2.de_heldout."""
    keys = list(cfg["labels"]["de_settings"])
    models = _models(cfg)
    axes = two_axes(cfg, fig, FIG, "S_dsde_settings_e")
    for ax, metric, ylabel in zip(axes, ("confirmed", "recovered"),
                                  ("Validated on unseen nuclei", "Unseen-nuclei DE genes found")):
        rng = np.random.default_rng(0)
        for i, k in enumerate(keys):
            for j, model in enumerate(models):
                d = pd.read_csv(_es(cfg, "de_heldout", model, cfg["inputs"]["easysci_v2"]["de_runs"][k]), sep="\t")
                d = d[d.threshold == THRESHOLD]
                strip(cfg, ax, i + (j - 0.5) * 0.36, d[metric], model, rng, width=0.3,
                      label=method_style(cfg, model)["label"] if i == 0 else None)
        _setting_ticks(cfg, ax, keys)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=cfg["style"]["font"]["small_pt"] - 0.5, handlelength=0.8)


def panel_f(cfg, fig):
    """DS on EasySci, checked on the unseen nuclei: for DS junctions LeafCutter could not test, the share validated at
    0.1 (figures.S_dsde_settings.unseen_check = confirmed) or the sign agreement with the unseen nuclei's raw reads, per
    pair with >= 10 DS junctions entering validation (dots) and median (bar), for the models in
    figures.S_dsde_settings.models, posterior mean against posterior sample. Gray = depth-matched junctions SpliceVI did
    not find. The numbers give the median number entering validation per pair. Input: inputs.easysci_v2.ds_heldout."""
    keys = list(DS_RUNS)
    check = cfg["figures"][FIG].get("unseen_check", "sign")   # confirmed or sign
    models = _models(cfg)
    ax = axes_in(fig, (10, 11, 2, 3))
    rng = np.random.default_rng(0)
    tiny = cfg["style"]["font"]["small_pt"] - 1

    # Per setting and model: the depth-matched baseline and the DS junctions, with the median count under them
    for i, k in enumerate(keys):
        for j, model in enumerate(models):
            d = _ds_validation(cfg, model, k, check)
            enough = d[d.untestable_n_checkable >= MIN_IN_VALIDATION]
            x = i + (j - 0.5) * 0.4
            strip(cfg, ax, x, enough.baseline_sign_agree, "baseline", rng, width=0.3,
                  label="Junctions not DS, depth-matched" if i == 0 and j == 0 else None)
            strip(cfg, ax, x, enough.untestable_sign_agree, model, rng, width=0.3,
                  label=method_style(cfg, model)["label"] if i == 0 else None)
            ax.text(x, 0.03, f"{d.untestable_n_checkable.median():.0f}", ha="center", va="bottom", fontsize=tiny,
                    color=color(cfg, "full_depth"))

    # Chance level for the sign (none for the share validated)
    if check == "sign":
        reference_line(cfg, ax, y=0.5)
    _setting_ticks(cfg, ax, keys)
    ax.set_ylabel("DS junctions validated, unseen nuclei" if check == "confirmed" else "Sign agreement, unseen nuclei")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=cfg["style"]["font"]["small_pt"], handlelength=0.8, bbox_to_anchor=(1, 0.08))


def _ds_validation(cfg, model, setting, check):
    """One model's EasySci DS validation table for a DS setting at FDR 0.05. With check = confirmed, the rerun table
    with the shares validated at 0.1, in the sign columns (fig4._heldout)."""
    if check == "confirmed":
        from figures.panels.fig4 import _heldout
        return _heldout(cfg, "ds_heldout", model, setting, check="confirmed")
    d = pd.read_csv(_es(cfg, "ds_heldout", model, cfg["inputs"]["easysci_v2"]["ds_runs"][setting]), sep="\t")
    return d[d.threshold == THRESHOLD]


PANELS = {"S_dsde_settings_a": panel_a,
          "S_dsde_settings_b": panel_b,
          "S_dsde_settings_c": panel_c,
          "S_dsde_settings_d": panel_d,
          "S_dsde_settings_e": panel_e,
          "S_dsde_settings_f": panel_f}
