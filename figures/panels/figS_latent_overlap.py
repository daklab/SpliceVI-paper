"""Supplementary figure S_latent_overlap: within cell types, the splicing and expression encoders of SpliceVI share part
of each cell's neighbourhood, and the shared part stays after sequencing depth is regressed out.

    a  per cell type: 15-NN overlap of the splicing and expression latents, raw (x) against depth-regressed (y, OLS
       residuals on log library size and log detected junctions). Identity line, and the random-neighbour expectation
       15 / 199 (ledger row LatentOverlapNull) as dotted lines.
    b  per cell type: cross-validated R^2 of log library size and log detected junctions, predicted from the SpliceVI
       splicing latent, the SpliceVI expression latent and scVI (ridge, folds grouped by mouse). Bar = median over
       types.

No number is printed in either panel. Input: inputs.latent_depth ({AB,TMS}_per_type.tsv from latent_depth.py, per cell
type with >= 200 test cells, means over 10 random 200-cell subsamples). Panel functions draw only; make_figures.py saves
the panels and their source data (SOURCE_DATA).
"""
import os

import numpy as np
import pandas as pd

from figures.style import axes_in, color, method_style, reference_line, resolve_color

DS = [("AB", "allen_data", "AB"), ("TMS", "tms_data", "TMS")]
LAT = [("splicing", "splicevi_splicing"), ("expression", "splicevi_expression"), ("scvi", "scvi")]
TGT = [("loglib", "log library size"), ("logdetj", "log detected junctions")]
NULL = 15 / 199            # the ledger row LatentOverlapNull


def _per_type(cfg, ds):
    """The per-type table of one atlas."""
    b = cfg["inputs"]["latent_depth"]
    return pd.read_csv(os.path.join(b["dir"], b["per_type"].format(ds=ds)), sep="\t")


def panel_a(cfg, fig):
    """Neighbour overlap of the splicing and expression latents per cell type, raw against depth-regressed."""
    ax = axes_in(fig, (10.5, 9.0, 2.0, 2.0))
    lim = (0, 0.5)

    # The identity line and the random-neighbour expectation (rose = null controls, the YAML key `null` reads as None)
    ax.plot(lim, lim, color=color(cfg, "full_depth"), lw=cfg["style"]["line"]["reference_pt"], ls=(0, (3, 2)), zorder=0)
    for k in ("x", "y"):
        reference_line(cfg, ax, **{k: NULL}, color=resolve_color(cfg, "rose"), ls=":")

    # One point per cell type and atlas
    for ds, key, lab in DS:
        T = _per_type(cfg, ds)
        st = method_style(cfg, key)
        ax.scatter(T.ov_raw, T.ov_resid, s=9, marker=st["marker"], color=st["color"], lw=0, alpha=0.85, label=lab,
                   zorder=2)
    ax.plot([], [], color=resolve_color(cfg, "rose"), lw=cfg["style"]["line"]["reference_pt"], ls=":",
            label="Random neighbors")

    # Axes
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Neighbor overlap, splicing vs expression latent")
    ax.set_ylabel("Overlap, depth regressed out")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)


def panel_b(cfg, fig):
    """Depth predicted from each latent per cell type (CV R^2), points per type and the median."""
    # 9 mm on top for the key
    ax = axes_in(fig, (10.5, 12.0, 1.5, 9.0))
    rng = np.random.default_rng(0)

    # One group per atlas and depth measure, one strip per latent
    xt, xl, x = [], [], 0.0
    for ds, _, dlab in DS:
        T = _per_type(cfg, ds)
        for t, tlab in TGT:
            for j, (lat, key) in enumerate(LAT):
                v = T[f"r2_{t}_{lat}"].to_numpy(float)
                xx = x + (j - 1) * 0.28
                c = method_style(cfg, key)["color"]
                ax.scatter(xx + rng.uniform(-0.07, 0.07, len(v)), v, s=3, color=c, alpha=0.5, lw=0, zorder=2)
                ax.plot([xx - 0.11, xx + 0.11], [np.median(v)] * 2, color=c, lw=1.6, solid_capstyle="butt", zorder=3)
            xt.append(x)
            xl.append(f"{dlab}\n{tlab}")
            x += 1.0
        x += 0.3

    # Axes
    reference_line(cfg, ax, y=0)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl)
    ax.set_xlim(xt[0] - 0.55, xt[-1] + 0.55)
    ax.set_ylim(-0.8, 1.0)
    ax.set_ylabel("Depth predicted from latent (CV R²)")

    # The key, above the axes
    hs = [ax.plot([], [], color=method_style(cfg, k)["color"], lw=1.6, solid_capstyle="butt")[0] for _, k in LAT]
    ax.legend(hs,
              ["SpliceVI splicing latent", "SpliceVI expression latent", "scVI latent"],
              loc="lower left",
              bbox_to_anchor=(0, 1.0),
              ncol=3,
              frameon=False,
              handlelength=1.2,
              handletextpad=0.3,
              columnspacing=0.8,
              borderaxespad=0.2)


def _source(cfg):
    """The per-type tables of both atlases."""
    cols = (["dataset", "type", "n_cells", "n_mice", "reps", "ov_raw", "ov_resid"]
            + [f"r2_{t}_{lat}" for t, _ in TGT for lat, _ in LAT])
    return pd.concat([_per_type(cfg, ds)[cols] for ds, _, _ in DS], ignore_index=True)


def _source_a(cfg):
    """Source data of the figure."""
    return {"S_latent_overlap_per_type": _source(cfg)}


PANELS = {"S_latent_overlap_a": panel_a, "S_latent_overlap_b": panel_b}
SOURCE_DATA = {"S_latent_overlap_a": _source_a}
