"""Shared helper functions for the figures: the figure configuration, one matplotlib style, sizes in millimeters, the
panel containers, the shared plot elements, and saving every panel the same way. Panel code takes colours and labels
from here, never as literal values.

The configuration (load_config) combines config/figure_style.yaml (how the figures look), config/figure_inputs.yaml
(the file each panel reads) and config/paths.yaml (fonts, the PDF tools, where runs write), with an optional overlay.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn  # noqa: E402,F401  (registers the mako colour map named in `cmaps`)

from common import config as pipeline_config  # noqa: E402

MM = 1 / 25.4
RUN_VARIABLE = "SPLICEVI_PAPER_RUN"   # the run whose outputs the figures read, when no run id is passed
STYLE_BLOCKS = ("methods", "data", "misc")


# ----------------------------------------------------------------------------------------------------------------------
# The configuration
# ----------------------------------------------------------------------------------------------------------------------

def resolve_input_folders(inputs: dict, run_folder) -> dict:
    """The inputs with every relative folder key (a key ending in "dir") joined to the run folder. Absolute folders
    stay as they are, and other values are left for the figure code to join to their group's folder."""
    resolved = {}
    for key, value in inputs.items():
        if isinstance(value, dict):
            resolved[key] = resolve_input_folders(value, run_folder)
        elif (isinstance(key, str) and key.endswith("dir") and isinstance(value, str) and not os.path.isabs(value)
              and run_folder):
            resolved[key] = os.path.normpath(os.path.join(run_folder, value))
        else:
            resolved[key] = value
    return resolved


def load_config(overlay=None, run_id=None) -> dict:
    """The figure configuration as one dictionary, in the layout the panel code reads (style, palette, methods, data,
    misc, labels, figures, inputs, output_dir, tools, ...). overlay is a YAML file merged over the configuration
    (default: the file named in SPLICEVI_PAPER_CONFIG_OVERLAY), run_id the run whose outputs the figures read (default:
    SPLICEVI_PAPER_RUN)."""
    full = pipeline_config.load_config(overlay=overlay)
    paths = full.pop("paths")
    full.pop("settings")
    full.pop("ledger_inputs")
    figure_inputs = full.pop("figure_inputs")

    # The inputs: figure_inputs.yaml, with any inputs of the overlay merged over them
    inputs = pipeline_config.merge(figure_inputs.get("inputs", {}), full.pop("inputs", {}))
    run_id = run_id or os.environ.get(RUN_VARIABLE)
    run_folder = os.path.join(paths["output_root"], run_id) if run_id else None
    full["inputs"] = resolve_input_folders(inputs, run_folder)

    # Where panels and figures are written: the overlay's output_dir, else the run's figures folder
    if not full.get("output_dir") and run_folder:
        full["output_dir"] = os.path.join(run_folder, "figures")

    # Fonts: the machine's Arial files first, then the substitute fonts in the repository
    font = full["style"]["font"]
    repository_fonts = [os.path.join(pipeline_config.REPOSITORY_ROOT, f) for f in font.get("repository_files", [])]
    font["files"] = list(paths.get("fonts", {}).get("arial", [])) + repository_fonts

    # The Python with PyMuPDF that places the schematics, and the folder schematic paths are relative to
    full["tools"] = {"pdf_python": paths.get("interpreters", {}).get("pdf_tools_python")}
    full["_dir"] = pipeline_config.REPOSITORY_ROOT

    check_styles(full)
    return full


def check_styles(cfg):
    """Each key in exactly one of methods / data / misc, and every colour a palette token."""
    seen = {}
    for block in STYLE_BLOCKS:
        for key, value in (cfg.get(block) or {}).items():
            if key in seen:
                raise ValueError(f"style key '{key}' is defined in both '{seen[key]}' and '{block}' of "
                                 "figure_style.yaml")
            seen[key] = block

            token = value if block == "misc" else value["color"]
            if token not in cfg["palette"]:
                raise ValueError(f"{block}.{key}: color '{token}' is not a palette token")


def apply_style(cfg):
    """matplotlib settings from the configuration: fonts (with glyph fallback), sizes in pt, thin axes, no top and
    right spines, editable text in PDF (TrueType, fonttype 42)."""
    st = cfg["style"]

    # Register the font files, then use the first family of the list that is installed
    for font_file in st["font"].get("files", []):
        if not os.path.isabs(font_file):
            font_file = os.path.join(cfg["_dir"], font_file)
        if os.path.exists(font_file):
            fm.fontManager.addfont(font_file)
    installed = {f.name for f in fm.fontManager.ttflist}
    family = [f for f in st["font"]["family"] if f in installed] or ["DejaVu Sans"]

    fs, sm, lw = st["font"]["size_pt"], st["font"]["small_pt"], st["line"]
    plt.rcParams.update({
        # Text
        "font.family": family,
        "font.size": fs,
        "axes.labelsize": fs,
        "axes.titlesize": fs,
        "axes.titleweight": "normal",
        "legend.fontsize": sm,
        "xtick.labelsize": sm,
        "ytick.labelsize": sm,
        "legend.title_fontsize": sm,
        # Lines and ticks
        "axes.linewidth": lw["axes_pt"],
        "xtick.major.width": lw["axes_pt"],
        "ytick.major.width": lw["axes_pt"],
        "xtick.minor.width": lw["axes_pt"] * 0.8,
        "ytick.minor.width": lw["axes_pt"] * 0.8,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.labelpad": 2.5,
        "lines.linewidth": lw["data_pt"],
        "lines.markersize": lw["marker_pt"],
        "patch.linewidth": lw["axes_pt"],
        # Axes and legends
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.3,
        "legend.columnspacing": 0.8,
        # Files: editable text, the colour resolution
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": st["dpi"]["color"],
        "figure.dpi": 100,
        "savefig.transparent": False,
        # Mathematics in the text font; sf = gene symbols (gene()), italic digits too. Glyphs the text font lacks in
        # mathematics (minus, \mid, \sim, \bar) come from STIX Sans, which is Unicode-encoded, so PDF text extracts
        # as the right characters
        "mathtext.fontset": "custom",
        "mathtext.rm": family[0],
        "mathtext.it": family[0] + ":italic",
        "mathtext.bf": family[0] + ":bold",
        "mathtext.cal": family[0],
        "mathtext.sf": family[0] + ":italic",
        "mathtext.fallback": "stixsans",
        # Theme order of colours; panels should still name their keys
        "axes.prop_cycle": matplotlib.cycler(color=[cfg["palette"][k] for k in ("teal", "indigo", "ochre", "olive",
                                                                                "gray")]),
    })


# ----------------------------------------------------------------------------------------------------------------------
# Axes and labels
# ----------------------------------------------------------------------------------------------------------------------

def plain_log(axis, every=1):
    """Decade ticks of a log axis as plain numbers (1, 10, 1,000) instead of 10^k: an exponent prints at 0.7 x the tick
    size, below the 5 pt floor. every=2 labels every other decade (ticks stay on all), where wide numbers would
    touch."""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    def fmt(v, _):
        """The tick label of value v: a plain number at labelled decades, else nothing."""
        if v <= 0 or round(np.log10(v)) % every or abs(np.log10(v) - round(np.log10(v))) > 1e-9:
            return ""
        return f"{v:,.0f}" if v >= 1 else f"{v:g}"

    axis.set_major_formatter(FuncFormatter(fmt))
    axis.set_minor_formatter(NullFormatter())


def gene(symbol):
    """A gene symbol in italics, digits included (Nrxn1, Cacna1d): mathtext \\mathsf, set to the text font in italics in
    apply_style (\\mathit would draw the digits upright). Every gene symbol in every figure is italic, protein names
    stay roman."""
    return f"$\\mathsf{{{symbol}}}$"


# ----------------------------------------------------------------------------------------------------------------------
# Colours and method styles
# ----------------------------------------------------------------------------------------------------------------------

def _entry(cfg, key):
    """(block, entry) of a key in methods / data / misc."""
    for block in STYLE_BLOCKS:
        if key in (cfg.get(block) or {}):
            return block, cfg[block][key]
    raise KeyError(f"'{key}' is not in methods / data / misc of figure_style.yaml (add new methods to `methods:`)")


def color(cfg, key):
    """Hex colour of a key from methods / data / misc."""
    block, entry = _entry(cfg, key)
    return cfg["palette"][entry if block == "misc" else entry["color"]]


def resolve_color(cfg, name):
    """Hex colour for a palette token or a methods / data / misc key (for configuration blocks that may name either)."""
    return cfg["palette"][name] if name in cfg["palette"] else color(cfg, name)


def method_style(cfg, key, ms=None):
    """Plot keyword arguments for a method or dataset from `methods:` / `data:` (colour, marker, line style, filled or
    open marker), e.g. ax.plot(x, y, **method_style(cfg, "splicevi")). Paper model = solid and filled, variants =
    dashed and open."""
    block, entry = _entry(cfg, key)
    if block == "misc":
        raise KeyError(f"'{key}' is a misc color, use color(cfg, '{key}')")

    c = cfg["palette"][entry["color"]]
    return dict(color=c,
                marker=entry["marker"],
                linestyle=entry["linestyle"],
                label=entry["label"],
                markersize=ms or cfg["style"]["line"]["marker_pt"],
                markeredgecolor=c,
                markeredgewidth=0.7,
                markerfacecolor=c if entry["filled"] else "white")


# ----------------------------------------------------------------------------------------------------------------------
# Panel containers
# ----------------------------------------------------------------------------------------------------------------------

class Slot:
    """A panel's rectangle on an assembled page: the page Figure plus the rectangle's position and size in mm."""

    def __init__(self, page, x_mm, y_mm, w_mm, h_mm):
        """The page and the rectangle (x, y from the page's bottom-left, in mm)."""
        self.page, self.x, self.y, self.w, self.h = page, x_mm, y_mm, w_mm, h_mm


def axes_in(container, pad_mm=(9.5, 8.0, 2.0, 2.5)):
    """One Axes inside a panel container (a standalone Figure at the panel's size, or a Slot of the assembled page)
    with fixed margins in mm (left, bottom, right, top), so the axes sit identically in both outputs."""
    left, bottom, right, top = pad_mm
    if isinstance(container, Slot):
        page = container.page
        page_w, page_h = page.get_size_inches() / MM
        x, y, w, h = container.x, container.y, container.w, container.h
        return page.add_axes([(x + left) / page_w, (y + bottom) / page_h,
                              (w - left - right) / page_w, (h - bottom - top) / page_h])

    w, h = container.get_size_inches() / MM
    return container.add_axes([left / w, bottom / h, 1 - (left + right) / w, 1 - (bottom + top) / h])


def container_mm(container):
    """(w, h) in mm of a panel container (a standalone Figure or a Slot of the assembled page)."""
    if isinstance(container, Slot):
        return container.w, container.h
    w, h = container.get_size_inches() / MM
    return w, h


def sub_slot(container, x_mm, y_mm, w_mm, h_mm):
    """A rectangle inside a panel container (x, y from its bottom-left, in mm), usable with axes_in(), so one panel can
    hold facets or a legend strip and still draw identically standalone and on the assembled page."""
    base = container if isinstance(container, Slot) else Slot(container, 0, 0, *container_mm(container))
    return Slot(base.page, base.x + x_mm, base.y + y_mm, w_mm, h_mm)


def two_axes(cfg, container, fig_id, pid, gap_mm=12, pad=(10, 11, 2, 3)):
    """Two side-by-side axes in one panel (left, right), sharing the bottom and top margins; pad in mm as axes_in."""
    w = cfg["figures"][fig_id]["panels"][pid]["w"]
    left, bottom, right, top = pad
    half = (w - left - right - gap_mm) / 2
    return (axes_in(container, (left, bottom, w - left - half, top)),
            axes_in(container, (left + half + gap_mm, bottom, right, top)))


# ----------------------------------------------------------------------------------------------------------------------
# Shared plot elements
# ----------------------------------------------------------------------------------------------------------------------

def strip(cfg, ax, x, vals, key, rng, width=0.5, label=None, **kw):
    """Per-item dots (jittered) and their median as a short bar, in the colour of a methods / data key."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    c = color(cfg, key)
    ax.scatter(x + rng.uniform(-width * 0.3, width * 0.3, len(vals)), vals, s=3, color=c, alpha=0.45, lw=0, zorder=2,
               **kw)
    if len(vals):
        ax.plot([x - width / 2, x + width / 2], [np.median(vals)] * 2, color=c, lw=1.6, zorder=3,
                solid_capstyle="butt", label=label)


def pair_points(cfg, ax, x, y, n, colour, rng, width=0.3, min_n=5, horizontal=False, size=1.0, alpha=0.25):
    """Faint per-pair values behind a pooled or median mark (figure_style show_pair_points): positions jittered by
    +-width/2 along x (along y when horizontal), area ~ sqrt(n) times size, values from fewer than min_n DS junctions
    left out. Crowded panels pass size and alpha below 1. pair_points_key draws the matching size key."""
    x, y, n = np.asarray(x, float), np.asarray(y, float), np.asarray(n, float)
    kept = np.isfinite(y) & np.isfinite(x) & (n >= min_n)
    jitter = rng.uniform(-width / 2, width / 2, int(kept.sum()))
    xs, ys = (x[kept], y[kept] + jitter) if horizontal else (x[kept] + jitter, y[kept])
    ax.scatter(xs, ys, s=size * (1.5 + 0.6 * np.sqrt(n[kept])), color=colour, alpha=alpha, lw=0, zorder=1)


def pair_points_key(cfg, ax, keys, title, size=1.0, **legend_kw):
    """Size key for pair_points: gray dots at fixed values (keys), same area formula and size factor as the data, drawn
    as a second legend so the panel's own legend stays. legend_kw places it (loc, bbox_to_anchor, ncol)."""
    handles = [ax.scatter([], [], s=size * (1.5 + 0.6 * np.sqrt(k)), color=color(cfg, "connector"), alpha=0.6, lw=0)
               for k in keys]
    first = ax.get_legend()

    fs = cfg["style"]["font"]["small_pt"] - 1
    kw = dict(fontsize=fs, title_fontsize=fs, handletextpad=0.05, borderaxespad=0.2, columnspacing=0.6, frameon=False)
    kw.update(legend_kw)
    key = ax.legend(handles, [f"{k:,}" for k in keys], title=title, **kw)
    key._legend_box.align = "left"

    # Keep the panel's own legend beside the key
    if first is not None:
        ax.add_artist(first)
    return key


def reference_line(cfg, ax, y=None, x=None, **kw):
    """A dashed reference line in the full-depth colour (horizontal at y, or vertical at x)."""
    style = dict(color=color(cfg, "full_depth"), lw=cfg["style"]["line"]["reference_pt"], ls=(0, (3, 2)), zorder=0)
    style.update(kw)
    return ax.axhline(y, **style) if y is not None else ax.axvline(x, **style)


# ----------------------------------------------------------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------------------------------------------------------

CREATOR = "SpliceVI paper figures"
# Explicit file metadata: Creator set, Producer and Software left to matplotlib, no Title, Author, Subject or Keywords,
# so no path or user name ends up in a figure file. None removes a key
METADATA = {"pdf": {"Creator": CREATOR, "Title": None, "Author": None, "Subject": None, "Keywords": None},
            "svg": {"Creator": CREATOR},   # the SVG writer adds no title or description and accepts strings only
            "png": {"Creator": CREATOR, "Title": None, "Author": None, "Description": None}}


def save(cfg, fig, path_base, formats=("pdf", "tiff", "png")):
    """PDF (vector, editable text), TIFF at the colour resolution, PNG at the review resolution, and SVG on request
    (text kept as text). Every file is written with METADATA (no paths)."""
    os.makedirs(os.path.dirname(path_base), exist_ok=True)
    if "pdf" in formats:
        fig.savefig(path_base + ".pdf", metadata=METADATA["pdf"])
    if "svg" in formats:
        fig.savefig(path_base + ".svg", metadata=METADATA["svg"])
    if "tiff" in formats:
        fig.savefig(path_base + ".tiff", dpi=cfg["style"]["dpi"]["color"], pil_kwargs={"compression": "tiff_lzw"})
    if "png" in formats:
        fig.savefig(path_base + "_review.png", dpi=cfg["style"]["dpi"]["review"], metadata=METADATA["png"])
    plt.close(fig)
    return path_base + ".pdf"
