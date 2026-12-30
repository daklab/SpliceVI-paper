#!/usr/bin/env python3
"""Builds the figures from the evaluation outputs: every panel alone at its printed size, the numbers behind the
panels listed in the figure module's SOURCE_DATA, and every figure assembled on one page.

Outputs per figure, under <output_dir>/fig<N>/:
    panels/<id>.pdf (+ .tiff, _review.png)   each panel alone at its final printed size
    source_data/<name>.tsv                   the numbers behind the panels of the figure module's SOURCE_DATA (Figures
                                             3 and 4, S_dsde_settings, S_easysci_data and S_easysci_validation have
                                             none, and some panels of the other figures are not listed)
    fig<N>.pdf (+ .tiff, _review.png)        the whole figure at page width with panel letters, drawn by the same panel
                                             code, with the schematics placed as vectors

With --final_dir, every assembled figure PDF is also copied to <final_dir>/fig<N>.pdf, and <final_dir>/BUILD.tsv
records each file's md5, the commit it was built from, whether the figure code had uncommitted changes, and the build
time.

The configuration is config/figure_style.yaml, config/figure_inputs.yaml and config/paths.yaml (figures/style.py
load_config). Inputs are read from the run given by --run_id (or SPLICEVI_PAPER_RUN); --config_overlay merges a YAML
file over the configuration, for example to read the files of the original runs.

Usage:
    export PYTHONPATH=$PWD
    python figures/make_figures.py --list
    python figures/make_figures.py --run_id <run> --figure 3            # every panel of Figure 3 and the page
    python figures/make_figures.py --run_id <run> --panels 3d 3e        # only these panels (and the page)
    python figures/make_figures.py --run_id <run> --all [--final_dir <folder>]
"""
import argparse
import datetime
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt

from common.messages import log
from figures.style import CREATOR, MM, Slot, apply_style, load_config, save

TAG = "FIGURES"
HERE = os.path.dirname(os.path.abspath(__file__))

# The figures: figure id -> panel module (supplementary figures are named by content, their numbers are in the
# captions). One module can draw several figure files (FIGURES).
FIGURE_MODULES = {
    "1": "fig1",
    "2": "fig2",
    "3": "fig3",
    "4": "fig4",
    "S_molecules": "figS_molecules",
    "S_kappa": "figS_kappa",
    "S_leafletfa_programs": "figS_leafletfa_programs",
    "S_umaps_tms": "figS_umaps",
    "S_umaps_allen": "figS_umaps",
    "S_detection_share": "figS_detection_share",
    "S_within_type": "figS_within_type",
    "S_switch_classes": "figS_switch_classes",
    "S_loco_detail": "figS_loco_detail",
    "S_slain1": "figS_slain1",
    "S_latent_overlap": "figS_latent_overlap",
    "S_impute_all": "figS_impute_all",
    "S_fdr_calibration": "figS_fdr_calibration",
    "S_dsde_settings": "figS_dsde_settings",
    "S_easysci_data": "figS_easysci_data",
    "S_easysci_validation": "figS_easysci_data",
}


# ----------------------------------------------------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------------------------------------------------

def figure_module(fig_id):
    """The panel module of a figure."""
    return importlib.import_module(f"figures.panels.{FIGURE_MODULES[fig_id]}")


def panels_of(fig_id):
    """A module's PANELS, or its FIGURES[fig_id] when one module draws several figure files (one page per dataset)."""
    module = figure_module(fig_id)
    return getattr(module, "FIGURES", {}).get(fig_id, module.PANELS)


def panel_size(cfg, fig_id, pid, row=()):
    """(w, h) in mm from the configuration. A panel the configuration gives no size (the schematics) is 56 mm wide and
    as tall as the tallest sized panel of its row (50 mm when the row has none)."""
    panels = cfg["figures"][fig_id]["panels"]
    if pid in panels:
        return panels[pid]["w"], panels[pid]["h"]
    return 56, max((panels[p]["h"] for p in row if p in panels), default=50)


def letter(cfg, pid):
    """The panel letter of a panel id ("3b" -> "b", "S_umaps_tms_a" -> "a"). Named panels (e.g. 1logo) get no letter."""
    name = pid.rsplit("_", 1)[1] if "_" in pid else pid.lstrip("0123456789")
    if len(name) != 1:
        return ""
    return name.upper() if cfg["style"]["panel_label"]["case"] == "upper" else name.lower()


def build_panel(cfg, fig_id, pid):
    """One panel alone at its final size -> <output_dir>/fig<N>/panels/<pid>.*"""
    w, h = panel_size(cfg, fig_id, pid)
    fig = plt.figure(figsize=(w * MM, h * MM))
    panels_of(fig_id)[pid](cfg, fig)

    formats = cfg["figures"][fig_id].get("formats", ("pdf", "tiff", "png"))
    path = save(cfg, fig, os.path.join(cfg["output_dir"], f"fig{fig_id}", "panels", pid), formats=formats)
    write_source_data(cfg, fig_id, pid)
    return path


def write_source_data(cfg, fig_id, pid):
    """The tables behind a panel -> <output_dir>/fig<N>/source_data/<name>.tsv, when the module defines
    SOURCE_DATA[pid] (a function cfg -> {name: DataFrame}). Panel functions stay draw-only."""
    function = getattr(figure_module(fig_id), "SOURCE_DATA", {}).get(pid)
    if function is None:
        return

    folder = os.path.join(cfg["output_dir"], f"fig{fig_id}", "source_data")
    os.makedirs(folder, exist_ok=True)
    for name, table in function(cfg).items():
        table.to_csv(os.path.join(folder, name + ".tsv"), sep="\t", index=False)
        log(TAG, f"  source data {name}.tsv")


# ----------------------------------------------------------------------------------------------------------------------
# The assembled page
# ----------------------------------------------------------------------------------------------------------------------

def flat(row):
    """The panel ids of a layout row (cells that stack several panels are expanded)."""
    return [p for cell in row for p in (cell if isinstance(cell, list) else [cell])]


def cell_size(cfg, fig_id, cell, row, gap_mm):
    """(w, h) of one layout cell: a panel id, or a list of panel ids stacked top to bottom (width = widest, height =
    sum + gaps)."""
    if isinstance(cell, list):
        sizes = [panel_size(cfg, fig_id, p, row) for p in cell]
        return max(w for w, _ in sizes), sum(h for _, h in sizes) + gap_mm * (len(sizes) - 1)
    return panel_size(cfg, fig_id, cell, row)


def draw_placeholder(page, x, y, w, h, page_w, page_h, pid):
    """A gray box for a slot with neither code nor a schematic file."""
    page.patches.append(plt.Rectangle((x / page_w, y / page_h), w / page_w, h / page_h,
                                      transform=page.transFigure, color="#EEEEEE", zorder=-1))
    page.text((x + w / 2) / page_w, (y + h / 2) / page_h, f"{pid}: schematic", ha="center", va="center",
              color="#777777")


def schematic_item(cfg, panel_config, x, top_mm):
    """Where a schematic drawn outside matplotlib goes: its top-left corner `inset` mm right of the slot's (room for
    the letter), at its `scale` (default 100 %)."""
    path = panel_config["file"]
    if not os.path.isabs(path):
        path = os.path.join(cfg["_dir"], path)
    return dict(file=path, x_mm=x + panel_config.get("inset", 0.0), top_mm=top_mm,
                scale=panel_config.get("scale", 1.0))


def draw_cell(cfg, fig_id, page, cell, row, x, y, page_w, page_h, gap_mm, schematics):
    """The panels of one layout cell, top to bottom from height y, with their letters. Schematic files are added to
    schematics (placed after saving)."""
    fc, st = cfg["figures"][fig_id], cfg["style"]
    functions = panels_of(fig_id)
    top = y
    for pid in (cell if isinstance(cell, list) else [cell]):
        w, h = panel_size(cfg, fig_id, pid, flat(row))
        panel_config = fc["panels"].get(pid, {})
        dy = panel_config.get("dy", 0)   # optional dy (mm) moves a panel down

        # The panel itself: code, a schematic file, or a placeholder
        if pid in functions:
            functions[pid](cfg, Slot(page, x, top - h - dy, w, h))
        elif panel_config.get("file"):
            schematics.append(schematic_item(cfg, panel_config, x, page_h - (top - dy)))
        else:
            draw_placeholder(page, x, top - h - dy, w, h, page_w, page_h, pid)

        # Its letter at the slot's top-left corner
        page.text(x / page_w, top / page_h, panel_config.get("letter", letter(cfg, pid)), ha="left", va="top",
                  fontsize=st["font"]["panel_label_pt"],
                  fontweight="bold" if st["panel_label"]["bold"] else "normal")
        top -= h + gap_mm


def build_assembled(cfg, fig_id, gap_mm=2.0, final_dir=None):
    """The whole figure on one page of the configured width: every panel drawn by the same function into its slot of
    the layout, plus panel letters. A layout row is a list of cells; a cell is a panel id or a list of panel ids
    stacked top to bottom (e.g. [1a, [1b, 1c]])."""
    fc = cfg["figures"][fig_id]
    page_w = cfg["style"]["width_mm"][fc["width"]]

    # Row heights and the page size
    rows = [(row, max(cell_size(cfg, fig_id, c, flat(row), gap_mm)[1] for c in row)) for row in fc["layout"]]
    page_h = sum(h for _, h in rows) + gap_mm * (len(rows) - 1)
    page = plt.figure(figsize=(page_w * MM, page_h * MM))

    # Every cell, left to right and top to bottom
    schematics, y = [], page_h
    for row, row_height in rows:
        x = 0.0
        for cell in row:
            cw, _ = cell_size(cfg, fig_id, cell, flat(row), gap_mm)
            first = cell[0] if isinstance(cell, list) else cell
            x = fc["panels"].get(first, {}).get("x", x)   # optional fixed left edge (mm)
            if x + cw > page_w + 0.01:
                log(TAG, f"WARNING: figure {fig_id} row {row} is wider than {page_w} mm")
            draw_cell(cfg, fig_id, page, cell, row, x, y, page_w, page_h, gap_mm, schematics)
            x += cw + gap_mm
        y -= row_height + gap_mm

    # Save, place the schematics, and copy to the final folder
    path = save(cfg, page, os.path.join(cfg["output_dir"], f"fig{fig_id}", f"fig{fig_id}"))
    if schematics:
        overlay_schematics(cfg, path, schematics)
    log(TAG, f"assembled {path} ({page_w} x {page_h:.0f} mm)")
    if final_dir:
        publish_final(fig_id, path, final_dir)


def overlay_schematics(cfg, pdf, items):
    """Stamp the schematic PDFs into the assembled PDF (vectors, 100 % unless the panel's configuration sets `scale`)
    and re-render its TIFF and review PNG (overlay_schematics.py). Runs in this process's Python when PyMuPDF is
    importable, else under the PDF tools' Python of paths.yaml."""
    base = pdf[:-len(".pdf")]
    job = dict(pdf=pdf,
               tiff=base + ".tiff",
               tiff_dpi=cfg["style"]["dpi"]["color"],
               png=base + "_review.png",
               png_dpi=cfg["style"]["dpi"]["review"],
               creator=CREATOR,
               items=items)
    job_file = base + "_schematics.json"
    with open(job_file, "w") as handle:
        json.dump(job, handle, indent=1)

    # The Python that has PyMuPDF
    python = sys.executable
    try:
        import fitz  # noqa: F401
    except ImportError:
        python = cfg["tools"].get("pdf_python") or sys.exit(f"[{TAG}] the schematics need PyMuPDF: set "
                                                            "interpreters.pdf_tools_python in paths.yaml")

    result = subprocess.run([python, os.path.join(HERE, "overlay_schematics.py"), job_file], capture_output=True,
                            text=True)
    print(result.stdout.strip())
    if result.returncode:
        sys.exit(f"[{TAG}] overlay_schematics.py failed:\n{result.stderr}")
    os.remove(job_file)


def publish_final(fig_id, path, final_dir):
    """Copy an assembled figure PDF to <final_dir>/fig<N>.pdf and record it in <final_dir>/BUILD.tsv (one row per
    file)."""
    os.makedirs(final_dir, exist_ok=True)
    name = f"fig{fig_id}.pdf"
    shutil.copyfile(path, os.path.join(final_dir, name))

    # The build's provenance: md5, commit, uncommitted changes in the figure code and its configuration, time
    def git(*arguments):
        """The output of a git command in this repository."""
        return subprocess.run(["git", "-C", HERE, *arguments], capture_output=True, text=True).stdout.strip()

    repository = os.path.dirname(HERE)
    with open(path, "rb") as handle:
        md5 = hashlib.md5(handle.read()).hexdigest()
    changed = git("status", "--porcelain", "--", HERE, os.path.join(repository, "config"))
    row = dict(file=name,
               md5=md5,
               figure=fig_id,
               commit=git("rev-parse", "--short", "HEAD"),
               uncommitted_changes="yes" if changed else "no",
               built=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    write_build_row(final_dir, row)
    log(TAG, f"final {os.path.join(final_dir, name)}")


def write_build_row(final_dir, row):
    """Replace or add one file's row in <final_dir>/BUILD.tsv, rows sorted by file name."""
    build_file = os.path.join(final_dir, "BUILD.tsv")
    rows = []
    if os.path.exists(build_file):
        with open(build_file) as handle:
            header = handle.readline().rstrip("\n").split("\t")
            rows = [dict(zip(header, line.rstrip("\n").split("\t"))) for line in handle if line.strip()]
    rows = sorted([r for r in rows if r["file"] != row["file"]] + [row], key=lambda r: r["file"])
    with open(build_file, "w") as handle:
        handle.write("\t".join(row) + "\n" + "".join("\t".join(r.get(k, "") for k in row) + "\n" for r in rows))


# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_id", help="the run whose outputs the figures read (default: SPLICEVI_PAPER_RUN)")
    parser.add_argument("--config_overlay", help="a YAML file merged over the configuration")
    parser.add_argument("--output_dir", help="where panels, source data and assembled pages go (default: the run's "
                                             "figures folder, or the overlay's output_dir)")
    parser.add_argument("--final_dir", help="also copy each assembled figure PDF here and record it in BUILD.tsv")
    parser.add_argument("--figure", nargs="*", default=[])
    parser.add_argument("--panels", nargs="*", default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser, parser.parse_args()


def figure_of_panel(pid):
    """The figure id of a panel id ("3d" -> "3", "S_kappa_b" -> "S_kappa")."""
    return pid.rsplit("_", 1)[0] if "_" in pid else pid.rstrip("abcdefghijklmnopqrstuvwxyz")


def main():
    """Lists the panels, or builds the requested panels and their figures."""
    parser, arguments = parse_arguments()
    cfg = load_config(overlay=arguments.config_overlay, run_id=arguments.run_id)
    if arguments.output_dir:
        cfg["output_dir"] = arguments.output_dir
    apply_style(cfg)

    # --list: every panel with the first line of its docstring
    if arguments.list:
        for fig_id in FIGURE_MODULES:
            for pid, function in panels_of(fig_id).items():
                print(f"{pid}: {(function.__doc__ or '').strip().splitlines()[0]}")
        return

    # The panels to build
    figures = list(FIGURE_MODULES) if arguments.all else arguments.figure
    to_build = [(f, p) for f in figures for p in panels_of(f)] + [(figure_of_panel(p), p) for p in arguments.panels]
    if not to_build:
        parser.error("nothing to do: give --figure, --panels, --all or --list")
    if not cfg.get("output_dir"):
        parser.error("no output folder: give --run_id, --output_dir or an overlay with output_dir")

    # Each panel alone, then each figure assembled
    for fig_id, pid in to_build:
        log(TAG, f"{pid}: {build_panel(cfg, fig_id, pid)}")
    for fig_id in sorted({f for f, _ in to_build}):
        build_assembled(cfg, fig_id, final_dir=arguments.final_dir)


if __name__ == "__main__":
    main()
