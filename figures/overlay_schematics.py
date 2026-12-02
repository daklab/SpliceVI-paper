"""Places schematic PDFs (drawn outside matplotlib) into an assembled figure PDF as vectors, then re-renders the
figure's TIFF and review PNG from the composed PDF, so all three outputs show the same figure. Run by
make_figures.py with a JSON job. Needs PyMuPDF (fitz) and Pillow, so it runs under the PDF tools' Python of
config/paths.yaml when the build environment lacks them.

Job (JSON file, the only argument):
    {"pdf": "<assembled>.pdf", "tiff": "<assembled>.tiff", "tiff_dpi": 350, "png": "<assembled>_review.png",
     "png_dpi": 150, "creator": "...", "items": [{"file": "<schematic>.pdf", "x_mm": 3.0, "top_mm": 0.0,
     "scale": 1.0}, ...]}
x_mm and top_mm are the schematic's top-left corner, from the page's left and top edges. scale (optional, default
1.0 = 100 %) multiplies the schematic's page size. Schematics are placed at 100 % unless their configuration sets
`scale`, so their text keeps the size it was drawn at. `scale` is for an export whose artwork came out smaller than
drawn, which would put its text below the 6 pt floor.

Usage: python figures/overlay_schematics.py <job.json>
"""
import json
import os
import sys

import fitz
from PIL import Image

PT_PER_MM = 72 / 25.4


def place_schematics(page, items):
    """Stamp each schematic's first page onto the page at its position and scale."""
    for item in items:
        source = fitz.open(item["file"])
        rect = source[0].rect
        scale = float(item.get("scale", 1.0))
        x0, y0 = item["x_mm"] * PT_PER_MM, item["top_mm"] * PT_PER_MM
        page.show_pdf_page(fitz.Rect(x0, y0, x0 + rect.width * scale, y0 + rect.height * scale), source, 0)
        print(f"[SCHEMATIC] {os.path.basename(item['file'])} at x {item['x_mm']:.1f} mm, top {item['top_mm']:.1f} mm "
              f"({rect.width * scale / PT_PER_MM:.2f} x {rect.height * scale / PT_PER_MM:.2f} mm, {100 * scale:.2f} %)")


def render(page, path, dpi, image_format):
    """Render the page to an image file at the given resolution."""
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    if image_format == "TIFF":
        image.save(path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    else:
        image.save(path, format="PNG", dpi=(dpi, dpi))


def main(job_path):
    """Run one job: place the schematics, save the PDF without metadata but the creator, re-render TIFF and PNG."""
    with open(job_path) as handle:
        job = json.load(handle)

    # Place the schematics
    document = fitz.open(job["pdf"])
    place_schematics(document[0], job["items"])

    # Save in place, with only the creator in the metadata (no paths, names or dates)
    document.set_metadata({"creator": job.get("creator", ""), "producer": "", "title": "", "author": "", "subject": "",
                           "keywords": "", "creationDate": "", "modDate": ""})
    temporary = job["pdf"] + ".tmp"
    document.save(temporary, garbage=3, deflate=True, no_new_id=True)
    document.close()
    os.replace(temporary, job["pdf"])

    # The TIFF and PNG from the composed PDF
    page = fitz.open(job["pdf"])[0]
    if job.get("tiff"):
        render(page, job["tiff"], job["tiff_dpi"], "TIFF")
    if job.get("png"):
        render(page, job["png"], job["png_dpi"], "PNG")


if __name__ == "__main__":
    main(sys.argv[1])
