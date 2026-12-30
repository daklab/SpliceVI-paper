# Figures

The figures, drawn from the outputs of a run. Every panel is drawn by one function that works both alone, at the panel's printed size, and in its slot of the assembled page, so the two always agree.

| File | What it does |
|---|---|
| `make_figures.py` | Builds panels, source data and assembled figures (the command-line entry point) |
| `style.py` | Shared helper functions for the figures: the configuration, the matplotlib style, sizes in mm, panel containers, shared plot elements, saving |
| `overlay_schematics.py` | Places the schematics drawn outside the code into the assembled PDFs as vectors and re-renders their TIFF and PNG |
| `panels/` | One module per figure, with a `PANELS` table (panel id -> drawing function) and, in most modules, a `SOURCE_DATA` table (panel id -> the tables behind it, for some of the data panels) |
| `schematics/` | The two schematics drawn outside the code (Figure 3a and the EasySci data supplementary figure, panel a) |
| `fonts/` | Liberation Sans, a metric-compatible substitute for Arial (SIL Open Font License), for machines without Arial |

The configuration has three parts (`config/README.md`): `figure_style.yaml` (how the figures look and every panel's printed size), `figure_inputs.yaml` (the file each panel reads, inside the run's output folder) and `paths.yaml` (the Arial files and the Python with PyMuPDF for the schematics).

## Usage

```bash
export PYTHONPATH=$PWD        # repository root
python figures/make_figures.py --list                             # every panel
python figures/make_figures.py --run_id <run> --figure 3          # every panel of Figure 3 and the assembled page
python figures/make_figures.py --run_id <run> --panels 3d 3e      # some panels (and their figure's page)
python figures/make_figures.py --run_id <run> --all --final_dir <folder>
```

`--config_overlay <file.yaml>` merges a YAML file over the configuration, for example to read the inputs from other folders or to write somewhere else (its `output_dir`).

## Outputs

Under `<run folder>/figures/fig<N>/` (or `--output_dir`):

- `panels/<id>.pdf`, `.tiff` and `_review.png`: each panel alone at its printed size
- `source_data/<name>.tsv`: the numbers behind the panels listed in the figure module's `SOURCE_DATA` (Figures 3 and 4, S_dsde_settings, S_easysci_data and S_easysci_validation have none)
- `fig<N>.pdf`, `.tiff` and `_review.png`: the assembled figure

With `--final_dir`, each assembled PDF is also copied there as `fig<N>.pdf`, and `BUILD.tsv` records its md5, the commit it was built from and whether the figure code had uncommitted changes.

Resources: the pipeline's figure jobs request 2 CPUs and 2 GB each, and each figure takes under a minute. The schematics need PyMuPDF and Pillow, which run under `interpreters.pdf_tools_python` of `paths.yaml` when the build environment lacks them.
