# Settings

Every setting of the paper reproduction, in four files. Scripts read them through `common.config.load_config()`, and shell scripts with `python -m common.config get <key>` (for example `paths.output_root`).

| File | Contents |
|---|---|
| `paths.yaml` | The only machine-specific file: where the model-ready input data is, where runs write, the software environments, outside tools, fonts and the job scheduler. The only file with absolute paths. Not tracked by Git: each machine makes its own from `paths.template.yaml`. |
| `settings.yaml` | Analysis settings: replicates and seeds, model and training settings, thresholds, downsampling and the cell-type pairs tested |
| `figure_style.yaml` | How the figures look: page sizes, fonts, colours, how each method and dataset is drawn, every panel's printed size and the layout of each assembled figure |
| `figure_inputs.yaml` | The file each figure panel reads, by group: each group's folder keys (names ending in `dir`) are inside the run's output folder, its other values are relative to those folders, with a comment naming the producing script |

The figure code (`figures/style.py`) reads `figure_style.yaml`, `figure_inputs.yaml` and the fonts and PDF tools of `paths.yaml` as one configuration. An overlay file (`--config_overlay`, or the environment variable `SPLICEVI_PAPER_CONFIG_OVERLAY`) is merged over it last, for example to read inputs from absolute paths.

## Setting up a machine

Copy `paths.template.yaml` to `paths.yaml` and replace every `<...>` value with this machine's paths. `paths.yaml` is ignored by Git, and the other files need no change. Values that only some steps use (for example the comparison methods' tools) can stay as they are when those steps are not run. An optional `paths.local.yaml` (also ignored) is merged over `paths.yaml`, for a few values that differ on one machine.

## Outputs

A run writes everything under `<output_root>/<run id>/`, one folder per pipeline step. No step writes into the input data folders or into the repository.
