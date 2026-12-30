# Settings

Every setting of the paper reproduction, in six files. Scripts read all but `saved_models.yaml` through `common.config.load_config()`, and shell scripts with `python -m common.config get <key>` (for example `paths.output_root`).

| File | Contents |
|---|---|
| `paths.yaml` | The only machine-specific file that describes where the model-ready input data is, where runs write, the software environments, outside tools, fonts and the job scheduler. The only file with absolute paths. Not tracked by Git, so you should make your own from `paths.template.yaml`. |
| `settings.yaml` | Analysis settings: replicates and seeds, model and training settings, thresholds, downsampling and the cell-type pairs tested |
| `figure_style.yaml` | How the figures look: page sizes, fonts, colors, how each method and dataset is drawn, every panel's printed size and the layout of each assembled figure |
| `figure_inputs.yaml` | The file each figure panel reads, by group: each group's folder keys (names ending in `dir`) are inside the run's output folder, its other values are relative to those folders, with a comment naming the producing script |
| `ledger_inputs.yaml` | The tables each ledger number is computed from, one group per rule module of `ledger/rules/`, relative to the run's output folder, with a comment naming the producing script |
| `saved_models.yaml` | Every model's key in the job files (`{model:<key>}`), its folder in the run and its folder under `paths.yaml` `saved_models`. Read by `pipeline/run_paper.py` |

The figure code (`figures/style.py`) reads `figure_style.yaml`, `figure_inputs.yaml` and the fonts and PDF tools of `paths.yaml` as one configuration. An overlay file (`--config_overlay`, or the environment variable `SPLICEVI_PAPER_CONFIG_OVERLAY`) is merged over it last, for example to read inputs from absolute paths.

## Setting up a machine

Copy `paths.template.yaml` to `paths.yaml` and replace every `<...>` value with this machine's paths. `paths.yaml` is ignored by Git, and the other files need no change. Values that only some steps use (for example the comparison methods' tools) can stay as they are when those steps are not run. An optional `paths.local.yaml` (also ignored) is merged over `paths.yaml`, for a few values that differ on one machine.

## Outputs

A run writes everything under `<output_root>/<run id>/`, one folder per pipeline step. No step writes into the input data folders or into the repository.
