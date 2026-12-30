# Running the pipeline

`run_paper.sh` (a wrapper around `run_paper.py`) runs the reproduction pipeline, or the part of it that some figures and ledger areas need. It selects the targets, takes every job they need, directly or through other jobs, and submits the jobs to SLURM in dependency order (each job waits for the jobs it needs), or runs them one after another on this machine (`config/paths.yaml`, `scheduler.mode`). Every job writes its log to `<run>/logs/<step>/`.

```bash
bash run_paper.sh --list                                         # the run groups and their targets
bash run_paper.sh --run_id <run> --groups main_figures --dry_run # print the sbatch lines, submit nothing
bash run_paper.sh --run_id <run> --groups atlas_latents easysci  # several groups, shared jobs run once
bash run_paper.sh --run_id <run> --targets figure_3 ledger:downsampled_allen
```

A run folder that already exists is refused unless `--resume` is given, so a mistyped run id cannot submit into an earlier run. A job whose dependency failed is canceled (`--kill-on-invalid-dep=yes`) instead of waiting in the queue.

| File | What it holds |
|---|---|
| `run_paper.py` | The command line: the catalog of the run, the selection of the targets' jobs and their submission (`common/jobs.py`) |
| `catalog.py` | Reading the job files and expanding them into one job per SLURM job, with the placeholders filled in from the configuration (its docstring describes the job entries) |
| `jobs/*.yaml` | The job entries, one file per pipeline step or evaluation area: command, needs, `for` (one job per value), resources, CPU type, GPU type, environments |
| `groups.yaml` | The run groups (sets of figures and ledger areas run together) and, for each ledger area, the jobs whose tables its rules read |

## Run groups

| Group | Targets | SLURM jobs (`--models saved`) |
|---|---|---|
| `main_figures` | Figures 1 to 4 | 220 |
| `atlas_latents` | Figure 1, S_leafletfa_programs, S_umaps (TMS, AB), S_detection_share, S_latent_overlap, ledger area latents | 110 |
| `atlas_prediction` | Figure 2, S_within_type, S_loco_detail, S_switch_classes, S_impute_all, ledger areas within_type, held_out_populations, known_switches | 48 |
| `downsampled_ab` | Figure 3, S_dsde_settings, S_fdr_calibration, ledger areas downsampled_allen, significant_counts, fdr_calibration | 124 |
| `easysci` | Figure 4, S_easysci_validation, S_easysci_data, S_slain1, ledger area easysci | 69 |
| `coverage` | S_molecules, ledger areas splicing_coverage and data | 23 |
| `psi_prior` | S_kappa, ledger area psi_prior | 152 |
| `all` | every figure and the whole ledger | 406 |

Figures 1 and 2 (TMS and AB models) and Figures 3 and 4 (downsampled AB and EasySci) share only two jobs, the AB MuData build (`build_allen`) and `link_saved_models` (with `--models train`, the first AB SpliceVI replicate), so either half can run first. Figure 4 reuses most of Figure 3's jobs, and the PSI prior figure needs many jobs of its own. When ledger areas are selected, a last job builds the ledger of those areas and compares it with the ledger in the repository (`ledger/compare_ledgers.py --only_built`). The ledger areas data, downsampled_allen and easysci first run a summary job of the data step (`summarize_ledger_inputs_<area>`, `ledger/summarize_inputs.py`), which takes the few values the ledger needs from the MuData files, the model-ready data, the EasySci build, the genome annotation and the models, so the ledger reads only tables.

## Models

By default (`--models saved`) a run starts from the saved models: the job `link_saved_models` links each model of `config/saved_models.yaml` from `paths.yaml` `saved_models` (the unpacked archives of the Zenodo record) into the run, at the place the training scripts would write it (`<run>/train/<group>[/<variant>]/rep<i>`). `--models train` runs the train step's jobs instead (`jobs/train.yaml`): one job per model, each writing its model to the same place, so the evaluation jobs read the trained models unchanged (469 jobs for `all`, against 406 from the saved models). The TMS scVI models of Figure 1 are then the seeded TMS scVI replicates (the three original ones were trained without a seed). With `--models train`, tuVI, TRVI, scQuint and LeafletFA are trained too (`train/README.md`, section "Training tuVI, TRVI, scQuint and LeafletFA").

## Rebuilding the figures and numbers from the deposited tables

The Zenodo record holds every table the figure and ledger steps read (`figure_ledger_tables.tar`, laid out as a run folder, with the ledger's summary tables) and the UMAP coordinates of Figure 1f (`umap_coords.tsv.gz`). To rebuild the 20 figures and the 494 numbers of the ledger from these two files alone, without a GPU, the input data or any model, unpack the tar in a new run folder `<output_root>/<run>/`, put `umap_coords.tsv.gz` in `<run>/evaluate/latents/umap/`, and run:

```bash
bash run_paper.sh --run_id <run> --groups all --steps figures ledger
```

`--steps` keeps only the jobs of the named steps (here the 20 figure jobs and the ledger job) and drops their needs on jobs of other steps, whose outputs the run folder already holds. A run of the figure and ledger steps alone may use a run folder that exists. These jobs need no particular CPU type (2 CPUs and 2 GB for each figure, 8 GB for the ledger). On a machine without SLURM, set `scheduler: {mode: local}` in `config/paths.yaml` and the 21 jobs run one after another (6.5 minutes in one CPU job, peak memory 1.8 GB).

## Before a run

- `config/paths.yaml`: the input data, the output folder, `saved_models`, the environments and interpreters, the scheduler.
- The CPU types of `config/settings.yaml` (`cpu` and `cpu_constraint` keys) make each job run on the CPU type of its original job, so its results can be compared with the original ones exactly (README, "Hardware and exact reproduction").
