# Training

Trains every model the paper uses: the SpliceVI models, the two transfer models fitted to EasySci, and the comparison methods of Figure 1.

The settings are in `config/settings.yaml`, section `training`. The tuVI, TRVI, scQuint and LeafletFA training scripts are not added yet.

## Scripts

| Script | What it trains | Writes, inside `<run>/train/` |
|---|---|---|
| `train_splicevi_group.py` | One SpliceVI model of a group of `training.splicevi` (one replicate, and one held-out population or setting value for the groups that have them), from scratch | `<group>[/<variant>]/rep<i>/`: `model.pt` (with the per-epoch losses, `history_`) and `run_info.json` |
| `train_transfer.py --model finetuned_decoders` | The paper's EasySci model: AB replicate 1 with its decoders fine-tuned on the EasySci training-nuclei metacells (`SPLICEVI.finetune_decoders`) | `transfer_finetuned_decoders/`: `model.pt` (with the fine-tuning history and settings), `checkpoint/`, `train.log`, `run_info.json` |
| `train_transfer.py --model finetuned_encoders` | AB replicate 1 with its decoders frozen and its encoders trained on the EasySci training-nuclei metacells | `transfer_finetuned_encoders/`: `model/model.pt`, `train_history.csv`, `result.json`, `run_info.json` |
| `train_scvi.py` | One scVI model (expression only) of an atlas | `scvi_<atlas>/rep<i>/`: `model.pt` and `run_info.json` |
| `training.py` | Shared helper functions: where each training file and model is inside a run, settings resolved over a function's defaults, seeding, the run record | |

The SpliceVI scripts pass every model and training argument explicitly: the defaults of the installed SpliceVI with the settings put in, and a setting that is not an argument of the installed version stops the script. `train_scvi.py` passes the settings listed in `training.scvi` and leaves the other scVI arguments at the defaults of the installed scvi-tools. `run_info.json` records the resolved arguments, the seed, the training file, the code commits, the node and the package versions. `--max_epochs` and `--no_training` (build the model and save it untrained) are for checks.

The training files are data step outputs inside the run, found by their names in the settings (`training.py`, `DATA_FILES`): `tms_train` and `allen_train` are the 70 / 30 training files in `data/tms/` and `data/allen/`, `tms_train_without_population` is `data/held_out/<key>.h5mu` (the keys of `evaluation.held_out_populations.populations`), `downsampled_allen_thinned` and `downsampled_allen_full` are in `data/downsampled_allen/mdata/`, `allen_replay_subset` is `data/replay/allen_train_20k.h5mu` and `easysci_training_nuclei` is `data/easysci/easysci_v2_mdata_in80_1000_2026-10-24.h5mu`. The fine-tuned-decoders model reads the EasySci model-ready AnnData of the training nuclei directly from `paths.data.easysci` (`model_ready/easysci_v2_{splice,ge}_model_ready_in80_1000_2026-10-24.h5ad`), as the paper's job did.

## Usage

```bash
export PYTHONPATH=$PWD        # the repository root (the splicevi package must be importable too)
# SpliceVI, one model at a time (replicates 1-3 where the group has them)
python train/train_splicevi_group.py --group tms --replicate 1 --run_id <run>
python train/train_splicevi_group.py --group allen_raw_psi_input --replicate 2 --run_id <run>
python train/train_splicevi_group.py --group tms_without_held_out_population --variant spleenB --replicate 3 --run_id <run>
python train/train_splicevi_group.py --group allen_psi_prior --variant 0.05 --replicate 1 --run_id <run>
python train/train_splicevi_group.py --group downsampled_allen --replicate 1 --run_id <run>      # environment python_gpu

# The transfer models, after AB replicate 1 (environment python_gpu)
python train/train_transfer.py --model finetuned_decoders --run_id <run>
python train/train_transfer.py --model finetuned_encoders --run_id <run>

# scVI
python train/train_scvi.py --atlas allen --replicate 1 --run_id <run>
```

Each command is one GPU job, in the environment the group names (`environment`, default `python`). In `python`, avoid the GPU nodes `paths.scheduler.exclude_gpu_nodes.python`. The paper's jobs ran on NVIDIA L40S GPUs.

## Settings

Every SpliceVI setting not listed in `training` is the SpliceVI default, which is the paper's setting (SpliceVI 0.2.0 or later). Each model group lists only what differs from those defaults:

- `atlas_settings`: what all models of an atlas share. Tabula Muris Senis models correct for the mouse (`batch_key: mouse.id`). Allen Brain models have one batch and no adversarial mixing.
- `splicevi`: one entry per model group, with its training data (a data step output, see `data/README.md`), its replicates and any setting of its own. Replicate i is trained with seed `seed_base + i`. A group with `one_model_per_population` or `one_model_per_init_value` has one model per listed value.
- `transfer_finetuned_decoders`, `transfer_finetuned_encoders`: the two models fitted to the EasySci training-nuclei metacells, both starting from the first AB replicate.
- `scvi`, `splicing_baselines`: the comparison methods. tuVI, TRVI, scQuint and LeafletFA run with their authors' code (`config/paths.yaml`, `tools`).

`environment` names the entry of `paths.environments` a group was trained in, when it is not `python`.

## Models

| Group | Models | Used in |
|---|---|---|
| `tms`, `allen` | 3 replicates each | Figures 1 and 2, latent overlap, S_kappa (kappa 0). AB replicate 1 is the base of both transfer models |
| `tms_raw_psi_input`, `allen_raw_psi_input` | 3 each | Figure 1 (raw PSI input ablation) |
| `tms_without_held_out_population` | 4 populations x 3 replicates | Figure 2c, S_loco_detail |
| `tms_psi_prior`, `allen_psi_prior` | kappa 0.02, 0.05, 0.1, replicate 1 | S_kappa |
| `downsampled_allen`, `downsampled_allen_psi_prior`, `downsampled_allen_full_depth` | 1 each | Figure 3, S_kappa b |
| `joint_allen_easysci`, `easysci_only` | 1 each | S_easysci_validation c |
| `transfer_finetuned_decoders` | 1 | Figures 3f-g and 4, the EasySci supplementary figures |
| `transfer_finetuned_encoders` | 1 | Figure 3g, S_easysci_validation h |
| `scvi` | 3 per atlas | Figure 1, and TMS replicate 1 in Figure 2c |
| tuVI, TRVI, scQuint | 1 per atlas | Figure 1 |
| LeafletFA | 3 seeds per atlas (seed 0 is the main fit, seeds 1-2 the replicates) | Figure 1 |

## How the paper's models were trained

The settings above were checked against the record of every paper model: the training records of the pipeline runs, the settings printed in the training logs, and the fine-tuning settings stored in the transfer model. All match.

- The three TMS scVI models of Figure 1 were trained without a seed. The other scVI models used the replicate seeds. A reproduction seeds all of them, so its TMS scVI models can only match the paper's within replicate variation.
- The paper's TRVI runs stopped at a 2-hour time limit and were resumed once from their best checkpoint, with warm-up and temperature annealing off. Every TRVI result of the paper uses the resumed checkpoints.
- The downsampled AB models and the four EasySci models were trained in `python_gpu` (newer PyTorch). The others were trained in `python`.
- The pipeline's SpliceVI models and the scVI models were trained with a Weights & Biases logger, so their saved `model.pt` has no per-epoch history (their per-epoch losses are in the W&B run files). The scripts here use the scvi-tools logger, which stores the history in `model.pt`. The logger only reads values and does not change training.
- The fine-tuned-encoders job ran a SpliceVI version whose `SPLICEVI.train` default was a constant learning rate (no scheduler). The settings now state it (`lr_scheduler_type: plateau`, which without `reduce_lr_on_plateau` means no scheduler), because the default today lowers the learning rate after epoch 400.

## scQuint and LeafletFA fits

The scQuint and LeafletFA fits of Figure 1 are not refitted by this repository: the evaluation applies the saved fits to the TEST inputs (`evaluate/latents/embed_scquint.py`, `evaluate/latents/leafletfa_latents.py`).

- scQuint: one fit per atlas on the TRAIN cells' junction counts (`export_latents.py --model_kind counts`, `<DS>_TRAIN_counts.npz`), in the scQuint environment on the CPU (16 cores). Its introns are grouped with scQuint's `group_introns(by="three_prime")` on the full junction table, which keeps 51,119 of the 79,768 junctions, and the model is scQuint's `run_vae` with its default settings (`training.splicing_baselines.scquint`), torch and numpy seeded with `seed`. The fit saved the network weights (`<DS>_vae_state.pt`) and the junction table with the kept junctions and their intron groups (`<DS>_junctions.tsv`). The fitting script is not on this branch yet. In the paper's jobs the fit and the main test's embedding ran in one job, and the saved model applied to the same inputs gives that embedding again (`embed_scquint.py main_test`).
- LeafletFA: three fits per atlas (seeds 0, 1 and 2, seed 0 being the main fit), made with the LeafletFA repository's driver (`scripts/splicevi_baseline/run_leafletfa_baseline.py --train <TRAIN file> --K 20 --seed <s> --phi-dtype float64 --device cuda`, its default fitting settings: 16,200 steps of 8,192 cells, learning rate 0.025 decaying to a tenth, per-ATSE concentration at least 2) on a GPU (RTX PRO 6000 Blackwell) in the LeafletFA environment. Each fit folder (`tools.leafletfa_fits`, `<dataset name>/full_K20_s<s>_f64/fit/`) holds `fit.npz` (the globals and the TRAIN cells' loadings) and the fitting checkpoint. The TMS seed-0 fit ran from a LeafletFA working tree with uncommitted changes (its run record says so). The other five ran from commits with the same model code (`leafletfa/`) as the head of LeafletFA's main branch.

## Resources (measured on the paper's jobs, one GPU each unless marked CPU)

Memory to request is the measured peak (sacct MaxRSS) plus 25%.

| Models | Run time | Peak memory | Request |
|---|---|---|---|
| TMS SpliceVI, one replicate (all TMS groups) | 4 h 45 min to 5 h | 44-46 GB | 58 GB |
| AB SpliceVI, one replicate (all AB groups) | about 5 h | 49 GB | 61 GB |
| Downsampled AB, downsampled metacells / full depth | 35 min to 1 h / 2 h | 13 GB / 24 GB | 17 GB / 30 GB |
| Joint AB + EasySci / EasySci only | 4 h 20 min / 1 h 5 min | 27 GB / 5 GB | 34 GB / 6 GB |
| Transfer, fine-tuned decoders | 6 h 30 min (stopped early at epoch 171) | 31 GB | 38 GB |
| Transfer, fine-tuned encoders | 1 h 50 min | 46 GB | 58 GB |
| scVI | 10-16 min | 44-46 GB (the paper's script read the whole MuData) | 58 GB |
| tuVI / TRVI | 40 min / 2 h, then 1 h 20 min resumed | | 96 GB |
| scQuint (CPU, 16 cores) | 2-2 h 40 min | | 96 GB |

## Where the training inputs come from

- The TMS and AB training files, the files without a held-out population and the EasySci training-nuclei MuData: the data step (`data/README.md`).
- `joint_allen_easysci` and `easysci_only`: `data/build_joint_allen_easysci.py`, written to `data/joint_allen_easysci/joint_allen_easysci.h5mu` and `data/joint_allen_easysci/easysci_only.h5mu` in the run (the names `train/training.py` expects, `DATA_FILES`).
- The tuVI and TRVI input files: `data/make_tuvi_trvi_inputs.py`.
- The TRAIN junction counts scQuint was fitted on: `evaluate/latents/export_latents.py --model_kind counts`.
