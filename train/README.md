# Training

Trains every model the paper uses: the SpliceVI models, the two transfer models fitted to EasySci, and the comparison methods of Figure 1.

The settings are in `config/settings.yaml`, section `training`.

## Scripts

| Script | What it trains | Writes, inside `<run>/train/` |
|---|---|---|
| `train_splicevi_group.py` | One SpliceVI model of a group of `training.splicevi` (one replicate, and one held-out population or setting value for the groups that have them), from scratch | `<group>[/<variant>]/rep<i>/`: `model.pt` (with the per-epoch losses, `history_`) and `run_info.json` |
| `train_transfer.py --model finetuned_decoders` | The main EasySci model: AB replicate 1 with its decoders fine-tuned on the EasySci training-nuclei metacells (`SPLICEVI.finetune_decoders`) | `transfer_finetuned_decoders/`: `model.pt` (with the fine-tuning history and settings), `checkpoint/`, `train.log`, `run_info.json` |
| `train_transfer.py --model finetuned_encoders` | AB replicate 1 with its decoders frozen and its encoders trained on the EasySci training-nuclei metacells | `transfer_finetuned_encoders/`: `model/model.pt`, `train_history.csv`, `result.json`, `run_info.json` |
| `train_scvi.py` | One scVI model (expression only) of an atlas | `scvi_<atlas>/rep<i>/`: `model.pt` and `run_info.json` |
| `train_tuvi_trvi.py` | tuVI, or one of the two TRVI runs (first run, `--resume`), of one dataset, with the authors' code | `tuvi/<DS>/`, `trvi_first_run/<DS>/`, `trvi/<DS>/`: the best checkpoint and `run_info.json` |
| `train_scquint.py` | scQuint of one dataset, in the scQuint interpreter on the CPU | `scquint/`: `<DS>_junctions.tsv`, `<DS>_mapping.tsv`, `<DS>_vae_state.pt`, `run_info_<DS>.json` |
| `train_leafletfa.py` | LeafletFA of one dataset and seed, with the LeafletFA repository's driver | `leafletfa/<DS>/seed<s>/`: `fit/fit.npz`, the driver's `run_record.json`, `run_info.json` |
| `training.py` | Shared helper functions: where each training file and model is inside a run, settings resolved over a function's defaults, seeding, the run record | |

The SpliceVI scripts pass every model and training argument explicitly: the defaults of the installed SpliceVI with the settings put in, and a setting that is not an argument of the installed version stops the script. `train_scvi.py` passes the settings listed in `training.scvi` and leaves the other scVI arguments at the defaults of the installed scvi-tools. `run_info.json` records the resolved arguments, the seed, the training file, the code commits, the node and the package versions. `--max_epochs` and, in `train_splicevi_group.py` and `train_scvi.py`, `--no_training` (build the model and save it untrained) are for checks.

The training files are data step outputs inside the run, found by their names in the settings (`training.py`, `DATA_FILES`): `tms_train` and `allen_train` are the 70 / 30 training files in `data/tms/` and `data/allen/`, `tms_train_without_population` is `data/held_out/<key>.h5mu` (the keys of `evaluation.held_out_populations.populations`), `downsampled_allen_thinned` and `downsampled_allen_full` are in `data/downsampled_allen/mdata/`, `allen_replay_subset` is `data/replay/allen_train_20k.h5mu` and `easysci_training_nuclei` is `data/easysci/easysci_training_nuclei_metacells.h5mu`. The fine-tuned-decoders model reads the EasySci model-ready splicing AnnData of the training nuclei directly (`config/paths.yaml`, `data.easysci_model_ready.training_splicing`), as the original job did.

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

Each command is one GPU job, in the environment the group names (`environment`, default `python`). In `python`, avoid the GPU nodes `paths.scheduler.exclude_gpu_nodes.python`. The original TMS, AB and scVI models were trained on NVIDIA L40S GPUs. In `python_gpu`, the model on downsampled AB data and both transfer models were trained on L40S GPUs and the others (the downsampled models with the PSI prior and at full depth, the joint and the EasySci-only models) on NVIDIA RTX PRO 6000 Blackwell GPUs (`b6k`). The pipeline requests the same GPU type for each (`pipeline/jobs/train.yaml`).

## Settings

Every SpliceVI setting not listed in `training` is the SpliceVI default (SpliceVI 0.2.0 or later), the setting the original models were trained with. Each model group lists only what differs from those defaults:

- `atlas_settings`: what all models of an atlas share. Tabula Muris Senis models correct for the mouse (`batch_key: mouse.id`). Allen Brain models have one batch and no adversarial mixing.
- `splicevi`: one entry per model group, with its training data (a data step output, see `data/README.md`), its replicates and any setting of its own. Replicate i is trained with seed `seed_base + i`. A group with `one_model_per_population` or `one_model_per_init_value` has one model per listed value.
- `transfer_finetuned_decoders`, `transfer_finetuned_encoders`: the two models fitted to the EasySci training-nuclei metacells, both starting from the first AB replicate.
- `scvi`, `splicing_baselines`: the comparison methods. tuVI, TRVI, scQuint and LeafletFA run with their authors' code (`config/paths.yaml`, `tools`).

`environment` names the entry of `paths.environments` a group was trained in, when it is not `python`.

## Models

| Group | Models | Used in |
|---|---|---|
| `tms`, `allen` | 3 replicates each | Figures 1 and 2 and the supplementary figures behind them, S_molecules, S_kappa (kappa 0). AB replicate 1 is the base of both transfer models |
| `tms_raw_psi_input`, `allen_raw_psi_input` | 3 each | Figure 1 (raw PSI input ablation) |
| `tms_without_held_out_population` | 4 populations x 3 replicates | Figure 2c, S_loco_detail |
| `tms_psi_prior`, `allen_psi_prior` | kappa 0.02, 0.05, 0.1, replicate 1 | S_kappa |
| `downsampled_allen`, `downsampled_allen_psi_prior`, `downsampled_allen_full_depth` | 1 each | Figure 3, S_kappa b, S_dsde_settings a-d, S_fdr_calibration |
| `joint_allen_easysci`, `easysci_only` | 1 each | S_easysci_validation c |
| `transfer_finetuned_decoders` | 1 | Figure 4, S_easysci_data, S_easysci_validation, S_slain1, S_dsde_settings e-f, S_fdr_calibration |
| `transfer_finetuned_encoders` | 1 | S_easysci_validation h |
| `scvi` | 3 per atlas | Figure 1, S_within_type, S_latent_overlap, and TMS replicate 1 in Figure 2c |
| tuVI, TRVI, scQuint | 1 per atlas (TRVI: the resumed run; its first run in `trvi_first_run/`) | Figure 1 |
| LeafletFA | 3 seeds per atlas (seed 0 is the main fit, seeds 1-2 the replicates) | Figure 1 |

## How the original models were trained

The settings above were checked against the record of every original model: the training records of the pipeline runs, the settings printed in the training logs, and the fine-tuning settings stored in the transfer model. All match.

- The three TMS scVI models of Figure 1 were trained without a seed. The other scVI models used the replicate seeds. A reproduction seeds all of them, so its TMS scVI models can only match the original ones within replicate variation.
- The original TRVI runs stopped at a 2-hour time limit and were resumed once from their best checkpoint, with warm-up and temperature annealing off. Every TRVI result of the paper uses the resumed checkpoints. Trained instead as one uninterrupted run (`--max_epochs 1000`, which drops the stop points, and no `--resume`), TRVI ran until early stopping (best epoch 193 for TMS and 241 for AB) and gave a cell-type kNN accuracy of 0.667 (TMS) and 0.449 (AB) in the Figure 1 test, against 0.653 and 0.455 for the resumed runs. Like the resumed runs, it lost no accuracy on the content-only input, and its AUROC for the planted changes stayed within 0.01 of theirs at every shift. The conclusions drawn from Figure 1 for TRVI therefore do not depend on the stop and resume.
- The downsampled AB models and the four EasySci models were trained in `python_gpu` (newer PyTorch). The others were trained in `python`.
- The pipeline's SpliceVI models and the scVI models were trained with a Weights & Biases logger, so their saved `model.pt` has no per-epoch history (their per-epoch losses are in the W&B run files). The scripts here use the scvi-tools logger, which stores the history in `model.pt`. The logger only reads values and does not change training.
- The fine-tuned-encoders job ran a SpliceVI version whose `SPLICEVI.train` default was a constant learning rate (no scheduler). The settings now state it (`lr_scheduler_type: plateau`, which without `reduce_lr_on_plateau` means no scheduler), because the default today lowers the learning rate after epoch 400.

## Note on redoing evaluations after retraining models

A retrained model is close to the original one but not identical, even from the same seed. GPU sums are added in no fixed order, and the differences will accumulate over training. The SpliceVI version the original models were trained with also drew a random number at each training step for a debugging check (removed since), so a retrain follows another random path. With the random-draw debugging statements taken out of the old version, the old and the current SpliceVI give identical weights after training on a CPU. The evaluations of retrained models therefore differ from those of the original models. One retrained model of each SpliceVI group and three retrained scVI replicates per atlas gave the following:

- Within the variation between the original replicates, or close to the original single models: the TMS models (both PSI inputs), the TMS model without the spleen B cells, the TMS and AB models with the PSI prior (kappa 0.1), the downsampled AB model at full depth, the joint and EasySci-only models and both transfer models. The model on downsampled AB data finds 9% more DS junctions in all (96,524 against 88,612) and 8% more junctions found by LeafCutter at precision 0.7 (1,793 against 1,660), with precision 0.65 against 0.63 at read support 3-9.
- Two evaluations differ by more than the variation between the original replicates, without changing the conclusions drawn from them. The cell-type kNN accuracy and planted-change AUROC of the AB splicing latent space are lower (`evaluate/latents/README.md`), and the downsampled AB model with the PSI prior finds more DS junctions (`evaluate/downsampled_allen/README.md`).
- scVI: retrained with the replicate seeds and the same settings, its kNN accuracy is 0.611-0.624 on AB and 0.735-0.742 on TMS, against 0.611-0.616 and 0.739-0.746 for the original replicates. Only 2 of the 6 retrained models fall within mean ± 2 SD of the original ones, so scVI varies between training runs more than its three original replicates suggest, which is why Figure 1 compares three replicates of each model. The planted-change AUROC and the similarity of the latent spaces (CKA, shared neighbors) are within the variation between the original replicates.

## How the original scQuint and LeafletFA fits were made

The evaluation applies the scQuint and LeafletFA fits to the TEST inputs (`evaluate/latents/embed_scquint.py`, `evaluate/latents/leafletfa_latents.py`). The original fits were made as follows, and `train_scquint.py` and `train_leafletfa.py` make them the same way (section "Training tuVI, TRVI, scQuint and LeafletFA").

- scQuint: one fit per atlas on the TRAIN cells' junction counts (`export_latents.py --model_kind counts`, `<DS>_TRAIN_counts.npz`), in the scQuint environment on the CPU (16 cores). Its introns are grouped with scQuint's `group_introns(by="three_prime")` on the full junction table, which keeps 51,119 of the 79,768 junctions, and the model is scQuint's `run_vae` with its default settings (`training.splicing_baselines.scquint`), torch and numpy seeded with `seed`. The fit saved the network weights (`<DS>_vae_state.pt`) and the junction table with the kept junctions and their intron groups (`<DS>_junctions.tsv`). In the original jobs the fit and the main test's embedding ran in one job, and the saved model applied to the same inputs gives that embedding again (`embed_scquint.py main_test`).
- LeafletFA: three fits per atlas (seeds 0, 1 and 2, seed 0 being the main fit), made with the LeafletFA repository's driver (`scripts/splicevi_baseline/run_leafletfa_baseline.py --train <TRAIN file> --K 20 --seed <s> --phi-dtype float64 --device cuda`, its default fitting settings: 16,200 steps of 8,192 cells, learning rate 0.025 decaying to a tenth, per-ATSE concentration at least 2) on a GPU (RTX PRO 6000 Blackwell) in the LeafletFA environment. Each fit folder (`tools.leafletfa_fits`, `<dataset name>/full_K20_s<s>_f64/fit/`) holds `fit.npz` (the globals and the TRAIN cells' loadings) and the fitting checkpoint. The TMS seed-0 fit ran from a LeafletFA working tree with uncommitted changes (its run record says so). The other five ran from commits with the same model code (`leafletfa/`) as the head of LeafletFA's main branch.

## Training tuVI, TRVI, scQuint and LeafletFA

The comparison methods of Figure 1 are trained with their authors' code, each in its own environment, and written where the evaluation reads them (`config/saved_models.yaml`).

| Script | What it trains | Environment | Writes, inside `<run>/train/` |
|---|---|---|---|
| `train_tuvi_trvi.py --model tuvi` | tuVI of one dataset (TMS or AB) | `paths.interpreters.tuvi_trvi_python`, one L40S GPU (its PyTorch has no kernels for the b6k GPUs) | `tuvi/<DS>/`: the best checkpoint, the authors' loss plot (`figures/tabulaMuris/`) and `run_info.json` |
| `train_tuvi_trvi.py --model trvi` | the first TRVI run, with KL warm-up and temperature annealing | same | `trvi_first_run/<DS>/`, as above |
| `train_tuvi_trvi.py --model trvi --resume` | the second TRVI run, from the first run's best checkpoint (network and optimizer) with warm-up and annealing off | same | `trvi/<DS>/`, as above |
| `train_scquint.py train` | scQuint of one dataset | SpliceVI's environment, which starts the fit in `paths.interpreters.scquint_python` (CPU, 16 cores) | `scquint/`: `<DS>_junctions.tsv`, `<DS>_mapping.tsv`, `<DS>_vae_state.pt` and `run_info_<DS>.json` |
| `train_leafletfa.py` | LeafletFA of one dataset and seed | SpliceVI's environment, which starts LeafletFA's driver in `paths.interpreters.leafletfa_python` (one GPU) | `leafletfa/<DS>/seed<s>/`: `fit/fit.npz`, `fit/checkpoint.pt`, the driver's `run_record.json` and `run_info.json` |

Inputs: tuVI and TRVI read the run's tuVI and TRVI input files (`<run>/data/tuvi_trvi_inputs/<DS>`, `data/make_tuvi_trvi_inputs.py`), scQuint the TRAIN junction counts written by `evaluate/latents/export_latents.py --model_kind counts` (`<run>/evaluate/latents/emb/inputs`), and LeafletFA the dataset's TRAIN file of the data step.

```bash
export PYTHONPATH=$PWD
TUVI_TRVI_PYTHON=$(python -m common.config get paths.interpreters.tuvi_trvi_python)
$TUVI_TRVI_PYTHON -u train/train_tuvi_trvi.py --model tuvi --dataset TMS --run_id <run>
$TUVI_TRVI_PYTHON -u train/train_tuvi_trvi.py --model trvi --dataset TMS --run_id <run>
$TUVI_TRVI_PYTHON -u train/train_tuvi_trvi.py --model trvi --resume --dataset TMS --run_id <run>
python train/train_scquint.py train --dataset TMS --run_id <run>          # environment python, 16 CPUs
python train/train_leafletfa.py --dataset TMS --seed 0 --run_id <run>     # environment python, one b6k GPU
```

The settings are in `training.splicing_baselines`:

- tuVI and TRVI (`tuvi`, `trvi`): the networks are built with every constructor argument from the settings, He-initialized as in the authors' notebooks (TRVI's modality weights start equal), and trained with the authors' functions (`train_VAE`, `train_MMVAEplus`) and AdamW, with torch and numpy seeded with `seed`. The authors' trainer keeps only the checkpoint with the best validation loss, which holds the network, the optimizer and the losses of every epoch up to it. The original first TRVI runs were stopped by their job time limit after 146 (TMS) and 161 (AB) epochs, and the TMS resumed run after 93 epochs. The AB resumed run ended by early stopping. `trvi.stop_after_epochs` holds these numbers, and a rerun stops after the same epochs. A killed run leaves its best checkpoint in the trainer's `models/` folder, and a rerun stops until the model's folder is deleted.
- scQuint (`scquint`): the junctions are grouped with `group_introns` (`intron_groups`), and every argument of `run_vae` is passed from `fit` and `vae` (scQuint's defaults, with which the original fit ran). `run_vae` itself holds out 10% of the cells for early stopping on their reconstruction error. The fit also depends on Python's string hashing (scvi 0.5 keeps the cell attributes' names in a set, whose order changes with the hash seed) and on the threads of the linear algebra library, so the fit runs with `PYTHONHASHSEED` set to `python_hash_seed` (1, which gives the order of the original fits) and `OMP_NUM_THREADS` and `MKL_NUM_THREADS` set to `threads` (32, the logical CPUs of the original 16-CPU jobs). With them, a fit on the original CPU types (`cpu`: v5 for TMS, v4 for AB) gives the original AB fit exactly (every weight identical) and a TMS fit whose weights differ from the original by at most 5e-4.
- LeafletFA (`leafletfa`): the driver gets every fitting option from `fit` and every projection option from `evaluation.latents.leafletfa.projection`, and no file to project, so it only fits. The driver runs with only its environment's packages (`PYTHONNOUSERSITE=1`). `train_leafletfa.py` checks afterwards that the settings in the driver's record are the ones passed. A rerun after a killed job resumes the fit from the driver's checkpoint with another random stream (the seed plus the step it stopped at), so its result differs from an uninterrupted fit, and `run_info.json` records the step (`resumed_from_step`).

On a GPU, sums can be added in another order from run to run, and such last-digit differences grow during training, so retrained tuVI, TRVI and LeafletFA models can be close to the original ones without being identical: a retrained run can keep its best checkpoint at another epoch and give somewhat different latent spaces. In the checks of the training scripts (the first 3 epochs of tuVI and TRVI on the original GPU type, and complete LeafletFA fits), TRVI's losses and tuVI's TMS losses were identical to the original ones, tuVI's AB losses within 2e-6 (relative), and LeafletFA's losses within 3e-6 over all 16,200 steps. The training scripts refuse to write into a model folder that is a link to a saved model (`train/baselines.py`).

## Resources (measured on the original jobs, one GPU each unless marked CPU)

Peak memory is sacct's MaxRSS. The Request column is the memory each job requests in `pipeline/jobs/train.yaml`.

| Models | Run time | Peak memory | Request |
|---|---|---|---|
| TMS SpliceVI, one replicate (all TMS groups) | 4 h 45 min to 5 h | 44-46 GB | 64 GB |
| AB SpliceVI, one replicate (all AB groups) | about 5 h | 49 GB | 64 GB |
| Downsampled AB, downsampled metacells / full depth | 35 min to 1 h / 2 h | 13 GB / 24 GB | 40 GB / 40 GB |
| Joint AB + EasySci / EasySci only | 4 h 20 min / 1 h 5 min | 27 GB / 5 GB | 60 GB / 40 GB |
| Transfer, fine-tuned decoders | 6 h 30 min (stopped early at epoch 171) | 31 GB | 60 GB |
| Transfer, fine-tuned encoders | 1 h 50 min | 46 GB | 64 GB |
| scVI | 10-16 min | 44-46 GB (the original script read the whole MuData) | 64 GB |
| tuVI, TMS / AB | 42 / 39 min (L40S) | 9.0 / 8.7 GB | 12 GB |
| TRVI first run, TMS / AB | 2 h each (stopped by the time limit after 146 / 161 epochs) | 10.5 / 10.2 GB | 14 GB |
| TRVI resumed, TMS / AB | 1 h 18 min (stopped by the time limit after 93 epochs) / 57 min | 10.5 / 10.3 GB | 14 GB |
| scQuint (CPU, 16 cores), TMS / AB | 1 h 48 min / 2 h 40 min | 2.4 / 6.2 GB | 4 / 8 GB |
| LeafletFA fit, TMS / AB (b6k GPU, 8 CPUs) | 13 / 38 min | 9.2 / 21.3 GB (GPU 7 / 21 GB) | 12 / 27 GB |

## Where the training inputs come from

- The TMS and AB training files, the files without a held-out population and the EasySci training-nuclei MuData: the data step (`data/README.md`).
- `joint_allen_easysci` and `easysci_only`: `data/build_joint_allen_easysci.py`, written to `data/joint_allen_easysci/joint_allen_easysci.h5mu` and `data/joint_allen_easysci/easysci_only.h5mu` in the run (the names `train/training.py` expects, `DATA_FILES`).
- The tuVI and TRVI input files: `data/make_tuvi_trvi_inputs.py`.
- The TRAIN junction counts scQuint was fitted on: `evaluate/latents/export_latents.py --model_kind counts`.
- The TRAIN files LeafletFA is fitted on: the data step (`data/README.md`).
