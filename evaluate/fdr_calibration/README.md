# FDR calibration

These scripts make the tables of the FDR calibration supplementary figure and its numbers. They test whether SpliceVI's posterior expected FDR is calibrated, that is whether about 5% of the DS junctions reported at an expected FDR of 5% are false.

The DS junctions at expected FDR level L are the largest set whose mean (1 - proba_ds) is at most L (`common/significance.py`). They are kept when their read support (the smaller of `n_obs_group1` and `n_obs_group2`) is at least k. Two data sets are scored, each with the DM posterior sample (the original setting) and the posterior mean:
- **Downsampled AB** (the 45 pairs of Figure 3): DS on the downsampled data, judged against the full-depth data. In reference A a DS junction is true when full-depth LeafCutter finds it, among the junctions in introns it tested. In reference B it is true when the full-depth pooled dPSI is at least 0.1 in the direction of SpliceVI's dPSI, among junctions with at least 20 full-depth ATSE reads in each cell type.
- **EasySci** (the pairs of Figure 4): DS of the transfer model with fine-tuned decoders on the training metacells, judged against the unseen nuclei (reference B with at least 5 unseen reads in each cell type).

The null test splits one cell type's metacells into two random groups, so every DS junction between them is false. There are two kinds of split: each donor's metacells dealt to both groups, or a random half of the donors against the rest. It runs both models of the original DS runs with their settings.

| Script | What it does |
|---|---|
| `calibration_tables.py` | `junctions`: every junction with proba_ds >= 0.5 or significant at a level, the check of reference A, and the tables by level and read support and by proba_ds bin. `subsets`: the tables by read-support minimum, proba_ds cutoff, full-depth read minimum and rare cell types |
| `null_splits.py` | `splits`: the null test for one model and kind of split (with `--check`, one real pair of the original run recomputed first). `summarize`: the splits with DS junctions, per model, kind and cell type |

## Inputs

- The SpliceVI DS runs (`evaluate/splicevi_de_ds/<run>/<setting>/`, given as the folder `evaluate/splicevi_de_ds/`): for each data set the run folder of `evaluation.fdr_calibration.de_ds_runs` (`downsampled_allen`, `transfer_finetuned_decoders`) and for each DS setting the folder of `evaluation.fdr_calibration.runs`.
- The downsampled AB data: the full-depth pair folders (`evaluate/downsampled_allen/pairs_full/`), `evaluate/downsampled_allen/paper_tables/ds_precision_by_read_support.tsv` (reference A must reproduce it) and the downsampled MuData (`data/downsampled_allen/mdata/thinned.h5mu`).
- EasySci: the pair folders of the unseen nuclei (`evaluate/easysci/pseudobulk_valid/`), `evaluate/easysci/figure4_tables/cell_type_groups.tsv` (`figure4_tables.py`) and the training metacells.
- For the null test, the model trained on the downsampled AB data and the transfer model with fine-tuned decoders (`train/README.md`).

## Outputs

`calibration_tables.py` writes to one folder:
- `junctions_p50.tsv.gz`, `calls_table.tsv`, `per_pair.tsv`, `reliability.tsv` (`junctions`)
- `reliability_v2.tsv`, `restore_support.tsv`, `restore_pcut.tsv`, `reference_noise.tsv`, `rare_easysci.tsv` (`subsets`)

The figure reads `restore_support.tsv` and `reliability_v2.tsv`.

`null_splits.py` writes to another folder: `<model>_splits.tsv` (donors dealt to both groups), `<model>_mouse_splits.tsv`, `<model>_check.tsv` and `summary.tsv`.

## Usage

```bash
export PYTHONPATH=$PWD        # repository root
python evaluate/fdr_calibration/calibration_tables.py junctions --splicevi_de_ds_dir <splicevi_de_ds> \
    --full_depth_pairs <pairs_full> --figure_tables_dir <paper_tables> --downsampled_mdata <downsampled .h5mu> \
    --unseen_pseudobulk_dir <unseen nuclei pairs> --easysci_mdata <training metacells .h5mu> --out_dir <out>
python evaluate/fdr_calibration/calibration_tables.py subsets --cell_type_groups <cell_type_groups.tsv> --out_dir <out>
for model in ab easysci; do
  for kind in donor_balanced mouse; do
    python evaluate/fdr_calibration/null_splits.py splits --model ${model} --model_dir <model> --mdata <data .h5mu> \
        --cell_types <the five cell types of evaluation.fdr_calibration.null_splits.cell_types> --split_kind ${kind} \
        --out_dir <null dir>      # add --check --reference_run <the original DS run> to recompute one real pair first
  done
done
python evaluate/fdr_calibration/null_splits.py summarize --out_dir <null dir>
```

## CPU type and resources

The settings are in `config/settings.yaml` (`evaluation.fdr_calibration`). The original jobs ran on the io partition's AMD nodes. The CPUs and memory below are what the pipeline's jobs request (`pipeline/jobs/evaluate_fdr_calibration.yaml`), with times and peaks measured on its runs:
- `calibration_tables.py`: 1 CPU, 16 GB (`junctions`, 2 minutes) and 8 GB (`subsets`, under a minute)
- `null_splits.py splits`: 4 CPUs, 26 GB (AB) or 38 to 39 GB (EasySci) (peak 21 and 31 GB), about 2 hours per model and kind of split, in the newer-PyTorch environment (`paths.environments.python_gpu`) on the CPU
- `null_splits.py summarize`: 1 CPU, 8 GB, seconds
