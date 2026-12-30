# Within-type prediction

These scripts test whether SpliceVI predicts how a cell's splicing departs from the mean of its tissue-cell type (the Supplementary Figure on within-type prediction and the Supplementary Note about it), in TMS and AB, with SpliceVI replicate 1.

An entry is one observed TEST cell and junction, in tissue-cell types with at least 200 TEST cells, and a group is one tissue-cell type and one junction with at least 10 observing cells. The observed departure is the entry's PSI minus the leave-one-cell-out TEST pseudobulk of its group. The predicted departure is the prediction minus its mean over the group's cells, weighted by ATSE reads. The statistic is r of the two, pooled over all entries, with a 95% interval from 1,000 resamples of mice and a shuffled control (predictions permuted among the cells of each group). A predictor that knows only the cell type scores 0.

SpliceVI decodes every entry with its ATSE's fold hidden from the encoder. It is compared with predictions from expression alone, all fitted on TRAIN cells with their settings chosen by the score on TRAIN half B (fitted on half A of the TRAIN animals):
- a ridge per junction on the matched scVI latent, weighted by ATSE reads
- the read-pooled PSI of the nearest TRAIN cells of the same type in that latent, the 50 nearest and the number chosen by CV (50, 200 or 500)

Each is also scored partial on four per-cell quality covariates (log library size, log detected genes, log observed junctions, Scrublet doublet score), and those covariates alone are a predictor of their own.

| Script | What it does |
|---|---|
| `within_type.py` | Shared: entries and groups, the statistic with its bootstraps, the quality covariates, the ridge, the neighbors |
| `decode_and_score_quality.py` | First step per atlas: SpliceVI's predictions at the entries (saved), and the quality-only predictor |
| `score_within_type.py` | Second step per atlas: SpliceVI, the ridge on scVI and the neighbors, as is and partial on QC, with the paired differences |

## Inputs

- The TRAIN and TEST MuData of TMS and AB (`data/README.md`).
- SpliceVI replicate 1 of each atlas (training groups `tms` and `allen`) and the scVI replicate 1 of each atlas, trained with seed 20260926 (`train/README.md`).

## Outputs

In one folder, with `<prefix>` = `TMS_rep1` or `AB_rep1`. The tables keep the names the figure and the ledger read.

| File | Script | Contents |
|---|---|---|
| `<prefix>_within_type_controls_qc.tsv` (+ `_cvgrid.tsv`) | `decode_and_score_quality.py` | r of the quality-only predictor, its penalty grid |
| `<prefix>_joint_hidden.npy`, `<prefix>_entries_signature.npy` | `decode_and_score_quality.py` | SpliceVI's predictions and a fingerprint of the entries, for the second step |
| `<prefix>_within_type_controls_ridge_partialqc.tsv` (+ `_cvgrid.tsv`) | `score_within_type.py` | r of every predictor (as is and partial on QC) with shuffled controls, the paired differences, the CV grids |

## Usage

```bash
export PYTHONPATH=$PWD        # repository root
python evaluate/within_type/decode_and_score_quality.py --atlas tms --model_dir <TMS SpliceVI replicate 1> \
    --test_mdata <TMS test .h5mu> --train_mdata <TMS train .h5mu> --out_dir <out>
python evaluate/within_type/score_within_type.py --atlas tms --scvi_dir <TMS scVI replicate 1> \
    --test_mdata <TMS test .h5mu> --train_mdata <TMS train .h5mu> --out_dir <out>
```

The same with `--atlas allen` and the AB files. For AB, the second step fits the ridge on scVI and runs the CV on about 20,000 TRAIN cells, drawn in proportion to each tissue-cell type with at least 10 per type (20,018 cells in the original run, `evaluation.within_type.atlases`). The quality-only ridge of the first step uses every TRAIN cell.

## The original runs

The original tables also hold rows that no figure or number uses, and these scripts do not write them:
- a second SpliceVI model
- r by fifths of ATSE coverage and of three quality covariates
- in AB, the same statistics for cell groups at subclass and cluster level
- in the first step's table, SpliceVI's rows (the second step writes them)

The shuffled controls share one random generator, drawn in the order the predictors are scored. The original runs drew more shuffles from it (a second SpliceVI model, and in AB one per level), so the scripts draw and discard those too (`paper_shuffle_levels`, `paper_skipped_models` in `evaluation.within_type`), and every value of the rows they write is the same as in the original tables.

The original second step fixed the scVI ridge penalty at 10,000 and compared two neighbor settings (the 50-cell reference and the setting an earlier run had chosen over the full grids of five penalties and six neighbor settings). These scripts search the full grids, which choose the same settings, so the TEST values are the same. Only the CV grid tables have more rows.

## CPU type and resources

Results depend slightly on the CPU type and thread count. The original jobs ran on the CPU types recorded in `evaluation.within_type.cpu`, with 8 CPUs for the first step and 16 for the second. The scripts do not read these settings, but the pipeline's jobs (`pipeline/jobs/evaluate_within_type.yaml`) request the same CPU types and numbers of CPUs, which reproduces the original files exactly. When running the scripts outside the pipeline, request them from the scheduler yourself.

The pipeline's jobs request 8 CPUs and 72 GB (TMS) or 129 GB (AB) for the first step and 16 CPUs and 122 GB (TMS) or 226 GB (AB) for the second. Measured on its runs: the first step peaked at 57 GB (TMS, 34 minutes) and 112 GB (AB, 1.7 hours), the second at 57 GB (TMS, 43 minutes) and 183 GB (AB, 1.8 hours).
