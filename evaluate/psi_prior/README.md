# PSI prior strength

These scripts make the tables of panels a and c of the PSI prior supplementary figure. The PSI prior pulls each cell's decoded PSI toward the population PSI with strength kappa. The evaluations compare SpliceVI models trained with kappa 0 (no prior), 0.02, 0.05 and 0.1, in three settings:
- TMS: the TMS TEST cells at full depth
- AB: the AB TEST cells at full depth
- ABthin: the AB TEST cells thinned in memory to EasySci depth (each read kept with probability 0.011)

In the thinned setting the expression counts and junction reads are thinned binomially. The ATSE totals, observed mask and PSI are then rebuilt from the thinned reads, and the models decode with their depth covariates at the training mean.

- **Null test (panel a).** Two random halves of one cell type, balanced by animal, have no real differences, so every DS junction between them is a false one. Each setting's five best-sampled cell types are split 20 times. DS uses the Figure 4 settings (DM posterior samples) at delta 0.1 and 0.25. The reported share is the share of runs with at least one DS junction at each nominal FDR, with a Clopper-Pearson 95% interval.
- **Positive control (panel a).** The same comparison between halves of two different cell types, kappa 0, where real differences exist.
- **Between-type differences (panel c).** Whether the prior reduces real differences between cell types. The test compares SpliceVI's mean decoded PSI over a type's cells without reads with the read-weighted PSI of the type's other cells, centered per junction over types (between-type r). Each kappa is paired with kappa 0 over the same animal resamples.

Panel b reads the scoring tables of the downsampled AB data (`evaluate/downsampled_allen/`).

| Script | What it does |
|---|---|
| `psi_prior.py` | Shared helper functions for the PSI prior evaluations: the settings, the in-memory thinning, the best-sampled cell types, the halves balanced by animal |
| `null_splits.py` | The null test for one setting, kappa and cell type |
| `positive_control.py` | The positive control for one setting |
| `between_type_differences.py` | The between-type measures for one setting and kappa, and the sums the summary needs |
| `summarize.py` | `null`: the null test over all types and splits, and the reading. `between_type_differences`: the between-type measures per setting, with paired differences |
| `figure_tables.py` | The tables of panels a and c |

## Inputs

- The TMS and AB TEST and TRAIN MuData (`data/README.md`).
- The SpliceVI models of each atlas trained with each kappa (`train/README.md`, replicate 1 each).
- For `between_type_differences.py`, the TRAIN junction reads and junction table that `export_latents.py --model_kind counts` writes (`evaluate/latents/`).

## Outputs

All in one folder (`--out_dir`). The file names are the ones the figure reads.

| File | Script |
|---|---|
| `null_splits/<setting>_k<kappa>_t<type>.tsv`, `null_splits/types_<setting>.tsv` | `null_splits.py` |
| `positive_control/<setting>_posctrl.tsv` | `positive_control.py` |
| `shrinkage/<setting>_k<kappa>.tsv`, `shrinkage/<setting>_k<kappa>_accumulators.npz` | `between_type_differences.py` |
| `null_summary.tsv`, `reading.tsv`, `shrinkage/summary_<setting>.tsv` | `summarize.py` |
| `figure/a_null_calls.tsv`, `figure/a_positive_control.tsv`, `figure/c_shrinkage.tsv` | `figure_tables.py` |

The `shrinkage/` folder and `c_shrinkage.tsv` keep the original names, which the figure code reads.

## Usage

The summaries read the outputs of every job, so they run last.

```bash
export PYTHONPATH=$PWD        # repository root
for setting in TMS AB ABthin; do                  # ABthin uses the AB files and models
  for kappa in 0 0.02 0.05 0.1; do
    for type_index in 0 1 2 3 4; do
      python evaluate/psi_prior/null_splits.py --setting ${setting} --kappa ${kappa} --model_dir <model> \
          --test_mdata <test .h5mu> --type_index ${type_index} --out_dir <out>
    done
    python evaluate/psi_prior/between_type_differences.py --setting ${setting} --kappa ${kappa} --model_dir <model> \
        --test_mdata <test .h5mu> --train_mdata <train .h5mu> --counts_dir <counts folder> --out_dir <out>
  done
  python evaluate/psi_prior/positive_control.py --setting ${setting} --model_dir <kappa 0 model> \
      --test_mdata <test .h5mu> --out_dir <out>
  python evaluate/psi_prior/summarize.py between_type_differences --setting ${setting} --out_dir <out>
done
python evaluate/psi_prior/summarize.py null --out_dir <out>
python evaluate/psi_prior/figure_tables.py --out_dir <out>
```

## CPU type and resources

The settings are in `config/settings.yaml` (`evaluation.psi_prior`), with the CPU types of the original jobs (`evaluation.psi_prior.cpu`).

The pipeline's jobs (`pipeline/jobs/evaluate_psi_prior.yaml`) request 8 CPUs each, as the original jobs had; memory and times below are the job file's requests and the times measured on its runs:
- `null_splits.py`: 35 GB (TMS), 38 GB (AB) or 40 GB (downsampled AB) (peak 35 GB), 1.5 to 10 hours per job (most 2 to 4)
- `positive_control.py`: 35 to 42 GB (peak 31 GB), 25 to 95 minutes
- `between_type_differences.py`: 32 GB (TMS), 41 GB (AB) or 52 GB (downsampled AB) (peak 39 GB), 10 to 30 minutes

`summarize.py between_type_differences` takes 4 CPUs, 2 to 3 GB and 1.3 to 2.3 hours per setting (over 3 hours on the oldest nodes). The other summaries take 1 CPU, 8 GB and under a minute.

The DS tests sample from the model. The original runs did not seed them, and the positive control's counts change from run to run by a few percent: for TMS microglia vs B cells at delta 0.1 and FDR 0.05, the current figure panel shows 290 DS junctions and two later runs of the same code 295 and 301. `positive_control.py` therefore sets a seed before each test (`evaluation.psi_prior.positive_control.seed`), so a rerun repeats exactly, but the current figure panel, which came from the unseeded run, cannot be reproduced exactly. The null test finds no DS junctions in any run, and its tables and the ledger numbers of this step were identical in every rerun.
