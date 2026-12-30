# Known splicing switches across AB cell groups

These scripts test whether SpliceVI's predicted PSI follows known neuronal splicing switches (Figure 2a-b, the switch classes supplementary figure and the numbers about them), and apply the same test to every junction of every ATSE (the genome-wide imputation supplementary figure). They use the AB TEST cells and the three AB replicates.

Ten ATSEs are scored, seven positive controls (Nrxn1-3 SS4, Gria2 flip / flop, Grin1 exon 5, Agrn z and y sites) and three more, each by one inclusion junction (`evaluation.known_switches.atses` in `config/settings.yaml`). Every ATSE is decoded with its ATSE fold hidden from the encoder, so a cell's prediction never sees its own reads on that ATSE. A cell group is the cell type annotation without its cluster number. Cell groups are compared between random halves of the TEST animals (20 splits), with the prediction from half A and the observed PSI from half B.

| Script | What it does |
|---|---|
| `switches.py` | Shared: the ATSE list, cell groups, the halves of the animals (the decoding with an ATSE's fold hidden is in `common/splicevi_models.py`) |
| `score_switches.py` | Per replicate: per-cell measures and the comparison across cell groups (Figure 2a), and the per-cell file (Figure 2b) |
| `score_all_junctions.py` | Every junction of the positive-control ATSEs, replicate 1 (switch classes figure, panel c) |
| `score_every_atse.py` | The Figure 2a test on every junction of every ATSE: `decode` per replicate (sums per cell group and animal), `score` over the three replicates |
| `switch_summaries.py` | Tables built from the three replicates' outputs: read coverage, Spearman rho, neuron class tests, the read-weighting check |

## Inputs

- The AB TEST and TRAIN MuData (`data/README.md`) and the three AB SpliceVI replicates (`train/README.md`).

## Outputs

The file names are the ones the figures and the ledger read.

| File | Script | Contents |
|---|---|---|
| `switch_percell_rep<rep>.tsv` | `score_switches.py` | Per ATSE, predictor and group size: MAE, centered r and within-group r per cell |
| `s111_subclass_rep<rep>.tsv` | `score_switches.py` | Per ATSE, split and method (decoder, raw half A): r across groups, sign agreement, MAE against half B |
| `s111_subclass_values_rep<rep>.tsv` | `score_switches.py` | The group values per split: decoder (`dec`), raw half A (`raw`), half B (`truth`) |
| `s111_cells_rep<rep>.npz` | `score_switches.py` | Per cell: decoded PSI, reads, TRAIN predictors, group, animal, joint latent |
| `alljunc_*_rep1.*` | `score_all_junctions.py` | Decoded PSI of every junction, values per split and group, r per junction |
| `group_sums_{W,K,N,C}_rep<rep>.npz`, `samples_rep<rep>.txt`, `samples_data.npz` | `score_every_atse.py decode` | Sums per cell group and animal: ATSE reads x decoded PSI, junction reads, ATSE reads, observing cells |
| `per_junction.tsv.gz`, `summary.tsv`, `controls.tsv`, `pooled_per_split.tsv` | `score_every_atse.py score` | r per junction (imputed and split-half ceiling), the summary, the positive-control junctions, the pooled departure r per split |
| `event_coverage.tsv`, `switch_extra.tsv`, `class_*.tsv`, `weighting_check.tsv` | `switch_summaries.py` | The summary tables listed in the script |

## Usage

```bash
export PYTHONPATH=$PWD        # repository root
for rep in 1 2 3; do
  python evaluate/known_switches/score_switches.py --model_dir <AB replicate $rep> --replicate $rep \
      --test_mdata <AB test .h5mu> --train_mdata <AB train .h5mu> --out_dir <out>
done
python evaluate/known_switches/score_all_junctions.py --model_dir <AB replicate 1> --replicate 1 \
    --test_mdata <AB test .h5mu> --out_dir <out> --switch_dir <out>
python evaluate/known_switches/switch_summaries.py --switch_dir <out> --out_dir <out>
for rep in 1 2 3; do
  python evaluate/known_switches/score_every_atse.py decode --model_dir <AB replicate $rep> --replicate $rep \
      --test_mdata <AB test .h5mu> --train_mdata <AB train .h5mu> --out_dir <every ATSE dir>
done
python evaluate/known_switches/score_every_atse.py score --switch_dir <out> --out_dir <every ATSE dir>
```

## CPU type and resources

Results depend slightly on the CPU type. The decoding runs in single precision, and even the double-precision correlations of replicate 1 differ in the last digits (about 1e-15) between CPU generations. The original jobs ran on the CPU types recorded in `evaluation.known_switches.cpu` (replicate 1 on an AMD node, replicates 2 and 3 on two older Intel generations, the all-junction decode on an Intel node), with 8 CPUs for the scoring and 4 for the all-junction decode. The scripts do not read these settings, but the pipeline's jobs request the same CPU types and numbers of CPUs, which reproduces the original files exactly. When running the scripts outside the pipeline, request them from the scheduler yourself. The models are loaded on the CPU (`evaluation.splicevi_load`).

The pipeline's jobs (`pipeline/jobs/evaluate_known_switches.yaml`) request 8 CPUs and 47 GB for `score_switches.py`, 4 CPUs and 47 GB for `score_all_junctions.py`, and 2 CPUs and 1 GB for `switch_summaries.py`. Measured on its runs, `score_switches.py` took 28 to 50 minutes per replicate and `score_all_junctions.py` about 40 minutes, each with a peak of 37-38 GB; `switch_summaries.py` takes about a minute.

`score_every_atse.py decode` takes about 1 hour per replicate with 4 CPUs and 67 GB (peak 53 GB), and `score` about 1 minute with 4 CPUs and 8 GB (peak 6 GB). The original jobs for it ran in an environment with numpy 2.4 and PyTorch 2.11 (newer than the one this repository's other jobs used), on the CPU types in `evaluation.known_switches.every_atse.cpu`. In that environment and on those CPU types, the SpliceVI version this repository uses gives the original files exactly.
