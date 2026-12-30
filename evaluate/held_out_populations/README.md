# Tissue-cell type populations held out of training

These scripts test whether SpliceVI predicts the splicing of a TMS tissue-cell type population it never saw in training (Figure 2c, the supplementary figure on the held-out populations and the numbers about them). Four populations are held out, one per model (`evaluation.held_out_populations.populations` in `config/settings.yaml`), and each is trained with three seeds.

The model trained without a population decodes that population's TEST cells with every ATSE's fold hidden from the encoder. Its read-weighted mean per junction is compared with the population's read-pooled TEST PSI on the junctions whose ATSE has at least 20 TEST reads in the population (`min_test_reads`). The score is r of (predicted - p_bar) with (observed - p_bar) across junctions, where p_bar is the PSI of all TRAIN cells without the population. SpliceVI is compared with TRAIN pseudobulks of other populations: the nearest population in the held-out model's expression latent space and in the scVI model's, the populations of the same broad cell type in other tissues, and the relative named in advance. The best of them per seed is the comparator of Figure 2c. The population's own TRAIN pseudobulk (oracle) and a null that decodes each cell from a random TRAIN cell of another population are scored beside them.

| Script | What it does |
|---|---|
| `populations.py` | Shared: TRAIN pseudobulks, the population's TEST reads, the correlation by ATSE sums, both bootstraps, decoding from given latents |
| `score_held_out.py` | Per population and seed: every predictor's r, SpliceVI minus each comparator with ATSE-bootstrap and cell-bootstrap intervals |
| `read_seeds.py` | The reading over the three seeds: the best comparator per population and seed, and whether SpliceVI beats it |
| `score_random_cell.py` | Per population and seed: the null (random training cell) beside SpliceVI, the best comparator and the oracle, and one row per junction |
| `held_out_summaries.py` | The cell counts of each population, and the oracle comparison at higher TEST-read thresholds |

## Inputs

- The TMS TEST and TRAIN MuData (`data/README.md`).
- The models trained without each population (training group `tms_without_held_out_population`, three seeds each), the TMS SpliceVI replicates of the same seeds (group `tms`) and the TMS scVI model trained with seed 20260926 (`train/README.md`).

## Outputs

All in one folder of the evaluation. The file names are the ones the figures and the ledger read.

| File | Script | Contents |
|---|---|---|
| `rep<seed>/loco_<key>.tsv` | `score_held_out.py` | r per predictor and junction set (all, by TEST-read group, per entry), the differences with both intervals |
| `rep<seed>/loco_<key>_meta.tsv` | `score_held_out.py` | The nearest populations, junctions whose TRAIN reads are all in the population, the population PSI check |
| `reading.tsv`, `reading_summary.tsv` | `read_seeds.py` | The best comparator per population and seed, and per seed the populations SpliceVI beats |
| `null/loco_null_<key>_rep<seed>.tsv` | `score_random_cell.py` | r of SpliceVI, the null, the best comparator and the oracle, and two differences, with both intervals |
| `null/loco_perjunction_<key>_rep<seed>.tsv.gz` | `score_random_cell.py` | One row per scored junction: TEST reads, observed PSI, p_bar and each prediction |
| `heldout_counts.tsv`, `null/oracle_threshold.tsv` | `held_out_summaries.py` | The cell counts, and r of SpliceVI, the oracle and the best comparator by TEST-read threshold |

## Usage

`score_random_cell.py` reads `reading.tsv`, so it runs after `read_seeds.py`.

```bash
export PYTHONPATH=$PWD        # repository root
for key in spleenB heartEndo diaphMuscle tongueKera; do
  for seed in 1 2 3; do
    python evaluate/held_out_populations/score_held_out.py --population $key --seed $seed \
        --model_dir <model without $key, seed $seed> --full_model_dir <TMS replicate $seed> --scvi_dir <TMS scVI> \
        --test_mdata <TMS test .h5mu> --train_mdata <TMS train .h5mu> --out_dir <out>
  done
done
python evaluate/held_out_populations/read_seeds.py --out_dir <out>
for key in spleenB heartEndo diaphMuscle tongueKera; do
  for seed in 1 2 3; do
    python evaluate/held_out_populations/score_random_cell.py --population $key --seed $seed \
        --model_dir <model without $key, seed $seed> --test_mdata <TMS test .h5mu> --train_mdata <TMS train .h5mu> \
        --out_dir <out>
  done
done
python evaluate/held_out_populations/held_out_summaries.py --test_mdata <TMS test .h5mu> \
    --train_mdata <TMS train .h5mu> --out_dir <out>
```

## CPU type and resources

Results depend slightly on the CPU type, because the decoding runs in single precision. The original jobs ran on the CPU types recorded in `evaluation.held_out_populations.cpu`, with 8 CPUs. The scripts do not read these settings, but the pipeline's jobs request the same CPU types and numbers of CPUs, which reproduces the original files exactly. When running the scripts outside the pipeline, request them from the scheduler yourself.

The original runs scored seed 1 twice. The first scoring (spleen B cells and diaphragm muscle on Intel nodes, the other two on AMD nodes) gave the tables Figure 2c and the ledger read. A second scoring on AMD nodes added the cell bootstrap, and the original `reading.tsv` takes its seed-1 cell-bootstrap columns from it. This folder scores seed 1 once, on the CPU types of the first scoring, and its seed-1 tables hold the rows of both original scorings. Its seed-1 cell-bootstrap values for spleen B cells and diaphragm muscle therefore differ from the original `reading.tsv` in the last digits (at most 4e-8). Which populations SpliceVI beats does not change.

The pipeline's jobs (`pipeline/jobs/evaluate_held_out_populations.yaml`) request 8 CPUs and 88 GB per scoring job and 8 CPUs and 80 GB per null job. Measured on its runs, a scoring job took 6 to 14 minutes with a peak of 70 GB, and a null job 2 to 6 minutes with a peak of 64 GB. `read_seeds.py` and `held_out_summaries.py` take 1 CPU and 8 GB, and seconds.
