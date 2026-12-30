# Pseudobulk tests between cell types

The model-free comparison for SpliceVI's DE and DS: raw counts summed per animal and cell type, then DESeq2 for genes and LeafCutter for junctions, with animals as replicates. Used for the downsampled AB data (the full-depth results are the truth the downsampled ones are scored against) and for EasySci (training nuclei and unseen nuclei).

| Script | What it does |
|---|---|
| `build_pseudobulk.py` | Per cell type, each animal's counts summed over its metacells: `gene_counts.tsv.gz`, `leafcutter_counts.txt.gz` (LeafCutter clusters = SpliceVI's ATSEs), `samples.tsv` |
| `build_cell_type_pairs.py` | Per pair of cell types, the animals with both: the same three files with samples `<cell type>|<animal>` |
| `run_deseq2.R` | DESeq2 per pair, paired design `~ mouse + cell_type`, log2 fold change = A vs B (`deseq2.tsv.gz`) |
| `raw_effects.py` | The pooled raw log2 fold change of every gene and PSI difference of every junction of a pair folder, which the scoring compares SpliceVI's effects with |
| `read_deseq2_results.py` | Reads a pair folder's DESeq2 results (`deseq2.tsv.gz`) by gene name, for the scoring and validation scripts |
| `run_leafcutter.sh` | LeafCutter per pair, animal as confounder, deltapsi = A - B (`leafcutter_cluster_significance.txt`, `leafcutter_effect_sizes.txt`) |

```bash
export PYTHONPATH=$PWD        # repository root, Python environment active
python evaluate/pseudobulk/build_pseudobulk.py --mdata <metacells.h5mu> --out_dir <run>/pseudobulk --min_nuclei <n>
python evaluate/pseudobulk/build_cell_type_pairs.py --pseudobulk_dir <run>/pseudobulk --out_dir <run>/pairs --cell_types A B C ...
$(python -m common.config get paths.environments.r_deseq2) && Rscript evaluate/pseudobulk/run_deseq2.R <run>/pairs <min_counts> <min_samples>
bash evaluate/pseudobulk/run_leafcutter.sh <run>/pairs        # or one pair per job: ... <run>/pairs A__vs__B
```

In a run the pipeline writes the pseudobulk and pair folders of each data set under the evaluation that reads them:

| Data | Pseudobulk (`--out_dir` of `build_pseudobulk.py`) | Pair folders (`--out_dir` of `build_cell_type_pairs.py`) |
|---|---|---|
| Downsampled AB, downsampled depth | `evaluate/downsampled_allen/pseudobulk_thinned/` | `evaluate/downsampled_allen/pairs_thinned/` |
| Downsampled AB, full depth | `evaluate/downsampled_allen/pseudobulk_full/` | `evaluate/downsampled_allen/pairs_full/` |
| EasySci, training nuclei | `evaluate/easysci/pseudobulk_train_all/` | `evaluate/easysci/pseudobulk_train/` |
| EasySci, unseen nuclei | `evaluate/easysci/pseudobulk_valid_all/` | `evaluate/easysci/pseudobulk_valid/` |

The values are in `config/settings.yaml` (`evaluation.pseudobulk`): `--min_nuclei` is 2 for the downsampled AB data and 20 for EasySci, and DESeq2 keeps genes with at least 10 counts in at least 3 samples. The pipeline's jobs pass them from there, `--min_metacells` and `--min_animals` default to the settings. The cell types are the lists in `config/settings.yaml` (`evaluation.splicevi_de_ds.cell_types`).

## Hardware

- LeafCutter's full-depth tests on the downsampled AB data differ on another CPU type in about half of the pairs (20 of 45), by up to about 40 significant clusters in a pair. The original tasks ran one pair per job on several CPU types, so `evaluation.pseudobulk.leafcutter_full_cpu` in `config/settings.yaml` gives each pair the CPU type of its original task. With those CPU types, 44 of the 45 pairs were identical to the original results and the 45th differed in the 15th digit of one adjusted p-value.
- DESeq2 depends on the node's operating system rather than its CPU. With the same R module and inputs, Ubuntu 24.04 and Ubuntu 22.04 nodes give log2 fold changes that differ by up to 0.02 in 30 of the 45 full-depth pairs, which moves up to 3 genes per pair across the significance cutoff. The original full-depth results are reproduced exactly on Ubuntu 24.04 nodes (all 45 pairs) and the results on the thinned data on Ubuntu 22.04 nodes. SLURM has no feature for the operating system, so a run cannot request one.

Resources (what the pipeline's jobs request, `pipeline/jobs/evaluate_pseudobulk.yaml`, with times measured on its runs): pseudobulk + pairs + DESeq2 2 CPUs and 18 GB for the downsampled data (8 minutes) and 29 GB at full depth (peak 23 GB, 1 h 15 min). The EasySci jobs, which also run LeafCutter, take 4 CPUs and 27 GB for the training nuclei (peak 21 GB) and 24 GB for the unseen nuclei (peak 19 GB), 1 h 15 min to 1 h 40 min. LeafCutter: 4 CPUs and 2 GB, 35 minutes for all pairs of the downsampled data and up to 27 minutes per pair at full depth.
