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
python evaluate/pseudobulk/build_pseudobulk.py --mdata <metacells.h5mu> --out_dir <run>/pseudobulk --min_nuclei 2
python evaluate/pseudobulk/build_cell_type_pairs.py --pseudobulk_dir <run>/pseudobulk --out_dir <run>/pairs --cell_types A B C ...
$(python -m common.config get paths.environments.r_deseq2) && Rscript evaluate/pseudobulk/run_deseq2.R <run>/pairs
bash evaluate/pseudobulk/run_leafcutter.sh <run>/pairs        # or one pair per job: ... <run>/pairs A__vs__B
```

In a run the pipeline writes the pseudobulk and pair folders of each data set under the evaluation that reads them:

| Data | Pseudobulk (`--out_dir` of `build_pseudobulk.py`) | Pair folders (`--out_dir` of `build_cell_type_pairs.py`) |
|---|---|---|
| Downsampled AB, downsampled depth | `evaluate/downsampled_allen/pseudobulk_thinned/` | `evaluate/downsampled_allen/pairs_thinned/` |
| Downsampled AB, full depth | `evaluate/downsampled_allen/pseudobulk_full/` | `evaluate/downsampled_allen/pairs_full/` |
| EasySci, training nuclei | `evaluate/easysci/pseudobulk_train_all/` | `evaluate/easysci/pseudobulk_train/` |
| EasySci, unseen nuclei | `evaluate/easysci/pseudobulk_valid_all/` | `evaluate/easysci/pseudobulk_valid/` |

The paper's settings: the downsampled AB data with `--min_nuclei 2`, EasySci with the defaults (`--min_metacells 1 --min_nuclei 20`). The cell types are the lists in `config/settings.yaml` (`evaluation.splicevi_de_ds.cell_types`).

Resources (measured on the paper's jobs): pseudobulk + pairs + DESeq2 2 CPUs and 30 GB, 9 minutes for the downsampled data and 1 h 15 min at full depth. LeafCutter: 4 CPUs and 4 GB, 35 minutes for all pairs of the downsampled data and 1-6 minutes per pair at full depth.
