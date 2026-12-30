# How many DE genes and DS junctions each method finds

`significant_counts.py` counts the DE genes and DS junctions of every method on the downsampled AB data (at full and downsampled depth) and on EasySci (the training nuclei), and the overlaps between these sets. The counts are the numbers the Results quote for these data. Only existing results are read, with each data set's own rules:
- **DESeq2**: adjusted p < 0.05, among the genes DESeq2 tested.
- **LeafCutter**: cluster p.adjust < 0.05 and |intron dPSI| >= 0.1.
- **SpliceVI**: posterior expected FDR 0.05, and for read support at least 3 metacells with reads on the ATSE in each cell type. DS comes from the DM posterior sample runs, DE from the ZINB expected runs.
- **Count test**: its top-k DS tables (`evaluate/easysci/count_test.py topk`).

A DS junction's ATSE is its LeafCutter cluster, and its gene is the ATSE's gene. An EasySci DS junction is untestable by LeafCutter when its cluster was not tested successfully in that pair.

| Step | Writes |
|---|---|
| `counts` | `call_counts_long.tsv.gz` (every DE gene and DS junction per pair), `call_counts.tsv` (per data set, depth and method), `sources.tsv` |
| `extensions` | `significant_overlaps.tsv` (gene and ATSE overlaps, DS genes named with the genome annotation), `call_counts_ext.tsv` (SpliceVI on the full-depth AB data, and DE with \|log2 fold change\| >= 1), `sources_ext.tsv` |

`sources*.tsv` give one md5 per group of input files, so a later run can be matched to the inputs it read.

## Inputs

- The downsampled AB data: the pair folders `evaluate/downsampled_allen/pairs_full/` and `pairs_thinned/`, and the downsampled and full-depth MuData (`data/downsampled_allen/mdata/thinned.h5mu`, `full.h5mu`, for the junction -> LeafCutter intron map).
- EasySci: the pair folders of the training nuclei (`evaluate/easysci/pseudobulk_train/`), the count test's top-k tables (`evaluate/easysci/count_test/`) and the training metacells.
- The SpliceVI DE / DS runs (`evaluate/splicevi_de_ds/`).
- The genome annotation (`paths.data.genome_gtf`, for `extensions`).

The runs read are set in `config/settings.yaml` (`evaluation.significant_counts`): the SpliceVI runs as `<run>/<setting>` of `evaluate/splicevi_de_ds/`, and the count test's top-k tables as `<run>/<setting>_support3` of the count test's folder. The column `de_run` of `call_counts_ext.tsv` names the DE run read in the same way.

## Usage

```bash
export PYTHONPATH=$PWD        # repository root
python evaluate/significant_counts/significant_counts.py counts --splicevi_de_ds_dir <splicevi_de_ds> \
    --full_depth_pairs <pairs_full> --thinned_pairs <pairs_thinned> --downsampled_mdata <thinned.h5mu> \
    --training_pseudobulk_dir <EasySci training nuclei pairs> --count_test_dir <count test> \
    --easysci_mdata <EasySci training .h5mu> --out_dir <out>
python evaluate/significant_counts/significant_counts.py extensions --splicevi_de_ds_dir <splicevi_de_ds> \
    --full_depth_pairs <pairs_full> --thinned_pairs <pairs_thinned> --full_depth_mdata <full.h5mu> \
    --training_pseudobulk_dir <EasySci training nuclei pairs> --out_dir <out>
```

The pipeline's jobs request 2 CPUs and 16 GB for each step. Each step took 1 to 4 minutes on the pipeline's runs.
