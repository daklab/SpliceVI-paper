# SpliceVI DE and DS between cell types

`run_cell_type_pairs.py` runs SpliceVI's `differential_splicing` and `differential_expression` between every pair of the given cell types, and writes the full tables per pair: `<out_dir>/<A>__vs__<B>/DS.csv.gz` and `DE.csv.gz`, plus `run_info.json` (arguments, node, code commits, package versions).

- Every argument of SpliceVI's DE and DS is passed explicitly, so a run does not depend on the package defaults. The settings compared in the paper are listed in `config/settings.yaml` (`evaluation.splicevi_de_ds.settings`).
- Every cell's depth inputs to the decoders are set to the mean over the file (SpliceVI's `fix_depth_inputs`, passed explicitly from `evaluation.splicevi_de_ds.fix_depth_inputs`).
- The seed is set before every pair, so results do not depend on the order the pairs run in.
- The significance flags in the tables, `is_ds_fdr` in `DS.csv.gz` and `is_de_fdr_0.05` in `DE.csv.gz`, are at the expected FDR level, `differential_testing.fdr` in `config/settings.yaml` (0.05). `--fdr` sets another level and changes only these columns (and the name of the DE flag). Tables written with the earlier default store both flags at FDR 0.2 (DE column `is_de_fdr_0.2`). The reported numbers and the figures do not read the stored flags. They recompute significance from `proba_ds` and `proba_de` (`common/significance.py`).
- EasySci cell types are made from the provider's Main_cluster_name annotation, merging numbered subtypes and oligodendrocyte progenitor cells into oligodendrocytes (`common/celltypes.py`, `EASYSCI_CELL_TYPES`).

```bash
export PYTHONPATH=$PWD:<SpliceVI>/src        # repository root
python evaluate/splicevi_de_ds/run_cell_type_pairs.py --model_dir <model> --mdata <data.h5mu> --out_dir <dir> \
    --cell_types Excitatory_neurons Inhibitory_neurons ... --norm_expression_function decoder \
    --norm_splicing_function dm_posterior_mean
```

The original runs (model, data, cell types, settings and CPU type of each) are in `evaluation.splicevi_de_ds.runs`.

Row order of the DE tables: the DE tables used in the paper were written by an earlier SpliceVI that listed genes with tied probabilities in another order. A rerun gives the same values with tied genes in feature order. Two outputs read the tables in row order (`common/significance.py` keeps tied genes at the FDR cutoff in table order, and `evaluate/easysci/baseline.py` draws its depth-matched baseline in row order) and so move slightly: the SpliceVI DE rows of the downsampled AB scores (precision by up to 0.004) and the EasySci DE validation of the transfer model (confirmed and recovered fractions by up to 0.001, the baseline columns by up to 0.26). The original DE tables give the values reported in the paper exactly, and the deposited score tables (`figure_ledger_tables.tar`) hold those values. The DS tables are not affected.

Resources (what the pipeline's jobs request, `pipeline/jobs/evaluate_splicevi_de_ds.yaml`, with times measured on its runs): 8 CPUs (kept for identical results) and, depending on the setting, 16 to 34 GB for the downsampled AB data, 40 to 46 GB at full depth and 29 to 49 GB for the EasySci models (peaks 13 to 41 GB). A run of all pairs takes 25 minutes to 17 hours depending on the data and setting, and the full-depth runs with posterior sampling take longest.
