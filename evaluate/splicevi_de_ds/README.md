# SpliceVI DE and DS between cell types

`run_cell_type_pairs.py` runs SpliceVI's `differential_splicing` and `differential_expression` between every pair of the given cell types, and writes the full tables per pair: `<out_dir>/<A>__vs__<B>/DS.csv.gz` and `DE.csv.gz`, plus `run_info.json` (arguments, node, code commits, package versions).

- Every argument of SpliceVI's DE and DS is passed explicitly, so a run does not depend on the package defaults. The settings compared in the paper are listed in `config/settings.yaml` (`evaluation.splicevi_de_ds.settings`).
- Every cell's depth inputs to the decoders are set to the mean over the file (SpliceVI's `fix_depth_inputs`, passed explicitly from `evaluation.splicevi_de_ds.fix_depth_inputs`).
- The seed is set before every pair, so results do not depend on the order the pairs run in.
- The significance flags in the tables, `is_ds_fdr` in `DS.csv.gz` and `is_de_fdr_0.05` in `DE.csv.gz`, are at the paper's expected FDR, `differential_testing.fdr` in `config/settings.yaml` (0.05). `--fdr` sets another level and changes only these columns (and the name of the DE flag). Tables written with the earlier default store both flags at FDR 0.2 (DE column `is_de_fdr_0.2`). The paper's numbers and figures do not read the stored flags: they recompute significance from `proba_ds` and `proba_de` (`common/significance.py`).
- EasySci cell types are made from the provider's Main_cluster_name annotation, merging numbered subtypes and oligodendrocyte progenitor cells into oligodendrocytes (`common/celltypes.py`, `EASYSCI_CELL_TYPES`).

```bash
export PYTHONPATH=$PWD:<SpliceVI>/src        # repository root
python evaluate/splicevi_de_ds/run_cell_type_pairs.py --model_dir <model> --mdata <data.h5mu> --out_dir <dir> \
    --cell_types Excitatory_neurons Inhibitory_neurons ... --norm_expression_function decoder \
    --norm_splicing_function dm_posterior_mean
```

The runs of the paper (model, data, cell types, settings and CPU type of each) are in `evaluation.splicevi_de_ds.runs`.

Resources (measured on the paper's jobs): 8 CPUs (kept for identical results), 32 GB for the downsampled AB data, 64 GB at full depth, 48 GB for EasySci. A run of all pairs takes 20 minutes to 9 hours depending on the data and setting.
