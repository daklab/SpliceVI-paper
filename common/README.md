# Shared code

Functions used by several pipeline steps, one implementation each.

| Module | Contents |
|---|---|
| `messages.py` | `log(tag, text)`, progress messages in the `[TAG] text` style |
| `files.py` | `file_md5`, the md5 of a file |
| `significance.py` | `significant_at_fdr`, which features (DS junctions, DE genes) are significant at a posterior expected false discovery rate (stable sort, so ties are cut the same way on every machine), and the FDR levels the tables report |
| `stats.py` | `pearson_r`, `pearson_r_from_sums` and `residualize` |
| `arrays.py` | `read_layer` and `read_csr_group`, sparse layers read straight from a `.h5mu` file, `read_h5mu_element`, one element of a `.h5mu` file (such as `obs` or `mod/splicing/var`), and `atse_layout`, the junctions of each ATSE |
| `leafcutter.py` | LeafCutter intron names, the junction -> intron map, reading and writing count files, reading results and which introns are significant |
| `celltypes.py` | `tissue_cell_types` ("tissue \| broad cell type"), the EasySci cell types (`EASYSCI_CELL_TYPES`, `set_easysci_cell_types`), matching AB and EasySci cell types to shared labels, and groupings of cell-type pairs |
| `config.py` | `load_config`, `setting` (one value of the settings, used for the scripts' defaults), `run_directory` (a run's output folder or a path inside it), `add_setting_options` and `settings_with_options` (command-line options that override settings), and `python -m common.config get <key>` for shell scripts |
| `splicevi_models.py` | `read_model_mudata`, `load_splicevi` and `register_mudata`, a MuData and a saved SpliceVI model on it (registration settings in `evaluation.splicevi_setup`), `batch_tensors` (the model's input tensors of some cells), and `atse_codes`, `junction_folds`, `decode_with_folds_hidden` and `decode_entries_with_folds_hidden`, decoding with each ATSE's fold hidden from the encoder (one masked forward pass, `decode_with_junctions_hidden`), and `fix_depth_inputs_to_mean`, every cell's depth inputs to the decoders replaced by their mean over the file |
| `scvi_models.py` | `scvi_expression_latent`, the latent space of a saved scVI model on a MuData file's expression modality, and `scvi_setup`, its registration for an atlas (`evaluation.scvi_setup`, with the atlas's batch key from `training.scvi.<atlas>`) |
| `jobs.py` | `Job` and `Runner`, the pipeline's jobs submitted with sbatch (each after the jobs it needs, on the partition, CPU type and GPU type it requests, with its log in `<run>/logs/<step>/`) or run one after another on this machine |
| `run_records.py` | `write_run_record`, the `run_info.json` a job writes: arguments, node, code commits, package versions |

Scripts import these with the repository root on the Python path. To run a script or the tests by hand, start from the repository root with `export PYTHONPATH=$PWD`.
