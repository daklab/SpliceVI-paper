# Data preparation

Builds every data file the models are trained and scored on, starting from the model-ready inputs (config/paths.yaml, `data`). Nothing here writes into the input folders.

| Script | What it makes |
|---|---|
| `build_mudata.py` | A SpliceVI MuData from a splicing and a gene expression AnnData, optionally with a stratified 70 / 30 train / test split by cell. Used for the Tabula Muris Senis (TMS) and Allen Brain (AB) datasets (split), and without a split for the EasySci metacells (training and unseen nuclei) and the downsampled Allen Brain data. |
| `downsample_allen.py` | AB cells pooled into small metacells and their reads thinned to the depth and coverage pattern of the EasySci atlas, plus the same metacells at full depth (the truth the downsampled results are scored against) |
| `remove_cell_population.py` | A training file without one "tissue \| broad cell type" population, for the models that never see it (held-out cell populations) |
| `make_content_only_test.py` | A copy of a test file in which every cell keeps which ATSEs have reads and how many, but its junction usage is redrawn around the population usage (Test 2 of the presence-versus-content tests) |
| `make_replay_subset.py` | A fixed random 20,000 AB training cells, the reference cells kept in training while the AB model's decoders are fine-tuned on EasySci |
| `build_joint_allen_easysci.py` | The training files of the joint AB + EasySci model (AB training cells and EasySci training-nuclei metacells in one MuData, with the technology as the batch covariate) and of the EasySci-only model (the same file restricted to its EasySci metacells) |
| `select_planted_atses.py` | The 2,000 ATSEs of the planted-change test of Figure 1 (`evaluate/latents`), with the dominant and second junction of each |
| `make_tuvi_trvi_inputs.py` | The input files of tuVI and TRVI (3,000 most variable genes and their junctions, training / validation / test parts) |

## Where the model-ready inputs come from

The two Tabula Muris Senis and Allen Brain AnnData files that `build_mudata.py` starts from (`splice_adata_aligned_filtered_minCells75_minJuncs500_2026-06-17.h5ad` and `ge_adata_aligned_filtered_minCells75_minJuncs500_2026-06-17.h5ad` in `model_ready`) are made by the preprocessing pipeline in the [Leaflet-analysis repository](https://github.com/daklab/Leaflet-analysis), tag `splicevi-model-input-2026-11`, folder `GenomeBiology_Submission2026/pipelines/splicevi_model_input/`. Its entry point `run_mouse_model_input.sh` prints or runs each step:

1. per-cell junction files (regtools) pooled into one junction table
2. ATSEs built with ATSEmapper
3. a cell x junction count matrix
4. cells and genes matched to gene expression, and cell QC
5. the junction and cell filters (junctions in at least 75 cells, cells with at least 500 junctions)

The EasySci model-ready AnnData files (`easysci_v2_{ge,splice}_model_ready_{in80,heldout20}_1000_2026-10-24.h5ad` in `<easysci>/model_ready/`, for the training and unseen nuclei of each metacell) are not made by that pipeline. They are built by the scripts in `manuscript/easysci_processing/build_v2/` of this repository at tag `easysci-processing-2026-11`, run in order by `run_v2.sh` with the settings in `v2_config.py`:

1. `v2_0_nucleus_table.py`: one row per nucleus, linking its two barcodes and read files
2. `v2_2_expression.py`: gene counts per nucleus, from the published count matrix
3. `v2_3_splicing.py`: junction counts per nucleus at the AB junctions lifted over to mm39, with the counting code of `03_splicing_counts/` (lift-over in `02_liftover/`)
4. `v2_4_metacells.py`: k-means clusters with one cluster per 1,000 nuclei, split by cell type, condition, sex and mouse into metacells, with 20% of the nuclei of each metacell kept aside as unseen nuclei
5. `v2_5_build.py`: model-ready AnnData files for the training and unseen nuclei, with cell types from `06_labels/`. `run_v2.sh` then made MuData files from them with `preprocess/core/createtesttrainmudata.py`, the earlier version of `build_mudata.py`. The pipeline here builds the MuData again with `build_mudata.py` (below), which gives files identical to those

`build_v2/MANIFEST_build_v2.md` lists every script, job, output and checksum.

## The Tabula Muris Senis and Allen Brain splits

```bash
export PYTHONPATH=$PWD        # repository root
python data/build_mudata.py \
    --splicing <model_ready>/splice_adata_aligned_filtered_minCells75_minJuncs500_2026-06-17.h5ad \
    --expression <model_ready>/ge_adata_aligned_filtered_minCells75_minJuncs500_2026-06-17.h5ad \
    --output <run>/data/tms/TMS_ONLY_model_ready_combined_ge_splicing_aligned_filtered_minCells75_minJuncs500_2026-06-17.h5mu \
    --dataset_filter tabula_muris_senis \
    --split --test_size 0.30 --random_state 42 --stratify_cols broad_cell_type age
```

For AB, use `--dataset_filter allen_brain` and an `AB_ONLY_...` output name. The split is by cell, stratified by broad cell type and age, so every mouse has cells in both the training and the test set.

Resources: the PSI layer is stored dense, so a build needs about (cells x junctions x 8 bytes) plus the inputs. The Tabula Muris Senis and Allen Brain builds peaked at 140 GB and 149 GB and took 3 minutes each. Request 190 GB.

## The EasySci metacells

```bash
for part in in80 heldout20; do   # training nuclei, unseen nuclei
    python data/build_mudata.py \
        --splicing <easysci>/model_ready/easysci_v2_splice_model_ready_${part}_1000_2026-10-24.h5ad \
        --expression <easysci>/model_ready/easysci_v2_ge_model_ready_${part}_1000_2026-10-24.h5ad \
        --output <run>/data/easysci/easysci_v2_mdata_${part}_1000_2026-10-24.h5mu
done
python data/build_mudata.py \
    --splicing <easysci>/model_ready/easysci_v2_splice_model_ready_1000_2026-10-24.h5ad \
    --expression <easysci>/model_ready/easysci_v2_ge_model_ready_1000_2026-10-24.h5ad \
    --output <run>/data/easysci/easysci_v2_mdata_1000_2026-10-24.h5mu   # all nuclei
```

No split and no dataset filter: every metacell is kept, and the three files hold the same 28,714 metacells, with counts from the training nuclei, the unseen nuclei and all nuclei. The models read the training-nuclei file, the validation reads the unseen-nuclei file, and the all-nuclei file is read only for the observed ATSEs per metacell (`evaluate/splicing_coverage/observed_atses.py easysci`). Resources: 160 GB each.

## AB data downsampled to EasySci depth

```bash
python data/downsample_allen.py --out_dir <run>/data/downsampled_allen/sim \
    --allen_files <run>/data/allen/train_70_30_AB_ONLY_<name>.h5mu <run>/data/allen/test_30_70_AB_ONLY_<name>.h5mu \
    --easysci_mdata <run>/data/easysci/easysci_v2_mdata_in80_1000_2026-10-24.h5mu \
    --cell_type_mapping <easysci_allen_cell_type_mapping> --seed 0 --n_groups 20 --cells_per_metacell 4
for depth in thinned full; do
    python data/build_mudata.py --splicing <run>/data/downsampled_allen/sim/${depth}_splice.h5ad \
        --expression <run>/data/downsampled_allen/sim/${depth}_ge.h5ad \
        --output <run>/data/downsampled_allen/mdata/${depth}.h5mu
done
```

The downsampling writes its AnnData files and tables to `data/downsampled_allen/sim/`, and the MuData built from them go to `data/downsampled_allen/mdata/` (`thinned.h5mu` downsampled, `full.h5mu` at full depth), where the evaluations read them. The depth target is the EasySci file the EasySci models are trained on (the training nuclei of each metacell).

**Hardware.** Unlike most steps, the downsampling can give different data on other hardware, not only different last digits. Many mice tie in the value that places them in donor groups, and numpy orders tied values differently on CPUs with and without AVX-512 instructions. The k-means and principal components that pool cells into metacells also differ between the two. On other hardware some mice therefore fall in other donor groups and some cells in other metacells, so the downsampled data, and every result built on them, differ from the paper's, although they follow the same rule. The paper's data were made with numpy 1.26 on an Intel Xeon E5-2690 v4 CPU (no AVX-512, `settings.yaml`, `downsampling.cpu_constraint`) and are reproduced exactly there. They are also deposited with the paper's data on Zenodo, for anyone who needs the exact files.

Resources (measured on the paper's jobs): 4 CPUs and 50 GB for the downsampling (peak 40 GB, 4 minutes), and 40 GB for each MuData build (peak 30 GB).

## Held-out cell populations, content-only test files and the replay subset

```bash
# One training file per held-out population (Tabula Muris Senis).
for population in "Spleen | B CELL" "Heart | ENDOTHELIAL CELL" "Diaphragm | SKELETAL MUSCLE CELL" "Tongue | KERATINOCYTE"; do
    python data/remove_cell_population.py --input <run>/data/tms/train_70_30_TMS_ONLY_<name>.h5mu \
        --output <run>/data/held_out/<population>.h5mu --population "$population"
done

# Content-only copies of both test files.
python data/make_content_only_test.py --input <run>/data/tms/test_30_70_TMS_ONLY_<name>.h5mu \
    --output <run>/data/content_only/test_30_70_TMS_ONLY_<name>.h5mu --seed 20260926
python data/make_content_only_test.py --input <run>/data/allen/test_30_70_AB_ONLY_<name>.h5mu \
    --output <run>/data/content_only/test_30_70_AB_ONLY_<name>.h5mu --seed 20260926

# Replay subset of the AB training cells.
python data/make_replay_subset.py --input <run>/data/allen/train_70_30_AB_ONLY_<name>.h5mu \
    --output <run>/data/replay/allen_train_20k.h5mu --n_cells 20000 --seed 20261134
```

Resources (measured on the paper's jobs): removing a population needs 150 GB (peak 123 GB, under 3 minutes each), a content-only copy 35 GB (peak 28 GB, under 5 minutes) and the replay subset 26 GB (peak 21 GB, 2 minutes).

## The joint AB + EasySci training files

```bash
python data/build_joint_allen_easysci.py \
    --allen <run>/data/allen/train_70_30_AB_ONLY_<name>.h5mu \
    --easysci <run>/data/easysci/easysci_v2_mdata_in80_1000_2026-10-24.h5mu \
    --output <run>/data/joint_allen_easysci/joint_allen_easysci.h5mu \
    --easysci_only_output <run>/data/joint_allen_easysci/easysci_only.h5mu
```

Every EasySci training metacell is kept (none is held out). Both inputs have the same genes and junctions in the same order, which the script checks. The joint file keeps the layers the models read (`length_norm`, `junc_ratio`, `cell_by_junction_matrix`, `cell_by_cluster_matrix`, `psi_mask`), the cell table columns `technology`, `dataset`, `broad_cell_type` and `condition`, and the library size (row sum of `length_norm`). The EasySci-only file is read back from the written joint file, so both models see the same EasySci data.

Resources (measured on the paper's jobs): 2 CPUs and 160 GB (peak 123 GB for the joint file and 25 GB for the EasySci-only file in two jobs, 110 GB for both in one run of this script), under 5 minutes. The joint file takes 32 GB on disk, the EasySci-only file 4 GB.

## Inputs of the Figure 1 latent-space tests

```bash
# The planted-change ATSEs: TMS chosen on the training file, AB on the test file (data.planted_atses)
python data/select_planted_atses.py --selection_mdata <run>/data/tms/train_70_30_TMS_ONLY_<name>.h5mu \
    --population_mdata <run>/data/tms/train_70_30_TMS_ONLY_<name>.h5mu --output <run>/data/planted_atses/planted_atses_TMS.csv
python data/select_planted_atses.py --selection_mdata <run>/data/allen/test_30_70_AB_ONLY_<name>.h5mu \
    --population_mdata <run>/data/allen/test_30_70_AB_ONLY_<name>.h5mu --output <run>/data/planted_atses/planted_atses_AB.csv

# The tuVI and TRVI input files
python data/make_tuvi_trvi_inputs.py --dataset TMS --train_mdata <run>/data/tms/train_70_30_TMS_ONLY_<name>.h5mu \
    --test_mdata <run>/data/tms/test_30_70_TMS_ONLY_<name>.h5mu --out_dir <run>/data/tuvi_trvi_inputs/TMS
python data/make_tuvi_trvi_inputs.py --dataset AB --train_mdata <run>/data/allen/train_70_30_AB_ONLY_<name>.h5mu \
    --test_mdata <run>/data/allen/test_30_70_AB_ONLY_<name>.h5mu --out_dir <run>/data/tuvi_trvi_inputs/AB
```

The planted-change ATSEs are the 2,000 most often observed ATSEs with at least two junctions and reads in at least 1,000 cells, and the dominant and second junction of each are the two with the highest population PSI (reads summed over all cells of the file). For TMS both are taken from the training file, for AB from the test file, as in the paper. **Hardware.** ATSEs observed in the same number of cells are ordered by numpy's default sort, whose order of tied values depends on the CPU. On other hardware the chosen ATSEs and junctions are the same, but tied ATSEs come out in another order, and the row order matters for the subsets of `evaluate/latents/fewer_shifts.py`. The paper's tables were made with numpy 1.26 on an AMD EPYC 9254 CPU (with AVX-512, `settings.yaml`, `data.planted_atses.cpu_constraint`) and are reproduced exactly there. They differ on an Intel Xeon E5-2690 v4 (no AVX-512). Other CPUs with AVX-512 were not tested.

The tuVI and TRVI inputs keep the cell types with at least 100 training cells (TMS: tissue and cell ontology class, AB: six cell classes and the dentate gyrus cells), the 3,000 most variable genes of those training cells and the junctions of those genes. The training cells are split at random into a training (90%) and a validation (10%) part with `training.splicing_baselines.input_split_seed`, and the test cells of the kept types are kept whole. **Hardware.** The single-precision X of every file (numpy's log1p) and the order of cell types with the same number of cells come out differently on CPUs with and without AVX-512: X differs by at most one unit in the last place (about 1e-6), and tied cell types are listed in another order in `cell_types.tsv`. The counts, PSI, cells, genes and junctions are the same. The paper's TMS files were made on an Intel Xeon E5-2690 v4 (no AVX-512) and its AB files on an Intel Xeon Gold 6226R (with AVX-512, `data.tuvi_trvi_inputs.cpu_constraint`), and each is reproduced exactly only on a CPU of the same kind (the AB files also on an AMD EPYC 9254).

Resources (measured on the check runs): `select_planted_atses.py` 1 CPU, 6 GB (peak 5.5 GB), under 1 minute. `make_tuvi_trvi_inputs.py` 4 CPUs, 12 GB (peak 4.2 GB TMS, 9.4 GB AB), 1 to 3 minutes.

The shuffled-splicing training file and the masked test copies of earlier analyses are not made here, because no number in the paper depends on them.

Every script writes a run record (`run_info_*.json`, named after its output file or after the script) into its output folder: arguments, code commits, node and package versions.
