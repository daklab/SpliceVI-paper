# SpliceVI results reproduction

The code of the analyses in the SpliceVI paper: data preparation, model training, evaluations, figures, and the ledger of every reported number. The SpliceVI model itself is a separate package, [daklab/SpliceVI](https://github.com/daklab/SpliceVI). The datasets are Tabula Muris Senis (TMS), Allen Brain (AB) and the EasySci atlas.

## Reproducing the numbers and figures

The ledger is a table of every number reported in the text and captions of the paper (`ledger/results_ledger.tsv`): each number with its name, its value as printed, and the analysis table it is computed from. The Zenodo record ([10.5281/zenodo.24665754](https://doi.org/10.5281/zenodo.24665754)) holds `figure_ledger_tables.tar`, the tables the figures and the ledger are made from, and `umap_coords.tsv.gz`. From these two files the code below rebuilds the ledger, compares it number by number with the ledger in the repository, and draws the 20 figures. No input data, model or GPU is needed, and a run takes a few minutes on one CPU.

1. Make `config/paths.yaml` from `config/paths.template.yaml` (`config/README.md`) and fill in `output_root` (where runs are written), `environments.python` (the shell line that activates the SpliceVI environment), `interpreters.pdf_tools_python` (a Python with PyMuPDF and Pillow, which places the schematics) and `fonts.arial` (the four Arial `.ttf` files). The figures match those in the manuscript pixel for pixel only with Arial. To run on one machine, set `mode: local` under `scheduler` (the partitions are then not needed). To use SLURM, fill in its partitions instead. Leave every other value as its placeholder. `run_paper.sh` reads `config/paths.yaml` with the `python3` on the PATH, which needs PyYAML.
2. With `<downloads>` the folder holding the two files and `<output_root>` the value set in `paths.yaml`, run from the repository root

```bash
mkdir -p <output_root>/<run>/evaluate/latents/umap
tar -xf <downloads>/figure_ledger_tables.tar -C <output_root>/<run>
cp <downloads>/umap_coords.tsv.gz <output_root>/<run>/evaluate/latents/umap/
bash run_paper.sh --run_id <run> --groups all --steps figures ledger
```

where `<run>` is any name for the run. The figures are written to `<output_root>/<run>/figures/<figure>/<figure>.pdf`. The ledger is written to `<output_root>/<run>/ledger/results_ledger.tsv`, and its comparison with `ledger/results_ledger.tsv` is the last line of `<output_root>/<run>/logs/ledger/ledger.out` (with SLURM, `ledger_<job id>.out`), for example `494 numbers compared, 494 identical, 0 different`.

## The rest of the pipeline

The scripts of every step are here, and each was checked against the original runs: the data and evaluation steps reproduce the original outputs from the same inputs, and the training scripts use the original settings (training on a GPU is not repeatable to the last digit, see below). The steps are built so that the outputs of one feed the next (data, training, evaluation, figures, ledger), and `run_paper.sh` runs them as one job graph (`pipeline/README.md`), so a full rerun is possible in principle. The trained models, and the exact input files they were trained on, are in the same Zenodo record.

## Layout

| Folder | Contents |
|---|---|
| `config/` | Locations of the input data and the output folder, model settings, seeds and figure style |
| `data/` | Train / test splits, masked and downsampled copies of the data, EasySci metacell inputs |
| `train/` | SpliceVI replicates, the model on downsampled AB data, the transfer models and the comparison methods |
| `evaluate/` | Evaluations behind each figure and table |
| `figures/` | Figure panels and assembled figures |
| `ledger/` | Every number in the paper, with the file it comes from, and the scripts that check a run against the paper |
| `common/` | Code shared by several pipeline steps |
| `pipeline/` | `run_paper.sh` (in the repository root) and the job catalog: runs the whole pipeline or some of its run groups (`pipeline/README.md`) |
| `tests/` | Tests of the shared code |

Each folder has its own README saying what it does, what it reads and writes, and how to run it on its own.

## Hardware and exact reproduction

Numerical libraries (numpy, the linear algebra libraries, PyTorch) take different code paths on CPUs with and without AVX-512 instructions, and between versions. Most steps therefore give the original outputs exactly when run on the CPU type the original job used, and differ only in the last digits elsewhere. These are differences of hardware and library versions, not of the method. For differential splicing and expression, the small changes in the posterior probabilities can move a few junctions or genes near the FDR cutoff in or out of the significant set (`evaluate/README.md`). To allow an exact comparison, `config/settings.yaml` names the CPU type of each original job (the `cpu` and `cpu_constraint` keys, as SLURM features of the lab's cluster): v3 Intel Xeon E5-2697 v3 and v4 Intel Xeon E5-2690 v4 (both without AVX-512), v5 Intel Xeon Gold 6226R and v6 AMD EPYC 9254 (both with AVX-512). The value io names the io partition, whose nodes are AMD EPYC, rather than a feature. On another cluster, `scheduler.cpu_types` and `gpu_types` in `config/paths.yaml` give each of these names the local node feature or GPU type, or "" to run anywhere. The original environment used numpy 1.26.

Steps that run on a GPU (training, fine-tuning and LeafletFA's projections) are not repeatable to the last digit even on the same GPU, because GPU sums are accumulated in no fixed order. Their results therefore vary slightly between runs (`train/README.md`, `evaluate/latents/README.md`), and the saved models and LeafletFA projections of the original runs are the starting point for an exact reproduction.

The steps below differ by more than rounding in a rerun. In most of them a difference in rounding or in the order of tied values changes a discrete choice, and the last four do not depend on the hardware at all:

| Step | What differs in a rerun | Reproduced exactly |
|---|---|---|
| AB data downsampled to EasySci depth (`data/downsample_allen.py`) | Some mice fall in other donor groups and some cells in other metacells, so the downsampled data and every result built on them differ | On Intel Xeon E5-2690 v4. The data used in the paper are deposited |
| Planted-change ATSEs of Figure 1 (`data/select_planted_atses.py`) | Tied ATSEs come out in another order, which changes the subsets taken in that order. The chosen ATSEs and junctions are the same | On AMD EPYC 9254 |
| tuVI and TRVI input files (`data/make_tuvi_trvi_inputs.py`) | Tied cell types are listed in another order, and the log-normalized values differ in the last digit. Counts, cells, genes and junctions are the same | TMS on Intel Xeon E5-2690 v4. AB on Intel Xeon Gold 6226R or AMD EPYC 9254 |
| Training (`train/train_splicevi_group.py`, `train/train_scvi.py`) | A retrained model is close to the original but not identical, even from the same seed. GPU sums are added in no fixed order, and the original SpliceVI version drew extra random numbers during training, so each training run follows another random path and the evaluations of retrained models vary from run to run (`train/README.md`, section "Note on redoing evaluations after retraining models") | From the deposited models |
| UMAP coordinates of the presence-versus-content test (`evaluate/latents/presence_content_umaps.py`) | The points land in other positions | On Intel Xeon E5-2690 v4, with 8 threads |
| LeafCutter's full-depth tests on the downsampled AB data (`evaluate/pseudobulk/run_leafcutter.sh`) | About half of the pairs differ on another CPU type, by up to about 40 significant clusters in a pair | Each pair on the CPU type of its original job, which ran on several CPU types (`evaluation.pseudobulk.leafcutter_full_cpu` in `config/settings.yaml`) |
| DESeq2 (`evaluate/pseudobulk/run_deseq2.R`) | Depends on the node's operating system rather than its CPU. With the same R module and inputs, Ubuntu 24.04 and Ubuntu 22.04 nodes give log2 fold changes that differ by up to 0.02 in 30 of the 45 full-depth pairs, which moves up to 3 genes per pair across the significance cutoff | Full-depth data on Ubuntu 24.04 nodes, thinned data on Ubuntu 22.04 nodes. Cannot be fixed on a run, because SLURM has no feature for the operating system |
| Order of SpliceVI's DE tables | The DE tables used in the paper were written by an earlier SpliceVI that listed genes with tied probabilities in another order. A rerun gives the same values with tied genes in feature order. Two outputs read the tables in row order and so move slightly: the SpliceVI DE rows of the downsampled AB scores (precision by up to 0.004) and the EasySci DE validation of the transfer model (confirmed and recovered fractions by up to 0.001, the random baseline drawn in row order by up to 0.26) | From the deposited score tables at the moment, but future runs should be stable for ties |
| EasySci UMAP (`evaluate/easysci/easysci_umap.py`) | Computed from a latent space evaluated on a GPU, so its layout changes between runs | From the deposited coordinates |
| Positive control of the PSI prior supplementary figure, panel a (`evaluate/psi_prior/positive_control.py`) | The DS tests behind the current figure panel had no seed, so a rerun finds a few percent more or fewer DS junctions per pair (290 in the panel, 295 and 301 in two reruns). Reruns now set a seed and repeat exactly | Not exactly. A seeded rerun repeats itself but not the current figure panel |
| Slain1 supplementary figure, panel c (`evaluate/easysci/example_gene_candidates.py`, `evaluate/easysci/slain1_figure.py`) | The candidate genes and panel c were made from an earlier fit of the transfer model with fine-tuned decoders, which is not deposited. The pipeline uses the deposited fit, as Figure 4 does. Slain1 passes in the same four cell-type pairs and the reads and raw PSI are the same, but SpliceVI's PSI differs by up to 0.003, the four pairs appear in another order and 14 of the 15 candidate genes are the same | Not exactly. The reads and raw PSI of the panel are reproduced exactly |

Each of these scripts says so in its docstring, and its folder's README gives the details.
