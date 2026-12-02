# SpliceVI paper reproduction

The code of the SpliceVI paper's analyses: data preparation, model training, evaluations, figures, and the ledger of every number the paper reports. The SpliceVI model itself is a separate package, [daklab/SpliceVI](https://github.com/daklab/SpliceVI). The datasets are Tabula Muris Senis (TMS), Allen Brain (AB) and the EasySci atlas.

## Reproducing the paper's numbers and figures

The ledger is a table of every number reported in the paper's text and captions (`ledger/results_ledger.tsv`): each number with its name, its value as printed, and the analysis table it is computed from. The paper's Zenodo record ([10.5281/zenodo.24665754](https://doi.org/10.5281/zenodo.24665754)) holds `figure_ledger_tables.tar`, the tables the figures and the ledger are made from, and `umap_coords.tsv.gz`. From these two files the code below rebuilds the ledger, compares it with the paper's number by number, and draws the paper's 20 figures. No input data, model or GPU is needed, and a run takes a few minutes on one CPU.

1. Make `config/paths.yaml` from `config/paths.template.yaml` (`config/README.md`) and fill in `output_root` (where runs are written), `environments.python` (the shell line that activates the SpliceVI environment), `interpreters.pdf_tools_python` (a Python with PyMuPDF and Pillow, which places the schematics) and `fonts.arial` (the four Arial `.ttf` files). The figures match the published ones pixel for pixel only with Arial. To run on one machine, set `mode: local` under `scheduler` (the partitions are then not needed); to use SLURM, fill in its partitions instead. Leave every other value as its placeholder. `run_paper.sh` reads `config/paths.yaml` with the `python3` on the PATH, which needs PyYAML.
2. With `<downloads>` the folder holding the two files and `<output_root>` the value set in `paths.yaml`, run from the repository root

```bash
mkdir -p <output_root>/<run>/evaluate/latents/umap
tar -xf <downloads>/figure_ledger_tables.tar -C <output_root>/<run>
cp <downloads>/umap_coords.tsv.gz <output_root>/<run>/evaluate/latents/umap/
bash run_paper.sh --run_id <run> --groups all --steps figures ledger
```

where `<run>` is any name for the run. The figures are written to `<output_root>/<run>/figures/<figure>/<figure>.pdf`. The ledger is written to `<output_root>/<run>/ledger/results_ledger.tsv`, and its comparison with the paper's ledger is the last line of `<output_root>/<run>/logs/ledger/ledger.out` (with SLURM, `ledger_<job id>.out`), for example `494 numbers compared, 494 identical, 0 different`.

## The rest of the pipeline

The scripts of every step are here, and each was checked against the paper's runs: the data and evaluation steps give the paper's outputs from the paper's inputs, and the training scripts use the paper's settings (training on a GPU is not repeatable to the last digit, see below). The steps are built so that the outputs of one feed the next (data, training, evaluation, figures, ledger), and `run_paper.sh` runs them as one job graph (`pipeline/README.md`), so a full rerun is possible in principle. The trained models, and the exact input files they were trained on, are in the same Zenodo record.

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

Numerical libraries (numpy, the linear algebra libraries, PyTorch) take different code paths on CPUs with and without AVX-512 instructions, and between versions. Most steps therefore give the paper's outputs exactly when run on the CPU type the paper's job used, and differ only in the last digits elsewhere. These are differences of hardware and library versions, not of the method. For differential splicing and expression, the small changes in the posterior probabilities can move a few junctions or genes near the FDR cutoff in or out of the significant set (`evaluate/README.md`). To allow an exact comparison, `config/settings.yaml` names the CPU type of each paper job (the `cpu` and `cpu_constraint` keys, as SLURM features of the lab's cluster): v3 Intel Xeon E5-2697 v3 and v4 Intel Xeon E5-2690 v4 (both without AVX-512), v5 Intel Xeon Gold 6226R and v6 AMD EPYC 9254 (both with AVX-512). The value io names the io partition, whose nodes are AMD EPYC, rather than a feature. The paper's environment used numpy 1.26.

Steps that run on a GPU (training, fine-tuning and LeafletFA's projections) are not repeatable to the last digit even on the same GPU, because GPU sums are accumulated in no fixed order. Their results therefore vary slightly between runs (`train/README.md`, `evaluate/latents/README.md`), and the paper's saved models and LeafletFA projections are the starting point for an exact reproduction.

Four steps differ by more than rounding on other hardware, because there a difference in rounding or in the order of tied values changes a discrete choice:

| Step | What differs on other hardware | Reproduced exactly on |
|---|---|---|
| AB data downsampled to EasySci depth (`data/downsample_allen.py`) | Some mice fall in other donor groups and some cells in other metacells, so the downsampled data and every result built on them differ (the paper's data are deposited) | Intel Xeon E5-2690 v4 |
| Planted-change ATSEs of Figure 1 (`data/select_planted_atses.py`) | Tied ATSEs come out in another order, which changes the subsets taken in that order. The chosen ATSEs and junctions are the same | AMD EPYC 9254 |
| tuVI and TRVI input files (`data/make_tuvi_trvi_inputs.py`) | Tied cell types are listed in another order, and the log-normalized values differ in the last digit. Counts, cells, genes and junctions are the same | TMS: Intel Xeon E5-2690 v4. AB: Intel Xeon Gold 6226R or AMD EPYC 9254 |
| UMAP coordinates of the presence-versus-content test (`evaluate/latents/presence_content_umaps.py`) | The points land in other positions | Intel Xeon E5-2690 v4, with 8 threads |

Each of these scripts says so in its docstring, and its folder's README gives the details.
