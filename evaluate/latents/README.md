# Latent spaces: the tests of Figure 1

Each model's latent space of the TEST cells is scored on two questions.

- **Presence versus content.** Cell-type kNN accuracy (15 neighbors, folds of whole animals) on the real splicing input, on a content-only input and on the exact population average. In the content-only input each cell keeps which ATSEs have reads and how many, but its junction usage is redrawn around the population usage (`data/make_content_only_test.py`). A latent space that reflects junction usage loses accuracy on it.
- **Planted changes.** PSI shifts of 0.05, 0.1 and 0.2 are planted in 2,000 ATSEs, in a random 20% of the cells of each cell type and animal. The AUROC of planted vs other cells (out-of-fold logistic regression) is reported with a 95% interval over resamples of animals. At a shift of 0.1 it is also compared with the chance level of 100 label permutations within each cell type and animal.

| Script | What it does |
|---|---|
| `test_inputs.py` | The splicing inputs of the TEST cells (real, content-only, population average, three planted changes) |
| `export_latents.py` | One model's latent spaces on every input (or those given with `--inputs`), or the inputs as count matrices for scQuint |
| `scoring.py` | The measures and the folds of whole animals |
| `score_latents.py` | The tables of Figure 1, in three groups (`--tables`) |
| `fair_test_atses.py` | The planted-change test on the ATSEs inside tuVI / TRVI's input (Figure 1c, open markers): the shifted set, the eligible list, five random draws, and how many of the main test's shifted ATSEs are inside the input |
| `embed_scquint.py` | scQuint's latent spaces with its saved model, in the scQuint environment: every input of the main test (`main_test`), and the inset test's inputs (`coverage`, `embed`) |
| `leafletfa_latents.py` | LeafletFA's latent spaces from its saved fits, with the LeafletFA repository's own driver in the LeafletFA environment: every input of the main test for each seed (`main_test`, with the export), the inset test's inputs (`inset`), or the export alone (`export`) |
| `score_fair_test.py` | The AUROC tables of that test: tuVI, TRVI and SpliceVI, then scQuint and LeafletFA, then the draws |
| `knn_per_type.py` | Cell-type kNN accuracy per cell type, SpliceVI's joint latent space against scVI's over the three replicates (Figure 1g) |
| `fewer_shifts.py` | The planted-change test with 20 and 200 shifted ATSEs (random subsets of the main test's 2,000), SpliceVI only: the subsets, then the AUROC of the re-embedded inputs. Run separately from the pipeline as a side analysis |
| `latent_depth.py` | How much of the within-type agreement of SpliceVI's splicing and expression latent spaces is sequencing depth (latent overlap supplementary figure): `latent` writes the expression latent space, `score` the tables |
| `latent_noise_ceiling.py` | The noise ceiling of that agreement: the splicing latent spaces of two random halves of each cell's reads, compared with each other and with the expression latent space |
| `detection_share.py` | Detection share of every replicate's splicing latent space: the R² of its real-input embedding predicted from its content-only embedding (detection-share supplementary figure) |
| `presence_content_umaps.py` | UMAP coordinates of every model's latent space on the real and the content-only input, for the UMAP supplementary figures and Figure 1f |

The three groups of tables are:

- `record`: every model's main fit
- `leafletfa_live`: LeafletFA restricted to its live programs
- `replicates`: every replicate of every model

The scoring reads the latent spaces of each model on every input (one `.npz` per dataset and model, replicates in `reps/`) and the LeafletFA fits. `export_latents.py` writes them for SpliceVI, scVI, tuVI and TRVI. scQuint needs an old software stack (Python 3.7, scvi 0.5.0, torch 1.6) that cannot be installed next to SpliceVI's, so it runs in its own environment (`paths.yaml` `interpreters.scquint_python`). `export_latents.py --model_kind counts` writes its inputs as count matrices, and `embed_scquint.py` applies the saved scQuint model to them (`main_test` for the main test, `embed` for the inset test). scQuint was fitted on the TRAIN cells' count matrices (`train/`). LeafletFA is its authors' tool and runs from its source folder (`tools.leafletfa_source`) in its own environment (`interpreters.leafletfa_python`, on a GPU). `leafletfa_latents.py` starts its driver (`scripts/splicevi_baseline/run_leafletfa_baseline.py`) on a fit in the run (`--fit_dir`, `<run>/train/leafletfa/<dataset>/seed<s>`, trained by `train/train_leafletfa.py` or linked from the saved fits): the per-cell program loadings of the TEST inputs are inferred with every global of the fit frozen, and the export writes the centered log of the loadings in the format of the other embedding files. The main test's projections of seed s are written to `<run>/evaluate/latents/leafletfa/<dataset name>/full_K20_s<s>_f64/` with the fit linked as `fit/fit.npz`, so this folder is the scoring's `--leafletfa_fits`, and the seed-0 export is linked into the embeddings folder. tuVI and TRVI are applied with their own input files and checkpoints (the TRVI model used is the resumed run, `<run>/train/trvi/<dataset>`), and their source code is read from `config/paths.yaml` (`tools.tuvi_trvi_source`).

The planted ATSEs are a table with one row per ATSE: `atse` (its code, the position of its id among the sorted ATSE ids), `dom_j` and `sec_j` (the column indices of its dominant and second junction). The original tables, deposited in the Zenodo record, list 2,000 well-covered ATSEs each: `planted_atses_TMS.csv` for Tabula Muris Senis (dominant junctions from the TRAIN population PSI) and `planted_atses_AB.csv` for Allen Brain (chosen on the TEST file). They are made by `data/select_planted_atses.py`, and the tuVI and TRVI input files by `data/make_tuvi_trvi_inputs.py` (`data/README.md`).

```bash
export PYTHONPATH=$PWD        # repository root
python evaluate/latents/export_latents.py --model_kind splicevi --model_dir <model> --dataset TMS \
    --test_mdata <test .h5mu> --train_mdata <train .h5mu> --content_only_mdata <content-only test .h5mu> \
    --planted_atses <planted ATSEs .csv> --out <dir>/TMS_splicevi.npz
<scQuint python> evaluate/latents/embed_scquint.py main_test --dataset TMS --scquint_dir <scQuint fit> \
    --main_counts_dir <dir>/inputs --out_dir <dir>
for seed in 0 1 2; do
    python evaluate/latents/leafletfa_latents.py main_test --dataset TMS --seed ${seed} \
        --fit_dir <run>/train/leafletfa/TMS/seed${seed} --train_mdata <train .h5mu> --test_mdata <test .h5mu> \
        --content_only_mdata <content-only test .h5mu> --main_counts_dir <dir>/inputs \
        --out_dir <leafletfa dir>/TMS/full_K20_s${seed}_f64
done
ln -s <leafletfa dir>/TMS/full_K20_s0_f64/embeddings/TMS_leafletfa.npz <dir>/TMS_leafletfa.npz
for tables in record leafletfa_live replicates; do
    python evaluate/latents/score_latents.py --tables ${tables} --embeddings_dir <dir> \
        --leafletfa_fits <leafletfa dir> --out_dir <dir>
done
for dataset in TMS AB; do
    python evaluate/latents/knn_per_type.py --dataset ${dataset} --embeddings_dir <dir> --out_dir <dir>
done
python evaluate/latents/detection_share.py --embeddings_dir <dir> --out_dir <dir>
python evaluate/latents/presence_content_umaps.py --embeddings_dir <dir> --leafletfa_fits <leafletfa dir> --out_dir <umap dir>
for dataset in TMS AB; do
    python evaluate/latents/latent_depth.py latent --dataset ${dataset} --test_mdata <test .h5mu> \
        --model_dir <SpliceVI replicate 1> --out_dir <depth dir>
    python evaluate/latents/latent_depth.py score --dataset ${dataset} --test_mdata <test .h5mu> \
        --embeddings_dir <dir> --out_dir <depth dir>
    python evaluate/latents/latent_noise_ceiling.py --dataset ${dataset} --test_mdata <test .h5mu> \
        --model_dir <SpliceVI replicate 1> --out_dir <noise ceiling dir>
done
```

The test drawn as open markers in Figure 1c (`fair_test_atses.py`, then the exports, `embed_scquint.py` and `score_fair_test.py`):

```bash
python evaluate/latents/fair_test_atses.py --dataset TMS --test_mdata <test .h5mu> --train_mdata <train .h5mu> \
    --tuvi_inputs <tuVI / TRVI input folder> --planted_atses <main test planted ATSEs> --out_dir <fair test dir>
python evaluate/latents/export_latents.py --model_kind splicevi --model_dir <model> --dataset TMS ... \
    --planted_atses <fair test dir>/events_TMS_TU.csv --n_planted_atses $(cat <fair test dir>/events_TMS_TU.n) \
    --inputs planted_d0.05 planted_d0.1 planted_d0.2 --out <fair test dir>/emb/TMS_splicevi.npz
#   the same for tuVI, TRVI and the counts (--out <fair test dir>/inputs), and for each draw
#   (draws/events_TMS_draw<k>.csv, --n_planted_atses 1000 --inputs planted_d0.1, --out draws/emb/TMS_<model>_draw<k>.npz)
<scQuint python> evaluate/latents/embed_scquint.py coverage|embed --dataset TMS ...
python evaluate/latents/leafletfa_latents.py inset --dataset TMS --fit_dir <run>/train/leafletfa/TMS/seed0 \
    --train_mdata <train .h5mu> --main_counts_dir <dir>/inputs --counts_dir <fair test dir>/inputs \
    --out_dir <fair test dir>/leafletfa/TMS
python evaluate/latents/score_fair_test.py inside --fair_test_dir <dir> --main_tables <dir>
python evaluate/latents/score_fair_test.py more --fair_test_dir <dir> --main_embeddings <dir> --fits_dir <dir>
python evaluate/latents/score_fair_test.py draws --fair_test_dir <dir>
```

The test with fewer shifted ATSEs (`fewer_shifts.py`): the subsets (`events_<DS>_n<n>.csv`), the SpliceVI exports on them (`emb/<DS>_splicevi_n<n>.npz`) and the AUROC table (`planted_fewer.tsv`, with the main test's values beside it):

```bash
python evaluate/latents/fewer_shifts.py atses --planted_atses TMS=<main TMS planted ATSEs> AB=<main AB planted ATSEs> \
    --out_dir <fewer dir>
for dataset in TMS AB; do
  for n in 20 200; do
    python evaluate/latents/export_latents.py --model_kind splicevi --model_dir <SpliceVI replicate 1> --dataset ${dataset} \
        --test_mdata <test .h5mu> --train_mdata <train .h5mu> --content_only_mdata <content-only test .h5mu> \
        --planted_atses <fewer dir>/events_${dataset}_n${n}.csv --n_planted_atses ${n} --inputs planted_d0.1 \
        --out <fewer dir>/emb/${dataset}_splicevi_n${n}.npz
  done
done
python evaluate/latents/fewer_shifts.py score --main_tables <dir> --out_dir <fewer dir>
```

The two LeafletFA steps start the driver as the original runs did. The main test's projections were made by the run that fitted each model, which uses the fit's globals as saved, so `main_test` links the fit where the driver keeps its own fit. The inset test's projections passed the fit as `--reference-fit`, which renormalizes the program weights once more (a change in the last digits). From the saved original projections, the export gives the original embedding files array for array, for every dataset and seed. The projections themselves are not repeatable to the last digit since they run on a GPU, where the sums of the sparse likelihood are accumulated with atomic additions in no fixed order, so two runs of the same command differ slightly. Rerun on the same kind of GPU and compared with the original projections, the per-cell program weights differed by up to 0.06, the top program of a cell was the same for at least 99.8% of cells, and the embeddings built from them (the centered log of the weights) differed by up to 2.1. The original projections are therefore needed to reproduce the reported LeafletFA numbers exactly. The main test's projections of AB go in a folder named after the dataset, `<leafletfa dir>/Allen/full_K20_s<s>_f64` (the scoring looks them up as `<leafletfa dir>/<dataset name>`, `evaluation.latents.datasets`).

The test settings are in `config/settings.yaml` (`evaluation.latents`), and the options of `score_latents.py` change them. The embeddings are scored in double precision with a stable assignment of animals to folds. A rerun of the original scoring on an AMD CPU gave the same tables to the last digit. The exported latent spaces are single precision, and a model's forward pass can differ in the last digits between CPU generations.

Retrained models (`train/README.md`, section "Note on redoing evaluations after retraining models") give scores that differ from those of the original models. For TMS, a retrained SpliceVI model scores within the variation between the original replicates. For AB, six retrained SpliceVI models gave a splicing kNN accuracy of 0.561-0.567 against 0.572-0.575 for the three original replicates. Their AUROC is 0.923-0.996 at a shift of 0.1 against 0.995-0.999, and 0.776-0.933 at a shift of 0.05 against 0.938-0.966. With the raw PSI input, one retrained model gave a splicing kNN accuracy of 0.596 against 0.598-0.600. The kNN accuracy of the joint latent space is 0.628-0.638 against 0.630-0.631. These differences do not change the conclusions drawn from Figure 1. The AB splicing latent space still separates the shifted cells far above chance (0.51 at a shift of 0.1), still loses accuracy on the content-only input (0.10-0.14 against 0.11-0.14 for the original replicates and 0.04 for scQuint), and its kNN accuracy stays below scQuint's (0.580) and above LeafletFA's (0.425). At a shift of 0.05, two of the six retrained models fall below scQuint's AUROC (0.910).

Resources: the CPUs and memory are what the pipeline's jobs request (`pipeline/jobs/evaluate_latents.yaml`), and the times and peaks are measured on the pipeline's runs unless marked. Short jobs can need more than their measured peak (sacct samples memory only now and then), so request at least the amount in the job file.

- `export_latents.py`, 8 CPUs: SpliceVI 72 to 101 GB per replicate (peak 57 to 77 GB, 20 to 55 minutes), scVI 30 to 40 GB (about 1 minute), tuVI and TRVI 44 GB (peak 33 GB, under 10 minutes), the count matrices 43 GB (peak 34 GB, 10 to 25 minutes)
- `score_latents.py`: `record` and `replicates` 8 CPUs, 2 GB, about 20 minutes; `leafletfa_live` 8 CPUs, 1 GB, under 2 minutes
- `knn_per_type.py`: 8 CPUs, 8 GB, under 1 minute per dataset
- `detection_share.py`: 4 CPUs, 1 GB, about 2 minutes
- `presence_content_umaps.py`: 4 CPUs on a v4 node, 2 GB, about 7 minutes
- `embed_scquint.py main_test`: 16 CPUs, 8 GB (peak 4.4 GB), 1 to 2 minutes (the original jobs: TMS on v5, AB on v4)
- `leafletfa_latents.py main_test`: one GPU (RTX PRO 6000 Blackwell, `b6k`), 8 CPUs, 20 GB, 10 to 35 minutes per seed (peak 11 GB). `inset`: 18 GB, 20 to 40 minutes (peak 8 GB). The export alone takes under a minute
- `fewer_shifts.py` (not a pipeline job; measured on the original jobs): under a minute for the subsets, 10 minutes for the scoring (1 CPU, 3 GB). The exports took 10 to 13 minutes, TMS with 4 CPUs on v4 (95 GB) and AB with 2 CPUs on the io partition (90 GB)
- `latent_depth.py`: `latent` 8 CPUs, 31 GB (peak 25 GB), under 10 minutes, and `score` 4 CPUs, 8 GB, about 2 minutes (1 GB ran out of memory within seconds)
- `latent_noise_ceiling.py`: 4 CPUs, 71 GB (TMS) and 80 GB (AB), TMS about 40 minutes, AB 2 to 3 hours (68 GB ran out of memory after 2.5 hours)
- the inset test, 2 CPUs per job unless given:
  - `fair_test_atses.py`: 8 GB (TMS) and 28 GB (AB; 8 GB ran out of memory while reading the AB files), under a minute
  - the SpliceVI exports: 85 GB, and 72 GB (TMS) or 84 GB (AB) for the random draws (original jobs: peak 57 GB TMS, 67 GB AB, 10 to 35 minutes)
  - the tuVI and TRVI exports: 42 GB, and 21 GB (TMS) or 40 GB (AB) for the draws, a few minutes each (peak 33 GB)
  - the counts export: 43 GB, a few minutes
  - `embed_scquint.py`: 4 CPUs, 4 GB, 1 minute
  - `score_fair_test.py`: 1 GB, 15 to 35 minutes (`draws` about 1 hour 20 minutes)

The CPU types of the original jobs are in `evaluation.latents` (`depth.cpu`, `per_type.cpu`, `detection_share.cpu`, `fair_test.cpu`). The inset test ran on the io partition's AMD nodes, apart from SpliceVI's TMS exports (v4).

**Hardware.** The UMAP coordinates are the one output of this step that changes by more than the last digits on other hardware: they depend on the CPU type and on the number of threads of numba and the linear algebra libraries, and elsewhere the points land in other positions. The script sets the threads from `evaluation.latents.umap.threads` (8). The original coordinates are reproduced exactly with 8 threads on an Intel Xeon E5-2690 v4 (v4), with 4 or 8 SLURM CPUs, but not with 4 threads, with 2 logical CPUs, or on an AMD EPYC 9254 (v6). An Intel Xeon Gold 6226R (v5) was tested only with 2 logical CPUs, which also fails on v4. The job needs at least 8 logical CPUs (4 CPUs on the lab's nodes, two logical CPUs per core). The other outputs of this step differ at most in the last digits on another CPU type.
