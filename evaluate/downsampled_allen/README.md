# Scoring the downsampled AB data against full depth

The AB cells pooled into metacells and downsampled to EasySci depth (`data/downsample_allen.py`) have a known truth, the same metacells at full depth. These scripts score SpliceVI's DE and DS on the downsampled data, and DESeq2 / LeafCutter on the downsampled pseudobulk, against DESeq2 / LeafCutter and the pooled raw effects of the full-depth pseudobulk (Figure 3 and its supplementary panels).

| Script | What it scores | Writes |
|---|---|---|
| `score_against_full_depth.py` | Precision, recall, sign and r of each method's DE genes and DS junctions at FDR 0.05 / 0.1 / 0.2, per pair | `thinning_scores.tsv` |
| `score_ds_by_read_support.py` | SpliceVI's DS junctions by how many metacells saw them (0 / 1-2 / 3-9 / 10-49 / 50+): precision, sign, r | `ds_precision_by_read_support.tsv`, `..._by_pair.tsv`, `ds_real_calls_by_pair.tsv` |
| `score_ds_at_equal_precision.py` | Real DS junctions found at precision 0.7 / 0.8 / 0.9, without an FDR cutoff | `ds_equal_precision.tsv`, `ds_precision_curves.tsv` |
| `score_de_fold_changes.py` | Whether DE fold changes are on the full-depth scale (slope, r, sign) | `de_fold_change_scores.tsv` |
| `precision_curves.py` | The precision curves of LeafCutter and of the pseudobulk count test, ranked by their own scores (Figure 3e) | `leafcutter`: `fig3e_leafcutter_curve.tsv`, `fig3e_leafcutter_curve_summary.tsv`. `count_test`: `curve.tsv`, `summary.tsv` |
| `count_test_followups.py` | SpliceVI against the count test: both references, the Figure 4e design, overlap and strata at precision 0.7, a same-reads check | `curves_A_B.tsv`, `fig4e_design_*.tsv`, `metacells_per_type.tsv`, `overlap_at_0_7.tsv`, `strata_A.tsv`, `same_reads_check.tsv` |
| `figure3_example.py` | The example of Figure 3 (Cacna1d, excitatory against inhibitory neurons): the junctions it was chosen from, reads and decoded PSI per metacell of its ATSE, its DS statistics, and its exons and junctions on the genome (exon names in `evaluation.downsampled_allen.figure3_example`) | `fig3g_example_candidates.tsv`, `fig3g_example_units.tsv.gz`, `cacna1d_call_stats.tsv`, `cacna1d_atse_structure.tsv` |
| `full_depth_truth.py` | Shared helper functions for the downsampled AB evaluations: pairs, DESeq2 / LeafCutter readers, raw effects, the junction -> intron map | |

Inputs: the pair folders of the full-depth and downsampled pseudobulk (`evaluate/pseudobulk/`, written in a run as `evaluate/downsampled_allen/pairs_full/` and `pairs_thinned/`), the downsampled data (`data/downsampled_allen/mdata/thinned.h5mu`, for the junction -> LeafCutter intron map), and SpliceVI DE / DS runs (`evaluate/splicevi_de_ds/<run>/<setting>/`). The four scoring scripts take the runs as `--splicevi LABEL=DIR`, and the labels name the methods in the outputs. The other scripts take the folder `evaluate/splicevi_de_ds/` as `--splicevi_de_ds_dir` and read the run that `evaluation.downsampled_allen` names as `<run>/<setting>` (`precision_curves.pairs_run`, `figure3_example.ds_run`, `count_test_followups.splicevi_run`).

```bash
export PYTHONPATH=$PWD        # repository root
python evaluate/downsampled_allen/score_against_full_depth.py --full_depth_pairs <dir>/pairs_full --thinned_pairs <dir>/pairs_thinned \
    --mdata <downsampled data.h5mu> --out_dir <dir> --splicevi thinned_default=<run> full_default=<run> ...
python evaluate/downsampled_allen/precision_curves.py leafcutter --full_depth_pairs <dir>/pairs_full \
    --thinned_pairs <dir>/pairs_thinned --splicevi_de_ds_dir <splicevi_de_ds> --figure_tables_dir <dir>/paper_tables \
    --out_dir <curves>
for task in 0 1 2 3 4 5 6 7 8; do     # or one SLURM array task each (--array=0-8 sets --task)
  python evaluate/easysci/count_test.py test --pseudobulk_dir <dir>/pairs_thinned --out_dir <count test> \
      --n_tasks 9 --task ${task}
done
python evaluate/downsampled_allen/precision_curves.py count_test --full_depth_pairs <dir>/pairs_full \
    --figure_tables_dir <dir>/paper_tables --count_test_dir <count test> \
    --leafcutter_summary <curves>/fig3e_leafcutter_curve_summary.tsv --out_dir <count test>
python evaluate/downsampled_allen/count_test_followups.py --full_depth_pairs <dir>/pairs_full \
    --thinned_pairs <dir>/pairs_thinned --splicevi_de_ds_dir <splicevi_de_ds> \
    --downsampled_mdata <data>/mdata/thinned.h5mu --count_test_dir <count test> --out_dir <count test>/followups
for step in candidates statistics locus; do
  python evaluate/downsampled_allen/figure3_example.py ${step} --downsampled_mdata <data>/mdata/thinned.h5mu \
      --downsampled_splicing <data>/sim/thinned_splice.h5ad --full_depth_pairs <dir>/pairs_full \
      --thinned_pairs <dir>/pairs_thinned --splicevi_de_ds_dir <splicevi_de_ds> --out_dir <example>
done
python evaluate/downsampled_allen/figure3_example.py decode --downsampled_mdata <data>/mdata/thinned.h5mu \
    --full_depth_mdata <data>/mdata/full.h5mu --model_dir <model trained on the downsampled data> --out_dir <example>
```

In a run, `<dir>` is `evaluate/downsampled_allen/` (`pairs_full/`, `pairs_thinned/`, and `paper_tables/` with the outputs of the four scoring scripts above), `<data>` is `data/downsampled_allen/` (`sim/` from the downsampling, `mdata/` the MuData built from it) and `<splicevi_de_ds>` is `evaluate/splicevi_de_ds/`.

Resources (measured on the paper's jobs): 2 CPUs and 2 GB (peak under 0.5 GB), 2 to 11 minutes for the four scoring scripts. The curves and follow-ups take 1 CPU, under 16 GB and a few minutes each. The count test runs as 9 tasks of 1 CPU and 12 GB, 1 to 9 minutes each, on the io partition's AMD nodes like the paper's. `figure3_example.py decode` loads the model and both MuData files: 4 CPUs, 48 GB (peak 38 GB), a few minutes, on the paper job's CPU type (`evaluation.downsampled_allen.figure3_example.cpu`). Its other steps take 1 CPU and under 8 GB.
