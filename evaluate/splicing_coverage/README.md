# Splicing coverage per cell

These scripts make the tables of the supplementary figure on how much of a cell's splicing is measured, in the TMS and AB TEST cells and in EasySci:
- how many ATSEs a cell, nucleus or metacell observes (at least one read on the ATSE)
- how many reads it has on each observed ATSE
- how many independent counts those reads are worth (effective counts)
- how detection depends on the expression of the ATSE's gene

Reads of one ATSE in one cell are correlated, with intra-cell correlation rho, so n reads are worth M_eff = n / (1 + (n - 1) rho) independent counts. rho is estimated in two ways. The model-implied estimate is rho = 1 / (1 + phi), with phi SpliceVI's fitted Dirichlet-multinomial concentration of the ATSE. The measured estimate fits rho per read bin from the reads themselves, against the leave-one-cell-out PSI of the cell's tissue-cell type.

| Script | What it does |
|---|---|
| `observed_atses.py` | `counts`: observed ATSEs per TEST cell. `detect`: detection by the gene's expression. `easysci`: observed ATSEs per EasySci nucleus and metacell |
| `effective_counts_measured.py` | rho and M_eff per read bin measured from the data, and the effective counts per cell |
| `effective_counts_model.py` | M_eff of every observed (cell, ATSE) from SpliceVI's fitted concentration |
| `coverage_tables.py` | The tables of panels b-e from the outputs of the three scripts above |

## Inputs

- The TMS and AB TEST MuData (`data/README.md`) and SpliceVI replicate 1 of each atlas (`train/README.md`).
- The EasySci v2 build (`paths.data.easysci`): the per-nucleus junction counts, the metacell membership table and the model-ready metacell MuData.

## Outputs

All in one folder. The file names are the ones the figure reads.

| File | Script |
|---|---|
| `counts_<DS>_TEST.tsv.gz`, `counts_<DS>_TEST_summary.tsv` | `observed_atses.py counts` |
| `panel_e_<DS>_percell.tsv.gz`, `panel_e_<DS>_pooled.tsv` | `observed_atses.py detect` |
| `panel_a_easysci_v2_{nucleus,metacell}.tsv.gz`, `panel_a_easysci_v2_summary.tsv` | `observed_atses.py easysci` |
| `<DS>_TEST/molecules_per_event.tsv`, `molecules_per_event_summary.txt`, `effective_molecules.tsv` | `effective_counts_measured.py` |
| `panel_b_<DS>.npz` | `effective_counts_model.py` |
| `panel_b.tsv`, `panel_b_hist.tsv`, `panel_c.tsv`, `panel_d.tsv`, `panel_d_hist.tsv`, `panel_e.tsv` | `coverage_tables.py` |

## Usage

`coverage_tables.py` reads the outputs of the other three, so it runs last.

```bash
export PYTHONPATH=$PWD        # repository root
for dataset in TMS AB; do
  python evaluate/splicing_coverage/observed_atses.py counts --dataset ${dataset} --mdata <test .h5mu> --out_dir <out>
  python evaluate/splicing_coverage/observed_atses.py detect --dataset ${dataset} --mdata <test .h5mu> --out_dir <out>
  python evaluate/splicing_coverage/effective_counts_measured.py --dataset ${dataset} --mdata <test .h5mu> --out_dir <out>
  python evaluate/splicing_coverage/effective_counts_model.py --dataset ${dataset} --test_mdata <test .h5mu> \
      --model_dir <SpliceVI replicate 1> --out_dir <out>
done
python evaluate/splicing_coverage/observed_atses.py easysci --mdata <run>/data/easysci/easysci_v2_mdata_1000_2026-10-24.h5mu \
    --out_dir <out>
python evaluate/splicing_coverage/coverage_tables.py --coverage_dir <out>
```

## CPU type and resources

The paper's jobs ran with single-threaded BLAS (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), on the CPU types recorded in `evaluation.splicing_coverage.cpu`. `effective_counts_measured.py` used 16 torch threads (about 1 hour per dataset), and the other scripts take a few minutes each.
