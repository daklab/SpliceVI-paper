# EasySci: checks against the unseen nuclei and the transfer checks

Each EasySci metacell's nuclei were split into training nuclei (80%, the data the models see) and unseen nuclei (20%, which no model saw). SpliceVI's DS junctions and DE genes between cell types, found on the training nuclei, are checked against the raw counts of the unseen nuclei (Figure 4 and the EasySci supplementary figures). The transfer model with fine-tuned decoders is also checked against both atlases (Figure 4a and the EasySci validation supplementary figure, panel h).

| Script | What it does |
|---|---|
| `validate_ds_junctions.py` | Per pair and FDR level, SpliceVI's DS junctions split into LeafCutter-testable and -untestable ones (testability from LeafCutter on the training nuclei), each checked against the unseen nuclei's pooled reads: sign agreement, "validated at 0.1" (raw dPSI >= 0.1 in SpliceVI's direction), agreement across animals and r, next to a depth-matched baseline of junctions SpliceVI did not find, and the same by read support. Also writes one row per DS junction and per baseline junction (`ds_junctions_and_baseline.tsv.gz`), from which the figures compute measures over junctions |
| `validate_de_genes.py` | Per pair and FDR level, SpliceVI's DE genes against DESeq2 on the same pseudobulk (confirmed, recovered) and against the raw counts (sign agreement, agreement across animals, r), next to a depth-matched baseline |
| `count_test.py` | A per-junction quasi-binomial test on the training pseudobulk (`test`), and its top k junctions per pair, k = SpliceVI's number of DS junctions (`topk`), written as a DS run that `validate_ds_junctions.py` checks like SpliceVI's |
| `figure4_tables.py` | The Figure 4 tables: cell-type and pair groups, metacells, nuclei and animals per cell type, sparsity, LeafCutter coverage, the examples and SpliceVI against LeafCutter per intron |
| `transfer_closer_to_easysci.py` | Figure 4a: per junction and cell type both atlases have, whether the transfer model's decoded PSI is closer to EasySci's reads than to AB's (GPU) |
| `transfer_by_pair_group.py` | EasySci validation supplementary figure, panel h: frozen against fine-tuned decoders on the unseen nuclei by cell-type pair group (sign agreement; `figure4_confirmed.py` uses its pair grouping for the share validated that the panel draws) |
| `easysci_umap.py` | UMAP of the EasySci training metacells in the transfer model's latent space (EasySci supplementary figure, GPU) |
| `figure4_confirmed.py` | How often the unseen nuclei confirm DS junctions: the tables of Figure 4d-e, of the transfer panel (EasySci validation supplementary figure) and of the numbers on the LeafCutter comparison scatter plots |
| `example_atse_lookup.py` | Where the values quoted for the Prkg1 example of Figure 4f come from: its junctions checked against the annotation, its PSI per cell type, and the pairs where SpliceVI finds it. Run separately from the pipeline as a side analysis |
| `example_atse_diagrams.py` | The drawings of the examples' ATSEs (Figure 4f and the supplementary examples): each ATSE's junctions and the GENCODE vM19 exons they join, as a JSON the figures read |
| `example_gene_candidates.py` | The candidate genes for the Slain1 supplementary figure (`select`), their ATSE structure and cassette exons against GENCODE vM19 (`structure`), and the same junctions in AB with raw and LeafletFA PSI (`atlas`) |
| `slain1_figure.py` | The tables of the Slain1 supplementary figure from the reads and the annotation: splice site motifs and annotation of the candidates' junctions, the gene model, the per-animal PSI in the pairs that pass the candidate rule, the AB group PSI, expression and DE, and the skipping PSI against expression |
| `slain1_imputed.py` | SpliceVI's decoded Slain1 expression per EasySci training metacell and AB test cell (panel d) |
| `related_cell_types.py` | SpliceVI's DS junctions per pair and by cell class (neuron, glia, other), the table of every read-supported DS junction deposited with the paper, and its rows in pairs of two neuron types |
| `baseline.py` | The depth-matched baseline shared by the two validation scripts |

Inputs: SpliceVI DS and DE runs (`evaluate/splicevi_de_ds/<run>/<setting>/`), the pair folders of the pseudobulk of the unseen nuclei and of the training nuclei (`evaluate/pseudobulk/`, written in a run as `evaluate/easysci/pseudobulk_valid/` and `pseudobulk_train/`, with each cell type's pseudobulk of the training nuclei in `pseudobulk_train_all/`), the EasySci training- and unseen-nuclei MuData, the AB training MuData, the joint AB + EasySci training file, and the saved transfer model.

In a run, each DS validation writes `evaluate/easysci/validation/ds/<run>/<setting>[_support3]/`, named after the DS run it checks (`_support3` when only read-supported junctions are kept, `evaluation.easysci_validation.runs`), with the count test's top junctions under `validation/ds/count_test/<run>/`. Each DE validation writes `evaluate/easysci/validation/de/<run>/<setting>/`. The count test writes its p-values to `evaluate/easysci/count_test/pvalues/` and each top-k table to `count_test/<run>/<setting>[_support3]/`.

```bash
export PYTHONPATH=$PWD        # repository root
python evaluate/easysci/validate_ds_junctions.py --splicevi_dir <run> --pseudobulk_dir <unseen nuclei pairs> \
    --leafcutter_pairs_dir <training nuclei pairs> --mdata <EasySci training nuclei .h5mu> --out_dir <dir> \
    [--min_support 3 --junction_table]
python evaluate/easysci/validate_de_genes.py --splicevi_dir <run> --pseudobulk_dir <unseen nuclei pairs> --out_dir <dir>
python evaluate/easysci/count_test.py test --pseudobulk_dir <training nuclei pairs> --out_dir <dir> \
    --n_tasks 11 --task <i>
python evaluate/easysci/count_test.py topk --out_dir <dir> --splicevi_dir <run> \
    --mdata <EasySci training nuclei .h5mu> [--min_support 3] [--out_name <name>]
python evaluate/easysci/figure4_tables.py --training_pairs <dir> --training_pseudobulk <dir> --unseen_pairs <dir> \
    --training_mdata <.h5mu> --unseen_mdata <.h5mu> --junction_table <ds_calls_fdr0.05.tsv.gz> \
    --example_ds_dir <run> --leafcutter_comparison =<run> dmsample=<run> --out_dir <dir>
python evaluate/easysci/transfer_closer_to_easysci.py --model_dir <transfer model> --mdata <training nuclei .h5mu> \
    --unseen_mdata <unseen nuclei .h5mu> --allen_mdata <AB training .h5mu> --out_dir <dir>
python evaluate/easysci/transfer_by_pair_group.py --validation_dir <validation>/ds --mdata <training nuclei .h5mu> \
    --out_dir <dir>
python evaluate/easysci/easysci_umap.py --model_dir <transfer model> --mdata <joint training .h5mu> \
    --out_dir <dir>
python evaluate/easysci/figure4_confirmed.py --validation_dir <validation>/ds --figure4_dir <figure4_tables.py outputs> \
    --training_pseudobulk_dir <training nuclei pairs> --mdata <training nuclei .h5mu> --out_dir <dir>
python evaluate/easysci/example_atse_diagrams.py --example_trace <figure4_tables.py example_trace.tsv> \
    --mdata <training nuclei .h5mu> --out <example_atse_diagrams.json>
python evaluate/easysci/example_gene_candidates.py select --junction_table <ds_calls_fdr0.05.tsv.gz> --out_dir <dir>
python evaluate/easysci/example_gene_candidates.py structure --mdata <training nuclei .h5mu> --out_dir <dir>
python evaluate/easysci/example_gene_candidates.py atlas --allen_mdata <AB .h5mu, all cells> \
    --leafletfa_table <LeafletFA AB export> --out_dir <dir>
for step in annotation gene_model trace allen_groups expression specificity; do
  python evaluate/easysci/slain1_figure.py ${step} --candidates_dir <example_gene_candidates.py outputs> \
      --training_pseudobulk_dir <training nuclei pairs> \
      --unseen_pseudobulk_dir <unseen nuclei pairs> --ds_dir <SpliceVI DS run> --de_dir <SpliceVI DE run> \
      --mdata <training nuclei .h5mu> \
      --allen_mdata <AB .h5mu, all cells> --out_dir <dir>
done
python evaluate/easysci/example_atse_diagrams.py --example_trace <dir>/slain1_trace4.tsv --mdata <training nuclei .h5mu> \
    --out <dir>/slain1_atse_diagram.json
python evaluate/easysci/slain1_imputed.py easysci --model_dir <transfer model> --mdata <training nuclei .h5mu> \
    --de_dir <DE run> --out_dir <dir>
python evaluate/easysci/slain1_imputed.py allen --model_dir <AB replicate 1> --mdata <AB TEST .h5mu> --out_dir <dir>
python evaluate/easysci/slain1_imputed.py summary --out_dir <dir>
python evaluate/easysci/related_cell_types.py --splicevi_dir <run> --junction_table <ds_calls_fdr0.05.tsv.gz> \
    --training_pseudobulk_dir <dir> --unseen_pseudobulk_dir <dir> --figure4_dir <figure4_tables.py outputs> \
    --mdata <training nuclei .h5mu> --out_dir <dir>
python evaluate/easysci/example_atse_lookup.py --ds_dir <run> --training_pseudobulk_dir <dir> \
    --unseen_pseudobulk_dir <dir> --figure4_dir <dir> --mdata <training nuclei .h5mu> --out_dir <dir>
```

The settings of the original runs are in `config/settings.yaml`:

- `evaluation.easysci_validation`: the validation runs, each with the CPU type of its original task (correlations and medians move in the 15th digit between CPU types)
- `evaluation.easysci_count_test`: the count test's tasks and their CPU types, and the SpliceVI runs that set k
- `evaluation.easysci_example_candidates`: the selection rule, the excluded genes and the AB counterpart of each cell type. The figure's candidates were chosen with an earlier version of the selection (an earlier fit of the transfer model, LeafCutter testability from the unseen nuclei), so running it now gives a slightly different list (the script's docstring says how). Panel c of the Slain1 figure was made from that earlier fit too. With the deposited fit, its SpliceVI PSI differs by up to 0.003 and its four pairs come out in another order (`slain1_figure.py`).
- `evaluation.easysci_slain1`: the gene, its ATSE and junctions, the DS and DE runs, and the AB groups of panel b
- `evaluation.easysci_related_types`: the DS and validation runs, read support levels and the cell class of each type
- `evaluation.easysci_figure4` and `evaluation.easysci_transfer`: thresholds, output names, and the GPU type and environment of the two GPU scripts

Column names and most output file names are the original ones, since the figures and the ledger read them.

Resources: the CPUs and memory are what the pipeline's jobs request (`pipeline/jobs/evaluate_easysci.yaml`), and the times are measured on the pipeline's runs.

- `validate_ds_junctions.py`: 2 CPUs, 1 GB, 1 to 2 minutes per run; `validate_de_genes.py`: 2 CPUs, 16 GB, under 1 minute per run
- `count_test.py test`: 1 CPU and 1 GB per task, 30 to 60 minutes per task (11 tasks)
- `transfer_closer_to_easysci.py`: 1 GPU, 2 CPUs, 29 GB (peak 23 GB), about 20 minutes
- `easysci_umap.py`: 1 GPU, 4 CPUs, 41 GB (peak 32 GB), 5 minutes
- `transfer_by_pair_group.py`: 1 CPU, 8 GB, under 1 minute
- `figure4_tables.py`: 2 CPUs, 1 GB, about 2 minutes
- `figure4_confirmed.py`: 1 CPU on the io partition, 8 GB, under 1 minute
- `example_atse_lookup.py` (not a pipeline job): 1 CPU, under 1 GB, under a minute
- `example_atse_diagrams.py`: 1 CPU, 8 GB, under 1 minute
- `example_gene_candidates.py`: 1 CPU, 8 GB, under 1 minute
- `slain1_figure.py`: 1 CPU, 2 GB, a few minutes. `slain1_imputed.py`: 8 CPUs and 28 GB (EasySci) or 32 GB (AB) per model (peak 22 and 25 GB, 6 and 16 minutes), on the CPU type of the original jobs (v4)
- `related_cell_types.py`: 2 CPUs on the io partition, 8 GB, under 1 minute

`easysci_umap.py` computes the latent space on a GPU, whose sums are accumulated in no fixed order, so the UMAP layout changes between runs. The coordinates shown in the paper are deposited.

`validate_de_genes.py` reads SpliceVI's DE tables in row order, so a DE rerun moves its results slightly (`../splicevi_de_ds/README.md`, "Row order of the DE tables").

`figure4_confirmed.py`'s correlations depend on the CPU type in the last digits. The original tables were made on the io partition's AMD nodes (`evaluation.easysci_figure4.confirmed.cpu`).
