# Evaluations

The evaluations behind each figure and table of the paper. Each folder is one part of the step, and its README says what it reads, what it writes and how to run it. Settings are in `config/settings.yaml`, section `evaluation`.

| Folder | What it does |
|---|---|
| `splicevi_de_ds/` | SpliceVI differential splicing and expression between pairs of cell types, for the downsampled AB data and for EasySci |
| `pseudobulk/` | The model-free pseudobulk tests (DESeq2, LeafCutter) between the same pairs, and the pooled raw effects |
| `downsampled_allen/` | Scoring DE and DS on the downsampled AB data against the same metacells at full depth (Figure 3) |
| `easysci/` | Checking SpliceVI's DS junctions in EasySci against the reads of the unseen nuclei (Figure 4) |
| `latents/` | Scoring each model's latent space: presence versus content and planted changes (Figure 1) |
| `known_switches/` | SpliceVI's predicted PSI at known neuronal splicing switches across AB cell groups (Figure 2a-b) |
| `fdr_calibration/` | Whether SpliceVI's posterior expected FDR is calibrated, against full depth and the unseen nuclei, and a null test between random halves of one cell type (FDR calibration supplementary figure) |
| `held_out_populations/` | Predicting the splicing of TMS tissue-cell type populations left out of training (Figure 2c) |
| `psi_prior/` | The PSI prior strength (kappa): false DS junctions between random halves of one cell type, a positive control, and whether the prior reduces real differences between cell types (PSI prior supplementary figure, panels a and c) |
| `significant_counts/` | How many DE genes and DS junctions each method finds on the downsampled AB data and EasySci, and their overlaps |
| `splicing_coverage/` | How much of a cell's splicing is measured: ATSEs observed, reads, effective counts, detection by expression (splicing coverage supplementary figure) |
| `within_type/` | Predicting how a cell's splicing departs from its tissue-cell type, SpliceVI against expression alone (within-type supplementary figure) |

The remaining evaluations are added as they are moved over.

## Results and the CPU type

SpliceVI's DE and DS tables come from Monte Carlo draws, and their values depend slightly on the CPU type the job runs on (for example, CPUs with and without AVX-512). With the same seed and CPU type, a rerun from the saved model gives the paper's tables exactly. On another CPU type the posterior probabilities can move by up to a few thousandths, and a few junctions near the FDR cutoff can enter or leave the significant set. Each DE / DS run therefore lists the CPU type its paper run used (`evaluation.splicevi_de_ds.runs`, SLURM features v3 to v6 on the lab's cluster). Leave it empty to run anywhere and accept these small differences.

The other evaluations list the CPU type of their paper jobs for the same reason: on another CPU type their tables can differ in the last digits, which is a difference of hardware, not of the method. The one evaluation whose output changes by more than that is the UMAP of the presence-versus-content test (`latents/README.md`). The CPU types and the steps whose output depends on the hardware are listed in the repository's README ("Hardware and exact reproduction").
