#!/usr/bin/env Rscript
# Pseudobulk differential expression between two cell types, for every pair folder of build_cell_type_pairs.py.
#
# Paired design ~ mouse + cell_type (each animal gives one sample of each cell type). The contrast is the first cell
# type of the folder name against the second, so log2FoldChange = log2(A / B). Genes are kept when they have at least
# <min_counts> counts in at least <min_samples> samples (the pipeline passes evaluation.pseudobulk.deseq2 of
# config/settings.yaml), with independentFiltering = FALSE.
# Writes <pair>/deseq2.tsv.gz and <pairs_dir>/deseq2_celltype_summary.tsv.
# The results depend on the node's operating system: Ubuntu 24.04 and 22.04 give log2 fold changes that differ by up to
# 0.02, which can move a few genes per pair across the significance cutoff (README.md of this folder).
#
# Usage: Rscript evaluate/pseudobulk/run_deseq2.R <pairs_dir> <min_counts> <min_samples>
#        (in the R environment of paths.environments.r_deseq2)
suppressMessages({ library(DESeq2) })
arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) != 3) stop("usage: run_deseq2.R <pairs_dir> <min_counts> <min_samples>")
pairs_dir <- arguments[1]
min_counts <- as.numeric(arguments[2])
min_samples <- as.numeric(arguments[3])
summary_rows <- list()

for (pair_dir in list.dirs(pairs_dir, recursive = FALSE)) {
  cell_types <- strsplit(basename(pair_dir), "__vs__")[[1]]
  if (length(cell_types) != 2 || !file.exists(file.path(pair_dir, "samples.tsv"))) next

  # Counts of the pair's samples, and the genes with enough counts.
  genes <- read.delim(gzfile(file.path(pair_dir, "gene_counts.tsv.gz")), check.names = FALSE)
  samples <- read.delim(file.path(pair_dir, "samples.tsv"), stringsAsFactors = FALSE)
  counts <- as.matrix(genes[, samples$sample, drop = FALSE])
  rownames(counts) <- genes$gene_id
  counts <- counts[rowSums(counts >= min_counts) >= min_samples, , drop = FALSE]

  # Paired test of A against B (B is the reference level).
  samples$mouse <- factor(samples$mouse)
  samples$cell_type <- factor(samples$cell_type, levels = c(cell_types[2], cell_types[1]))
  dds <- DESeqDataSetFromMatrix(counts, colData = samples, design = ~ mouse + cell_type)
  dds <- DESeq(dds, quiet = TRUE)
  contrast <- c("cell_type", cell_types[1], cell_types[2])
  result <- as.data.frame(results(dds, contrast = contrast, independentFiltering = FALSE))
  result$gene_id <- rownames(result)
  write.table(result, gzfile(file.path(pair_dir, "deseq2.tsv.gz")), sep = "\t", quote = FALSE, row.names = FALSE)

  # One summary row per pair.
  n_significant <- sum(result$padj < 0.05, na.rm = TRUE)
  summary_rows[[length(summary_rows) + 1]] <- data.frame(
    pair = basename(pair_dir), n_mice = nlevels(samples$mouse), genes_tested = nrow(result),
    n_padj_0.05 = n_significant, n_padj_0.2 = sum(result$padj < 0.2, na.rm = TRUE))
  cat("[DESEQ2]", basename(pair_dir), "padj < 0.05:", n_significant, "of", nrow(result), "\n")
}

summary_table <- do.call(rbind, summary_rows)
write.table(summary_table, file.path(pairs_dir, "deseq2_celltype_summary.tsv"), sep = "\t", quote = FALSE,
            row.names = FALSE)
