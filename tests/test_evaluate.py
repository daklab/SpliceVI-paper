"""Tests of the evaluation step's shared pieces (evaluate/). Small inputs built here, CPU, a few seconds.
Run from the repository root: PYTHONPATH=. pytest tests/"""
import numpy as np
import pandas as pd

from evaluate.pseudobulk.raw_effects import paired_sample_columns, pooled_log_fold_changes, pooled_psi_differences


def test_paired_columns_follow_the_animals_of_the_first_cell_type():
    """Paired columns follow the animals of the first cell type."""
    columns = ["A|m1", "A|m2", "B|m2", "B|m1"]
    assert paired_sample_columns(columns, "A", "B") == (["A|m1", "A|m2"], ["B|m1", "B|m2"])


def test_pooled_psi_differences_use_the_atse_reads():
    """Pooled PSI differences divide by the ATSE's reads."""
    # One ATSE (cluster c1) with two junctions. Cell type A has 30 and 10 reads, B 10 and 30 (pooled over two animals).
    counts = pd.DataFrame({"A|m1": [20, 5], "A|m2": [10, 5], "B|m1": [5, 15], "B|m2": [5, 15]},
                          index=["chr1:1:2:c1", "chr1:1:3:c1"])
    effects = pooled_psi_differences(counts, "A", "B")[0]
    assert np.allclose(effects.raw_dpsi.values, [30 / 40 - 10 / 40, 10 / 40 - 30 / 40])
    assert list(effects.nA) == [40, 40] and list(effects.nB) == [40, 40]


def test_pooled_log_fold_changes_are_zero_for_equal_expression():
    """Equal proportions give a zero pooled log fold change."""
    genes = pd.DataFrame({"gene_id": ["g1", "g2"], "gene_name": ["G1", "G2"],
                          "A|m1": [10, 90], "B|m1": [20, 180]})   # same proportions, twice the depth in B
    effects = pooled_log_fold_changes(genes, "A", "B")[0]
    assert np.allclose(effects.raw_lfc.values, 0.0)
