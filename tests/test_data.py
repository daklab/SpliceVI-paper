"""Tests of the data preparation step (data/). Small inputs built here, CPU, a few seconds.
Run from the repository root: PYTHONPATH=. pytest tests/"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from data.build_mudata import junction_ratio_and_mask, numeric_age
from data.make_content_only_test import redraw_junction_reads


def test_junction_ratio_in_blocks_equals_the_full_formula():
    """PSI computed in blocks equals the full-matrix formula, and the mask marks every stored entry."""
    rng = np.random.default_rng(0)
    atse_reads = sp.random(103, 40, density=0.3, format="csr", random_state=1,
                           data_rvs=lambda n: rng.integers(1, 30, n)).astype(np.int64)
    junction_reads = atse_reads.copy()
    junction_reads.data = rng.integers(0, junction_reads.data + 1)
    atse_reads[5, 3] = 0                              # an explicitly stored zero: masked as observed, ratio 0

    ratio, mask = junction_ratio_and_mask(junction_reads, atse_reads, rows_per_block=7)

    dense_junctions, dense_atse = junction_reads.toarray(), atse_reads.toarray()
    expected = np.divide(dense_junctions, dense_atse, out=np.zeros_like(dense_junctions, float),
                         where=(dense_atse != 0))
    assert ratio.dtype == np.float64
    assert np.array_equal(ratio, expected)
    # The mask is 1 at every stored ATSE entry, including the stored zero
    stored_entries = atse_reads.copy()
    stored_entries.data = np.ones_like(stored_entries.data)
    assert mask.dtype == np.uint8
    assert np.array_equal(mask.toarray(), stored_entries.toarray())
    assert mask[5, 3] == 1


def test_numeric_age_reads_month_strings_and_integers():
    """Ages like "3m" and plain integers are read as numbers."""
    as_strings = numeric_age(pd.DataFrame({"age": ["3m", " 18m", "24", "old"]}))
    assert list(as_strings.astype(object).where(as_strings.notna(), None)) == [3, 18, 24, None]
    assert list(numeric_age(pd.DataFrame({"age": [3, 18]}))) == [3, 18]


def test_redrawn_reads_keep_every_atse_total_and_follow_the_population_psi():
    """Redrawn junction reads keep each ATSE total and follow the population PSI."""
    rng = np.random.default_rng(0)
    atse_codes = np.array([0, 0, 0, 1, 2, 2])                     # ATSE 1 has a single junction
    totals = rng.integers(0, 50, size=(200, 3)).astype(np.int32)
    psi = np.array([0.5, 0.3, 0.2, 1.0, 0.9, 0.1])

    new_reads = redraw_junction_reads(totals, psi, atse_codes, len(atse_codes), np.random.default_rng(1))

    # Every (cell, ATSE) keeps its total, and the single-junction ATSE gets all of it
    for atse in range(3):
        assert np.array_equal(new_reads[:, atse_codes == atse].sum(1), totals[:, atse])
    assert np.array_equal(new_reads[:, 3], totals[:, 1])

    # The same seed gives the same draws, and the pooled usage is close to the population PSI
    again = redraw_junction_reads(totals, psi, atse_codes, len(atse_codes), np.random.default_rng(1))
    assert np.array_equal(new_reads, again)
    pooled = new_reads[:, :3].sum(0) / totals[:, 0].sum()
    assert np.allclose(pooled, psi[:3], atol=0.03)
