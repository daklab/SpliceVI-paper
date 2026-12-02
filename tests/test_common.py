"""Tests of the shared code in common/. Small inputs built here, CPU, a few seconds.
Run from the repository root: PYTHONPATH=. pytest tests/"""
import gzip
import hashlib
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from common import arrays, celltypes, files, leafcutter, significance, stats


def test_file_md5_matches_hashlib(tmp_path):
    """file_md5 equals hashlib's md5 of the whole file."""
    path = tmp_path / "a.bin"
    path.write_bytes(b"splicing" * 100_000)
    assert files.file_md5(str(path)) == hashlib.md5(b"splicing" * 100_000).hexdigest()


def test_source_fingerprint_forms(tmp_path):
    """The ledger fingerprint: plain md5, the short form for large files, and the <pair> concatenation."""
    small = tmp_path / "small.tsv"
    small.write_bytes(b"x\t1\n")
    assert files.source_fingerprint(str(small)) == files.file_md5(str(small))

    large = tmp_path / "large.h5mu"                  # sparse file just over 1 GB
    with open(large, "wb") as handle:
        handle.truncate(files.LARGE_FILE_BYTES + 1)
    head = hashlib.md5(b"\0" * files.LARGE_FILE_HEAD_BYTES).hexdigest()
    assert files.source_fingerprint(str(large)) == f"size:{files.LARGE_FILE_BYTES + 1}:md5first64MB:{head}"
    # With a stored plain md5, the plain md5 is computed
    assert files.source_fingerprint(str(large), stored="0" * 32) == files.file_md5(str(large))

    for name, content in (("results_a__vs__b.tsv", b"1"), ("results_a__vs__c.tsv", b"2")):
        (tmp_path / name).write_bytes(content)
    assert files.source_fingerprint(str(tmp_path / "results_<pair>.tsv")) == "concat:" + hashlib.md5(b"12").hexdigest()
    assert files.source_fingerprint(str(tmp_path / "missing.tsv")) is None


def test_significant_at_fdr_with_ties_keeps_table_order():
    """At the FDR cutoff, tied features are kept in table order."""
    # At FDR 0.04 three features are kept (two 1.0s and one 0.9), and the first 0.9 in the table is the one kept
    probabilities = [0.9, 1.0, 0.9, 0.2, 0.9, 1.0, 0.9]
    assert list(significance.significant_at_fdr(probabilities, 0.04)) == [True, True, False, False, False, True, False]


def test_pearson_r_and_sums():
    """pearson_r and pearson_r_from_sums agree with numpy, with and without missing values."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=100), rng.normal(size=100)
    expected = np.corrcoef(x, y)[0, 1]
    assert stats.pearson_r(x, y) == pytest.approx(expected)
    sums = (len(x), x.sum(), y.sum(), (x * y).sum(), (x * x).sum(), (y * y).sum())
    assert stats.pearson_r_from_sums(sums) == pytest.approx(expected)
    assert np.isnan(stats.pearson_r(x[:2], y[:2]))

    x_missing = x.copy()
    x_missing[0] = np.nan
    assert stats.pearson_r(x_missing, y) == pytest.approx(np.corrcoef(x[1:], y[1:])[0, 1])
    assert np.isnan(stats.pearson_r(x_missing, y, drop_nonfinite=False))


def test_residuals_are_uncorrelated_with_covariates():
    """residualize removes the linear part of the covariates."""
    rng = np.random.default_rng(1)
    covariates = rng.normal(size=(200, 2))
    values = covariates @ np.array([[1.0], [-2.0]]) + 3.0 + rng.normal(size=(200, 1))
    residuals = stats.residualize(values, covariates)
    assert np.allclose(np.column_stack([np.ones(200), covariates]).T @ residuals, 0, atol=1e-8)


def test_read_layer_from_h5mu(tmp_path):
    """read_layer returns the sparse layer stored in a small .h5mu file written here."""
    matrix = sp.random(10, 8, density=0.3, format="csr", random_state=0)
    path = tmp_path / "toy.h5mu"
    with h5py.File(path, "w") as h5:
        group = h5.create_group("mod/splicing/layers/psi_mask")
        group.create_dataset("data", data=matrix.data)
        group.create_dataset("indices", data=matrix.indices)
        group.create_dataset("indptr", data=matrix.indptr)
        group.attrs["shape"] = matrix.shape
    with h5py.File(path, "r") as h5:
        loaded = arrays.read_layer(h5, "psi_mask")
    assert loaded.dtype == np.float64
    assert (loaded != matrix).nnz == 0


def test_leafcutter_helpers(tmp_path):
    """LeafCutter intron names and count files."""
    assert leafcutter.leafcutter_intron_name("chr1_100_200_+", "Gria2 ATSE/1") == "chr1:100:200:clu_Gria2_ATSE_1_+"
    path = tmp_path / "counts.txt.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("cell_a cell_b\nchr1:1:5:clu_1_+ 3 0\nchr1:1:9:clu_1_+ 1 4\n")
    table = leafcutter.read_leafcutter_counts(str(path))
    assert list(table.columns) == ["cell_a", "cell_b"]
    assert table.loc["chr1:1:9:clu_1_+", "cell_b"] == 4


def test_pair_groups():
    """Pair groups by neuron / glia and by size and presence in the AB atlas."""
    assert celltypes.neuron_glia_pair_group("DG_neurons__vs__Astrocytes") == "neuron-glia"
    assert celltypes.neuron_glia_pair_group("Astrocytes__vs__Microglia") == "glia-glia"
    assert celltypes.size_and_allen_pair_group("A", "D", {"A"}, {"A"}) == "one small, in Allen"
    assert celltypes.size_and_allen_pair_group("D", "E", {"A"}, {"A"}) == "both large"


def test_shared_cell_type_labels(tmp_path):
    """AB and EasySci cell types map to the shared labels."""
    allen_obs = pd.DataFrame({"broad_cell_type": ["ASTROCYTE", "HIPPOCAMPAL NEURON", "HIPPOCAMPAL NEURON", "UNKNOWN"],
                              "cell_ontology_class": ["x_y", "Brain_DG", "Brain_CA1", "a_b"]})
    expected = ["astrocyte", "DG", "hippocampal CA/SUB (AB only)", "other (AB)"]
    assert list(celltypes.allen_shared_labels(allen_obs)) == expected

    mapping = tmp_path / "cell_type_mapping.csv"
    mapping.write_text("easysci_type,allen_type\nAstrocytes,astrocyte\nPurkinje_neurons,\n")
    easysci_obs = pd.DataFrame({"Main_cluster_name": ["Astrocytes", "Purkinje_neurons", "Bergmann_glia2"]})
    assert list(celltypes.easysci_shared_labels(easysci_obs, str(mapping))) == [
        "astrocyte", "Purkinje neurons (ES only)", "Bergmann glia (ES only)"]


# ----------------------------------------------------------------------------------------------------------------------
# Settings (common.config)
# ----------------------------------------------------------------------------------------------------------------------

def test_load_config_layout_and_local_paths(tmp_path):
    """load_config layout, the local paths file and the overlay."""
    from common import config as config_module
    for name, content in (("paths.yaml", "output_root: /a\ndata: {model_ready: /d}\n"),
                          ("paths.local.yaml", "output_root: /b\n"),
                          ("settings.yaml", "differential_testing: {fdr: 0.05}\n"),
                          ("figure_inputs.yaml", ""),
                          ("ledger_inputs.yaml", ""),
                          ("figure_style.yaml", "palette: {teal: '#006865'}\n")):
        (tmp_path / name).write_text(content)
    loaded = config_module.load_config(str(tmp_path))
    # The local file wins, and the other keys are kept
    assert loaded["paths"] == {"output_root": "/b", "data": {"model_ready": "/d"}}
    assert loaded["palette"]["teal"] == "#006865"
    assert config_module.get(loaded, "settings.differential_testing.fdr") == 0.05
    assert loaded["figure_inputs"] == {}
    assert loaded["ledger_inputs"] == {}
    assert config_module.run_directory(loaded, "run1", "train") == "/b/run1/train"

    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("settings: {differential_testing: {fdr: 0.1}}\n")
    with_overlay = config_module.load_config(str(tmp_path), overlay=str(overlay))
    assert config_module.get(with_overlay, "settings.differential_testing.fdr") == 0.1
    with pytest.raises(KeyError, match="missing_key"):
        config_module.get(loaded, "settings.missing_key")


def test_repository_config_loads():
    """The repository's config files load, and every method's colour is in the palette."""
    from common.config import load_config
    loaded = load_config()
    assert loaded["methods"]["splicevi"]["color"] in loaded["palette"]
    assert all(method["color"] in loaded["palette"] for method in loaded["methods"].values())


def test_easysci_cell_types_merge_subtypes_and_progenitors():
    """Numbered subtypes and progenitor cells are merged into their cell type."""
    from common.celltypes import easysci_cell_types
    annotations = ["Cortical_projection_neurons_2", "Oligodendrocyte_progenitor_cells", "Oligodendrocytes", "Microglia",
                   "Unknown"]
    expected = ["Cortical_projection_neurons", "Oligodendrocytes", "Oligodendrocytes", "Microglia", "Other"]
    assert list(easysci_cell_types(annotations)) == expected


@pytest.mark.parametrize("ending, outcome", [("", "completed"), ("raise ValueError('stop')", "failed (ValueError)")])
def test_run_record_is_completed_at_exit(tmp_path, ending, outcome):
    """A run record gets the finish time and the outcome when the script exits, also when it fails."""
    script = ("from common.run_records import write_run_record\n"
              f"write_run_record({str(tmp_path)!r}, {{'seed': 0}}, file_name='record.json')\n{ending}\n")
    environment = dict(os.environ, PYTHONPATH=os.getcwd())
    subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True)
    record = json.loads((tmp_path / "record.json").read_text())
    assert record["arguments"] == {"seed": 0} and record["finished"] is not None and record["outcome"] == outcome
    assert set(record["cpu"]) == {"model", "avx512"} and "numpy" in record["versions"]
