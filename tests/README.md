# Tests

Small, quick tests of the shared code and of the pieces of each step that can be checked on inputs built in the test itself. They run on a CPU in a few seconds and need no data files.

| File | What it tests |
|---|---|
| `test_common.py` | `common/`: checksums and ledger fingerprints, significance at an FDR with ties, correlations, reading sparse layers, LeafCutter names and count files, cell-type labels and pair groups, loading the settings |
| `test_data.py` | `data/`: the PSI computed in blocks, reading ages, the redrawn junction reads of the content-only test file |
| `test_evaluate.py` | `evaluate/`: the pooled raw effects between two cell types |

```bash
export PYTHONPATH=$PWD        # repository root
pytest tests/
```

The checks that each step reproduces the paper's files run on the paper's data and are kept with the run records, not here.
