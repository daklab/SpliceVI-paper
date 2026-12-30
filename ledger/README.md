# Ledger

Every number cited in the text, computed from a run's output tables, and the scripts that compare a run with the paper.

The text of the paper uses each number through a LaTeX command (for example `\ThinMetacellsExc`), defined in `numbers.tex`. The ledger is the table behind `numbers.tex`: for every command, its value at full precision, the text printed in the paper, what it measures and the tables it is computed from.

| File | What it does |
|---|---|
| `results_ledger.tsv` | The ledger: every number cited in the text, plus the numbers a figure checks its printed values against (`figures/panels/figS_slain1.py`) |
| `build_ledger.py` | Computes every number of a run with the rule modules and writes the run's `results_ledger.tsv` and `numbers.tex` |
| `compare_ledgers.py` | Compares a run's ledger with `results_ledger.tsv`, number by number |
| `ledger_rows.py` | Shared helper functions for the ledger: the record of one number, the formats numbers are printed in, the FDR level the text quotes, the selection of one row of a table, and the reading of a run's tables and of the summary tables |
| `summarize_inputs.py` | Takes the few values the rules need from the large files (the TMS and AB MuData, the model-ready data, the downsampled AB data, the EasySci build, the genome annotation and the saved models) and writes them as small tables in `<run>/data/ledger_summaries/`, one part per area that reads such files (jobs `summarize_ledger_inputs_<area>` of the data step) |
| `rules/<area>.py` | The rules of one evaluation area (one module per evaluation area, plus `data`, and for easysci the helper modules `easysci_*.py`): which table each number is computed from, and how |

The tables each rule reads are named in `config/ledger_inputs.yaml`, relative to the run folder. Inputs of the pipeline (the model-ready files, the EasySci build, the genome annotation) are named from the folders of `config/paths.yaml`. The rules never open those inputs, a MuData file or a model: they read the summary tables of `summarize_inputs.py` (group `summaries`), and each number still names the large file it comes from as its source. A run folder holding the output tables and the summary tables therefore builds the whole ledger.

The ledger's only fixed number is `FlowAllenOmitted`, the AB cells the junction input list of the preprocessing never named. It exists only in the upstream preprocessing repository (Leaflet-analysis, tag splicevi-model-input-2026-11), as the rows of the file named beside `ALLEN_OMITTED_CELLS` in `rules/data.py`. Every other number is computed from the run's outputs or the pipeline's inputs.

## Usage

```bash
export PYTHONPATH=$PWD        # repository root
python ledger/summarize_inputs.py --run_id <run> --part data            # also downsampled_allen, easysci
python ledger/build_ledger.py --run_id <run>                              # -> <run>/ledger/
python ledger/compare_ledgers.py --run_ledger <output_root>/<run>/ledger/results_ledger.tsv
```

`--areas` builds some areas only. Compare such a build with `--only_built`, so the numbers of the other areas are not listed as missing. `--config_overlay` points the rules at other files, for example the files of the original runs.

A number matches the paper when its printed text is the same and its value is the same. A value also matches when, rounded to the decimal places (or significant digits) of the expected value, it equals that value. An expected value written as a whole number must be met exactly. `compare_ledgers.py` exits with status 1 when any number differs, and `--out` writes the differences to a table.

Resources: the pipeline's ledger job requests 1 CPU and 8 GB (`pipeline/run_paper.py`) and takes under 30 s on the pipeline's runs. The `summarize_inputs.py` jobs request 1 CPU and 2 GB each (peak 1.3 GB) and take 20 s to 1 minute.
