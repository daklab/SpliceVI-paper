"""The tables of the splicing coverage supplementary figure, panels b-e, from the outputs of
effective_counts_model.py, effective_counts_measured.py and observed_atses.py detect (all in --coverage_dir):
    panel_b.tsv, panel_b_hist.tsv   reads per observed (cell, ATSE): quartiles, and the cumulative distribution
    panel_c.tsv                     effective counts per (cell, ATSE) by read bin, model-implied (fitted phi) and
                                    measured (within-ATSE rho), and the medians over all observed (cell, ATSE)
    panel_d.tsv, panel_d_hist.tsv   effective counts per cell (sum over its observed ATSEs), both estimates
    panel_e.tsv                     detection by expression bin: per bin the median and quartiles across cells (cells
                                    with at least min_atses_per_bin ATSEs in the bin) and the pooled share

Usage:
    export PYTHONPATH=$PWD
    python evaluate/splicing_coverage/coverage_tables.py --coverage_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "COVERAGE TABLES"
SETTINGS = setting("evaluation.splicing_coverage.tables")
DATASETS = setting("evaluation.latents.datasets")          # file prefix -> dataset name in the tables
MODEL = "model-implied (fitted φ)"
MEASURED = "data-measured (§77 within-event ρ)"
ALL = "ALL observed (median)"


def quartiles(values) -> dict:
    """Median, quartiles, mean and number."""
    return dict(median=float(np.median(values)),
                q25=float(np.quantile(values, 0.25)),
                q75=float(np.quantile(values, 0.75)),
                mean=float(np.mean(values)),
                n=int(len(values)))


def read_inputs(coverage_dir: str, settings) -> dict:
    """Per dataset: reads, model-implied and measured M_eff per observed (cell, ATSE), the cell of each, and the
    measured table per read bin."""
    inputs = {}
    for prefix, dataset in DATASETS.items():
        # The model-implied M_eff per observed (cell, ATSE)
        model = np.load(os.path.join(coverage_dir, f"panel_b_{prefix}.npz"))
        reads = model["n"].astype(np.float64)

        # The measured M_eff of each pair's read bin (1 for a single read)
        measured_table = pd.read_csv(os.path.join(coverage_dir, f"{prefix}_TEST", "molecules_per_event.tsv"),
                                     sep="\t")
        measured = np.ones_like(reads)
        several = reads >= 2
        measured[several] = measured_table["M_eff_within_event"].values[np.digitize(reads[several],
                                                                                    settings["read_bin_edges"])]

        inputs[dataset] = dict(reads=reads,
                               model=model["meff"].astype(np.float64),
                               cell=model["cell"],
                               measured=measured,
                               measured_table=measured_table)
    return inputs


def panel_b(inputs) -> tuple:
    """Reads per observed (cell, ATSE)."""
    rows, histogram = [], []
    for dataset, data in inputs.items():
        reads = data["reads"]

        # Summary of the reads
        rows.append(dict(panel="b",
                         dataset=dataset,
                         share_n1=float((reads == 1).mean()),
                         share_n_le3=float((reads <= 3).mean()),
                         **quartiles(reads)))

        # Their distribution and cumulative share
        values, counts = np.unique(reads, return_counts=True)
        for value, count, fraction in zip(values, counts, np.cumsum(counts) / len(reads)):
            histogram.append(dict(dataset=dataset,
                                  reads=float(value),
                                  pairs=int(count),
                                  ecdf=float(fraction)))
    return pd.DataFrame(rows), pd.DataFrame(histogram)


def panel_c(inputs, settings) -> pd.DataFrame:
    """M_eff per (cell, ATSE) by read bin, both estimates, and the medians over all observed (cell, ATSE)."""
    rows = []
    for dataset, data in inputs.items():
        reads, model, measured = data["reads"], data["model"], data["measured"]

        # Model-implied M_eff by read bin
        for (low, high), label in zip(settings["panel_c_bins"], settings["panel_c_labels"]):
            selected = (reads >= low) & (reads <= high)
            rows.append(dict(panel="c",
                             dataset=dataset,
                             estimate=MODEL,
                             bin=label,
                             pairs=int(selected.sum()),
                             n_median=float(np.median(reads[selected])),
                             meff_median=float(np.median(model[selected])),
                             meff_q25=float(np.quantile(model[selected], 0.25)),
                             meff_q75=float(np.quantile(model[selected], 0.75))))

        # Measured M_eff: 1 for a single read, then the measured table's bins
        rows.append(dict(panel="c",
                         dataset=dataset,
                         estimate=MEASURED,
                         bin="1",
                         pairs=int((reads == 1).sum()),
                         n_median=1.0,
                         meff_median=1.0,
                         meff_q25=1.0,
                         meff_q75=1.0))
        for _, row in data["measured_table"].iterrows():
            rows.append(dict(panel="c",
                             dataset=dataset,
                             estimate=MEASURED,
                             bin=row["bin"],
                             pairs=int(row["n_pairs"]),
                             n_median=float(row["median_n"]),
                             meff_median=float(row["M_eff_within_event"]),
                             meff_q25=np.nan,
                             meff_q75=np.nan,
                             rho=float(row["rho_within_event_additive"])))

        # Both estimates over all observed (cell, ATSE)
        for estimate, values in ((MODEL, model), (MEASURED, measured)):
            rows.append(dict(panel="c",
                             dataset=dataset,
                             estimate=estimate,
                             bin=ALL,
                             pairs=len(reads),
                             n_median=float(np.median(reads)),
                             meff_median=float(np.median(values)),
                             meff_q25=float(np.quantile(values, 0.25)),
                             meff_q75=float(np.quantile(values, 0.75))))
    return pd.DataFrame(rows)


def panel_d(inputs, settings) -> tuple:
    """Effective counts per cell (sum of M_eff over its observed ATSEs), both estimates, with a log histogram."""
    rows, histogram = [], []
    low, high, n_bins = settings["panel_d_histogram"]
    edges = np.logspace(np.log10(low), np.log10(high), n_bins + 1)
    for dataset, data in inputs.items():
        cell = data["cell"]
        n_cells = int(cell.max()) + 1
        for estimate, values in ((MODEL, data["model"]), (MEASURED, data["measured"])):
            # Effective counts per cell, and a summary
            per_cell = np.bincount(cell, weights=values, minlength=n_cells)
            rows.append(dict(panel="d",
                             dataset=dataset,
                             estimate=estimate,
                             reads_per_cell_median=float(np.median(np.bincount(cell, weights=data["reads"],
                                                                               minlength=n_cells))),
                             **quartiles(per_cell)))

            # Their histogram on log-spaced bins
            counts, _ = np.histogram(np.maximum(per_cell, low), edges)
            fractions = counts / max(len(per_cell), 1)
            for bin_low, bin_high, fraction in zip(edges[:-1], edges[1:], fractions):
                histogram.append(dict(dataset=dataset,
                                      estimate=estimate,
                                      bin_lo=bin_low,
                                      bin_hi=bin_high,
                                      fraction=fraction))
    return pd.DataFrame(rows), pd.DataFrame(histogram)


def panel_e(coverage_dir: str, settings) -> pd.DataFrame:
    """Detection by expression bin: across cells with enough ATSEs in the bin, and pooled."""
    width = setting("evaluation.splicing_coverage.detection.bin_width")
    highest = setting("evaluation.splicing_coverage.detection.max_expression")
    rows = []
    for prefix, dataset in DATASETS.items():
        per_cell = pd.read_csv(os.path.join(coverage_dir, f"panel_e_{prefix}_percell.tsv.gz"), sep="\t")
        pooled = pd.read_csv(os.path.join(coverage_dir, f"panel_e_{prefix}_pooled.tsv"), sep="\t").set_index("bin_idx")
        per_cell = per_cell[per_cell.n_events >= settings["min_atses_per_bin"]]

        # Per bin: across cells with enough ATSEs, and pooled
        last = pooled.index.max()
        for index, cells in per_cell.groupby("bin_idx"):
            # Where the bin is drawn: half a bin left of 0 when not detected, half a bin right of the top for "above"
            x = -width / 2 if index == 0 else (highest + width / 2 if index == last else width * index - width / 2)
            rows.append(dict(panel="e",
                             dataset=dataset,
                             bin_idx=int(index),
                             bin=pooled.loc[index, "bin"],
                             x_plot=x,
                             cells=len(cells),
                             frac_median=float(cells.frac_observed.median()),
                             frac_q25=float(cells.frac_observed.quantile(0.25)),
                             frac_q75=float(cells.frac_observed.quantile(0.75)),
                             pooled_pairs=int(pooled.loc[index, "pairs"]),
                             pooled_frac=float(pooled.loc[index, "pooled_frac_observed"])))
    return pd.DataFrame(rows)


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--coverage_dir", required=True, help="the folder of the three scripts' outputs")
    return parser.parse_args()


def main():
    """Writes the tables of panels b-e."""
    arguments = parse_arguments()
    settings = dict(SETTINGS, read_bin_edges=setting("evaluation.splicing_coverage.measured.read_bin_edges"))
    folder = arguments.coverage_dir
    write_run_record(folder, vars(arguments), file_name="run_info_coverage_tables.json", settings=settings)
    inputs = read_inputs(folder, settings)

    # Panel b: reads per observed (cell, ATSE)
    table, histogram = panel_b(inputs)
    table.to_csv(os.path.join(folder, "panel_b.tsv"), sep="\t", index=False)
    histogram.to_csv(os.path.join(folder, "panel_b_hist.tsv"), sep="\t", index=False)

    # Panel c: M_eff by read bin. Panel d: effective counts per cell. Panel e: detection by expression.
    panel_c(inputs, settings).to_csv(os.path.join(folder, "panel_c.tsv"), sep="\t", index=False)
    table, histogram = panel_d(inputs, settings)
    table.to_csv(os.path.join(folder, "panel_d.tsv"), sep="\t", index=False)
    histogram.to_csv(os.path.join(folder, "panel_d_hist.tsv"), sep="\t", index=False)
    panel_e(folder, settings).to_csv(os.path.join(folder, "panel_e.tsv"), sep="\t", index=False)
    log(TAG, "done")


if __name__ == "__main__":
    main()
