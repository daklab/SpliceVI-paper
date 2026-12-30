"""The ATSEs of the planted-change test restricted to the junctions tuVI and TRVI see (Figure 1c, open markers), for one
dataset.

tuVI and TRVI read only the junctions of their 3,000 most variable genes, so most of the 2,000 ATSEs shifted in the
planted-change test are outside their input. This script picks the shifted ATSEs by the main test's rule (at least two
junctions, reads in at least min_cells cells, the most often observed first), restricted to ATSEs whose junctions are
all inside that input, and draws random subsets of them to repeat the test. Here the cells are always the TEST cells
and the dominant and second junction of each ATSE are always chosen by the TRAIN population PSI, for both datasets.
The main test took both from the training file for TMS and from the test file for AB (data/select_planted_atses.py).

Inputs: the TEST and TRAIN MuData, tuVI / TRVI's input folder (its TEST file names their junctions) and the planted
ATSEs of the main test. Outputs in out_dir:
    events_<DS>_TU.csv, events_<DS>_TU.n         the shifted ATSEs inside the input (up to 2,000) and their number
    events_<DS>_TU_eligible.csv                  every eligible ATSE inside the input, the most often observed first
    draws/events_<DS>_draw<k>.csv, .n            random subsets of the eligible ATSEs (in eligible order)
    review_tuvi_coverage_<DS>.tsv                how many of the main test's shifted ATSEs are inside the input
    review_tuvi_cells_<DS>.tsv                   cells, junctions and cell types of tuVI / TRVI's input files
The original run wrote the last two for both datasets in one file each (review_tuvi_coverage.tsv, review_tuvi_cells.tsv,
the same rows), and its cells table also listed the checkpoint files found, which these tables leave out.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/latents/fair_test_atses.py --dataset TMS --test_mdata <test .h5mu> --train_mdata <train .h5mu> \\
        --tuvi_inputs <tuVI / TRVI input folder> --planted_atses <planted ATSEs of the main test> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.arrays import atse_layout, read_h5mu_element, read_layer
from common.config import setting
from common.messages import log
from common.run_records import write_run_record

TAG = "FAIR TEST ATSES"
SETTINGS = setting("evaluation.latents.fair_test")
INPUT_FILE = "adata_TU_3000_{part}.h5ad"   # tuVI / TRVI's input files, one per part of the cells


def read_counts(mdata_path: str, layer: str):
    """One splicing layer of a MuData file in double precision."""
    import h5py
    with h5py.File(mdata_path, "r") as handle:
        return read_layer(handle, layer)


def eligible_atses(arguments, settings) -> pd.DataFrame:
    """Every ATSE eligible under the rule, with all its junctions inside tuVI / TRVI's input, the most often observed
    first: its dominant and second junction (by TRAIN population PSI) and the fraction of TEST cells observing it."""
    import anndata as ad

    # TRAIN population PSI of every junction
    var = read_h5mu_element(arguments.train_mdata, "mod/splicing/var")
    train_reads = read_counts(arguments.train_mdata, "cell_by_junction_matrix")
    train_atse_reads = read_counts(arguments.train_mdata, "cell_by_cluster_matrix")
    total = np.asarray(train_atse_reads.sum(0)).ravel()
    population_psi = np.divide(np.asarray(train_reads.sum(0)).ravel(), total, out=np.zeros(len(total)),
                               where=total > 0)
    del train_reads, train_atse_reads

    # The TEST ATSE totals (same junctions as TRAIN)
    test_var = read_h5mu_element(arguments.test_mdata, "mod/splicing/var")

    assert (test_var.index == var.index).all(), "TRAIN and TEST junctions differ"

    test_atse_reads = read_counts(arguments.test_mdata, "cell_by_cluster_matrix")

    # Per ATSE: TEST cells observing it, and whether all its junctions are in the model's input
    layout = atse_layout(var)
    order, bounds = layout["order"], layout["bounds"]
    observing = np.asarray((test_atse_reads[:, order[bounds[:-1]]] > 0).sum(0)).ravel()
    n_cells = test_atse_reads.shape[0]

    # Which junctions are in tuVI / TRVI's input, and which ATSEs have all of theirs inside
    model_input = ad.read_h5ad(os.path.join(arguments.tuvi_inputs, INPUT_FILE.format(part="test")), backed="r")
    inside = np.zeros(len(var), bool)
    inside[pd.Index(var.index.astype(str)).get_indexer(model_input.var_names.astype(str))] = True
    all_inside = np.array([inside[order[bounds[a]:bounds[a + 1]]].all() for a in range(len(bounds) - 1)])

    # Eligible: >= 2 junctions, observed in enough TEST cells, all junctions inside, most observed first
    eligible = np.flatnonzero((layout["n_junctions"] >= 2)
                              & (observing >= settings["min_cells"])
                              & all_inside)
    eligible = eligible[np.argsort(-(observing[eligible] / n_cells), kind="stable")]

    # The dominant and second junction of each, by TRAIN population PSI
    rows = []
    for atse in eligible:
        junctions = order[bounds[atse]:bounds[atse + 1]]
        by_psi = junctions[np.argsort(-population_psi[junctions], kind="stable")]
        rows.append(dict(atse=int(atse),
                         event_id=layout["ids"][atse],
                         dom_j=int(by_psi[0]),
                         sec_j=int(by_psi[1]),
                         obs_frac=float(observing[atse] / n_cells)))

    log(TAG, f"{arguments.dataset}: {len(rows):,} eligible ATSEs inside the model's input")
    return pd.DataFrame(rows)


def coverage(arguments) -> tuple:
    """How many of the main test's shifted ATSEs and junctions are inside tuVI / TRVI's input, and the cells,
    junctions and cell types of their input files."""
    import anndata as ad

    # The TEST file's junctions, and the positions of the model's input junctions among them
    var = read_h5mu_element(arguments.test_mdata, "mod/splicing/var")
    model_input = ad.read_h5ad(os.path.join(arguments.tuvi_inputs, INPUT_FILE.format(part="test")), backed="r")
    positions = pd.Index(var.index.astype(str)).get_indexer(model_input.var_names.astype(str))

    assert (positions >= 0).all(), "the model's input has junctions the TEST file does not"

    inside = set(positions.tolist())

    # The main test's shifted ATSEs whose dominant / second junction is inside the input
    shifted = pd.read_csv(arguments.planted_atses)
    dominant, second = shifted.dom_j.isin(inside), shifted.sec_j.isin(inside)

    # The ATSEs with at least one junction inside
    atse_ids = var["event_id"].astype(str)
    atses_inside = set(atse_ids.iloc[sorted(inside)])

    # One row of coverage counts (the original column names)
    row = dict(dataset=arguments.dataset,
               junctions_total=len(var),
               atses_total=atse_ids.nunique(),
               tu_junctions=len(inside),
               tu_atses=len(atses_inside),
               tu_genes=int(model_input.var["gene_name"].nunique()) if "gene_name" in model_input.var else np.nan,
               shifted_atses=len(shifted),
               shifted_both_junctions_in=int((dominant & second).sum()),
               shifted_dom_in=int(dominant.sum()),
               shifted_sec_in=int(second.sum()),
               shifted_any_in=int((dominant | second).sum()),
               shifted_atse_any_junction_in=int(shifted.event_id.astype(str).isin(atses_inside).sum()))

    # Cells, junctions and cell types of each input file
    cells = []
    for part in ("train", "val", "test"):
        data = ad.read_h5ad(os.path.join(arguments.tuvi_inputs, INPUT_FILE.format(part=part)), backed="r")
        column = next((c for c in ("broad_cell_type", "cell_type", "cell_ontology_class") if c in data.obs), None)
        cells.append(dict(dataset=arguments.dataset,
                          part=part,
                          cells=data.n_obs,
                          junctions=data.n_vars,
                          cell_type_column=column,
                          cell_types=data.obs[column].nunique() if column else np.nan))

    return pd.DataFrame([row]), pd.DataFrame(cells)


def write_draws(eligible_file: str, out_dir: str, dataset: str, settings):
    """Random draws of the eligible ATSEs, each kept in eligible order: draws/events_<DS>_draw<k>.csv and .n. The
    eligible table is read back from its file (pandas' default float parsing), as the original draws were made, so the
    observed fractions are written with the same digits."""
    eligible = pd.read_csv(eligible_file)

    assert eligible.atse.is_unique, eligible_file

    # Each draw: its own seed, a sample of the eligible ATSEs kept in eligible order
    draws = settings["draws"]
    for k in range(1, draws["n"] + 1):
        rng = np.random.default_rng(settings["draw_seeds"][dataset] + k)
        draw = eligible.iloc[np.sort(rng.choice(len(eligible), draws["size"], replace=False))]
        stem = os.path.join(out_dir, "draws", f"events_{dataset}_draw{k}")
        draw.to_csv(f"{stem}.csv", index=False)
        with open(f"{stem}.n", "w") as handle:
            handle.write(str(draws["size"]))


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=list(SETTINGS["draw_seeds"]))
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--train_mdata", required=True)
    parser.add_argument("--tuvi_inputs", required=True, help="tuVI / TRVI's input folder (adata_TU_3000_*.h5ad)")
    parser.add_argument("--planted_atses", required=True, help="the planted ATSEs of the main test")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def main():
    """Writes the ATSE sets and the coverage tables of one dataset."""
    arguments = parse_arguments()
    settings = SETTINGS
    os.makedirs(os.path.join(arguments.out_dir, "draws"), exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name=f"run_info_fair_test_atses_{arguments.dataset}.json",
                     settings=settings)
    prefix = os.path.join(arguments.out_dir, f"events_{arguments.dataset}_TU")

    # The eligible ATSEs, and the shifted set (the first n_shifted of them, or all if fewer)
    eligible = eligible_atses(arguments, settings)
    eligible.assign(set="eligible_tu").to_csv(f"{prefix}_eligible.csv", index=False)
    shifted = eligible.head(settings["n_shifted"]).assign(set="high_tu")
    shifted.to_csv(f"{prefix}.csv", index=False)
    with open(f"{prefix}.n", "w") as handle:
        handle.write(str(len(shifted)))

    write_draws(f"{prefix}_eligible.csv", arguments.out_dir, arguments.dataset, settings)

    # Coverage of the main test's shifted ATSEs
    covered, cells = coverage(arguments)
    covered.to_csv(os.path.join(arguments.out_dir, f"review_tuvi_coverage_{arguments.dataset}.tsv"), sep="\t",
                   index=False)
    cells.to_csv(os.path.join(arguments.out_dir, f"review_tuvi_cells_{arguments.dataset}.tsv"), sep="\t", index=False)
    log(TAG, f"{arguments.dataset}: {len(shifted)} shifted inside the input, of the main test's "
             f"{int(covered.shifted_atses.iloc[0])} {int(covered.shifted_both_junctions_in.iloc[0])} with both shifted "
             "junctions inside")


if __name__ == "__main__":
    main()
