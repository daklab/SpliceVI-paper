"""Summary tables of the known-switch scoring (numbers about Figure 2a and the switch classes supplementary figure),
built from the saved outputs of score_switches.py for the three AB replicates.

    event_coverage.tsv       per ATSE: observing cells, reads per observing cell, PSI spread across cell groups, and
                             the median number of scored groups and decoder r
    switch_extra.tsv         per positive-control ATSE: Spearman rho across groups (decoder and raw half A against
                             half B), and the median MAE and r, over the splits of all replicates
    class_mouse_values.tsv   per ATSE, animal and neuron class (excitatory, inhibitory): imputed (read-weighted decoder)
                             and observed (read-pooled) PSI, replicate 1
    class_tests.tsv          per ATSE: paired Wilcoxon signed-rank test across animals (inhibitory minus excitatory),
                             imputed and observed, with Holm-adjusted P values over all tests
    class_cells.tsv          per cell with enough reads on the ATSE: neuron group, imputed and observed PSI
    weighting_check.tsv      r across groups with the half-A decoder mean read-weighted (as Figure 2a), unweighted, or
                             over all cells of the group, per replicate, ATSE and split

Usage:
    export PYTHONPATH=$PWD
    python evaluate/known_switches/switch_summaries.py --switch_dir <score_switches.py output> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from common.config import add_setting_options, setting, settings_with_options
from common.messages import log
from common.run_records import write_run_record
from evaluate.known_switches.switches import OPTIONS, atse_table, donor_halves, qualifying_groups

TAG = "SWITCH SUMMARIES"
SETTINGS = setting("evaluation.known_switches")


def read_replicates(switch_dir: str, settings) -> dict:
    """The cells file of each replicate, and the group values and across-group tables of all replicates."""
    replicates = settings["replicates"]
    cells = {rep: np.load(f"{switch_dir}/s111_cells_rep{rep}.npz", allow_pickle=True) for rep in replicates}
    values = pd.concat([pd.read_csv(f"{switch_dir}/s111_subclass_values_rep{rep}.tsv", sep="\t") for rep in replicates])
    across = pd.concat([pd.read_csv(f"{switch_dir}/s111_subclass_rep{rep}.tsv", sep="\t") for rep in replicates])
    return dict(cells=cells, values=values, across=across)


def check_same_reads(data: dict, settings) -> None:
    """The observed reads must be the same in every replicate's cells file."""
    first_replicate, *other_replicates = settings["replicates"]
    first = data["cells"][first_replicate]
    for rep in other_replicates:
        other = data["cells"][rep]
        if not (np.array_equal(other["K"], first["K"]) and np.array_equal(other["N"], first["N"])):
            raise ValueError(f"replicate {rep}: observed reads differ from replicate {first_replicate}")


def psi_by_group(groups, junction, reads, observing, min_cells: int) -> tuple:
    """Read-pooled PSI per cell group, over the groups with at least min_cells observing cells, and those groups."""
    by_group = (pd.DataFrame({"sub": groups[observing], "k": junction[observing], "n": reads[observing]})
                .groupby("sub")
                .agg(cells=("n", "size"), k=("k", "sum"), n=("n", "sum")))
    by_group = by_group[by_group.cells >= min_cells]
    return by_group.k / by_group.n, by_group


def event_coverage(data: dict, settings) -> pd.DataFrame:
    """Read coverage and PSI spread across cell groups per ATSE (observed reads, the same in every replicate)."""
    check_same_reads(data, settings)
    first = data["cells"][settings["replicates"][0]]
    junction_reads, atse_reads, groups = first["K"], first["N"], first["sub"]
    decoder = data["across"][data["across"].method == "decoder"]
    min_cells = settings["coverage_min_cells"]

    rows = []
    for e, name in enumerate(first["events"]):
        reads, junction = atse_reads[:, e], junction_reads[:, e]
        observing = reads > 0

        # PSI per cell group with enough observing cells
        psi, by_group = psi_by_group(groups, junction, reads, observing, min_cells)

        # The scoring's values for this ATSE: spread of half-B PSI across scored groups, and the decoder's r
        atse_values = data["values"][data["values"].event == name]
        truth_sd = atse_values.groupby(["rep", "split"]).truth.std()
        atse_decoder = decoder[decoder.event == name]

        rows.append(dict(
            event=name,
            set=first["sets"][e],
            test_cells=len(reads),
            observing_cells=int(observing.sum()),
            observing_share=round(observing.mean(), 4),
            median_atse_reads_per_observing_cell=float(np.median(reads[observing])),
            mean_atse_reads_per_observing_cell=round(float(reads[observing].mean()), 2),
            pooled_psi_all_test=round(float(junction.sum() / reads.sum()), 4),
            groups_ge20_observing=len(by_group),
            psi_sd_across_groups_ge20=round(float(psi.std()), 4),
            psi_range_across_groups_ge20=round(float(psi.max() - psi.min()), 4),
            psi_iqr_across_groups_ge20=round(float(psi.quantile(0.75) - psi.quantile(0.25)), 4),
            scored_groups_median=float(atse_decoder.n_subclasses.median()),
            halfB_truth_sd_across_scored_groups_median=round(float(truth_sd.median()), 4),
            decoder_r_median=round(float(atse_decoder.r_across_subclasses.median()), 4)))
    return pd.DataFrame(rows)


def spearman_per_split(atse_values: pd.DataFrame, min_groups: int) -> dict:
    """Spearman rho across groups of the decoder ("dec") and raw half A ("raw") against half B, per split with at
    least min_groups groups."""
    rho = {"dec": [], "raw": []}
    for _, split in atse_values.groupby(["rep", "split"]):
        if len(split) < min_groups:
            continue
        for column in rho:
            rho[column].append(spearmanr(split[column], split.truth).statistic)
    return rho


def switch_extra(data: dict, settings) -> pd.DataFrame:
    """Spearman rho, MAE and r across groups per positive-control ATSE, medians over all splits and replicates."""
    values = data["values"][data["values"].set == "primary"]
    across = data["across"][data["across"].set == "primary"]

    rows = []
    for name, atse_values in values.groupby("event", sort=False):
        rho = spearman_per_split(atse_values, settings["min_groups"])

        # The scoring's MAE and r of the decoder and of raw half A
        decoder = across[(across.event == name) & (across.method == "decoder")]
        raw = across[(across.event == name) & (across.method == "raw half-A pseudobulk")]

        rows.append(dict(event=name,
                         rho_decoder=float(np.nanmedian(rho["dec"])),
                         rho_raw=float(np.nanmedian(rho["raw"])),
                         mae_decoder=float(decoder.mae_vs_halfB.median()),
                         mae_raw=float(raw.mae_vs_halfB.median()),
                         r_decoder=float(decoder.r_across_subclasses.median()),
                         r_raw=float(raw.r_across_subclasses.median())))
    return pd.DataFrame(rows)


def hippocampal_region(group: str, tests_settings):
    """The hippocampal region of a cell group (by prefix, or the exact name), or None."""
    for prefix in tests_settings["region_prefixes"]:
        if group.startswith(prefix):
            return prefix
    return group if group in tests_settings["region_exact"] else None


def neuron_classes(cells, tests_settings) -> tuple:
    """Per cell: neuron class (excitatory, inhibitory, other), hippocampal region (or None) and neuron group (the
    region, or excitatory cortex / inhibitory / other)."""
    groups = cells["sub"].astype(str)
    broad = pd.Series(cells["typ"]).str.split(" | ", regex=False).str[1].values

    # Neuron class from the broad cell type
    class_types = tests_settings["classes"]
    classes = np.where(np.isin(broad, class_types["excitatory"]), "excitatory",
                       np.where(np.isin(broad, class_types["inhibitory"]), "inhibitory", "other"))

    # Hippocampal region from the cell group, and the neuron group (region first, else class)
    regions = np.array([hippocampal_region(group, tests_settings) for group in groups], dtype=object)
    neuron_groups = np.where(regions != None, regions,   # noqa: E711 (element-wise comparison)
                             np.where(classes == "excitatory", "excitatory cortex",
                                      np.where(classes == "inhibitory", "inhibitory", "other")))
    return classes, regions, neuron_groups


def holm(p_values) -> np.ndarray:
    """Holm-adjusted P values."""
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(len(p_values))
    running = 0
    for i, j in enumerate(order):
        running = max(running, min(1, (len(p_values) - i) * p_values[j]))
        adjusted[j] = running
    return adjusted


def observing_table(mice, classes, regions, junction_reads, atse_reads, decoded) -> pd.DataFrame:
    """One row per cell with reads on the ATSE: animal, class, region, junction reads, ATSE reads and ATSE reads x
    decoded PSI."""
    observing = atse_reads > 0
    return pd.DataFrame({"mouse": mice[observing],
                         "cls": classes[observing],
                         "reg": regions[observing],
                         "k": junction_reads[observing],
                         "n": atse_reads[observing],
                         "dn": decoded[observing] * atse_reads[observing]})


def class_values_by_animal(table: pd.DataFrame, min_cells: int) -> pd.DataFrame:
    """Imputed (read-weighted decoder) and observed (read-pooled) PSI per animal and class, one row per animal with
    both classes having at least min_cells cells."""
    per_class = (table[table.cls != "other"]
                 .groupby(["mouse", "cls"])
                 .agg(cells=("n", "size"), k=("k", "sum"), n=("n", "sum"), dn=("dn", "sum"))
                 .reset_index())
    per_class["imputed"], per_class["observed"] = per_class.dn / per_class.n, per_class.k / per_class.n
    return (per_class[per_class.cells >= min_cells]
            .pivot(index="mouse", columns="cls", values=["imputed", "observed", "cells"])
            .dropna())


def class_test(name: str, wide: pd.DataFrame, table: pd.DataFrame, tests_settings, min_cells: int) -> dict:
    """The paired test across animals (inhibitory minus excitatory), imputed and observed separately, and the
    animals with enough cells in both regions of each hippocampal contrast (not tested)."""
    test = dict(event=name, contrast="inhibitory minus excitatory", n_mice=len(wide))

    # Wilcoxon signed-rank test of the per-animal differences
    for kind in ("imputed", "observed"):
        difference = wide[(kind, "inhibitory")] - wide[(kind, "excitatory")]
        test[f"{kind}_excitatory_median"] = float(wide[(kind, "excitatory")].median())
        test[f"{kind}_inhibitory_median"] = float(wide[(kind, "inhibitory")].median())
        test[f"{kind}_median_diff"] = float(difference.median())
        test[f"{kind}_mice_inh_higher"] = int((difference > 0).sum())
        test[f"{kind}_p"] = float(wilcoxon(difference).pvalue)

    # Animals with enough cells in both regions of each hippocampal contrast
    region_counts = table[table.reg.notna()].groupby(["mouse", "reg"]).size().unstack(fill_value=0)
    for region_a, region_b in tests_settings["region_contrasts"]:
        both = (region_counts.get(region_a, 0) >= min_cells) & (region_counts.get(region_b, 0) >= min_cells)
        test[f"n_mice_both_{region_a}_{region_b}"] = int(both.sum()) if len(region_counts) else 0
    return test


def class_tables(cells, settings) -> tuple:
    """Per-animal class values, the paired tests, and the per-cell table, from one replicate's cells file."""
    tests_settings = settings["class_tests"]
    min_cells, min_reads = tests_settings["min_cells"], settings["min_reads_per_cell"]
    atse_names = list(cells["events"])
    mice = cells["mouse"].astype(str)
    classes, regions, neuron_groups = neuron_classes(cells, tests_settings)

    mouse_values, tests, per_cell = [], [], []
    for name in tests_settings["atses"]:
        e = atse_names.index(name)
        junction_reads, atse_reads, decoded = cells["K"][:, e], cells["N"][:, e], cells["DEC"][:, e]
        table = observing_table(mice, classes, regions, junction_reads, atse_reads, decoded)

        # Imputed and observed PSI per animal and class
        wide = class_values_by_animal(table, min_cells)
        for mouse, row in wide.iterrows():
            for neuron_class in ("excitatory", "inhibitory"):
                mouse_values.append(dict(event=name,
                                         mouse=mouse,
                                         cls=neuron_class,
                                         cells=int(row[("cells", neuron_class)]),
                                         imputed=row[("imputed", neuron_class)],
                                         observed=row[("observed", neuron_class)]))

        # The paired test across animals
        tests.append(class_test(name, wide, table, tests_settings, min_cells))

        # Cells with enough reads on the ATSE
        enough = atse_reads >= min_reads
        per_cell.append(pd.DataFrame({"event": name,
                                      "cell": cells["cells"][enough],
                                      "mouse": mice[enough],
                                      "group": neuron_groups[enough],
                                      "reads": atse_reads[enough],
                                      "imputed": decoded[enough],
                                      "observed": junction_reads[enough] / atse_reads[enough]}))

    # Holm adjustment over all tests (imputed and observed together)
    tests = pd.DataFrame(tests)
    adjusted = holm(np.concatenate([tests.imputed_p.values, tests.observed_p.values]))
    tests["imputed_p_holm"], tests["observed_p_holm"] = adjusted[: len(tests)], adjusted[len(tests):]

    per_cell = pd.concat(per_cell)
    return pd.DataFrame(mouse_values), tests, per_cell[per_cell.group != "other"]


def group_means(e: int, groups, in_half_a, decoded, junction_reads, atse_reads, settings) -> pd.DataFrame:
    """Per qualifying cell group of one split: the half-A decoder mean read-weighted (as Figure 2a), unweighted and
    over all half-A cells of the group, and the half-B read-pooled PSI (truth)."""
    group_rows = []
    for group, half_a, half_b in qualifying_groups(groups, in_half_a, atse_reads[:, e] > 0,
                                                   settings["min_cells_per_half"]):
        all_half_a = (groups == group) & in_half_a
        weighted = (atse_reads[half_a, e] * decoded[half_a, e]).sum() / atse_reads[half_a, e].sum()
        group_rows.append(dict(
            group=group,
            weighted=weighted,
            unweighted=decoded[half_a, e].mean(),
            all_cells=decoded[all_half_a, e].mean(),
            truth=junction_reads[half_b, e].sum() / atse_reads[half_b, e].sum()))
    return pd.DataFrame(group_rows)


def r_by_method(group_values: pd.DataFrame, rep: int, name: str, split: int) -> list:
    """r across groups between each decoder mean and the truth."""
    rows = []
    for method in ("weighted", "unweighted", "all_cells"):
        x = group_values[method] - group_values[method].mean()
        y = group_values.truth - group_values.truth.mean()
        rows.append(dict(rep=rep,
                         event=name,
                         split=split,
                         method=method,
                         n_groups=len(group_values),
                         r=float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else np.nan))
    return rows


def weighting_check(data: dict, settings) -> tuple:
    """r across groups for three half-A decoder means, and the largest difference between the read-weighted mean and
    the scoring's own group values."""
    names = atse_table(settings).query("set == 'primary'").name.tolist()
    rows, differences = [], []
    for rep in settings["replicates"]:
        cells = data["cells"][rep]
        decoded, junction_reads, atse_reads = (cells[key].astype(float) for key in ("DEC", "K", "N"))
        groups, mice, atse_names = cells["sub"], cells["mouse"], list(cells["events"])
        reference = data["values"][data["values"].rep == rep]

        for name in names:
            e = atse_names.index(name)
            for split, half_a_animals in enumerate(donor_halves(mice, settings)):
                in_half_a = np.isin(mice, list(half_a_animals))
                group_values = group_means(e, groups, in_half_a, decoded, junction_reads, atse_reads, settings)

                # Check: the read-weighted mean is the scoring's own group value
                scored = reference[(reference.event == name) & (reference.split == split)].set_index("sub")
                differences.append(float(np.abs(group_values.set_index("group").weighted
                                                - scored.dec.reindex(group_values.group).values).max()))

                # r of each decoder mean, for splits with enough groups
                if len(group_values) < settings["min_groups"]:
                    continue
                rows += r_by_method(group_values, rep, name, split)
    return pd.DataFrame(rows), max(differences)


def parse_arguments():
    """Command-line options, with the settings' options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--switch_dir", required=True, help="output folder of score_switches.py (all replicates)")
    parser.add_argument("--out_dir", required=True)
    add_setting_options(parser, SETTINGS, OPTIONS, "evaluation.known_switches")
    return parser.parse_args()


def main():
    """Reads the three replicates' scoring outputs and writes the summary tables."""
    arguments = parse_arguments()
    settings = settings_with_options(SETTINGS, OPTIONS, arguments)
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments), file_name="run_info_switch_summaries.json", settings=settings)
    data = read_replicates(arguments.switch_dir, settings)

    # Coverage and the extra measures per ATSE
    coverage = event_coverage(data, settings)
    coverage.to_csv(f"{arguments.out_dir}/event_coverage.tsv", sep="\t", index=False)
    extra = switch_extra(data, settings)
    extra.to_csv(f"{arguments.out_dir}/switch_extra.tsv", sep="\t", index=False)
    log(TAG, "Spearman rho, MAE and r per switch:\n" + extra.to_string())

    # Neuron class tests (replicate 1)
    mouse_values, tests, per_cell = class_tables(data["cells"][settings["replicates"][0]], settings)
    tests.to_csv(f"{arguments.out_dir}/class_tests.tsv", sep="\t", index=False)
    mouse_values.to_csv(f"{arguments.out_dir}/class_mouse_values.tsv", sep="\t", index=False)
    per_cell.to_csv(f"{arguments.out_dir}/class_cells.tsv", sep="\t", index=False)
    log(TAG, "class tests:\n" + tests.T.to_string())

    # The weighting check
    weighting, largest_difference = weighting_check(data, settings)
    weighting.to_csv(f"{arguments.out_dir}/weighting_check.tsv", sep="\t", index=False)
    log(TAG, f"check: read-weighted means equal the scoring's group values, max |diff| {largest_difference:.2e}")
    medians = weighting.groupby(["event", "method"], sort=False).r.median().unstack()
    medians = medians[["weighted", "unweighted", "all_cells"]]
    log(TAG, "median r by group mean:\n" + medians.round(3).to_string())
    log(TAG, "done")


if __name__ == "__main__":
    main()
