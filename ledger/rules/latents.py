"""Ledger numbers of the latent space tests (evaluate/latents/): the presence-versus-content and planted-change tests of
Figure 1 over the replicates, the per-type kNN comparison of SpliceVI's joint latent space with scVI's, the planted
change on the ATSEs inside tuVI / TRVI's input (with its random draws), and the within-type agreement of SpliceVI's
splicing and expression latent spaces (its depth check and noise ceiling), for TMS and AB."""
from scipy.stats import binomtest

from common.config import setting
from ledger.ledger_rows import Number, count, decimal, one_row, p_value, with_interval, word

SETTINGS = setting("evaluation.latents")
MODELS = SETTINGS["models"]                       # embedding file stem -> model name in the tables
TABLE_NAMES = SETTINGS["datasets"]                # file prefix (TMS | AB) -> dataset name in the tables
SPLICEVI = MODELS[SETTINGS["fair_test"]["splicevi"]]
DELTA = SETTINGS["chance_delta"]                  # the planted shift the numbers quote

# File prefix -> the atlas name in the macros, as the original macros spell it (two styles are in use)
ATLAS_ALLEN = {"TMS": "TMS", "AB": "Allen"}
ATLAS_AB = {"TMS": "TMS", "AB": "AB"}

# The other models of the inset test and its draws (macro part, model name in the tables, what it is)
INSIDE_MODELS = [("Scquint", MODELS["scquint"], "scQuint"),
                 ("LeafletFA", SETTINGS["leafletfa_live_name"], "LeafletFA (live programs only)")]
DRAW_MODELS = [("SpliceVI", SPLICEVI, "SpliceVI"),
               ("Tuvi", MODELS["tuvi"], "tuVI"),
               ("Trvi", MODELS["trvi"], "TRVI")]


# ----------------------------------------------------------------------------------------------------------------------
# Figure 1: the replicates and the cells tuVI is run on
# ----------------------------------------------------------------------------------------------------------------------

def replicate_numbers(sources) -> list:
    """SpliceVI's kNN drop on the content-only input and its planted-change AUROC: mean and range over replicates."""
    knn = sources.table("latents.knn_replicates")
    planted = sources.table("latents.planted_replicates")
    found = []
    for prefix, name in ATLAS_ALLEN.items():
        replicates = len(setting(f"training.splicevi.{SETTINGS['dataset_atlas'][prefix]}.replicates"))
        where = f"{prefix} TEST cells, SpliceVI's splicing latent space, mean (range) over its replicates"

        # Drop in cell-type kNN accuracy from the real to the content-only input
        drops = knn[(knn.dataset == TABLE_NAMES[prefix])
                    & (knn.model == SPLICEVI)
                    & (knn.embedding == "splicing")
                    & (knn.cells == "all")].drop_contentonly

        assert len(drops) == replicates, len(drops)

        found.append(Number(f"KnnDropSpliceVI{name}", drops.mean(),
                            with_interval(drops.mean(), drops.min(), drops.max(), 2), "accuracy",
                            f"{where}: the drop in cell-type kNN accuracy from the real input to the content-only "
                            "input (junction usage redrawn around the population usage)",
                            "latents.knn_replicates"))

        # Planted-change AUROC at the quoted shift
        aurocs = planted[(planted.dataset == TABLE_NAMES[prefix])
                         & (planted.model == SPLICEVI)
                         & (planted.embedding == "splicing")
                         & (planted.cells == "all")
                         & (planted.delta == DELTA)].auroc

        assert len(aurocs) == replicates, len(aurocs)

        found.append(Number(f"PlantedAUROCSpliceVI{name}", aurocs.mean(),
                            with_interval(aurocs.mean(), aurocs.min(), aurocs.max(), 3), "AUROC",
                            f"{where}: the AUROC of the cells with a planted PSI shift of {DELTA} against the others",
                            "latents.planted_replicates"))
    return found


def same_cells_numbers(sources) -> list:
    """Cell-type kNN accuracy of tuVI and of scVI on the TMS TEST cells tuVI is run on."""
    knn = sources.table("latents.knn")
    found = []
    for part, model, embedding, what in (("TuVI", MODELS["tuvi"], "splicing", "tuVI's splicing latent space (one fit)"),
                                         ("ScVI", MODELS["scvi"], "expression", "scVI's latent space (replicate 1)")):
        row = one_row(knn, dataset=TABLE_NAMES["TMS"], model=model, embedding=embedding, cells="crec_cells")
        found.append(Number(f"KnnSameCells{part}TMS", float(row.knn_real), decimal(row.knn_real, 3), "accuracy",
                            f"Cell-type kNN accuracy of {what} on the {int(row.n):,} TMS TEST cells tuVI is run on",
                            "latents.knn"))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Per-type kNN: SpliceVI's joint latent space against scVI's
# ----------------------------------------------------------------------------------------------------------------------

def per_type_numbers(sources) -> list:
    """The cell types where SpliceVI's joint latent space is better, worse, in total, and the sign test."""
    per_type = SETTINGS["per_type"]
    found = []
    for prefix, name in ATLAS_ALLEN.items():
        summary = sources.table("latents.knn_per_type_summary", {"ds": prefix})
        row = one_row(summary, model=MODELS[per_type["models"][0]])
        replicates = word(len(per_type["replicates"]))
        where = (f"{prefix} TEST cell types with at least {per_type['min_cells']} cells, cell-type kNN accuracy of "
                 f"SpliceVI's joint latent space against scVI's (each the mean over {replicates} replicates)")
        better, worse, total = int(row.higher), int(row.lower), int(row.types)
        margin = per_type["tie_margin"]

        # The counts of types (TMS as numbers, AB as words for running text, and the totals)
        if prefix == "TMS":
            found.append(Number("KnnTypesBetter", better, count(better), "TMS types",
                                f"{where}: the types where SpliceVI is higher by more than {margin}",
                                "latents.knn_per_type_summary"))
            found.append(Number("KnnTypesWorse", worse, count(worse), "TMS types",
                                f"{where}: the types where SpliceVI is lower by more than {margin}",
                                "latents.knn_per_type_summary"))
        else:
            found.append(Number("KnnTypesBetterAllenWord", better, word(better), "AB types",
                                f"{where}: the types where SpliceVI is higher by more than {margin}, as a word",
                                "latents.knn_per_type_summary"))
            found.append(Number("KnnTypesWorseAllenWord", worse, word(worse), "AB types",
                                f"{where}: the types where SpliceVI is lower by more than {margin}, as a word",
                                "latents.knn_per_type_summary"))
        found.append(Number("KnnTypesTotal" + ("" if prefix == "TMS" else "Allen"), total, count(total),
                            f"{prefix} types", f"{where}: the number of types", "latents.knn_per_type_summary"))

        # Two-sided exact sign test, the types within the margin left out
        p = binomtest(better, better + worse, 0.5, alternative="two-sided").pvalue
        found.append(Number(f"KnnSignTestP{name}", p, p_value(p), "p",
                            f"{where}: two-sided exact sign test of {better} types higher against {worse} lower, the "
                            f"types within {margin} left out",
                            "latents.knn_per_type_summary"))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# The planted change on the ATSEs inside tuVI / TRVI's input (Figure 1c, open markers)
# ----------------------------------------------------------------------------------------------------------------------

def input_atse_numbers(sources) -> list:
    """How many ATSEs are inside tuVI / TRVI's input: of the main test's shifted ATSEs, eligible, and shifted."""
    fair_test = SETTINGS["fair_test"]
    found = []
    for prefix, name in ATLAS_AB.items():
        coverage = one_row(sources.table("latents.input_coverage", {"ds": prefix}), dataset=prefix)
        eligible = sources.table("latents.input_eligible", {"ds": prefix}, sep=",")
        shifted = sources.table("latents.input_shifted", {"ds": prefix}, sep=",")

        assert eligible.atse.is_unique and shifted.atse.isin(eligible.atse).all(), prefix

        found += [
            Number(f"TuviShiftedInInput{name}", int(coverage.shifted_both_junctions_in),
                   count(coverage.shifted_both_junctions_in), "ATSEs",
                   f"{prefix}: the shifted ATSEs of the main planted-change test ({int(coverage.shifted_atses):,}) "
                   "whose dominant and second junctions are both in tuVI / TRVI's input (the junctions of their 3,000 "
                   "most variable genes)",
                   "latents.input_coverage"),
            Number(f"InputEligible{name}", len(eligible), count(len(eligible)), "ATSEs",
                   f"{prefix}: the ATSEs with at least two junctions, reads in at least {fair_test['min_cells']:,} "
                   "TEST cells and all their junctions in tuVI / TRVI's input",
                   "latents.input_eligible"),
            Number(f"TuviInputShifted{name}", len(shifted), count(len(shifted)), "ATSEs",
                   f"{prefix}: the ATSEs shifted in the test inside tuVI / TRVI's input, the "
                   f"{fair_test['n_shifted']:,} most often observed eligible ATSEs (all of them if fewer)",
                   "latents.input_shifted"),
        ]
    return found


def input_auroc_numbers(sources) -> list:
    """The AUROC of scQuint and LeafletFA on the ATSEs inside tuVI / TRVI's input."""
    table = sources.table("latents.input_more")
    found = []
    for part, model, what in INSIDE_MODELS:
        for prefix, name in ATLAS_AB.items():
            row = one_row(table, dataset=TABLE_NAMES[prefix], model=model, delta=DELTA)
            found.append(Number(f"{part}InputAuroc{name}", float(row.auroc_tu_events),
                                decimal(row.auroc_tu_events, 2), "AUROC",
                                f"The {prefix} TEST cells that tuVI / TRVI embed, {what} splicing latent space with "
                                f"its fit frozen: the AUROC of the cells with a planted PSI shift of {DELTA} on the "
                                "ATSEs inside tuVI / TRVI's input against the others",
                                "latents.input_more"))
    return found


def draw_numbers(sources) -> list:
    """The random draws of eligible ATSEs: their number and size, SpliceVI against tuVI / TRVI, and each model's
    range."""
    table = sources.table("latents.draws_auroc")
    summary = sources.table("latents.draws_summary")
    n_draws, size = table.draw.nunique(), int(table.n_events.iloc[0])
    where = f"{n_draws} random draws of {size:,} eligible ATSEs per atlas, shifted by {DELTA}"
    over = f"{n_draws} random draws of {size:,} eligible ATSEs shifted by {DELTA}"

    # SpliceVI's AUROC interval against tuVI's and TRVI's in each atlas and draw
    mine = table[table.model == SPLICEVI].set_index(["dataset", "draw"])
    others = table[table.model != SPLICEVI]
    above = sum(int(mine.loc[(row.dataset, row.draw)].ci_lo > row.ci_hi) for row in others.itertuples())

    found = [
        Number("InputDrawsN", n_draws, word(n_draws), "draws",
               "Random draws of eligible ATSEs inside tuVI / TRVI's input, per atlas", "latents.draws_auroc"),
        Number("InputDrawsSize", size, count(size), "ATSEs",
               "ATSEs shifted per draw, drawn at random without replacement from the eligible ATSEs",
               "latents.draws_auroc"),
        Number("InputDrawsComparisons", len(others), count(len(others)), "comparisons",
               f"{where}: the comparisons of SpliceVI with tuVI or TRVI, per atlas and draw", "latents.draws_auroc"),
        Number("InputDrawsSpliceVICIAbove", above, count(above), "comparisons",
               f"{where}: the comparisons in which SpliceVI's 95% interval of the AUROC lies entirely above the other "
               "model's", "latents.draws_auroc"),
    ]

    # Each model's lowest and highest AUROC over the draws
    for part, model, what in DRAW_MODELS:
        for prefix, name in ATLAS_AB.items():
            row = one_row(summary, dataset=TABLE_NAMES[prefix], model=model)
            for statistic, label in (("min", "Min"), ("max", "Max")):
                found.append(Number(f"{part}DrawsAuroc{label}{name}", float(row[statistic]),
                                    decimal(row[statistic], 2), "AUROC",
                                    f"The {prefix} TEST cells that tuVI / TRVI embed, {what} splicing latent space: "
                                    f"the {'lowest' if statistic == 'min' else 'highest'} AUROC over the {over}",
                                    "latents.draws_summary"))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Within-type agreement of the splicing and expression latent spaces
# ----------------------------------------------------------------------------------------------------------------------

def depth_numbers(sources) -> list:
    """The within-type neighbor overlap of SpliceVI's splicing and expression latent spaces, before and after depth is
    regressed out, the cell types it covers, and its chance level."""
    depth = SETTINGS["depth"]
    neighbors, subsample = depth["neighbors"], depth["subsample"]
    overlap_measure = f"fraction of {neighbors} neighbors"
    found = []
    for prefix, name in ATLAS_ALLEN.items():
        overall = sources.table("latents.depth_overall", {"ds": prefix})
        types = len(sources.table("latents.depth_per_type", {"ds": prefix}))
        means = overall[overall.scope == "cell-weighted mean over types"].set_index("metric").value
        where = (f"{prefix} TEST cells, SpliceVI replicate 1: the share of each cell's {neighbors} nearest neighbors "
                 f"in the splicing latent space that are also among its {neighbors} nearest in the expression latent "
                 f"space, within cell type ({depth['reps']} random subsamples of {subsample} cells per type, "
                 f"cell-weighted mean over the {types} types with at least {depth['min_type_cells']} TEST cells)")

        found += [
            Number(f"LatentOverlap{name}", float(means.ov_raw), decimal(means.ov_raw, 3), overlap_measure, where,
                   "latents.depth_overall"),
            Number(f"LatentOverlapDepth{name}", float(means.ov_resid), decimal(means.ov_resid, 3), overlap_measure,
                   f"{where}, after log library size and log detected junctions are regressed out of each latent "
                   "space within each subsample", "latents.depth_overall"),
            Number(f"LatentTypes{name}", types, count(types), "cell types",
                   f"{prefix}: the cell types with at least {depth['min_type_cells']} TEST cells in the neighbor "
                   "overlap analysis", "latents.depth_per_type"),
        ]

    # The chance level: two independent random sets of neighbors among the other cells of a subsample
    null = neighbors / (subsample - 1)
    table_null = float(sources.table("latents.depth_overall", {"ds": "AB"}).set_index("metric").value["null_raw"])

    assert abs(table_null - null) < 1e-5, (table_null, null)

    found.append(Number("LatentOverlapNull", null, decimal(null, 3), overlap_measure,
                        f"The expected overlap of two independent random sets of {neighbors} neighbors among the "
                        f"{subsample - 1} other cells of a {subsample}-cell subsample ({neighbors} / {subsample - 1})",
                        "latents.depth_overall"))
    return found


def noise_ceiling_numbers(sources) -> list:
    """The noise ceiling of the neighbor overlap: the splicing latent spaces of two random halves of each cell's
    reads."""
    found = []
    for prefix, name in ATLAS_AB.items():
        row = sources.table("latents.noise_ceiling_overall", {"ds": prefix}).iloc[0]
        found.append(Number(f"NoiseCeiling{name}", float(row.half_vs_half), decimal(row.half_vs_half, 2), "overlap",
                            f"{prefix} TEST cells ({int(row.cells):,} cells in {int(row.types)} cell types), SpliceVI "
                            "replicate 1, each cell's junction reads split at random into two halves: the within-type "
                            "neighbor overlap of the splicing latent spaces of the two halves, computed as for the "
                            "latent overlap", "latents.noise_ceiling_overall"))
    return found


def numbers(sources) -> list:
    """The latent space numbers of both atlases."""
    return (replicate_numbers(sources)
            + same_cells_numbers(sources)
            + per_type_numbers(sources)
            + input_atse_numbers(sources)
            + input_auroc_numbers(sources)
            + draw_numbers(sources)
            + depth_numbers(sources)
            + noise_ceiling_numbers(sources))
