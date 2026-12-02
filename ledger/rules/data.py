"""Ledger numbers of the input data (data/ and the input folders of config/paths.yaml): the TMS and AB cells, junctions,
ATSEs and genes of the model-ready data and their train / test split, the cell counts of the preprocessing before it,
the EasySci liftover, nuclei and metacells, the pool divisor of the SpliceVI models, and the length of the Cacna1d exons
of the Figure 3 example.

The large files (model-ready AnnData and MuData, the EasySci build, the genome annotation, the saved models) are read
through the small tables ledger/summarize_inputs.py takes from them (config/ledger_inputs.yaml group summaries). The
numbers keep the names of the large files as their sources."""
from common.celltypes import easysci_cell_types
from common.config import setting
from ledger.ledger_rows import Number, count, model_records, percent, summary_rows

# The atlases: macro name -> (source name prefix, name in the descriptions, value of the model-ready obs "dataset")
ATLASES = {"TMS": ("tms", "TMS", "tabula_muris_senis"), "Allen": ("allen", "AB", "allen_brain")}

# The split files: macro part -> (file prefix, name in the descriptions)
SPLITS = {"Train": ("train_70_30", "training"), "Test": ("test_30_70", "test")}

# AB cells the junction input list of the preprocessing never named (per-cell folders the file listing missed). The
# number exists only outside this repository and its input folders: the rows of
# GenomeBiology_Submission2026/figures/supplemental/data_quality/allen_omitted_cells/omitted_cells_list.tsv in the
# Leaflet-analysis repository at tag splicevi-model-input-2026-11 (ledger/README.md). It is the ledger's only fixed
# number.
ALLEN_OMITTED_CELLS = 9400


def model_ready_counts(sources) -> dict:
    """The cells per atlas and the distinct ATSEs and genes of the model-ready splicing data (quantity -> value)."""
    table = sources.table("summaries.model_ready_counts")
    return dict(zip(table.quantity, table.value))


# ----------------------------------------------------------------------------------------------------------------------
# TMS and AB: the model-ready data, its split and the preprocessing before it
# ----------------------------------------------------------------------------------------------------------------------

def split_numbers(sources) -> list:
    """The training and test cells of each atlas, and all its cells (the sum)."""
    split = setting("data.split")
    how = (f"cells of the {100 * (1 - split['test_size']):.0f} / {100 * split['test_size']:.0f} split by cell "
           f"(seed {split['random_state']}, stratified by {' and '.join(split['stratify_columns'])})")
    atlas_cells = model_ready_counts(sources)

    found = []
    for macro_atlas, (prefix, atlas, dataset) in ATLASES.items():
        # Training and test cells
        cells = {}
        for macro_split, (file_prefix, split_name) in SPLITS.items():
            name = f"data.{prefix}_split"
            cells[macro_split] = summary_rows(sources, name, split=file_prefix)
            found.append(Number(f"Split{macro_split}{macro_atlas}", cells[macro_split], count(cells[macro_split]),
                                "cells", f"{atlas}: {split_name} {how}", name))

        # All cells, which are the atlas's cells of the model-ready data
        total = sum(cells.values())

        assert total == int(atlas_cells[f"cells_{dataset}"]), (atlas, total)

        found.append(Number(f"CatalogCells{macro_atlas}", total, count(total), "cells",
                            f"{atlas}: cells of the model-ready data (training and test cells)",
                            (f"data.{prefix}_split", "data.model_ready_splicing")))
    return found


def catalog_numbers(sources) -> list:
    """The cells, junctions, ATSEs and genes with an ATSE of the model-ready TMS and AB data."""
    # The junctions' distinct ATSEs and genes, and the size of the data
    counts = model_ready_counts(sources)
    atses, genes = int(counts["distinct_event_id"]), int(counts["distinct_gene_name"])
    cells = summary_rows(sources, "data.model_ready_splicing", "obs")
    junctions = summary_rows(sources, "data.model_ready_splicing", "var")
    where = "the model-ready splicing data of TMS and AB together"

    # The cells, junctions, ATSEs and genes
    return [
        Number("FlowCellsFinal", cells, count(cells), "cells",
               f"Cells of {where}, those with at least 500 detected junctions after the junction filter",
               "data.model_ready_splicing"),
        Number("CatalogJunctionsMouse", junctions, count(junctions), "junctions", f"Junctions of {where}",
               "data.model_ready_splicing"),
        Number("CatalogATSEsMouse", atses, count(atses), "ATSEs",
               f"ATSEs of {where} (distinct ATSE ids of the junctions)", "data.model_ready_splicing"),
        Number("CatalogGenesMouse", genes, count(genes), "genes",
               f"Genes with at least one ATSE in {where} (distinct gene names of the junctions)",
               "data.model_ready_splicing"),
    ]


def preprocessing_numbers(sources) -> list:
    """Cell and junction counts of the preprocessing that made the model-ready data (outside this repository), read
    from its outputs in the input folders, and the AB cells its input list never named."""
    # The cells at each step of the preprocessing, and the junctions it dropped
    readable = summary_rows(sources, "data.pooled_junction_matrix")
    after_qc = summary_rows(sources, "data.cells_after_qc")
    singletons = summary_rows(sources, "data.singleton_junctions", "rows")
    upstream = "the preprocessing that made the model-ready data (Leaflet-analysis, tag splicevi-model-input-2026-11)"

    # The counts, and the fixed number of AB cells the input list never named
    return [
        Number("FlowCellsReadable", readable, count(readable), "cells",
               f"Cells of the pooled junction matrix of {upstream}: the per-cell junction files that could be read",
               "data.pooled_junction_matrix"),
        Number("FlowCellsQC", after_qc, count(after_qc), "cells",
               f"Cells after matching to gene expression and cell QC in {upstream}", "data.cells_after_qc"),
        Number("FlowSingletonsRegroup", singletons, count(singletons), "junctions",
               f"Junctions left without a partner when the ATSEs were rebuilt after the 75-cell junction filter in "
               f"{upstream}, and dropped (rows of its singleton junction table)", "data.singleton_junctions"),
        Number("FlowAllenOmitted", ALLEN_OMITTED_CELLS, count(ALLEN_OMITTED_CELLS), "cells",
               f"AB cells never named in the junction input list of {upstream}: per-cell folders the file listing "
               "missed. A fixed number, the rows of GenomeBiology_Submission2026/figures/supplemental/data_quality/"
               "allen_omitted_cells/omitted_cells_list.tsv in that repository", ()),
    ]


def pool_divisor_numbers(sources) -> list:
    """The pool divisor of the partial splicing encoder of each atlas's SpliceVI models, read from replicate 1."""
    found, divisors = [], model_records(sources, "data")["pool_divisor"]
    for macro_atlas, (prefix, atlas, _) in ATLASES.items():
        name = f"data.{prefix}_model"
        divisor = float(divisors[prefix])

        assert divisor.is_integer(), divisor

        found.append(Number(f"PoolDivisor{macro_atlas}", int(divisor), count(divisor), "junctions",
                            f"{atlas}: pool divisor of the partial splicing encoder (z_encoder_splicing.pool_divisor), "
                            "the median number of observed junctions per training cell, set from the training file "
                            "when the model is made and read from the SpliceVI model of replicate 1", name))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# EasySci
# ----------------------------------------------------------------------------------------------------------------------

def liftover_numbers(sources) -> list:
    """The AB junctions lifted from mm10 to mm39 and the ATSEs that pass every alignment check, from the junction
    table of the EasySci build."""
    junctions = sources.table("summaries.easysci_junctions", keep_default_na=False,
                              dtype={"route": str, "mm39": str, "s129_atse_pass": bool, "event_id": str})
    route, lifted = junctions.route.values, junctions.mm39.values
    atse_passes = junctions.s129_atse_pass.groupby(junctions.event_id.values)

    # The junctions lifted with the chain, and the ATSEs passing every alignment check
    kept = int((route == "chain").sum())

    assert kept == int((lifted != "nan").sum()), "lifted junctions without an mm39 position"
    assert (atse_passes.nunique() == 1).all(), "an ATSE whose junctions differ in the alignment checks"

    passed, total = int(atse_passes.first().sum()), int(atse_passes.ngroups)
    source = "data.easysci_junction_counts"

    # Before and after the liftover and the alignment checks
    return [
        Number("EasySciLiftoverJunctionsTotal", len(route), count(len(route)), "junctions",
               "AB junctions (mm10) before the liftover to mm39 for EasySci", source),
        Number("EasySciLiftoverJunctionsKept", kept, count(kept), "junctions",
               "AB junctions lifted to mm39 with the UCSC mm10ToMm39 chain, both ends mapped uniquely to the same "
               "chromosome and strand with an unchanged intron length", source),
        Number("EasySciAlignedATSEsTotal", total, count(total), "ATSEs",
               "AB ATSEs before the alignment checks for EasySci", source),
        Number("EasySciAlignedATSEsKept", passed, count(passed), "ATSEs",
               "AB ATSEs passing every alignment check (all junctions lifted, splice motif, inside the GENCODE vM27 "
               "basic gene, shared splice sites preserved)", source),
    ]


def nuclei_numbers(sources) -> list:
    """The training and unseen nuclei of the EasySci metacells, in all and per metacell, and the unseen share."""
    per_metacell = sources.table("summaries.easysci_metacell_nuclei").set_index("metacell")
    unseen = per_metacell["unseen"]
    training = per_metacell["nuclei"] - unseen
    unseen_share = unseen / per_metacell["nuclei"]
    source = "data.easysci_membership"

    found = [
        Number("EasySciTrainingNucleiAll", int(training.sum()), count(training.sum()), "nuclei",
               "EasySci nuclei in the training part of their metacell", source),
        Number("EasySciUnseenNucleiAll", int(unseen.sum()), count(unseen.sum()), "nuclei",
               "EasySci nuclei kept aside as unseen nuclei of their metacell", source),
        Number("EasySciTrainingNucleiPerMetacellMedian", float(training.median()), count(training.median()),
               "nuclei", "EasySci training nuclei per metacell, median over the metacells", source),
        Number("EasySciUnseenNucleiPerMetacellMedian", float(unseen.median()), count(unseen.median()), "nuclei",
               "EasySci unseen nuclei per metacell, median over the metacells", source),
    ]

    # The unseen share of each metacell's nuclei
    for macro, statistic in (("Min", "min"), ("Max", "max"), ("Median", "median")):
        share = float(getattr(unseen_share, statistic)())
        found.append(Number(f"EasySciUnseenShare{macro}Pct", share, percent(share, sign=False), "share",
                            f"Unseen nuclei / all nuclei of each EasySci metacell, {statistic} over the metacells "
                            "(printed as a percentage)", source))
    return found


def metacell_numbers(sources) -> list:
    """The EasySci training metacells and their cell types, and the metacells the transfer model kept for
    validation."""
    # The training metacells, their cell types and the transfer model's fine-tuning record
    metacells = summary_rows(sources, "data.easysci_training_splicing")
    names = sources.table("summaries.easysci_training_cell_types", keep_default_na=False)
    cell_types = easysci_cell_types(names.Main_cluster_name)
    fine_tuning = model_records(sources, "data")["transfer_finetune_params"]

    assert "Other" not in set(cell_types), "metacells without an EasySci cell type"
    assert int(names.metacells.sum()) == metacells, (int(names.metacells.sum()), metacells)
    assert fine_tuning["n_query"] == metacells, (fine_tuning["n_query"], metacells)

    # The validation metacells, as SPLICEVI.finetune_decoders draws them
    validation = int(round(fine_tuning["validation_fraction"] * fine_tuning["n_query"]))

    # The metacells, cell types and validation metacells
    return [
        Number("MetacellsEasySciAllTypes", metacells, count(metacells), "metacells",
               "EasySci training metacells, all cell types", "data.easysci_training_splicing"),
        Number("EasySciCellTypesAll", len(set(cell_types)), count(len(set(cell_types))), "cell types",
               "EasySci cell types of the training metacells (Main_cluster_name subtypes merged, common/celltypes.py)",
               "data.easysci_training_splicing"),
        Number("TransferValidationMetacells", validation, count(validation), "metacells",
               f"EasySci metacells the transfer model kept for validation: round({fine_tuning['validation_fraction']}"
               f" x {fine_tuning['n_query']:,} training metacells), from the fine-tuning record of the model",
               ("data.transfer_model", "data.easysci_training_splicing")),
    ]


# ----------------------------------------------------------------------------------------------------------------------
# Cacna1d
# ----------------------------------------------------------------------------------------------------------------------

def cacna1d_exons(sources) -> dict:
    """The exons of Cacna1d in the genome annotation (summaries.cacna1d_exons): (start, end) -> the names of the
    transcripts that have it."""
    exons = {}
    for row in sources.table("summaries.cacna1d_exons").itertuples():
        exons.setdefault((int(row.start), int(row.end)), set()).add(row.transcript)
    return exons


def cacna1d_exon_length(sources) -> Number:
    """The length of Cacna1d's two mutually exclusive exons of the Figure 3 example (the same for both)."""
    locus = setting("evaluation.downsampled_allen.figure3_example.locus.exon_names")
    exons = cacna1d_exons(sources)
    lengths = {name: end - start + 1 for name, (start, end) in locus.items()}

    assert all(tuple(coordinates) in exons for coordinates in locus.values()), "an exon not in the annotation"
    assert len(set(lengths.values())) == 1, lengths

    # The one length both exons have, and where they are
    length = next(iter(set(lengths.values())))
    places = ", ".join(f"exon {name} chr14:{start}-{end} ({', '.join(sorted(exons[(start, end)]))})"
                       for name, (start, end) in locus.items())
    return Number("CacnaExonLength", length, count(length), "nt",
                  f"Cacna1d: length of each of the two mutually exclusive exons in GENCODE vM19, {places}",
                  "data.genome_annotation")


def numbers(sources) -> list:
    """The numbers of the input data."""
    return (split_numbers(sources)
            + catalog_numbers(sources)
            + preprocessing_numbers(sources)
            + pool_divisor_numbers(sources)
            + liftover_numbers(sources)
            + nuclei_numbers(sources)
            + metacell_numbers(sources)
            + [cacna1d_exon_length(sources)])
