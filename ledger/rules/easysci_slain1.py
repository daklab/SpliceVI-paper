"""Ledger numbers of the Slain1 example (evaluate/easysci/example_gene_candidates.py, slain1_figure.py,
slain1_imputed.py): its cassette exon, the EasySci pairs where its skipping junction is DS, its imputed expression,
and its reads and raw PSI in AB cell groups."""
import pandas as pd

from common.config import setting
from ledger.ledger_rows import Number, count, decimal, one_row, rounded_count
from ledger.rules.easysci_shared import FDR, MIN_SUPPORT

SLAIN1 = setting("evaluation.easysci_slain1")
GENE, JUNCTIONS = SLAIN1["gene"], SLAIN1["junctions"]

# The AB groups of the supplementary figure (macro part -> group name of the settings and of the tables)
GROUPS = {"MatureOligo": "mature oligodendrocytes (clusters 371-375)", "OPC": "OPCs (clusters 365-366)",
          "Astro": "astrocytes", "ExcAllCells": "excitatory neurons", "Inh": "inhibitory neurons"}

# The groups whose raw PSI and reads the original ledger took from the first version of the group table, which holds
# the same values for them as the second (macro part -> source name)
FIRST_TABLE = {"OPC": "easysci.slain1_allen_groups_first", "ExcAllCells": "easysci.slain1_allen_groups_first"}


def group_text(name: str) -> str:
    """How a description names an AB group: its cells by broad cell type or by cluster numbers, all cells."""
    rule = SLAIN1["allen_groups"][name]
    if "broad" in rule:
        cells = f"broad cell type {rule['broad']}"
    else:
        first, last = rule["cluster_numbers"]
        cells = f"clusters {first}-{last}{rule['cluster_suffix']}"
    return f"AB, all cells (training and test), {name.split(' (')[0]} ({cells})"


# ----------------------------------------------------------------------------------------------------------------------
# The exon, the DS pairs and the expression in EasySci
# ----------------------------------------------------------------------------------------------------------------------

def exon_numbers(sources) -> list:
    """The length of the cassette exon the skipping junction skips, in nucleotides and amino acids."""
    annotation = sources.table("easysci.slain1_junction_annotation")
    row = one_row(annotation, gene=GENE, junction_id=JUNCTIONS["skipping"])
    first, last = (int(position) for position in row.exon.split("-"))
    length = last - first + 1

    assert length % 3 == 0, "the exon does not keep the frame"

    # Its length in nucleotides and in amino acids
    where = f"{GENE} cassette exon skipped by the junction {JUNCTIONS['skipping']} (GENCODE vM19 exon)"
    return [
        Number("SlainExonNt", length, count(length), "nt", f"{where}: its length (end - start + 1)",
               "easysci.slain1_junction_annotation"),
        Number("SlainExonAA", length // 3, count(length // 3), "aa",
               f"{where}: its length in amino acids (a multiple of 3 nucleotides, so the frame is kept)",
               "easysci.slain1_junction_annotation"),
    ]


def easysci_numbers(sources) -> list:
    """The pairs where the skipping junction is DS, and the imputed expression in oligodendrocytes against neurons."""
    de_table = sources.table("easysci.slain1_de")
    pairs = int(de_table.ds_called.sum())

    # The neuron types of the pairs that pass the candidate rule, and their imputed expression against the glial type
    passing = sources.table("easysci.slain1_trace")
    types = pd.Series(passing.pair.unique()).str.split("__vs__", expand=True)
    glia = set(types[0]) & set(types[1])

    assert len(glia) == 1, glia

    glia = glia.pop()
    neurons = sorted((set(types[0]) | set(types[1])) - {glia})
    summary = sources.table("easysci.slain1_imputed_summary")
    summary = summary[summary.dataset.str.startswith("EasySci")].set_index("group")["median"]
    fold = summary[glia] / summary[neurons].median()

    # The DS pairs and the fold of the imputed expression
    return [
        Number("SlainDSPairs", pairs, count(pairs), "pairs",
               f"EasySci pairs of a neuron type with oligodendrocytes or astrocytes where the {GENE} skipping junction "
               f"is a read-supported DS junction (expected FDR {FDR:g}, at least {MIN_SUPPORT} metacells with ATSE "
               "reads in each cell type, DM posterior sample)", "easysci.slain1_de"),
        Number("SlainExprOligoOverNeuronFold", float(fold), rounded_count(fold), "fold",
               f"{GENE} expression imputed by the transfer model with fine-tuned decoders on the EasySci training "
               f"metacells: the median in {glia.lower()} over the median of the {len(neurons)} neuron types' medians "
               "(the neuron types of the pairs that pass the candidate rule)",
               ("easysci.slain1_imputed_summary", "easysci.slain1_trace")),
    ]


# ----------------------------------------------------------------------------------------------------------------------
# AB cell groups
# ----------------------------------------------------------------------------------------------------------------------

def group_numbers(sources) -> list:
    """Each AB group's skipping-junction raw PSI, its ATSE reads and the mice with reads, over all cells."""
    tables = {name: sources.table(name).set_index("group")
              for name in ("easysci.slain1_allen_groups", "easysci.slain1_allen_groups_first")}
    found = []
    for part, wanted in (("OPC", ("Psi", "Reads")), ("ExcAllCells", ("Psi", "Reads")),
                         ("Astro", ("Psi", "Reads", "Mice")), ("Inh", ("Psi", "Reads"))):
        name = FIRST_TABLE.get(part, "easysci.slain1_allen_groups")
        row, where = tables[name].loc[GROUPS[part]], group_text(GROUPS[part])
        values = {"Psi": (float(row.raw_skip_psi), decimal(row.raw_skip_psi), "PSI",
                          f"{where}: the raw PSI of the {GENE} skipping junction (its reads over the ATSE's reads, "
                          f"{int(row.skip_reads):,} / {int(row.event_reads):,})"),
                  "Reads": (int(row.event_reads), count(row.event_reads), "reads",
                            f"{where}: the {GENE} ATSE reads"),
                  "Mice": (int(row.mice_with_reads), count(row.mice_with_reads), "mice",
                           f"{where}: the mice with at least one {GENE} ATSE read")}
        for kind in wanted:
            value, display, measure, description = values[kind]
            found.append(Number(f"SlainAllen{part}{kind}", value, display, measure, description, name))
    return found


def inclusion_numbers(sources) -> list:
    """Each AB group's reads of the two inclusion junctions, together and (neurons) one by one."""
    table = sources.table("easysci.slain1_junction_psi")
    table = table[table.dataset == "Allen, all cells"].set_index("group")
    upstream, downstream = JUNCTIONS["inclusion_upstream"], JUNCTIONS["inclusion_downstream"]
    found = []
    for part in ("ExcAllCells", "Inh", "MatureOligo", "OPC", "Astro"):
        row, where = table.loc[GROUPS[part]], group_text(GROUPS[part])
        macro = part.replace("AllCells", "")
        up, down = int(row.inclusion_upstream_reads), int(row.inclusion_downstream_reads)

        # The two inclusion junctions together
        found.append(Number(f"SlainAllen{macro}InclReads", up + down, count(up + down), "reads",
                            f"{where}: the reads of the two {GENE} inclusion junctions ({upstream} and {downstream}), "
                            f"of {int(row.event_reads):,} ATSE reads", "easysci.slain1_junction_psi"))

        # The neurons: each inclusion junction
        if part in ("ExcAllCells", "Inh"):
            found += [
                Number(f"SlainAllen{macro}InclUpReads", up, count(up), "reads",
                       f"{where}: the reads of the upstream inclusion junction {upstream}",
                       "easysci.slain1_junction_psi"),
                Number(f"SlainAllen{macro}InclDownReads", down, count(down), "reads",
                       f"{where}: the reads of the downstream inclusion junction {downstream}",
                       "easysci.slain1_junction_psi"),
            ]
    return found


def cortical_counterpart_numbers(sources) -> list:
    """The skipping junction in AB's counterpart of the cortical projection neurons (training cells), read from the
    per-counterpart table so it does not depend on which of Slain1's pairs ranked first."""
    cell_type = SLAIN1["counterpart"]
    row = one_row(sources.table("easysci.slain1_allen_counterparts"), gene=GENE, junction_id=JUNCTIONS["skipping"],
                  cell_type=cell_type)
    rule = setting("evaluation.easysci_example_candidates.atlas.counterparts")[cell_type]
    where = (f"AB training cells of the counterpart of the {cell_type.replace('_', ' ').lower()} (clusters whose "
             f"majority broad cell type is {' or '.join(rule['broad'])}, {', '.join(rule.get('exclude', []))} "
             f"excluded, {int(row.cells):,} cells)")

    # The raw PSI and the ATSE reads
    return [
        Number("SlainAllenExcPsi", float(row.raw_psi), decimal(row.raw_psi), "PSI",
               f"{where}: the raw PSI of the {GENE} skipping junction (its reads over the ATSE's reads, "
               f"{int(row.junction_reads):,} / {int(row.event_reads):,})", "easysci.slain1_allen_counterparts"),
        Number("SlainAllenExcReads", int(row.event_reads), count(row.event_reads), "reads",
               f"{where}: the {GENE} ATSE reads", "easysci.slain1_allen_counterparts"),
    ]


def mature_oligodendrocyte_cells(sources) -> pd.DataFrame:
    """Every AB cell of the mature oligodendrocyte group: cluster, mouse, skipping-junction and ATSE reads, as
    ledger/summarize_inputs.py took them from the AB MuData with every cell (summaries.slain1_mature_oligodendrocytes,
    from easysci.allen_mdata)."""
    return sources.table("summaries.slain1_mature_oligodendrocytes", keep_default_na=False,
                         dtype={"cluster": str, "mouse": str})


def mature_oligodendrocyte_numbers(sources) -> list:
    """The mature oligodendrocytes, from the AB MuData: their ATSE reads, raw PSI, and the mice with reads in their
    largest cluster."""
    cells = mature_oligodendrocyte_cells(sources)

    # The mice with reads in the group's largest cluster, and the group's raw PSI
    largest = cells.cluster.value_counts().index[0]
    in_largest = cells[cells.cluster == largest]
    mice = int(in_largest.mouse[in_largest.atse > 0].nunique())
    psi = cells.skip.sum() / cells.atse.sum()

    # The reads, the PSI and the mice
    where = group_text(GROUPS["MatureOligo"])
    return [
        Number("SlainAllenMatureOligoReads", int(cells.atse.sum()), count(cells.atse.sum()), "reads",
               f"{where}: the {GENE} ATSE reads ({len(cells)} cells, {int((cells.atse > 0).sum())} with reads)",
               "easysci.allen_mdata"),
        Number("SlainAllenMatureOligoPsi", float(psi), decimal(psi), "PSI",
               f"{where}: the raw PSI of the {GENE} skipping junction (its reads over the ATSE's reads, "
               f"{int(cells.skip.sum()):,} / {int(cells.atse.sum()):,})", "easysci.allen_mdata"),
        Number("SlainAllenMatureOligoMice", mice, count(mice), "mice",
               f"{where}: the mice with at least one {GENE} ATSE read in the group's largest cluster ({largest}, "
               f"{len(in_largest)} cells)", "easysci.allen_mdata"),
    ]


def numbers(sources) -> list:
    """Every number of the Slain1 example."""
    return (exon_numbers(sources) + easysci_numbers(sources) + group_numbers(sources) + inclusion_numbers(sources)
            + cortical_counterpart_numbers(sources) + mature_oligodendrocyte_numbers(sources))
