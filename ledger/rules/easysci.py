"""Ledger numbers of the EasySci evaluation (evaluate/easysci/): DS junctions between EasySci cell types found on the
training nuclei and assessed for replication in the unseen nuclei, SpliceVI against LeafCutter and the count test, the
two transfer models, DS between related cell types, and the Slain1 example.

The numbers are computed in helper modules, one per group of tables: easysci_validation.py (the validation runs),
easysci_figure4.py (the Figure 4 tables), easysci_replicated.py (the replication tables), easysci_transfer.py (the
transfer models) and easysci_slain1.py (the Slain1 example). The DS junctions between related cell types are here."""
from ledger.ledger_rows import Number, count, decimal
from ledger.rules import easysci_figure4, easysci_replicated, easysci_slain1, easysci_transfer, easysci_validation
from ledger.rules.easysci_shared import ASSESSED, FDR, MIN_SUPPORT

NEURON = "neuron"   # the cell class of the neuron types (evaluation.easysci_related_types.cell_classes)


def related_type_numbers(sources) -> list:
    """The read-supported DS junctions of Figure 4 in pairs of two neuron types, and the share of all of them in pairs
    of a neuron type and a non-neuronal type."""
    where = (f"EasySci, read-supported DS junctions (at least {MIN_SUPPORT} metacells with ATSE reads in each cell "
             f"type) of the transfer model with fine-tuned decoders at an expected FDR of {FDR:g} (DM posterior "
             "sample)")

    # Pairs of two neuron types
    neurons = sources.table("easysci.neuron_neuron_ds")
    entered = int(neurons.entered_validation.sum())
    median = float(neurons.splicevi_delta_psi.abs().median())
    found = [
        Number("DSNeuronNeuronJunctions", len(neurons), count(len(neurons)), "junctions",
               f"{where}, pairs of two neuron types: their number", "easysci.neuron_neuron_ds"),
        Number("DSNeuronNeuronGenes", neurons.gene_name.nunique(), count(neurons.gene_name.nunique()), "genes",
               f"{where}, pairs of two neuron types: their genes", "easysci.neuron_neuron_ds"),
        Number("DSNeuronNeuronMedianAbsDpsi", median, decimal(median), "dPSI",
               f"{where}, pairs of two neuron types: the median absolute SpliceVI dPSI", "easysci.neuron_neuron_ds"),
        Number("DSNeuronNeuronEntered", entered, count(entered), "junctions",
               f"{where}, pairs of two neuron types: those {ASSESSED}", "easysci.neuron_neuron_ds"),
    ]

    # Pairs of a neuron type and a non-neuronal type, as a percentage of all pairs' DS junctions
    pairs = sources.table("easysci.related_per_pair")
    mixed = (pairs.class_1 == NEURON) != (pairs.class_2 == NEURON)
    percentage = 100 * pairs.ds_junctions[mixed].sum() / pairs.ds_junctions.sum()
    found.append(Number("DSNeuronNonNeuronPct", float(percentage), decimal(percentage, 1), "percent",
                        f"{where}: the percentage in pairs of a neuron type and a non-neuronal type (glia or "
                        f"endothelial cells), of all {int(pairs.ds_junctions.sum()):,}", "easysci.related_per_pair"))
    return found


def numbers(sources) -> list:
    """Every EasySci number."""
    return (easysci_validation.numbers(sources) + easysci_figure4.numbers(sources)
            + easysci_replicated.numbers(sources) + easysci_transfer.numbers(sources)
            + related_type_numbers(sources) + easysci_slain1.numbers(sources))
