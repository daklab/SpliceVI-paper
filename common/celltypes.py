"""Cell-type labels: "tissue | broad cell type", the EasySci cell types, groupings of cell-type pairs, and matching cell
types between the AB and EasySci atlases."""
import numpy as np
import pandas as pd


def tissue_cell_types(obs) -> np.ndarray:
    """"tissue | broad cell type" of each cell, the population label of the TMS and AB analyses."""
    return (obs["tissue"].astype(str) + " | " + obs["broad_cell_type"].astype(str)).values


# EasySci cell types, from the provider's Main_cluster_name annotation (Supplementary Methods): numbered subtypes of one
# class are merged into one cell type, and oligodendrocyte progenitor cells are merged into oligodendrocytes
EASYSCI_CELL_TYPES = {
    "Astrocytes": ["Astrocytes"],
    "Bergmann_glia": ["Bergmann_glia"],
    "Cerebellum_granule_neurons": ["Cerebellum_granule_neurons"],
    "Cerebellum_interneurons": ["Cerebellum_interneurons"],
    "Purkinje_neurons": ["Purkinje_neurons"],
    "Unipolar_brush_cells": ["Unipolar_brush_cells"],
    "Choroid_plexus_epithelial_cells": ["Choroid_plexus_epithelial_cells"],
    "Cortical_projection_neurons": ["Cortical_projection_neurons_1", "Cortical_projection_neurons_2",
                                    "Cortical_projection_neurons_3"],
    "Dentate_gyrus_neurons": ["Dentate_gyrus_neurons"],
    "Endothelial_cells": ["Endothelial_cells"],
    "Ependymal_cells": ["Ependymal_cells"],
    "Habenula_neurons": ["Habenula_neurons"],
    "Hindbrain_neurons": ["Hindbrain_neurons_1", "Hindbrain_neurons_2"],
    "Inferior_olivary_nucleus_neurons": ["Inferior_olivary_nucleus_neurons"],
    "Interbrain_and_midbrain_neurons": ["Interbrain_and_midbrain_neurons_1", "Interbrain_and_midbrain_neurons_2"],
    "Interneurons": ["Interneurons_1", "Interneurons_2"],
    "Microglia": ["Microglia"],
    "OB_neurons": ["OB_neurons_1", "OB_neurons_2", "OB_neurons_3"],
    "Oligodendrocytes": ["Oligodendrocyte_progenitor_cells", "Oligodendrocytes"],
    "Pituitary_cells": ["Pituitary_cells"],
    "Striatal_neurons": ["Striatal_neurons_1", "Striatal_neurons_2"],
    "Vascular_leptomeningeal_cells": ["Vascular_leptomeningeal_cells"],
}
_EASYSCI_ANNOTATION_TO_CELL_TYPE = {annotation: cell_type for cell_type, annotations in EASYSCI_CELL_TYPES.items()
                                    for annotation in annotations}


def easysci_cell_types(main_cluster_name) -> np.ndarray:
    """The EasySci cell type of each metacell from its Main_cluster_name ("Other" for annotations not in the table)."""
    names = pd.Series(np.asarray(main_cluster_name, dtype=str))
    return names.map(_EASYSCI_ANNOTATION_TO_CELL_TYPE).fillna("Other").values


def set_easysci_cell_types(mdata) -> None:
    """Make obs "broad_cell_type" (in the MuData and in every modality) from Main_cluster_name, when the file has that
    annotation for every cell (EasySci). Files without it (AB, the downsampled AB data, the joint file) keep
    their own "broad_cell_type"."""
    if "Main_cluster_name" not in mdata.obs or (mdata.obs["Main_cluster_name"].astype(str).str.strip() == "").any():
        return
    cell_types = easysci_cell_types(mdata.obs["Main_cluster_name"])
    mdata.obs["broad_cell_type"] = cell_types
    for modality in mdata.mod:
        mdata[modality].obs["broad_cell_type"] = cell_types


# AB neuron types. Every other type in the downsampled AB comparison is glia.
ALLEN_NEURON_TYPES = {"Excitatory_neurons", "Inhibitory_neurons", "DG_neurons", "CA_SUB_neurons"}


def neuron_glia_pair_group(pair: str, neuron_types=ALLEN_NEURON_TYPES) -> str:
    """"glia-glia", "neuron-glia" or "neuron-neuron" for a pair written "typeA__vs__typeB"."""
    type_a, type_b = pair.split("__vs__")
    n_neuron_types = int(type_a in neuron_types) + int(type_b in neuron_types)
    if n_neuron_types == 2:
        return "neuron-neuron"
    if n_neuron_types == 1:
        return "neuron-glia"
    return "glia-glia"


def size_and_allen_pair_group(type_a: str, type_b: str, small_types, types_in_allen) -> str:
    """Group of an EasySci cell-type pair by whether its types are small and whether they are in the AB atlas."""
    a_small, b_small = type_a in small_types, type_b in small_types
    if not (a_small or b_small):
        return "both large"

    # One small type: grouped by whether the AB atlas has it
    if a_small != b_small:
        small = type_a if a_small else type_b
        return "one small, in Allen" if small in types_in_allen else "one small, not in Allen"

    # Both small: grouped by how many of the two the AB atlas has
    a_in, b_in = type_a in types_in_allen, type_b in types_in_allen
    if a_in and b_in:
        return "both small, in Allen"
    if not (a_in or b_in):
        return "both small, not in Allen"
    return "both small, one in, one not"


# ----------------------------------------------------------------------------------------------------------------------
# Matching cell types between the AB and EasySci atlases
# ----------------------------------------------------------------------------------------------------------------------

# AB broad cell types and the shared label each maps to. HIPPOCAMPAL NEURON is split by the cell ontology class:
# dentate gyrus ("DG") or "hippocampal CA/SUB (AB only)", which EasySci has no match for.
ALLEN_BROAD_TO_SHARED = {"ASTROCYTE": "astrocyte", "EXCITATORY NEURON": "excitatory",
                         "INHIBITORY NEURON": "inhibitory", "OLIGODENDROCYTE": "oligodendrocyte",
                         "MICROGLIA": "microglia", "ENDOTHELIAL CELL": "endothelial", "VLMC": "VLMC",
                         "PERICYTE": "pericyte (AB only)"}

# Shared labels of the cell types both atlases have
SHARED_CELL_TYPES = ["excitatory", "inhibitory", "DG", "astrocyte", "oligodendrocyte", "microglia", "endothelial",
                     "VLMC"]

# EasySci cell types (EASYSCI_CELL_TYPES) with a matching AB type, and their shared labels
EASYSCI_TO_SHARED = {"Cortical_projection_neurons": "excitatory", "Interneurons": "inhibitory",
                     "Dentate_gyrus_neurons": "DG", "Astrocytes": "astrocyte", "Oligodendrocytes": "oligodendrocyte",
                     "Microglia": "microglia", "Endothelial_cells": "endothelial"}


def allen_shared_labels(obs) -> np.ndarray:
    """The shared label of each AB cell ("other (AB)" for broad types with no shared label)."""
    broad = obs["broad_cell_type"].astype(str)
    labels = broad.map(ALLEN_BROAD_TO_SHARED)

    # Hippocampal neurons split by their cell ontology class
    hippocampal = broad == "HIPPOCAMPAL NEURON"
    subclass = obs["cell_ontology_class"].astype(str).str.split("_", n=1).str[1]
    labels[hippocampal] = np.where(subclass[hippocampal] == "DG", "DG", "hippocampal CA/SUB (AB only)")
    return labels.fillna("other (AB)").values


def easysci_shared_labels(obs, mapping_path: str) -> np.ndarray:
    """The shared label of each EasySci metacell from its Main_cluster_name, through the table mapping EasySci cell
    types to AB ones (columns easysci_type, allen_type). Types without a match get "<type name> (ES only)"."""
    mapping = pd.read_csv(mapping_path)
    to_shared = dict(zip(mapping.easysci_type, mapping.allen_type))

    # Each metacell's shared label, or its own type name marked EasySci only
    labels = []
    for easysci_type in obs["Main_cluster_name"].astype(str):
        shared = to_shared.get(easysci_type)
        if isinstance(shared, str) and shared:
            labels.append(shared)
        else:
            base_name = easysci_type.rstrip("0123456789").rstrip("_").replace("_", " ")
            labels.append(f"{base_name} (ES only)")
    return np.array(labels, dtype=object)
