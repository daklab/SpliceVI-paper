"""Reading parts of a .h5mu file (a table, a sparse layer) with h5py, without loading the whole MuData, and the
junctions of each ATSE (atse_layout)."""
import numpy as np
import scipy.sparse as sp


def read_h5mu_element(mdata_path: str, key: str):
    """One element of a .h5mu file, e.g. "obs" or "mod/splicing/var", as anndata reads it."""
    import anndata as ad
    import h5py
    with h5py.File(mdata_path, "r") as handle:
        return ad.io.read_elem(handle[key])


def read_csr_group(group, dtype=np.float64) -> sp.csr_matrix:
    """The CSR matrix stored in an h5py group with data / indices / indptr datasets and a "shape" attribute
    (dtype None keeps the stored type)."""
    return sp.csr_matrix((np.asarray(group["data"][:], dtype), group["indices"][:], group["indptr"][:]),
                         shape=tuple(group.attrs["shape"]))


def read_layer(h5file, layer: str, modality: str = "splicing", dtype=np.float64) -> sp.csr_matrix:
    """A layer of one modality of an open .h5mu file as a CSR matrix (layer "X" reads the modality's X)."""
    modality_group = h5file["mod"][modality]
    group = modality_group["X"] if layer == "X" else modality_group["layers"][layer]
    return read_csr_group(group, dtype)


def atse_layout(splicing_var) -> dict:
    """The ATSE codes and ids, the junctions of each ATSE in junction order, and each ATSE's number of junctions."""
    categories = splicing_var["event_id"].astype("category")
    codes = categories.cat.codes.values.astype(np.int64)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    return dict(ids=categories.cat.categories.values, order=order, bounds=bounds, n_junctions=np.diff(bounds))
