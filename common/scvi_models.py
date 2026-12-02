"""The expression latent space of a saved scVI model (scvi-tools SCVI) on the expression modality of a MuData file."""
import numpy as np

from common.arrays import read_h5mu_element
from common.config import setting


def scvi_setup(atlas: str) -> dict:
    """The SCVI.setup_anndata arguments for an atlas's scVI models: evaluation.scvi_setup with the atlas's batch key
    (training.scvi.<atlas>.batch_key)."""
    return dict(setting("evaluation.scvi_setup"), batch_key=setting(f"training.scvi.{atlas}.batch_key"))


def scvi_expression_latent(scvi_dir: str, mdata_path: str, setup: dict, cells=None) -> np.ndarray:
    """The scVI model's latent posterior means of the given cells (None = all cells) of a MuData file.

    Only the expression modality is read. The cell table's columns and the library size are copied into it, and it is
    registered with SCVI.setup_anndata(**setup) before the model is loaded.
    """
    import mudata as mu
    import scvi

    # The expression modality, with the library size and the cell table's columns
    expression = mu.read_h5ad(mdata_path, "rna")
    obs = read_h5mu_element(mdata_path, "obs")
    expression.obs["X_library_size"] = np.asarray(expression.obsm["X_library_size"]).ravel()
    for column in obs.columns:
        if column not in expression.obs.columns:
            expression.obs[column] = obs[column].values

    # Register it, load the model on it and return the latent means
    scvi.model.SCVI.setup_anndata(expression, **setup)
    model = scvi.model.SCVI.load(scvi_dir, adata=expression)
    return np.asarray(model.get_latent_representation(adata=expression, indices=cells))
