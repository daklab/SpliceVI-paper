"""Reading a MuData for a saved SpliceVI model, loading the model on it, decoding with parts of the splicing input
hidden from the encoder, and fixing every cell's depth inputs to the decoders to their mean.

The registration settings are evaluation.splicevi_setup of config/settings.yaml, and where the model is put
(accelerator, device) is evaluation.splicevi_load. SPLICEVI.load registers the data again with the model's own saved
setup.
"""
import numpy as np

from common.messages import log


def read_model_mudata(path: str):
    """The MuData at path, with the cell table's columns and the library size copied into the expression modality."""
    import mudata as mu
    mdata = mu.read_h5mu(path)
    mdata.obs["_indices"] = np.arange(mdata.n_obs)

    # Copy the library size and the cell table's columns into the expression modality
    if "X_library_size" in mdata["rna"].obsm_keys():
        mdata["rna"].obs["X_library_size"] = mdata["rna"].obsm["X_library_size"]
    for column in mdata.obs.columns:
        if column not in mdata["rna"].obs.columns:
            mdata["rna"].obs[column] = mdata.obs[column].values
    return mdata


def load_splicevi(model_dir: str, mdata, setup: dict, load: dict):
    """The saved SpliceVI model in model_dir on mdata, in evaluation mode. setup is passed to SPLICEVI.setup_mudata
    and load (accelerator, device) to SPLICEVI.load."""
    from splicevi import SPLICEVI
    SPLICEVI.setup_mudata(mdata, **setup)
    model = SPLICEVI.load(model_dir, adata=mdata, accelerator=load["accelerator"], device=load["device"])
    model.module.eval()
    return model


def register_mudata(model, mdata, setup: dict):
    """A second MuData (e.g. the TRAIN cells) registered for a model already loaded on another one."""
    from splicevi import SPLICEVI
    SPLICEVI.setup_mudata(mdata, **setup)
    return model._validate_anndata(mdata)


def batch_tensors(model, mdata, cells) -> dict:
    """The model's input tensors of the given cells (one batch, in that order), on the model's device."""
    import torch
    loader = model._make_data_loader(adata=mdata, indices=cells, batch_size=len(cells), shuffle=False)
    return {key: (value.to(model.module.device) if torch.is_tensor(value) else value)
            for key, value in next(iter(loader)).items()}


def atse_codes(splicing_var) -> np.ndarray:
    """The ATSE of each junction as an integer code (ATSE ids in sorted order)."""
    return splicing_var["event_id"].astype("category").cat.codes.values.astype(np.int64)


def decode_with_junctions_hidden(module, tensors: dict, keep) -> np.ndarray:
    """Decoded PSI of one batch (cells x junctions, single precision) at the latent mean, with the junctions where keep
    is 0 removed from the encoder input (observed mask and junction usage set to 0). tensors is not changed."""
    import torch
    masked = dict(tensors)
    masked["psi_observed_mask"] = tensors["psi_observed_mask"] * keep
    masked["junc_ratio"] = tensors["junc_ratio"] * keep
    with torch.no_grad():
        inference = module.inference(**module._get_inference_input(masked))
        return module.generative(**module._get_generative_input(masked, inference), use_z_mean=True)["p"].cpu().numpy()


def junction_folds(splicing_var, n_folds: int, seed: int) -> np.ndarray:
    """The fold of each junction: ATSEs are assigned to n_folds folds at random, and a junction takes its ATSE's
    fold."""
    codes = atse_codes(splicing_var)
    return np.random.default_rng(seed).integers(0, n_folds, codes.max() + 1)[codes]


def decode_with_folds_hidden(model, mdata, columns, fold_of_junction, batch_size: int, tag: str,
                             cells=None) -> np.ndarray:
    """Decoded PSI of the junctions in columns for the given cells (default all), each decoded with every junction of
    its fold removed from the encoder input (observed mask and junction usage set to 0). The decoder is read at the
    latent mean. Rows follow cells, in batches of batch_size consecutive cells."""
    import torch
    module = model.module
    cells = np.arange(mdata.n_obs) if cells is None else np.asarray(cells)
    folds = fold_of_junction[columns]
    decoded = np.zeros((len(cells), len(columns)))

    for fold in np.unique(folds):
        keep = torch.as_tensor((fold_of_junction != fold).astype(np.float32), device=module.device)
        fold_columns = np.flatnonzero(folds == fold)
        for start in range(0, len(cells), batch_size):
            rows = np.arange(start, min(start + batch_size, len(cells)))
            psi = decode_with_junctions_hidden(module, batch_tensors(model, mdata, cells[rows]), keep)
            decoded[np.ix_(rows, fold_columns)] = psi[:, columns[fold_columns]]
        log(tag, f"fold {fold} decoded ({len(fold_columns)} junctions)")
    return decoded


def decode_entries_with_folds_hidden(model, mdata, rows, columns, fold_of_junction, batch_size: int,
                                     tag: str) -> np.ndarray:
    """Decoded PSI (single precision) at the given (cell, junction) entries, each decoded with every junction of its
    fold removed from the encoder input, at the latent mean. Cells are read in batches of batch_size consecutive
    cells of mdata, and batches without entries are skipped."""
    import torch
    module = model.module
    entry_folds = fold_of_junction[columns]

    # The entries sorted by cell, and each fold's input mask
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    keeps = {fold: torch.as_tensor((fold_of_junction != fold).astype(np.float32), device=module.device)
             for fold in np.unique(fold_of_junction)}
    decoded = np.zeros(len(rows), np.float32)

    for start in range(0, mdata.n_obs, batch_size):
        # The entries of this batch of cells (skipped when there are none)
        cells = np.arange(start, min(start + batch_size, mdata.n_obs))
        first, last = np.searchsorted(sorted_rows, [cells[0], cells[-1] + 1])
        entries = order[first:last]
        if len(entries) == 0:
            continue

        tensors = batch_tensors(model, mdata, cells)
        for fold, keep in keeps.items():
            # The fold's entries, decoded with the fold's junctions hidden
            in_fold = entries[entry_folds[entries] == fold]
            psi = decode_with_junctions_hidden(module, tensors, keep)
            decoded[in_fold] = psi[rows[in_fold] - start, columns[in_fold]]
    log(tag, f"{len(rows):,} entries decoded")
    return decoded


def mean_depth_inputs(model, mdata) -> "torch.Tensor":
    """The mean over the file of every cell's three depth inputs (detected genes, observed junctions, library size),
    standardized with the model's own statistics."""
    import scipy.sparse as sp
    import torch
    from scvi import REGISTRY_KEYS
    module = model.module
    registry = model.adata_manager.data_registry

    # The three depth inputs of every cell, from the same registered fields the model reads
    expression = registry[REGISTRY_KEYS.X_KEY]
    counts = (mdata[expression.mod_key].layers[expression.attr_key] if expression.attr_name == "layers"
              else mdata[expression.mod_key].X)
    observed = registry["psi_observed_mask"]
    mask = mdata[observed.mod_key].layers[observed.attr_key]
    detected_genes = np.asarray((counts > 0).sum(axis=1)).ravel().astype(np.float64)
    observed_junctions = np.asarray((sp.csr_matrix(mask) > 0).sum(axis=1)).ravel().astype(np.float64)
    size_factor = model.adata_manager.get_from_registry(REGISTRY_KEYS.SIZE_FACTOR_KEY)
    library_size = np.asarray(size_factor).ravel().astype(np.float64)

    # Their mean, standardized as the model standardizes its inputs
    raw = np.log1p(np.column_stack([detected_genes, observed_junctions, library_size]))
    standardized = (raw - module.depth_cov_mean.cpu().numpy()) / module.depth_cov_std.cpu().numpy()
    return torch.as_tensor(standardized.mean(0), dtype=module.depth_cov_mean.dtype)


def fix_depth_inputs_to_mean(model, mdata):
    """Replace every cell's depth inputs to the decoders by their mean over this file, by wrapping the module's
    inference step. Returns (a function that removes the wrapper, the mean values), or (None, None) for a model
    without depth inputs."""
    module = model.module
    if not getattr(module, "decoder_depth_covariates", False):
        return None, None
    mean_inputs = mean_depth_inputs(model, mdata)
    original_inference = module.inference

    def inference_with_mean_depth(*args, **kwargs):
        """The model's inference step, with the depth inputs in its output replaced by mean_inputs."""
        outputs = original_inference(*args, **kwargs)
        depth = outputs.get("depth_cov") if isinstance(outputs, dict) else None
        if depth is not None:
            depth = depth.clone()
            depth[..., :3] = mean_inputs.to(depth.device, depth.dtype)
            outputs["depth_cov"] = depth
        return outputs

    previous = module.__dict__.get("inference")
    module.inference = inference_with_mean_depth

    def undo():
        """Put the module's own inference step back."""
        if previous is not None:
            module.inference = previous
        else:
            del module.inference

    return undo, mean_inputs.tolist()
