"""Shared helper functions for the training scripts of the comparison methods (train_tuvi_trvi.py, train_scquint.py,
train_leafletfa.py): the check that a model folder is a folder of the run itself.
"""
import os

from common.config import load_config, run_directory


def check_own_folder(run_id: str, out_dir: str) -> None:
    """Stop when the model folder, or a folder between it and the run's folder, is a symbolic link. The job
    link_saved_models links the saved model folders used in the paper into a run, and training must never write into
    them."""
    run = os.path.abspath(run_directory(load_config(), run_id))
    folder = os.path.abspath(out_dir)
    assert folder.startswith(run + os.sep), f"{folder} is not inside the run folder {run}"

    # Every folder from the model folder up to the run folder
    while folder != run:
        assert not os.path.islink(folder), f"{folder} is a link (a saved model): train into a run without it"
        folder = os.path.dirname(folder)
