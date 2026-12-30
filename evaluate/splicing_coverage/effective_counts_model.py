"""The effective counts per observed (cell, ATSE) that SpliceVI's fitted Dirichlet-multinomial implies (the
splicing coverage supplementary figure, panels c and d; its read counts also give panel b), for one dataset's TEST
cells: how many independent counts the reads are worth.

For n reads on an ATSE in a cell, M_eff = n / (1 + (n - 1) rho) with rho = 1 / (1 + phi), where phi is the ATSE's
fitted concentration (the model's get_phi, mapped to junctions through its junction -> ATSE matrix).

Output: <out_dir>/panel_b_<DS>.npz with, per observed (cell, ATSE): n (reads), meff, cell, phi.

Usage:
    export PYTHONPATH=$PWD
    python evaluate/splicing_coverage/effective_counts_model.py --dataset TMS --test_mdata <TMS test .h5mu> \\
        --model_dir <SpliceVI replicate 1> --out_dir <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.config import setting
from common.messages import log
from common.run_records import write_run_record
from common.splicevi_models import atse_codes, load_splicevi, read_model_mudata


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=["TMS", "AB"])
    parser.add_argument("--test_mdata", required=True)
    parser.add_argument("--model_dir", required=True, help="the SpliceVI replicate")
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def main():
    """Reads the fitted concentration and writes M_eff per observed (cell, ATSE)."""
    import torch
    arguments = parse_arguments()
    os.makedirs(arguments.out_dir, exist_ok=True)
    write_run_record(arguments.out_dir, vars(arguments),
                     file_name=f"run_info_effective_counts_model_{arguments.dataset}.json",
                     splicevi_setup=setting("evaluation.splicevi_setup"),
                     splicevi_load=setting("evaluation.splicevi_load"))

    # The TEST cells and the model
    mdata = read_model_mudata(arguments.test_mdata)
    module = load_splicevi(arguments.model_dir, mdata, setting("evaluation.splicevi_setup"),
                           setting("evaluation.splicevi_load")).module

    # The fitted concentration of each junction's ATSE
    with torch.no_grad():
        phi = module.get_phi().detach().cpu().float()
        phi_of_junction = torch.sparse.mm(module.junc2atse.cpu().float(), phi.unsqueeze(1)).squeeze(1).numpy()

    # One junction per ATSE (the ATSE totals repeat over its junctions), and M_eff of every observed (cell, ATSE)
    splicing = mdata["splicing"]
    atse_reads = sp.csr_matrix(splicing.layers["cell_by_cluster_matrix"]).astype(np.float32)
    first = pd.Series(np.arange(splicing.n_vars)).groupby(atse_codes(splicing.var)).first().values
    per_atse = atse_reads[:, first].tocsr()
    reads = per_atse.data.astype(np.float64)
    rho = 1.0 / (1.0 + phi_of_junction[first][per_atse.indices])
    effective = reads / (1.0 + (reads - 1.0) * rho)
    cell = np.repeat(np.arange(per_atse.shape[0]), np.diff(per_atse.indptr))

    np.savez_compressed(os.path.join(arguments.out_dir, f"panel_b_{arguments.dataset}.npz"),
                        n=reads.astype(np.float32),
                        meff=effective.astype(np.float32),
                        cell=cell.astype(np.int32),
                        phi=phi_of_junction[first].astype(np.float32))
    log("EFFECTIVE COUNTS", f"{arguments.dataset}: {per_atse.shape[0]:,} cells, {len(reads):,} observed (cell, ATSE), "
                           f"phi median {np.median(phi_of_junction[first]):.2f}, "
                           f"M_eff median {np.median(effective):.3f}")


if __name__ == "__main__":
    main()
