"""Reading the DE / DS tables written by run_cell_type_pairs.py."""
import os

import pandas as pd


def read_splicevi_ds(run_dir: str, pair: str, intron_of: dict) -> pd.DataFrame:
    """A SpliceVI DS table (<run_dir>/<pair>/DS.csv.gz) with each junction's LeafCutter intron name (column "intron",
    from common.leafcutter.junction_to_intron)."""
    ds = pd.read_csv(os.path.join(run_dir, pair, "DS.csv.gz"))
    ds["intron"] = ds.junction_id.astype(str).map(intron_of)
    return ds
