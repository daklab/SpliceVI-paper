"""The depth-matched baseline of the EasySci checks: features SpliceVI did not find, drawn to match the read depth of
the ones it found, so that a real difference has to beat what depth alone gives."""
import numpy as np
import pandas as pd


def depth_matched_baseline(found: pd.DataFrame, pool: pd.DataFrame, rng) -> pd.DataFrame:
    """Rows drawn from the pool to match the read depth (column logdepth) of the found rows that enter validation
    (the boolean column "checkable"), decile by decile of the found rows' depth. A decile draws with replacement when
    its pool is smaller than needed. The draws come from rng, so they follow the order of the found rows."""
    entered = found[found.checkable]
    if not (len(entered) and len(pool)):
        return pool.iloc[:0]

    # Deciles of the found rows' depth, and each row's decile
    edges = np.quantile(entered.logdepth, np.linspace(0, 1, 11))
    found_bins = np.clip(np.digitize(entered.logdepth, edges[1:-1]), 0, 9)
    pool_bins = np.clip(np.digitize(pool.logdepth, edges[1:-1]), 0, 9)

    # As many pool rows per decile as found rows in it
    drawn = []
    for decile in range(10):
        candidates, needed = np.flatnonzero(pool_bins == decile), int((found_bins == decile).sum())
        if len(candidates) and needed:
            drawn.extend(rng.choice(candidates, size=needed, replace=len(candidates) < needed))
    return pool.iloc[drawn]
