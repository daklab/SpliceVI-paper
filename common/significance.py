"""Significance at a posterior expected false discovery rate (DS junctions, DE genes)."""
import numpy as np
import pandas as pd

from common.config import setting

# The FDR levels results are reported at (settings: differential_testing.reported_fdr_levels), as (label, kind, level)
FDR_THRESHOLDS = [(f"FDR {level:g}", "fdr", level) for level in setting("differential_testing.reported_fdr_levels")]


def significant_at_fdr(probabilities, fdr: float) -> np.ndarray:
    """Which features, with posterior probabilities `probabilities`, are significant at expected FDR `fdr`.

    The rule of scvi-tools' is_de_fdr (and of SpliceVI's differential_splicing): sort features by probability, highest
    first, and keep the longest leading run whose mean (1 - probability) is at most `fdr`. The sort is stable, so
    features tied at the cutoff are kept in table order on every machine. Returned as booleans in the input order.
    """
    probability_series = pd.Series(np.asarray(probabilities, dtype=float))

    # Highest probability first, with a stable sort that keeps tied features in table order
    ordered = probability_series.sort_values(ascending=False, kind="stable")

    # Expected FDR of keeping the first k features = mean of (1 - probability) over them
    running_fdr = (1.0 - ordered).cumsum() / (1.0 + np.arange(len(ordered)))
    n_significant = int((running_fdr <= fdr).sum())

    significant = pd.Series(False, index=ordered.index)
    significant.iloc[:n_significant] = True
    return significant.loc[probability_series.index].values
