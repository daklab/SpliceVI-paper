"""Correlations and residuals."""
import numpy as np


def pearson_r(x, y, drop_nonfinite: bool = True) -> float:
    """Pearson correlation of x and y, or NaN with fewer than three points.

    drop_nonfinite=True leaves out pairs where either value is NaN or infinite. With False the values are used as
    given, so any NaN gives NaN (as numpy's corrcoef does).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if drop_nonfinite:
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else np.nan


def pearson_r_from_sums(sums) -> float:
    """Pearson correlation from running sums (n, sum x, sum y, sum xy, sum x^2, sum y^2), or NaN if either variance
    is 0.

    Used where the values are streamed in chunks and never held in memory together.
    """
    n, sum_x, sum_y, sum_xy, sum_xx, sum_yy = sums
    covariance = sum_xy / n - sum_x * sum_y / n ** 2
    variance_x = sum_xx / n - (sum_x / n) ** 2
    variance_y = sum_yy / n - (sum_y / n) ** 2
    return covariance / np.sqrt(variance_x * variance_y) if variance_x > 0 and variance_y > 0 else np.nan


def residualize(values, covariates) -> np.ndarray:
    """values minus their least-squares fit on the covariates plus an intercept (each column of values separately)."""
    design = np.column_stack([np.ones(len(covariates)), covariates])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients
