"""Full-denominator summaries and paired, finite-observation tests."""

from collections.abc import Sequence
import math
import numpy as np
from scipy.stats import wilcoxon


def summarize_k_star(k_stars: Sequence[int | None],
                     radii: Sequence[int] = (2, 4, 6, 8, 12, 16, 24, 32)) -> dict:
    """Inverse empirical-CDF quantiles (nearest rank), with None denoting +inf.

    No interpolation across the censoring boundary and no imputation. Empty
    samples have undefined rates/quantiles (None), not an artificial zero rate.
    """
    values = np.asarray([np.inf if value is None else value for value in k_stars], dtype=float)
    if np.any(np.isnan(values)) or np.any(values < 0) or np.any(values[np.isfinite(values)] % 1):
        raise ValueError("k_stars must be nonnegative integers, None, or +inf")
    ordered = np.sort(values)
    total, finite = len(values), values[np.isfinite(values)]

    def quantile(q):
        value = ordered[math.ceil(q * total) - 1] if total else np.inf
        return int(value) if np.isfinite(value) else None

    return {"total_samples": total, "uncensored_count": len(finite),
            "censored_count": total - len(finite),
            "censored_rate": (total - len(finite)) / total if total else None,
            "cdf": {str(r): float(np.count_nonzero(values <= r) / total) if total else None for r in radii},
            "q25": quantile(.25), "median": quantile(.5), "q75": quantile(.75),
            "uncensored_mean": float(finite.mean()) if len(finite) else None,
            "quantile_method": "inverse_empirical_cdf"}


def paired_wilcoxon(x: Sequence[float], y: Sequence[float], alternative: str = "two-sided") -> dict:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Paired observations must be matching finite 1D sequences")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("Unknown Wilcoxon alternative")
    diff = x - y
    nonzero = int(np.count_nonzero(diff))
    if not len(diff):
        return {"statistic": None, "pvalue": None, "median_diff": None, "n_nonzero": 0}
    if not nonzero:
        statistic, pvalue = 0.0, 1.0
    else:
        result = wilcoxon(diff, alternative=alternative)
        statistic, pvalue = float(result.statistic), float(result.pvalue)
    return {"statistic": statistic, "pvalue": pvalue,
            "median_diff": float(np.median(diff)), "n_nonzero": nonzero}
