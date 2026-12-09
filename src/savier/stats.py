"""Statistical helpers shared by the QC analyses."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, overload

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["calculate_noise_bound", "estimate_min_mols_per_cell", "percent", "ratio_percent"]


@overload
def percent(count: pd.Series, total: pd.Series | float) -> pd.Series: ...
@overload
def percent(count: float | np.number[Any], total: float | np.number[Any]) -> float: ...
def percent(count: Any, total: Any) -> Any:
    """*count* as a percentage of *total*, computed as ``100.0 * count / total``.

    The caller handles a zero *total*. Works on scalars and on pandas columns.
    """
    return 100.0 * count / total


@overload
def ratio_percent(count: pd.Series, total: pd.Series | float) -> pd.Series: ...
@overload
def ratio_percent(count: float | np.number[Any], total: float | np.number[Any]) -> float: ...
def ratio_percent(count: Any, total: Any) -> Any:
    """*count* as a percentage of *total*, computed as ``count / total * 100.0``.

    The ratio comes first, so the last bit can differ from :func:`percent`.
    The caller handles a zero *total*. Works on scalars and on pandas columns.
    """
    return count / total * 100.0


def calculate_noise_bound(
    n_molecules_non_gene_prefix: pd.Series,
    quant: float = 0.99,
) -> tuple[float, float]:
    """Bound the per-feature background level from non-gene (control) molecules.

    Works in log10 space with a median-absolute-deviation scale estimate.

    Args:
        n_molecules_non_gene_prefix: Per-feature counts of molecules whose feature
            name matches a non-gene prefix (negative controls, blanks).
        quant: One-sided normal quantile (``norm.ppf(quant)``) for each bound, e.g. ``0.99``.

    Returns:
        ``(lower, upper)`` bounds in linear counts, or the integers ``(0, 0)``
        for an empty input.
    """
    from scipy.stats import median_abs_deviation, norm

    if n_molecules_non_gene_prefix.empty:
        return 0, 0

    quant_val = norm.ppf(quant)
    log_counts = np.log10(n_molecules_non_gene_prefix.values)
    scale = median_abs_deviation(log_counts, scale="normal")
    lower = np.mean(log_counts) - quant_val * scale
    upper = np.mean(log_counts) + quant_val * scale
    return 10**lower, 10**upper


def estimate_min_mols_per_cell(
    n_mols_per_cell: Sequence[int] | np.ndarray,
    min_value: int = 10,
) -> int:
    """Choose a per-cell molecule-count floor from the count distribution.

    Locates the mode of the log10 count histogram and steps back from it by the
    distance to the 99th percentile of the upper tail.

    Args:
        n_mols_per_cell: Per-cell molecule counts.
        min_value: Absolute floor; the estimate never returns less than this.

    Returns:
        The molecule-count threshold, at least *min_value*.
    """
    log_counts = np.log10(np.asarray(n_mols_per_cell) + 1)
    histogram, edges = np.histogram(log_counts, bins=100)
    mode = edges[np.argmax(histogram)]
    spread = np.quantile(log_counts[log_counts > mode], 0.99) - mode
    return max(min_value, int(round(10 ** (mode - spread))))
