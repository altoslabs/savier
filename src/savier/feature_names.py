"""Feature-name classes: negative-control probes and excluded features.

Image QC and molecule QC both use this one definition of a negative-control probe: a
feature whose name starts with one of the negative-control prefixes, in any case. The
``--non-gene-prefix`` option sets the prefixes of both analyses.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

#: The default name prefixes of the negative-control probes, matched in any case.
NEG_CONTROL_PREFIXES: tuple[str, ...] = (
    "NegControlProbe_",
    "NegControlCodeword_",
    "Blank-",
    "Blank_",
    "antisense_",
)

#: Name prefixes of features that are neither real signal nor a background estimate,
#: so the SNR ratio drops them from both sides. ``UnassignedCodeword_*`` is a decoding
#: failure: the readout did not match any valid barcode.
EXCLUDED_PREFIXES: tuple[str, ...] = ("UnassignedCodeword_",)


def prefix_tuple(prefixes: str | Sequence[str]) -> tuple[str, ...]:
    """The prefixes as a tuple; one string is one prefix.

    Raises:
        ValueError: If there is no prefix, or a prefix is empty (it would match every
            feature).
    """
    result = (prefixes,) if isinstance(prefixes, str) else tuple(prefixes)
    if not result or not all(result):
        raise ValueError(f"Each negative-control prefix must be a non-empty string: {result!r}")
    return result


def _prefix_mask(names: np.ndarray, prefixes: tuple[str, ...]) -> np.ndarray:
    regex = "^(?:" + "|".join(re.escape(prefix) for prefix in prefixes) + ")"
    s = pd.Series(names, dtype="string")
    return s.str.match(regex, case=False).fillna(False).to_numpy(dtype=bool)


def _mask_for_column(values: pd.Series, prefixes: tuple[str, ...]) -> np.ndarray:
    """Prefix mask for a ``feature_name`` column.

    When the column is dictionary-encoded, the match runs over the distinct
    categories and the result is indexed by the codes.
    """
    if isinstance(values.dtype, pd.CategoricalDtype):
        cats = _prefix_mask(values.cat.categories.to_numpy(), prefixes)
        codes = values.cat.codes.to_numpy()
        out = np.zeros(codes.shape[0], dtype=bool)
        known = codes >= 0
        out[known] = cats[codes[known]]
        return out
    return _prefix_mask(values.astype(str).to_numpy(), prefixes)


def neg_mask_for_column(values: pd.Series, prefixes: tuple[str, ...]) -> np.ndarray:
    """Mask of the negative-control probes in a ``feature_name`` column."""
    return _mask_for_column(values, prefixes)


def excluded_mask_for_column(values: pd.Series) -> np.ndarray:
    """Mask of features that count as neither signal nor background."""
    return _mask_for_column(values, EXCLUDED_PREFIXES)


def build_feature_masks(
    feature_names: list[str], neg_prefixes: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Signal / background masks for the slide expression matrix.

    ``is_real`` is NOT simply ``~is_neg``: features with an ``EXCLUDED_PREFIXES``
    prefix (decoding failures) are neither, and are absent from both masks, so a
    feature is real, negative, or neither. The rules are those of the transcript
    column masks.
    """
    names = pd.Series(feature_names, dtype=object)
    is_neg = neg_mask_for_column(names, neg_prefixes)
    is_excluded = excluded_mask_for_column(names)
    is_real = ~is_neg & ~is_excluded
    return is_real, is_neg
