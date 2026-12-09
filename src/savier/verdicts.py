"""Verdict labels, the threshold rules and the worst-of rule of the QC grading stages.

Every threshold rule follows one convention: a value that meets its threshold gets
the better verdict. A minimum is met at ``value >= threshold``, a maximum at
``value <= threshold``.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = [
    "FAIL",
    "NOT_AVAILABLE",
    "NOT_COMPUTED",
    "PASS",
    "WARN",
    "at_least",
    "at_most",
    "within",
    "worst",
]

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
#: The rule does not apply, or its inputs are missing.
NOT_AVAILABLE = "N/A"
#: The component that feeds the rule was not run.
NOT_COMPUTED = "NOT_COMPUTED"

_RANK = {PASS: 0, WARN: 1, FAIL: 2}


def worst(verdicts: Iterable[str]) -> str:
    """Return the worst PASS, WARN or FAIL in *verdicts*, ignoring other labels.

    Returns :data:`NOT_AVAILABLE` when *verdicts* holds none of the three.
    """
    ranked = [verdict for verdict in verdicts if verdict in _RANK]
    return max(ranked, key=_RANK.__getitem__) if ranked else NOT_AVAILABLE


def at_least(value: float | None, pass_min: float, warn_min: float | None = None) -> str:
    """PASS at ``value >= pass_min``, else WARN at ``value >= warn_min``, else FAIL.

    Without *warn_min* every value below *pass_min* is WARN. ``None`` is N/A.
    """
    if value is None:
        return NOT_AVAILABLE
    if value >= pass_min:
        return PASS
    if warn_min is None or value >= warn_min:
        return WARN
    return FAIL


def at_most(value: float | None, pass_max: float, warn_max: float | None = None) -> str:
    """PASS at ``value <= pass_max``, else WARN at ``value <= warn_max``, else FAIL.

    Without *warn_max* every value above *pass_max* is WARN. A rule with no WARN band
    passes the same cut as both: ``at_most(v, cut, cut)`` is PASS or FAIL. ``None`` is N/A.
    """
    if value is None:
        return NOT_AVAILABLE
    if value <= pass_max:
        return PASS
    if warn_max is None or value <= warn_max:
        return WARN
    return FAIL


def within(value: float | None, low: float, high: float) -> str:
    """PASS when ``low <= value <= high``, else WARN; ``None`` is N/A."""
    if value is None:
        return NOT_AVAILABLE
    return PASS if low <= value <= high else WARN
