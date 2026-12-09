"""Exception hierarchy for :mod:`savier`.

A single base class lets a caller distinguish "the QC analysis rejected this
input" from an unexpected crash.
"""

from __future__ import annotations

__all__ = [
    "BundleError",
    "InsufficientDataError",
    "OutputDirectoryError",
    "SavierError",
    "ThresholdConfigError",
]


class SavierError(Exception):
    """Base class for the errors that savier raises."""


class BundleError(SavierError):
    """A Xenium bundle is missing a required file or is not readable."""


class InsufficientDataError(SavierError):
    """The input is valid but too sparse to produce a QC verdict.

    Raised when too few tissue tiles clear the intensity gate (1D GMM) or the
    tissue-coverage gate (2D GMM) to fit the blur GMMs.
    """


class OutputDirectoryError(SavierError):
    """The output directory holds the outputs of the other analysis."""


class ThresholdConfigError(SavierError):
    """A threshold YAML is malformed or names an unknown channel/metric."""
