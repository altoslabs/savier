"""Per-FoV quality and molecule density, and their status."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from savier.stats import percent
from savier.verdicts import FAIL, NOT_AVAILABLE, WARN, at_least

if TYPE_CHECKING:
    from savier.moleculeqc.stream import TranscriptStats


class FovQuality(NamedTuple):
    """Per-FoV QV consistency: the per-FoV values and the status of each FoV."""

    #: Deviation of each FoV's QV share from the eligible FoVs' median, in stdevs;
    #: ``None`` with fewer than two eligible FoVs (see ``_baseline_z``).
    dev_z: pd.Series | None
    #: FoVs with at least ``n_gate`` molecules.
    eligible: pd.Series
    mean_qv: pd.Series
    #: Molecules per FoV.
    n: pd.Series
    pct_above_qv20: pd.Series
    #: PASS, WARN, FAIL or N/A by FoV id.
    status: dict[str, str]


class FovDensity(NamedTuple):
    """Per-FoV molecule density, the per-FoV summary rows and the sample roll-ups."""

    eligible_count: int
    outlier_count: int | None
    warn_count: int | None
    pct_fail: float | None
    pct_warn: float | None
    dropout_count: int | None
    pct_dropout: float | None
    summary: list[dict[str, Any]]


def _baseline_z(values: pd.Series, eligible: pd.Series) -> pd.Series | None:
    """Deviation of each value from the median of the *eligible* values, in their stdevs.

    ``None`` without a within-sample baseline: fewer than two eligible values. When the
    eligible values are all equal, each eligible value deviates by 0 and the other values
    have no deviation (NaN).
    """
    reference = values[eligible]
    if len(reference) < 2:
        return None
    if not reference.std() > 0:
        return pd.Series(np.where(eligible, 0.0, np.nan), index=values.index)
    return (values - float(reference.median())) / float(reference.std())


def _deviation(dev_z: pd.Series | None, fov: Any) -> float | None:
    """The deviation of *fov*, or ``None`` when it has none."""
    if dev_z is None or pd.isna(dev_z.loc[fov]):
        return None
    return float(dev_z.loc[fov])


def low_outlier_status(
    n: int, dev: float | None, *, n_gate: int, z_warn: float, z_fail: float
) -> str:
    """One-sided z rule of a FoV: only low outliers (negative *dev*) flag.

    N/A below *n_gate* molecules, or without a deviation (*dev* is ``None``: fewer
    than two eligible FoVs); FAIL below ``-z_fail``, WARN below ``-z_warn``, else PASS.
    """
    if n < n_gate or dev is None:
        return NOT_AVAILABLE
    return at_least(dev, -z_warn, -z_fail)


def fov_quality_status(
    *, tx: TranscriptStats, n_gate: int, z_fail: float, z_warn: float
) -> FovQuality:
    """Per-FoV QV deviation from the FoV median and its PASS/WARN/FAIL/N/A status.

    A FoV with fewer than ``n_gate`` molecules is N/A; a deviation below
    ``-z_fail`` (``-z_warn``) is FAIL (WARN).
    """
    # Within-sample z-score on pct_above_qv20, one-sided (low outliers only).
    n = tx.fov["n"]
    pct_above = tx.fov["pct_above_qv20"]
    eligible = n >= n_gate
    dev_z = _baseline_z(pct_above, eligible)
    status = {
        str(fov): low_outlier_status(
            int(n.loc[fov]),
            _deviation(dev_z, fov),
            n_gate=n_gate,
            z_warn=z_warn,
            z_fail=z_fail,
        )
        for fov in n.index
    }
    return FovQuality(
        dev_z=dev_z,
        eligible=eligible,
        mean_qv=tx.fov["mean_qv"],
        n=n,
        pct_above_qv20=pct_above,
        status=status,
    )


def fov_density_status(
    *, quality: FovQuality, n_gate: int, z_fail: float, z_warn: float, tx: TranscriptStats
) -> FovDensity:
    """Per-FoV molecule density status, the per-FoV summary rows and their roll-ups."""
    # The molecule count per FoV gets the same one-sided z rule as the QV share.
    # FoVs below n_gate molecules are N/A.
    n = quality.n
    unassigned_pct = tx.fov["pct_unassigned"]
    mol_z = _baseline_z(n, quality.eligible)

    summary = [
        {
            "fov_id": str(fov),
            "n_molecules": int(n.loc[fov]),
            "mean_qv": float(quality.mean_qv.loc[fov]),
            "pct_above_qv20": float(quality.pct_above_qv20.loc[fov]),
            "dev_z": _deviation(quality.dev_z, fov),
            "status": quality.status[str(fov)],
            "molecule_dev_z": _deviation(mol_z, fov),
            "molecule_status": low_outlier_status(
                int(n.loc[fov]), _deviation(mol_z, fov), n_gate=n_gate, z_warn=z_warn, z_fail=z_fail
            ),
            "pct_unassigned": float(unassigned_pct.loc[fov]),
        }
        for fov in n.index
    ]
    # Each roll-up needs the baseline that its per-FoV statuses need.
    eligible_count = int(quality.eligible.sum())
    outlier_count = warn_count = dropout_count = None
    pct_fail = pct_warn = pct_dropout = None
    if quality.dev_z is not None:
        outlier_count = sum(1 for r in summary if r["status"] == FAIL)
        warn_count = sum(1 for r in summary if r["status"] == WARN)
        pct_fail = percent(outlier_count, eligible_count)
        pct_warn = percent(warn_count, eligible_count)
    if mol_z is not None:
        # Density dropouts: FoVs flagged WARN or FAIL on low density.
        dropout_count = sum(1 for r in summary if r["molecule_status"] in (FAIL, WARN))
        pct_dropout = percent(dropout_count, eligible_count)
    return FovDensity(
        eligible_count,
        outlier_count,
        warn_count,
        pct_fail,
        pct_warn,
        dropout_count,
        pct_dropout,
        summary,
    )
