"""Streaming aggregation over a Xenium ``transcripts.parquet``.

Every QC pass over the transcript table is a reduction: the largest output is
per-cell, the rest are per-FoV, per-gene, or scalars, and the two QV violin
plots take a capped row-level sample. No stage holds the whole table.

Aggregation runs on **pyarrow Acero**, streaming off the parquet scan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from numpy.typing import NDArray
from pyarrow import acero

from savier.exceptions import BundleError
from savier.stats import percent

if TYPE_CHECKING:
    from pathlib import Path

# Rows per record batch for the sampling pass.
DEFAULT_BATCH_ROWS = 2_000_000

DEFAULT_SAMPLE_ROWS = 1_000_000

QV_THRESHOLD = 20.0

#: The seed of the uniform row sample.
SAMPLE_SEED = 42

# Cap how far the scan may run ahead of the aggregate.
_SCAN_READAHEAD = {"fragment_readahead": 1, "batch_readahead": 2}


def _aggregate(
    dataset: ds.Dataset,
    scan_columns: Sequence[str],
    project_exprs: list[pc.Expression],
    project_names: list[str],
    aggregates: list[tuple[str, str, None, str]],
    keys: list[str],
) -> pa.Table:
    """Run one streaming hash aggregation off the parquet scan.

    ``scan_columns`` must list the *input* columns the projections reference, not
    the projection output names: a projection over a column the scan did not read
    yields nulls. Runs on one thread, so float sums add in file order.
    """
    return acero.Declaration.from_sequence(
        [
            acero.Declaration(
                "scan",
                acero.ScanNodeOptions(dataset, columns=list(scan_columns), **_SCAN_READAHEAD),
            ),
            acero.Declaration("project", acero.ProjectNodeOptions(project_exprs, project_names)),
            acero.Declaration("aggregate", acero.AggregateNodeOptions(aggregates, keys=keys)),
        ]
    ).to_table(use_threads=False)


@dataclass
class TranscriptStats:
    """Small tables and scalars; nothing here scales with transcript count."""

    n_rows: int
    n_gene_rows: int
    n_unassigned: int
    qv_sum: float
    qv_above_threshold: int
    codeword_counts: pd.Series
    fov: pd.DataFrame  # index fov_name; n, mean_qv, pct_above_qv20, pct_unassigned
    gene: pd.DataFrame  # index feature_name; n_molecules, n_unassigned, is_gene
    cell_nucleus_fraction: pd.Series  # index cell_id (assigned cells only)

    @property
    def mean_qv(self) -> float:
        return self.qv_sum / self.n_rows if self.n_rows else float("nan")

    @property
    def pct_qv_above_threshold(self) -> float:
        if not self.n_rows:
            return float("nan")
        return percent(self.qv_above_threshold, self.n_rows)

    @property
    def pct_unassigned(self) -> float:
        if not self.n_rows:
            return float("nan")
        return percent(self.n_unassigned, self.n_rows)

    @property
    def n_features(self) -> int:
        return len(self.gene)


def aggregate_transcripts(path: str | Path, background_cell_id: str) -> TranscriptStats:
    """Stream the transcript table, returning only small aggregates.

    Raises:
        BundleError: If the table has no rows.
    """
    dataset = ds.dataset(str(path), format="parquet")
    if dataset.count_rows() == 0:
        raise BundleError(f"{path} has no rows")

    unassigned = (pc.field("cell_id") == background_cell_id).cast(pa.int64())
    above = (pc.field("qv") > QV_THRESHOLD).cast(pa.int64())

    fov_tbl = _aggregate(
        dataset,
        ["fov_name", "qv", "cell_id"],
        # qv is float32 on disk; cast to float64 so the sum accumulates in double
        # precision.
        [pc.field("fov_name"), pc.field("qv").cast(pa.float64()), above, unassigned],
        ["fov_name", "qv", "above", "unassigned"],
        [
            ("qv", "hash_count", None, "n"),
            ("qv", "hash_sum", None, "qv_sum"),
            ("above", "hash_sum", None, "n_above"),
            ("unassigned", "hash_sum", None, "n_unassigned"),
        ],
        ["fov_name"],
    )
    fov = fov_tbl.to_pandas().set_index("fov_name").sort_index()
    fov["mean_qv"] = fov["qv_sum"] / fov["n"]
    fov["pct_above_qv20"] = percent(fov["n_above"], fov["n"])
    fov["pct_unassigned"] = percent(fov["n_unassigned"], fov["n"])

    gene_tbl = _aggregate(
        dataset,
        ["feature_name", "is_gene", "cell_id"],
        [
            pc.field("feature_name"),
            pc.field("is_gene").cast(pa.int64()),
            unassigned,
        ],
        ["feature_name", "is_gene", "unassigned"],
        [
            ("is_gene", "hash_count", None, "n_molecules"),
            # is_gene is a property of the feature, so max == the value.
            ("is_gene", "hash_max", None, "is_gene"),
            ("unassigned", "hash_sum", None, "n_unassigned"),
        ],
        ["feature_name"],
    )
    gene = gene_tbl.to_pandas().set_index("feature_name").sort_index()
    gene["is_gene"] = gene["is_gene"].astype(bool)

    cw_tbl = _aggregate(
        dataset,
        ["codeword_category"],
        [pc.field("codeword_category")],
        ["codeword_category"],
        [("codeword_category", "hash_count", None, "n")],
        ["codeword_category"],
    )
    codeword = (
        cw_tbl.to_pandas()
        .set_index("codeword_category")["n"]
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )

    # Per-cell nucleus fraction, assigned cells only.
    cell_tbl = acero.Declaration.from_sequence(
        [
            acero.Declaration(
                "scan",
                acero.ScanNodeOptions(
                    dataset,
                    columns=["cell_id", "overlaps_nucleus"],
                    **_SCAN_READAHEAD,
                ),
            ),
            acero.Declaration(
                "filter",
                acero.FilterNodeOptions(pc.field("cell_id") != background_cell_id),
            ),
            acero.Declaration(
                "project",
                acero.ProjectNodeOptions(
                    [
                        pc.field("cell_id"),
                        pc.field("overlaps_nucleus").cast(pa.int64()),
                    ],
                    ["cell_id", "ov"],
                ),
            ),
            acero.Declaration(
                "aggregate",
                acero.AggregateNodeOptions(
                    [
                        ("ov", "hash_sum", None, "ov_sum"),
                        ("ov", "hash_count", None, "n"),
                    ],
                    keys=["cell_id"],
                ),
            ),
        ]
    ).to_table(use_threads=True)
    cell = cell_tbl.to_pandas().set_index("cell_id").sort_index()
    fraction = (cell["ov_sum"] / cell["n"]).astype(float)

    gene_rows_tbl = acero.Declaration.from_sequence(
        [
            acero.Declaration(
                "scan",
                acero.ScanNodeOptions(dataset, columns=["is_gene"], **_SCAN_READAHEAD),
            ),
            acero.Declaration(
                "project",
                acero.ProjectNodeOptions([pc.field("is_gene").cast(pa.int64())], ["is_gene"]),
            ),
            acero.Declaration(
                "aggregate",
                acero.AggregateNodeOptions([("is_gene", "sum", None, "n_gene")]),
            ),
        ]
    ).to_table()

    n_rows = int(fov["n"].sum())
    return TranscriptStats(
        n_rows=n_rows,
        n_gene_rows=int(gene_rows_tbl.column("n_gene")[0].as_py()),
        n_unassigned=int(fov["n_unassigned"].sum()),
        qv_sum=float(fov["qv_sum"].sum()),
        qv_above_threshold=int(fov["n_above"].sum()),
        codeword_counts=codeword,
        fov=fov[["n", "mean_qv", "pct_above_qv20", "pct_unassigned"]],
        gene=gene[["n_molecules", "n_unassigned", "is_gene"]],
        cell_nucleus_fraction=fraction,
    )


def smallest_k(keys: np.ndarray, k: int) -> np.ndarray:
    """Ascending indices of the ``k`` smallest keys; equal keys keep the lower index."""
    kth = np.partition(keys, k - 1)[k - 1]
    take = keys < kth
    take[np.flatnonzero(keys == kth)[: k - int(take.sum())]] = True
    return np.flatnonzero(take)


#: The flag column that splits the sampled rows into the two groups.
SAMPLE_GROUP_COLUMN = "is_gene"


def sample_rows(
    path: str | Path,
    columns: list[str],
    k: int = DEFAULT_SAMPLE_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uniform samples of up to *k* rows where ``is_gene`` is True / False.

    A-Res: give every row an independent uniform key and keep the ``k`` smallest.
    That is an exactly uniform sample of the stream, and is deterministic for a
    given seed. Equal keys keep the earlier row. Rows come out in file order.
    """
    import pyarrow.parquet as pq

    rng = np.random.default_rng(SAMPLE_SEED)
    # group -> (keys, frame)
    keep: dict[bool, tuple[NDArray[Any] | None, pd.DataFrame | None]] = {
        True: (None, None),
        False: (None, None),
    }
    wanted = list(dict.fromkeys([*columns, SAMPLE_GROUP_COLUMN]))

    handle = pq.ParquetFile(str(path))
    for batch in handle.iter_batches(batch_size=DEFAULT_BATCH_ROWS, columns=wanted):
        df = batch.to_pandas()
        del batch
        flag = df[SAMPLE_GROUP_COLUMN].to_numpy(dtype=bool, copy=False)
        for group in (True, False):
            sel = df.loc[flag if group else ~flag, columns]
            if sel.empty:
                continue
            new_keys = rng.random(len(sel))
            keys, frame = keep[group]
            if keys is None:
                keys, frame = new_keys, sel.reset_index(drop=True)
            else:
                keys = np.concatenate([keys, new_keys])
                frame = pd.concat([frame, sel], ignore_index=True)
            if len(keys) > k:
                take = smallest_k(keys, k)
                keys = keys[take]
                frame = frame.iloc[take].reset_index(drop=True)
            keep[group] = (keys, frame)
        del df

    out = []
    for group in (True, False):
        _, frame = keep[group]
        out.append(frame if frame is not None else pd.DataFrame(columns=columns))
    return out[0], out[1]
