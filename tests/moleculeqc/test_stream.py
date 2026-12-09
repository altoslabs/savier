"""Tests of savier.moleculeqc.stream."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from savier.exceptions import BundleError
from savier.moleculeqc import stream


class TestSmallestK:
    def test_ties_keep_the_lower_index(self) -> None:
        keys = np.random.default_rng(0).integers(0, 5, 2_000).astype(np.float64)
        expected = np.sort(np.argsort(keys, kind="stable")[:700])
        np.testing.assert_array_equal(stream.smallest_k(keys, 700), expected)

    def test_distinct_keys_select_the_k_smallest(self) -> None:
        keys = np.random.default_rng(1).random(5_000)
        got = stream.smallest_k(keys, 1_000)
        np.testing.assert_array_equal(got, np.sort(np.argsort(keys)[:1_000]))


def _brute_force_sample(
    df: pd.DataFrame, k: int, batch_rows: int, seed: int = 42
) -> list[np.ndarray]:
    """sample_rows by definition: k smallest keys per group, ties to the earlier row."""
    rng = np.random.default_rng(seed)
    keys: dict[bool, list[np.ndarray]] = {True: [], False: []}
    rows: dict[bool, list[np.ndarray]] = {True: [], False: []}
    for start in range(0, len(df), batch_rows):
        batch = df.iloc[start : start + batch_rows]
        for group in (True, False):
            sel = batch[batch["is_gene"] == group]
            if len(sel):
                keys[group].append(rng.random(len(sel)))
                rows[group].append(sel["row"].to_numpy())
    out: list[np.ndarray] = []
    for group in (True, False):
        k_all, r_all = np.concatenate(keys[group]), np.concatenate(rows[group])
        out.append(np.sort(r_all[np.argsort(k_all, kind="stable")[:k]]))
    return out


def test_sample_rows_is_the_k_smallest_in_file_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = 20_000
    df = pd.DataFrame({"row": np.arange(n), "is_gene": np.random.default_rng(3).random(n) < 0.7})
    path = tmp_path / "tx.parquet"
    df.to_parquet(path, index=False, row_group_size=1_000)

    monkeypatch.setattr(stream, "DEFAULT_BATCH_ROWS", 1_000)  # many batches
    genes, other = stream.sample_rows(path, ["row"], k=1_500)
    want_genes, want_other = _brute_force_sample(df, 1_500, 1_000)

    np.testing.assert_array_equal(genes["row"].to_numpy(), want_genes)
    np.testing.assert_array_equal(other["row"].to_numpy(), want_other)


def test_a_transcript_table_without_rows_raises_naming_it(tmp_path: Path) -> None:
    path = tmp_path / "transcripts.parquet"
    pd.DataFrame(
        {
            "cell_id": pd.Series([], dtype=str),
            "qv": pd.Series([], dtype=np.float32),
            "fov_name": pd.Series([], dtype=str),
            "codeword_category": pd.Series([], dtype=str),
            "is_gene": pd.Series([], dtype=bool),
            "feature_name": pd.Series([], dtype=str),
            "overlaps_nucleus": pd.Series([], dtype=np.uint8),
        }
    ).to_parquet(path, index=False)
    with pytest.raises(BundleError, match=f"{path}.* has no rows"):
        stream.aggregate_transcripts(path, "UNASSIGNED")
