"""Writers of the bundle files that the molecule QC tests read."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

N_CELLS = 200
N_GENES = 40
N_NEG_PROBES = 6
N_UNASSIGNED_CODEWORDS = 4
N_TRANSCRIPTS = 30_000
FOVS = ["aa_1", "aa_2", "aa_3", "ab_1"]
BACKGROUND_CELL_ID = "UNASSIGNED"


def write_cell_feature_matrix(path: Path, counts: pd.DataFrame) -> None:
    """Write *counts* (features x cells) in the 10x HDF5 layout, as a CSC matrix."""
    dense = counts.to_numpy()
    data: list[int] = []
    indices: list[int] = []
    indptr = [0]
    for col in range(dense.shape[1]):
        rows = np.flatnonzero(dense[:, col])
        indices.extend(rows)
        data.extend(dense[rows, col])
        indptr.append(len(indices))
    names = counts.index.to_numpy(dtype="S")
    with h5py.File(path, "w") as fh:
        matrix = fh.create_group("matrix")
        matrix["barcodes"] = counts.columns.to_numpy(dtype="S")
        matrix["data"] = np.asarray(data, dtype=np.int32)
        matrix["indices"] = np.asarray(indices, dtype=np.int64)
        matrix["indptr"] = np.asarray(indptr, dtype=np.int64)
        matrix["shape"] = np.asarray(dense.shape, dtype=np.int32)
        features = matrix.create_group("features")
        features["_all_tag_keys"] = np.array([b"genome"])
        features["id"] = names
        features["name"] = names
        features["feature_type"] = np.full(len(names), b"Gene Expression")
        features["genome"] = np.full(len(names), b"Unknown")


def transcripts(rng: np.random.Generator) -> pd.DataFrame:
    """Gene counts follow a skewed profile; control and unassigned codewords are rare."""
    genes = [f"Gene{i:02d}" for i in range(N_GENES)]
    negs = [f"NegControlProbe_{i}" for i in range(N_NEG_PROBES)]
    unassigned = [f"UnassignedCodeword_{i}" for i in range(N_UNASSIGNED_CODEWORDS)]
    features = genes + negs + unassigned
    weights = np.concatenate(
        [
            rng.pareto(1.5, N_GENES) + 1.0,
            np.full(N_NEG_PROBES, 0.02),
            np.full(N_UNASSIGNED_CODEWORDS, 0.02),
        ]
    )
    feature_idx = rng.choice(len(features), size=N_TRANSCRIPTS, p=weights / weights.sum())
    category = np.array(
        ["predesigned_gene"] * N_GENES
        + ["negative_control_probe"] * N_NEG_PROBES
        + ["unassigned_codeword"] * N_UNASSIGNED_CODEWORDS
    )[feature_idx]
    cells = np.array([f"cell{i:03d}" for i in range(N_CELLS)])
    cell_id = np.where(
        rng.random(N_TRANSCRIPTS) < 0.2,
        BACKGROUND_CELL_ID,
        cells[rng.integers(0, N_CELLS, N_TRANSCRIPTS)],
    )
    return pd.DataFrame(
        {
            "cell_id": cell_id,
            "qv": rng.uniform(5.0, 40.0, N_TRANSCRIPTS).astype(np.float32),
            "fov_name": rng.choice(FOVS, N_TRANSCRIPTS),
            "codeword_category": category,
            "is_gene": feature_idx < N_GENES,
            "feature_name": np.array(features)[feature_idx],
            "overlaps_nucleus": rng.integers(0, 2, N_TRANSCRIPTS).astype(np.uint8),
        }
    )


def write_cells(bundle: Path, tx: pd.DataFrame, rng: np.random.Generator) -> None:
    cell_ids = [f"cell{i:03d}" for i in range(N_CELLS)]
    counts = tx[tx["cell_id"] != BACKGROUND_CELL_ID]["cell_id"].value_counts()
    total = counts.reindex(cell_ids, fill_value=0).to_numpy()
    cell_area = rng.uniform(50.0, 300.0, N_CELLS)
    pd.DataFrame(
        {
            "cell_id": cell_ids,
            "cell_area": cell_area,
            "nucleus_area": cell_area * rng.uniform(0.1, 0.6, N_CELLS),
            "nucleus_count": rng.integers(0, 2, N_CELLS),
            "total_counts": total,
            "transcript_counts": total,
        }
    ).to_parquet(bundle / "cells.parquet", index=False)


def write_tables(bundle: Path, tx: pd.DataFrame, rng: np.random.Generator) -> None:
    """Write transcripts.parquet, cells.parquet and cell_feature_matrix.h5 of *tx*."""
    tx.to_parquet(bundle / "transcripts.parquet", index=False)
    write_cells(bundle, tx, rng)
    assigned = tx[tx["is_gene"] & (tx["cell_id"] != BACKGROUND_CELL_ID)]
    counts = pd.crosstab(assigned["feature_name"], assigned["cell_id"])
    write_cell_feature_matrix(bundle / "cell_feature_matrix.h5", counts)


def write_bundle(root: Path, seed: int = 7) -> Path:
    """Write a small molecule QC bundle into *root*, made from *seed*; return *root*."""
    rng = np.random.default_rng(seed)
    (root / "morphology_focus").mkdir(parents=True)
    write_tables(root, transcripts(rng), rng)
    return root
