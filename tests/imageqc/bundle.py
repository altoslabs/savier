"""A small synthetic Xenium bundle that image QC reads end to end."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from tests.helpers_zarr import write_mask_zip

PIXEL_SIZE_UM = 0.2125
N_LEVELS = 4  # image QC reads level 3 for the tissue masks
N_GENES = 40
N_NEG = 4


def _nuclei(side: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nucleus labels inside a central ellipse of tissue, the flat-nucleus mask and the tissue.

    Most nuclei are small; a few are large discs that the DAPI channel draws flat, so
    the CCFS texture of their centres stays below the low-texture threshold.
    """
    yy, xx = np.mgrid[:side, :side]
    tissue = ((yy - side / 2) / (side * 0.38)) ** 2 + ((xx - side / 2) / (side * 0.42)) ** 2 < 1
    flat = np.zeros((side, side), dtype=bool)
    for cy in range(side // 4, 3 * side // 4 + 1, side // 8):
        flat |= (yy - cy) ** 2 + (xx - side // 2) ** 2 < 26**2
    seeds = np.zeros((side, side), dtype=bool)
    ys, xs = np.nonzero(tissue & ~ndimage.binary_dilation(flat, iterations=8))
    pick = rng.choice(len(ys), size=side // 4, replace=False)
    seeds[ys[pick], xs[pick]] = True
    labels, _ = ndimage.label(ndimage.binary_dilation(seeds, iterations=4) | flat)
    return labels.astype(np.uint32), flat, tissue


def _channel(base: np.ndarray, noise_sd: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = base + rng.normal(0, 1, base.shape) * noise_sd
    half = img.shape[1] // 2
    img[:, half:] = ndimage.gaussian_filter(img[:, half:], 3)  # the right half is out of focus
    return np.clip(img, 0, 65535).astype(np.uint16)


def _write_pyramid(path: Path, image: np.ndarray) -> None:
    with tifffile.TiffWriter(path) as tif:
        tif.write(image, tile=(128, 128), subifds=N_LEVELS - 1, compression="zlib")
        level = image
        for _ in range(N_LEVELS - 1):
            level = level[::2, ::2]
            tif.write(level, tile=(64, 64), subfiletype=1, compression="zlib")


def write_bundle(root: Path, *, side: int = 1024, seed: int = 0) -> Path:
    """Write a bundle with four morphology channels, cells and transcripts into ``root``."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    nuclei, flat, tissue = _nuclei(side, rng)
    cells = ndimage.grey_dilation(nuclei, size=(7, 7)) * tissue
    background = np.where(tissue, 1500.0, 200.0)
    textured = (nuclei > 0) & ~flat
    noise_sd = np.where(flat, 2.0, 40.0)

    (root / "morphology_focus").mkdir()
    channels = [
        background
        + 4000.0 * textured
        + rng.uniform(0, 8000, nuclei.shape) * textured
        + 30000.0 * flat,  # DAPI: speckled chromatin, and flat large nuclei
        ndimage.gaussian_filter(background + 3000.0 * ((cells > 0) & (nuclei == 0)), 1.5),
        ndimage.gaussian_filter(background + 2000.0 * (cells > 0), 1.5),
        ndimage.gaussian_filter(background + 800.0 * tissue, 1.5),
    ]
    for i, base in enumerate(channels):
        image = _channel(base, noise_sd, rng)
        _write_pyramid(root / "morphology_focus" / f"morphology_focus_000{i}.ome.tif", image)

    (root / "experiment.xenium").write_text(
        json.dumps({"pixel_size": PIXEL_SIZE_UM, "analysis_sw_version": "xenium-3.0.0.0"})
    )

    write_mask_zip(
        root / "cells.zarr.zip", {"0": nuclei, "1": cells.astype(np.uint32)}, chunks=(256, 256)
    )

    ids = np.unique(cells[cells > 0])
    centroids = ndimage.center_of_mass(np.ones_like(cells), cells, ids)
    cy, cx = (np.array(c) for c in zip(*centroids, strict=True))
    barcodes = [f"cell{i:05d}" for i in ids]
    counts = rng.poisson(60, len(ids))
    pd.DataFrame(
        {
            "cell_id": barcodes,
            "x_centroid": cx * PIXEL_SIZE_UM,
            "y_centroid": cy * PIXEL_SIZE_UM,
            "transcript_counts": counts,
            "cell_area": np.bincount(cells.ravel())[ids] * PIXEL_SIZE_UM**2,
            "nucleus_area": np.bincount(nuclei.ravel(), minlength=ids.max() + 1)[ids]
            * PIXEL_SIZE_UM**2,
            "nucleus_count": np.ones(len(ids), dtype=np.int64),
            "segmentation_method": "Segmented by nucleus expansion of 5.0µm",
        }
    ).to_parquet(root / "cells.parquet", index=False)

    clustering = root / "analysis" / "clustering" / "gene_expression_kmeans_10_clusters"
    clustering.mkdir(parents=True)
    pd.DataFrame({"Barcode": barcodes, "Cluster": rng.integers(1, 6, len(ids))}).to_csv(
        clustering / "clusters.csv", index=False
    )
    umap = root / "analysis" / "umap" / "gene_expression_2_components"
    umap.mkdir(parents=True)
    pd.DataFrame(
        {
            "Barcode": barcodes,
            "UMAP-1": rng.normal(size=len(ids)),
            "UMAP-2": rng.normal(size=len(ids)),
        }
    ).to_csv(umap / "projection.csv", index=False)

    n_tx = 40_000
    ys, xs = np.nonzero(tissue)
    pick = rng.integers(0, len(ys), n_tx)
    features = [f"Gene{i:02d}" for i in range(N_GENES)] + [
        f"NegControlProbe_{i}" for i in range(N_NEG)
    ]
    weights = np.r_[np.full(N_GENES, 1.0), np.full(N_NEG, 0.02)]
    pd.DataFrame(
        {
            "feature_name": rng.choice(features, n_tx, p=weights / weights.sum()),
            "x_location": (xs[pick] + rng.random(n_tx)) * PIXEL_SIZE_UM,
            "y_location": (ys[pick] + rng.random(n_tx)) * PIXEL_SIZE_UM,
            "qv": rng.uniform(10, 40, n_tx).astype(np.float32),
        }
    ).to_parquet(root / "transcripts.parquet", index=False)
    return root
