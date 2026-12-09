"""Synthetic label and value planes shared by the image QC tests."""

from __future__ import annotations

import types

import numpy as np
import pandas as pd
from scipy.ndimage import mean as ndimage_mean
from skimage.measure import regionprops


class RowSliceOnly:
    """Array handle that only supports ``.shape`` and ``[y0:y1]`` row slicing.

    Stands in for a zarr array or memmap.
    """

    def __init__(self, array: np.ndarray) -> None:
        self._array = array
        self.shape = array.shape

    def __getitem__(self, key: object) -> np.ndarray:
        if not isinstance(key, slice):
            raise TypeError(f"expected a row slice, got {key!r}")
        return self._array[key]


class MasksGroup:
    """Minimal stand-in for the zarr group passed as ``cell_masks_zarr``."""

    def __init__(self, nuclear: np.ndarray, cell: np.ndarray) -> None:
        self._masks = {"masks/0": nuclear, "masks/1": cell}
        self.store = types.SimpleNamespace(path="cells.zarr.zip")

    def get(self, name: str) -> np.ndarray | None:
        return self._masks.get(name)


def reference_ccfs(
    focus_maps: dict[str, np.ndarray], nuclear_mask: np.ndarray, cellseg_mask: np.ndarray
) -> pd.DataFrame:
    """The reference algorithm: np.unique + ndimage.mean + regionprops + bincount."""
    labels = np.unique(nuclear_mask)
    labels = labels[labels > 0]
    focus_map = focus_maps["dapi_focus_map"]
    mean_map = focus_maps["dapi_mean_map"]

    cell_focus = ndimage_mean(focus_map, nuclear_mask, labels)
    cell_intensity = ndimage_mean(mean_map, nuclear_mask, labels)

    dapi_norm = np.percentile(cell_intensity, 99)
    if dapi_norm == 0:
        dapi_norm = 1.0
    ccfs_dapi = np.asarray(cell_focus) / dapi_norm

    props = regionprops(nuclear_mask)
    label_to_ccfs = dict(zip(labels, ccfs_dapi, strict=True))
    label_to_intensity = dict(zip(labels, cell_intensity, strict=True))

    rows = []
    for p in props:
        cy, cx = p.centroid
        iy = min(int(cy), cellseg_mask.shape[0] - 1)
        ix = min(int(cx), cellseg_mask.shape[1] - 1)
        rows.append(
            {
                "label": p.label,
                "centroid-0": cy,
                "centroid-1": cx,
                "area_nucleus": p.area,
                "CCFS_DAPI": label_to_ccfs.get(p.label, np.nan),
                "mean_intensity": label_to_intensity.get(p.label, np.nan),
                "CellID": int(cellseg_mask[iy, ix]),
            }
        )
    out = pd.DataFrame(rows)

    cell_areas = np.bincount(cellseg_mask.ravel())
    out["area_cell"] = out["CellID"].map(
        lambda cid: int(cell_areas[cid]) if cid < len(cell_areas) else 0
    )

    for key, column in (
        ("boundary_mean_map", "mean_intensity_Boundary"),
        ("intrna_mean_map", "mean_intensity_IntRNA"),
    ):
        plane = focus_maps.get(key)
        if plane is None:
            out[column] = np.nan
            continue
        uniq = out["CellID"].unique()
        uniq = uniq[uniq > 0]
        per_cell = ndimage_mean(plane, cellseg_mask, uniq)
        out[column] = out["CellID"].map(dict(zip(uniq, per_cell, strict=True)))

    return out
