"""Tissue masks, holes and distance maps from the downsampled morphology images."""

from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from skimage import measure, morphology
from skimage.filters import apply_hysteresis_threshold, threshold_otsu
from skimage.segmentation import clear_border

# Tissue-mask degeneracy guard. A mask is rejected when its foreground
# fraction is outside [MIN_FG, MAX_FG] or its class separation is below MIN_SEP_SD.
TISSUE_HYST_GUARD_MIN_FG = 0.02  # foreground < 2% of field -> nothing detected

TISSUE_HYST_GUARD_MAX_FG = 0.90  # foreground > 90% of field -> no background

TISSUE_HYST_GUARD_MIN_SEP_SD = 3.0  # tissue mean must exceed bg mean by >= 3 bg-sd

# Hysteresis tissue mask. Background median + robust SD are estimated from NON-ZERO
# pixels. Tissue = pixels connected to a confident-bright seed (bg + SEED*robSD)
# grown down to a floor (bg + GROW*robSD). The degeneracy guard checks the
# foreground fraction and the class separation.
TISSUE_HYST_SEED_SD = 3.0  # seed: confident tissue at bg + 3*robSD

TISSUE_HYST_GROW_SD = 1.0  # grow connected tissue down to bg + 1*robSD

#: ``(whole_sample, objects, holes)``: labelled tissue, background components, holes.
TissueLabels = tuple[NDArray[Any], NDArray[Any], NDArray[Any]]

#: Sizes are in pixels of the downsampled masks.
#: Smallest hole kept as a hole; smaller background islands count as tissue.
MIN_SIZE_HOLE = 1500
#: Smallest background object kept for the tissue-edge distance map.
MIN_SIZE_EDGE = 500000
#: Percentile of a channel above which a pixel counts as dense intensity.
DENSE_INTENSITY_REGION_PERCENTILE = 97
#: Smallest dense-intensity region kept.
MIN_SIZE_DENSE_INTENSITY_REGION = 500


def _robust_background_stats(small0: NDArray[Any]) -> tuple[float, float] | None:
    """``(bg_median, robust_sd)`` of the background, estimated from NON-ZERO pixels
    (Otsu split on the non-zero values, below-threshold = background). None on a
    degenerate (empty / uniform) field."""
    arr = np.asarray(small0, dtype=np.float64)
    nz = arr[np.isfinite(arr) & (arr > 0)]
    if nz.size == 0 or float(nz.max()) == float(nz.min()):
        return None
    t = float(threshold_otsu(nz))
    bg = nz[nz < t]
    if bg.size == 0:
        bg = nz
    med = float(np.median(bg))
    mad = float(np.median(np.abs(bg - med)))
    rsd = 1.4826 * mad if mad > 0 else 1.0
    return med, rsd


def hysteresis_tissue_mask_with_guard(
    small0: NDArray[Any],
) -> tuple[NDArray[np.bool_], float | None, bool]:
    """Background-relative hysteresis tissue mask with a degeneracy guard.

    Returns ``(mask, low, ok)``:
      - mask: boolean tissue mask — pixels connected to a ``bg + 3*robSD`` seed,
        grown down to ``bg + 1*robSD``.
      - low: the grow threshold (``bg + 1*robSD``); callers build the background
        components (edge/hole distance maps) from ``small0 < low``.
      - ok: ``False`` when the field is degenerate / has no separable tissue.

    Guard (both required): foreground fraction in
    ``[TISSUE_HYST_GUARD_MIN_FG, TISSUE_HYST_GUARD_MAX_FG]`` AND class separation
    ``>= TISSUE_HYST_GUARD_MIN_SEP_SD`` background-SD.
    """
    stats = _robust_background_stats(small0)
    if stats is None:
        return np.zeros_like(small0, dtype=bool), None, False
    bg_med, rsd = stats
    low = bg_med + TISSUE_HYST_GROW_SD * rsd
    high = bg_med + TISSUE_HYST_SEED_SD * rsd
    arr = np.asarray(small0, dtype=np.float64)
    mask = apply_hysteresis_threshold(arr, low, high)
    fg_vals = arr[mask & np.isfinite(arr)]
    bg_vals = arr[(~mask) & np.isfinite(arr)]
    if fg_vals.size == 0 or bg_vals.size == 0:
        return mask, low, False
    fg_frac = float(np.mean(mask))
    bg_std = float(bg_vals.std())
    sep_sd = (float(fg_vals.mean()) - float(bg_vals.mean())) / bg_std if bg_std > 1e-9 else np.inf
    ok = (
        TISSUE_HYST_GUARD_MIN_FG <= fg_frac <= TISSUE_HYST_GUARD_MAX_FG
        and sep_sd >= TISSUE_HYST_GUARD_MIN_SEP_SD
    )
    return mask, low, ok


def drop_objects_smaller_than(labels: NDArray[np.integer], min_size: int) -> NDArray[np.integer]:
    """Remove labelled objects with fewer than `min_size` pixels; keep the rest."""
    # `max_size` removes objects of size <= max_size.
    return morphology.remove_small_objects(labels, max_size=min_size - 1)


def _label_tissue(thresh1: NDArray[np.bool_], thresh2: NDArray[np.bool_]) -> TissueLabels:
    """``(whole_sample, objects, holes)`` from a background and a tissue mask.

    Background components that do not touch the border and have at least
    ``MIN_SIZE_HOLE`` pixels are holes; smaller ones join the tissue.
    """
    objects = measure.label(thresh1)
    noborder = clear_border(objects)
    holes = drop_objects_smaller_than(noborder, MIN_SIZE_HOLE)
    small_objects = noborder ^ holes
    test_mask = measure.label(thresh2) + small_objects
    whole_sample = measure.label(test_mask > 0)
    return whole_sample, objects, holes


def compute_tissue_mask(small0: NDArray[Any]) -> TissueLabels:
    """Shared tissue-mask logic: the threshold + labelling.

    The threshold is background-relative HYSTERESIS (see
    hysteresis_tissue_mask_with_guard). The tissue mask keeps all foreground
    components.

    Returns ``(whole_sample, objects, holes)``:
      - whole_sample: labelled tissue mask. Empty when the guard rejects a
        degenerate / faint field (no separable tissue).
      - objects: labelled background components (``label(small0 < low)``, the
        hysteresis grow threshold) — callers that need the edge/distance map reuse
        this.
      - holes: labelled holes (border-cleared background components, small ones
        removed) — callers that need the hole distance map reuse this.
    """
    mask, low, ok = hysteresis_tissue_mask_with_guard(small0)
    if ok:
        thresh1 = small0 < low  # background (below the hysteresis grow threshold)
        thresh2 = mask  # tissue
    else:
        thresh1 = np.ones_like(small0, dtype=bool)
        thresh2 = np.zeros_like(small0, dtype=bool)
    return _label_tissue(thresh1, thresh2)


def compute_multistain_tissue_mask(
    small0: NDArray[Any], small1: NDArray[Any] | None, small2: NDArray[Any] | None
) -> TissueLabels:
    """Tissue EXTENT mask combining all available morphology stains.

    This builds a per-channel background-relative hysteresis mask (reusing
    hysteresis_tissue_mask_with_guard, so each channel is guarded against its OWN
    background) and ORs the channels that pass their guard. The union gets a
    foreground-fraction sanity check only.

    Used for tissue EXTENT / coverage ONLY. The DAPI-only mask (compute_tissue_mask)
    drives the focus/blur QC.

    Returns ``(whole_sample, objects, holes)`` like compute_tissue_mask. The union's
    own background components (``objects``/``holes``) are rebuilt from ``~union``.
    """
    union = None
    for ch in (small0, small1, small2):
        if ch is None:
            continue
        mask, _low, ok = hysteresis_tissue_mask_with_guard(ch)
        if ok:
            union = mask if union is None else (union | mask)
    if union is None:
        union = np.zeros_like(small0, dtype=bool)

    fg_frac = float(union.mean())
    if TISSUE_HYST_GUARD_MIN_FG <= fg_frac <= TISSUE_HYST_GUARD_MAX_FG:
        thresh1 = ~union  # background = everything outside the combined tissue
        thresh2 = union
    else:
        thresh1 = np.ones_like(small0, dtype=bool)
        thresh2 = np.zeros_like(small0, dtype=bool)
    return _label_tissue(thresh1, thresh2)


def _check_mask_shape(
    mask_shape: tuple[int, ...], image_shape: tuple[int, int], downsample_factor: int
) -> None:
    """Raise unless each mask side is the image side over *downsample_factor*, rounded.

    A pyramid level rounds down or up, so both ``floor`` and ``ceil`` fit.
    """
    fits = [{side // downsample_factor, -(-side // downsample_factor)} for side in image_shape]
    if len(mask_shape) != 2 or any(m not in f for m, f in zip(mask_shape, fits, strict=True)):
        raise ValueError(
            f"the tissue mask has shape {tuple(mask_shape)}; an image of "
            f"{image_shape[0]} x {image_shape[1]} down-sampled by {downsample_factor} needs "
            f"{sorted(fits[0])} x {sorted(fits[1])}"
        )


def per_tile_coverage(
    whole_sample: NDArray[Any],
    x1: NDArray[np.integer],
    x2: NDArray[np.integer],
    y1: NDArray[np.integer],
    y2: NDArray[np.integer],
    downsample_factor: int,
    *,
    image_shape: tuple[int, int],
) -> NDArray[np.float64]:
    """Per-tile tissue-coverage fraction for ROI tiles given in full-resolution coords,
    computed from a labelled `whole_sample` mask at `downsample_factor` resolution via a
    summed-area table. Returns a float array aligned to
    the x1/x2/y1/y2 arrays.

    Raises:
        ValueError: If the mask is not *image_shape* down-sampled by *downsample_factor*;
            the message names both shapes.
    """
    _check_mask_shape(np.shape(whole_sample), image_shape, downsample_factor)
    mask = np.asarray(whole_sample) > 0
    h, w = mask.shape
    ii = np.zeros((h + 1, w + 1), dtype=np.int64)
    ii[1:, 1:] = np.cumsum(np.cumsum(mask.astype(np.int64), axis=0), axis=1)
    r1 = np.clip(np.asarray(y1) // downsample_factor, 0, h)
    r2 = np.clip((np.asarray(y2) - 1) // downsample_factor + 1, 0, h)
    c1 = np.clip(np.asarray(x1) // downsample_factor, 0, w)
    c2 = np.clip((np.asarray(x2) - 1) // downsample_factor + 1, 0, w)
    area = np.maximum((r2 - r1) * (c2 - c1), 1)
    s = ii[r2, c2] - ii[r1, c2] - ii[r2, c1] + ii[r1, c1]
    return s.astype(np.float64) / area


def _sitk_image(mask: NDArray[np.generic]) -> sitk.Image:
    return sitk.GetImageFromArray(mask * 1 if mask.dtype == bool else mask)


def signed_distance_map(mask: NDArray[np.generic]) -> NDArray[np.float32]:
    """Signed Maurer distance of each pixel to the edge of the non-zero region.

    Euclidean, in pixels (no image spacing), not squared: 0 on the region's edge
    pixels, positive inside, negative outside.
    """
    distance = sitk.SignedMaurerDistanceMap(
        _sitk_image(mask), insideIsPositive=True, squaredDistance=False, useImageSpacing=False
    )
    return sitk.GetArrayFromImage(distance)


def fill_holes(mask: NDArray[np.generic]) -> NDArray[np.int64]:
    """The mask with every background region that does not touch the border filled.

    Pixels equal to 1 are foreground; a boolean mask counts True as 1.
    """
    return sitk.GetArrayFromImage(sitk.BinaryFillhole(_sitk_image(mask)))


def generate_tissue_mask(
    small0: NDArray[Any], small1: NDArray[Any] | None, small2: NDArray[Any] | None
) -> tuple[
    NDArray[Any],
    NDArray[Any],
    NDArray[Any],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[Any] | None,
    NDArray[np.float32] | None,
    NDArray[np.float32] | None,
]:
    """
    Generate tissue masks and distance maps from morphology images (cell/segmentation independent).

    Parameters:
    -----------
    small0, small1, small2 : numpy.ndarray
        Downsampled morphology images (DAPI, Boundary, Interior)

    Returns:
    --------
    tuple
        (whole_sample, holes, dense_intensity_regions, distance_map, distance_map2,
         multistain_whole_sample, multistain_distance_map, multistain_distance_map2)
        - whole_sample: Labeled DAPI tissue mask (drives focus/blur QC)
        - holes: Labeled holes mask (DAPI)
        - dense_intensity_regions: Labeled dense intensity regions mask
        - distance_map: Distance to edge map (DAPI)
        - distance_map2: Distance to nearest hole map (DAPI)
        - multistain_whole_sample: Labeled multi-stain tissue-EXTENT mask (DAPI OR Boundary
          OR Interior), or None on DAPI-only bundles. Drives the reported coverage / extent.
        - multistain_distance_map / multistain_distance_map2: edge / hole distance maps for
          the multi-stain mask (None on DAPI-only bundles)
    """
    whole_sample, objects, holes = compute_tissue_mask(small0)

    # Edge + distance maps.
    mask = drop_objects_smaller_than(objects, MIN_SIZE_EDGE)
    edge_sample = measure.label(mask)
    distance_map = signed_distance_map(edge_sample)
    distance_map2 = signed_distance_map(holes)

    # Detecting dense intensity regions — a pixel counts as artefact when it is
    # bright in ANY available channel. `small1` / `small2` are None for DAPI-only
    # bundles.
    #
    # The `.astype(np.int_)` turns that OR into a 0..3 count, and BinaryFillhole
    # treats only value 1 as foreground.
    t0 = np.percentile(small0, DENSE_INTENSITY_REGION_PERCENTILE)
    thresh_sum = (small0 >= t0).astype(np.int_)
    if small1 is not None:
        t1 = np.percentile(small1, DENSE_INTENSITY_REGION_PERCENTILE)
        thresh_sum = thresh_sum + (small1 >= t1).astype(np.int_)
    if small2 is not None:
        t2 = np.percentile(small2, DENSE_INTENSITY_REGION_PERCENTILE)
        thresh_sum = thresh_sum + (small2 >= t2).astype(np.int_)
    thresh_fill = fill_holes(thresh_sum > 0)
    objects_art = measure.label(thresh_fill)
    dense_intensity_regions = drop_objects_smaller_than(
        objects_art, MIN_SIZE_DENSE_INTENSITY_REGION
    )

    # Multi-stain tissue-EXTENT mask (DAPI OR Boundary OR Interior) + its edge/hole
    # distance maps, for the extent metrics and the extent figure. None on DAPI-only
    # bundles.
    if small1 is None and small2 is None:
        ms_whole_sample = ms_distance_map = ms_distance_map2 = None
    else:
        ms_whole_sample, ms_objects, ms_holes = compute_multistain_tissue_mask(
            small0, small1, small2
        )
        ms_edge = drop_objects_smaller_than(ms_objects, MIN_SIZE_EDGE)
        ms_distance_map = signed_distance_map(measure.label(ms_edge))
        ms_distance_map2 = signed_distance_map(ms_holes)

    return (
        whole_sample,
        holes,
        dense_intensity_regions,
        distance_map,
        distance_map2,
        ms_whole_sample,
        ms_distance_map,
        ms_distance_map2,
    )
