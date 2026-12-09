"""Blur classification of the ROIs: percentile threshold and Gaussian mixtures."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from savier.exceptions import InsufficientDataError
from savier.stats import ratio_percent

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


#: The tile columns the blur rules read; roi.py writes both.
FOCUS_COLUMN = "dapi_focus_score"
INTENSITY_COLUMN = "dapi_intensity"

#: Components and seed of both Gaussian mixtures: a blur and an in-focus component.
GMM_COMPONENTS = 2
GMM_SEED = 0


def _focus_feature(df: pd.DataFrame) -> NDArray[np.float64]:
    """The 1D GMM feature of the tiles: log1p of the raw focus score, as one column."""
    return np.log1p(df[FOCUS_COLUMN].to_numpy(dtype=np.float64)).reshape(-1, 1)


def _tissue_2d(df: pd.DataFrame, min_tissue_coverage: float) -> pd.Series:
    """The tissue tiles of the 2D GMM: ``tissue_coverage >= min_tissue_coverage``."""
    return df["tissue_coverage"] >= min_tissue_coverage


def _focus_features_2d(
    focus_scores: NDArray[np.float64], lap_vars: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The 2D GMM features: log1p of the focus score and of the Laplacian variance.

    A negative value counts as 0.
    """
    return np.column_stack(
        [np.log1p(np.maximum(focus_scores, 0.0)), np.log1p(np.maximum(lap_vars, 0.0))]
    )


def calculate_roi_blur_threshold(
    df_grid_roi: pd.DataFrame,
    intensity_threshold: float,
    focus_percentile: float,
) -> float:
    """
    Calculate tile blur detection threshold from raw focus scores.

    Exclude tiles with intensity < intensity_threshold, then calculate
    percentile from remaining tissue tiles.

    The threshold is applied to RAW focus scores (not normalized). Classification
    is: blurred if (focus_score <= threshold) OR (intensity < intensity_threshold)

    Parameters:
    -----------
    df_grid_roi : pandas DataFrame
        DataFrame with 'dapi_focus_score' (raw scores) and 'dapi_intensity'
    intensity_threshold : float
        Minimum intensity to include tiles in percentile calculation
    focus_percentile : float
        Percentile of raw scores to use as threshold

    Returns:
    --------
    float
        Threshold value in raw score units
    """
    intensity_col = INTENSITY_COLUMN

    focus_col = FOCUS_COLUMN

    tissue_rois = df_grid_roi[df_grid_roi[intensity_col] >= intensity_threshold]

    if len(tissue_rois) == 0:
        logger.warning(
            f"  Warning: No tiles with intensity >= {intensity_threshold}, using all tiles "
            "for threshold calculation"
        )
        tissue_rois = df_grid_roi

    raw_scores = tissue_rois[focus_col].to_numpy()

    threshold_raw = np.percentile(raw_scores, focus_percentile)

    return float(threshold_raw)


def fit_focus_gmm(
    df_grid_roi: pd.DataFrame,
    intensity_threshold: float,
) -> tuple[GaussianMixture, int]:
    """
    Fit a Gaussian Mixture Model (GMM) to tile focus scores from tissue tiles
    (intensity >= intensity_threshold) in log1p(focus score) space.

    The model learns 2 components that approximately correspond to:
    - Lower-focus (blurred) tiles
    - Higher-focus (in-focus) tiles

    This function does NOT classify tiles directly; it only returns the fitted GMM
    and identifies which component is the "blur" component (lower mean).

    Parameters
    ----------
    df_grid_roi : pandas.DataFrame
        DataFrame with at least:
        - 'dapi_focus_score'
        - 'dapi_intensity'
    intensity_threshold : float
        Minimum intensity to consider a tile as tissue.
        Tiles below this are excluded from GMM training.

    Returns
    -------
    gmm : sklearn.mixture.GaussianMixture
        GMM_COMPONENTS-component model (seed GMM_SEED) fitted on log1p(focus_score) of
        the tissue tiles.
    blur_component_idx : int
        Index of the GMM component corresponding to blurred tiles (lower mean).

    Raises
    ------
    InsufficientDataError
        Fewer tissue tiles than GMM components.
    """
    intensity_col = INTENSITY_COLUMN

    tissue_rois = df_grid_roi[df_grid_roi[intensity_col] >= intensity_threshold].copy()
    if len(tissue_rois) < GMM_COMPONENTS:
        raise InsufficientDataError(
            f"{len(tissue_rois)} tissue tile(s) with intensity >= {intensity_threshold}; "
            f"the GMM needs at least {GMM_COMPONENTS}."
        )

    x_log = _focus_feature(tissue_rois)

    gmm = GaussianMixture(
        n_components=GMM_COMPONENTS, covariance_type="full", random_state=GMM_SEED
    )
    with threadpool_limits(limits=1, user_api="blas"):
        gmm.fit(x_log)

    # The component with the lower mean is the blur component.
    means = gmm.means_.flatten()
    blur_component_idx = int(np.argmin(means))

    logger.info("  GMM focus model fitted on tissue tiles")
    logger.info(f"    Number of tissue tiles used: {len(tissue_rois)}")
    logger.info(f"    Component means (log1p focus): {means}")
    logger.info(f"    Blur component index: {blur_component_idx} (lower mean)")

    return gmm, blur_component_idx


def classify_roi_blur_by_threshold(
    df_grid_roi: pd.DataFrame,
    roi_threshold: float,
    intensity_threshold: float,
) -> pd.DataFrame:
    """
    Percentile-threshold fallback blur classification.

    Used when the 1D GMM fit fails (e.g. too few tissue tiles on a very dim
    sample). A tile is classified as blurred if its raw focus score is at or
    below ``roi_threshold`` OR its intensity is below ``intensity_threshold``.
    This produces the same columns as ``classify_roi_blur``:

    - 'blur_prob_gmm'    : NaN (no posterior probability without a GMM)
    - 'is_blurred_gmm'   : boolean, final classification
    - 'is_low_intensity' : boolean, intensity < intensity_threshold

    Parameters
    ----------
    df_grid_roi : pandas.DataFrame
        DataFrame with the columns 'dapi_focus_score' and 'dapi_intensity'.
    roi_threshold : float
        Raw focus-score threshold (from ``calculate_roi_blur_threshold``).
    intensity_threshold : float
        Tiles below this are auto-blurred.
    """
    df = df_grid_roi.copy()

    intensity_col = INTENSITY_COLUMN

    is_low_intensity = df[intensity_col] < intensity_threshold
    df["is_low_intensity"] = is_low_intensity
    df["blur_prob_gmm"] = np.nan
    df["is_blurred_gmm"] = (df[FOCUS_COLUMN] <= roi_threshold) | is_low_intensity

    total_rois = len(df)
    n_low_int = int(is_low_intensity.sum())
    n_blur = int(df["is_blurred_gmm"].sum())
    pct_low = ratio_percent(n_low_int, total_rois) if total_rois > 0 else 0.0
    pct_blur = ratio_percent(n_blur, total_rois) if total_rois > 0 else 0.0

    logger.info("  Percentile-threshold fallback blur classification completed")
    logger.info(f"    Total tiles: {total_rois}")
    logger.info(f"    Low-intensity tiles (auto-blurred): {n_low_int} ({pct_low:.1f}%)")
    logger.info(f"    Blurred tiles (threshold + intensity): {n_blur} ({pct_blur:.1f}%)")

    return df


def classify_roi_blur(
    df_grid_roi: pd.DataFrame,
    gmm: GaussianMixture,
    blur_component_idx: int,
    blur_prob_threshold: float,
    intensity_threshold: float,
) -> pd.DataFrame:
    """
    Classify each tile as blurred or in-focus using a fitted GMM and an intensity safeguard.

    Rules:
    ------
    - Tiles with intensity < intensity_threshold are always marked as blurred.
    - For tissue tiles (intensity >= threshold), use the GMM posterior probability
      of belonging to the "blur" component:
        - blur_prob = P(component == blur_component_idx | focus_score)
        - Tile is blurred if blur_prob > blur_prob_threshold.

    The classification is added, in new columns, to a copy of df_grid_roi:
    - 'blur_prob_gmm' : posterior probability of being blurred (NaN for low-intensity tiles)
    - 'is_blurred_gmm' : boolean, final classification combining intensity + GMM
    - 'is_low_intensity' : boolean, intensity < intensity_threshold

    Parameters
    ----------
    df_grid_roi : pandas.DataFrame
        DataFrame with at least:
        - 'dapi_focus_score'
        - 'dapi_intensity'
    gmm : sklearn.mixture.GaussianMixture
        Fitted GMM model from fit_focus_gmm()
    blur_component_idx : int
        Index of the GMM component corresponding to blurred tiles.
    blur_prob_threshold : float
        Threshold on posterior blur probability to classify a tile as blurred.
    intensity_threshold : float
        Intensity safeguard: tiles below this are auto-blurred.

    Returns
    -------
    df_grid_roi : pandas.DataFrame
        Input DataFrame with new columns:
        - 'blur_prob_gmm'
        - 'is_blurred_gmm'
        - 'is_low_intensity'
    """
    df = df_grid_roi.copy()

    intensity_col = INTENSITY_COLUMN

    is_low_intensity = df[intensity_col] < intensity_threshold
    df["is_low_intensity"] = is_low_intensity

    df["blur_prob_gmm"] = np.nan
    df["is_blurred_gmm"] = False

    tissue_mask = ~is_low_intensity
    if tissue_mask.any():
        x_log = _focus_feature(df.loc[tissue_mask])

        with threadpool_limits(limits=1, user_api="blas"):
            probs = gmm.predict_proba(x_log)
        blur_prob = probs[:, blur_component_idx]

        df.loc[tissue_mask, "blur_prob_gmm"] = blur_prob
        df.loc[tissue_mask, "is_blurred_gmm"] = blur_prob > blur_prob_threshold

    df.loc[is_low_intensity, "is_blurred_gmm"] = True

    total_rois = len(df)
    n_low_int = int(is_low_intensity.sum())
    n_blur = int(df["is_blurred_gmm"].sum())
    pct_blur = ratio_percent(n_blur, total_rois) if total_rois > 0 else 0.0

    logger.info("  GMM-based blur classification completed")
    logger.info(f"    Total tiles: {total_rois}")
    logger.info(
        f"    Low-intensity tiles (auto-blurred): {n_low_int} "
        f"({ratio_percent(n_low_int, total_rois):.1f}%)"
    )
    logger.info(f"    Blurred tiles (GMM + intensity): {n_blur} ({pct_blur:.1f}%)")

    return df


def fit_focus_gmm_2d(
    df_grid_roi: pd.DataFrame,
    min_tissue_coverage: float,
) -> tuple[GaussianMixture, int]:
    """
    Fit a 2D Gaussian Mixture Model (GMM) to tile focus scores using both
    focus score (std²/mean) and Laplacian variance as features.

    The model uses log1p-transformed features:
    - Feature 1: log1p(dapi_focus_score)
    - Feature 2: log1p(dapi_lap_var)

    Parameters
    ----------
    df_grid_roi : pandas.DataFrame
        DataFrame with at least:
        - 'dapi_focus_score'
        - 'dapi_lap_var' (Laplacian variance)
        - 'tissue_coverage'
    min_tissue_coverage : float
        Minimum 'tissue_coverage' to consider a tile as tissue. Tiles below this
        are excluded from GMM training.

    Returns
    -------
    gmm : sklearn.mixture.GaussianMixture
        GMM_COMPONENTS-component model (seed GMM_SEED) fitted on
        [log1p(focus_score), log1p(lap_var)] of the tissue tiles.
    blur_component_idx : int
        Index of the GMM component corresponding to blurred tiles (lower mean on the
        focus_score dimension).

    Raises
    ------
    InsufficientDataError
        Fewer tissue tiles than GMM components.
    """
    if "dapi_lap_var" not in df_grid_roi.columns:
        raise ValueError(
            "dapi_lap_var column not found. 2D GMM requires Laplacian variance. "
            "Make sure calculate_roi_focusscore() was used."
        )

    tissue_rois = df_grid_roi[_tissue_2d(df_grid_roi, min_tissue_coverage)].copy()
    if len(tissue_rois) == 0:
        raise InsufficientDataError(
            f"No tissue tiles with tissue_coverage >= {min_tissue_coverage}; cannot fit the 2D GMM."
        )

    focus_scores = tissue_rois[FOCUS_COLUMN].to_numpy(dtype=np.float64)
    lap_vars = tissue_rois["dapi_lap_var"].to_numpy(dtype=np.float64)

    valid_mask = ~(np.isnan(focus_scores) | np.isnan(lap_vars))
    if valid_mask.sum() < GMM_COMPONENTS:
        raise InsufficientDataError(
            f"{int(valid_mask.sum())} tissue tile(s) with finite focus and Laplacian "
            f"variance; the 2D GMM needs at least {GMM_COMPONENTS}."
        )

    x_2d = _focus_features_2d(focus_scores[valid_mask], lap_vars[valid_mask])

    gmm = GaussianMixture(
        n_components=GMM_COMPONENTS, covariance_type="full", random_state=GMM_SEED
    )
    with threadpool_limits(limits=1, user_api="blas"):
        gmm.fit(x_2d)

    # The blur component has the lower mean focus score (column 0).
    means_focus = gmm.means_[:, 0]
    blur_component_idx = int(np.argmin(means_focus))

    logger.info("  2D GMM focus model fitted on tissue tiles")
    logger.info(f"    Number of tissue tiles used: {valid_mask.sum()}")
    logger.info("    Component means (log1p focus_score, log1p lap_var):")
    for i, mean in enumerate(gmm.means_):
        logger.info(f"      Component {i}: [{mean[0]:.4f}, {mean[1]:.4f}]")
    logger.info(
        f"    Blur component index: {blur_component_idx} (lower mean on focus_score dimension)"
    )

    return gmm, blur_component_idx


def classify_roi_blur_2d(
    df_grid_roi: pd.DataFrame,
    gmm: GaussianMixture,
    blur_component_idx: int,
    blur_prob_threshold: float,
    min_tissue_coverage: float,
) -> pd.DataFrame:
    """
    Classify each tile as blurred or in-focus using a fitted 2D GMM.

    Uses both focus_score and Laplacian variance as features. The intensity does not
    gate the 2D class: a low-intensity tissue tile gets its GMM class.

    Rules:
    ------
    - Tissue is defined by tissue_coverage >= min_tissue_coverage.
    - Non-tissue tiles (low coverage / background) are marked as blurred.
    - Tissue tiles missing dapi_lap_var are marked as blurred (cannot use 2D GMM).
    - For tissue tiles with valid lap_var, use the 2D GMM posterior probability
      of belonging to the "blur" component:
        - blur_prob = P(component == blur_component_idx | focus_score, lap_var)
        - Tile is blurred if blur_prob > blur_prob_threshold.

    The classification is added, in new columns, to a copy of df_grid_roi:
    - 'blur_prob_gmm_2d' : posterior probability of being blurred (NaN for non-tissue or
      missing lap_var tiles)
    - 'is_blurred_gmm_2d' : boolean, the 2D GMM class, True for every non-tissue tile

    Parameters
    ----------
    df_grid_roi : pandas.DataFrame
        DataFrame with at least:
        - 'dapi_focus_score'
        - 'dapi_lap_var' (Laplacian variance)
        - 'tissue_coverage'
        - 'is_low_intensity' (from the 1D step; logged only)
    gmm : sklearn.mixture.GaussianMixture
        Fitted 2D GMM model from fit_focus_gmm_2d()
    blur_component_idx : int
        Index of the GMM component corresponding to blurred tiles.
    blur_prob_threshold : float
        Threshold on posterior blur probability to classify a tile as blurred.
    min_tissue_coverage : float
        Minimum 'tissue_coverage' to consider a tile as tissue.

    Returns
    -------
    df_grid_roi : pandas.DataFrame
        Input DataFrame with new columns:
        - 'blur_prob_gmm_2d'
        - 'is_blurred_gmm_2d'
    """
    df = df_grid_roi.copy()

    if "dapi_lap_var" not in df.columns:
        raise ValueError(
            "dapi_lap_var column not found. 2D GMM classification requires Laplacian variance."
        )

    is_low_intensity = df["is_low_intensity"]

    df["blur_prob_gmm_2d"] = np.nan
    df["is_blurred_gmm_2d"] = False

    # The tissue gate of fit_focus_gmm_2d. is_low_intensity does not gate blur.
    tissue_mask = _tissue_2d(df, min_tissue_coverage)
    has_lap_var = df["dapi_lap_var"].notna()
    valid_mask = tissue_mask & has_lap_var

    if valid_mask.any():
        focus_scores = df.loc[valid_mask, FOCUS_COLUMN].to_numpy(dtype=np.float64)
        lap_vars = df.loc[valid_mask, "dapi_lap_var"].to_numpy(dtype=np.float64)

        valid_data_mask = ~(np.isnan(focus_scores) | np.isnan(lap_vars))
        if valid_data_mask.sum() > 0:
            x_2d = _focus_features_2d(focus_scores[valid_data_mask], lap_vars[valid_data_mask])

            with threadpool_limits(limits=1, user_api="blas"):
                probs = gmm.predict_proba(x_2d)
            blur_prob = probs[:, blur_component_idx]

            valid_indices = df.index[valid_mask][valid_data_mask]
            df.loc[valid_indices, "blur_prob_gmm_2d"] = blur_prob
            df.loc[valid_indices, "is_blurred_gmm_2d"] = blur_prob > blur_prob_threshold

    # Non-tissue tiles and tissue tiles without lap_var are blurred.
    df.loc[~tissue_mask, "is_blurred_gmm_2d"] = True

    missing_lap_var = ~has_lap_var & tissue_mask
    df.loc[missing_lap_var, "is_blurred_gmm_2d"] = True

    total_rois = len(df)
    n_low_int = int(is_low_intensity.sum())
    n_missing_lap = int(missing_lap_var.sum())
    n_blur = int(df["is_blurred_gmm_2d"].sum())
    pct_blur = ratio_percent(n_blur, total_rois) if total_rois > 0 else 0.0

    logger.info("  2D GMM-based blur classification completed")
    logger.info(f"    Total tiles: {total_rois}")
    logger.info(
        f"    Low-intensity tiles (not a 2D GMM gate): {n_low_int} "
        f"({ratio_percent(n_low_int, total_rois):.1f}%)"
    )
    if n_missing_lap > 0:
        logger.info(
            f"    Tiles missing lap_var (auto-blurred): {n_missing_lap} "
            f"({ratio_percent(n_missing_lap, total_rois):.1f}%)"
        )
    logger.info(f"    Blurred tiles (2D GMM + non-tissue): {n_blur} ({pct_blur:.1f}%)")

    return df


class TileBlur(NamedTuple):
    """The tile blur classes and the models behind them, from :func:`classify_tile_blur`.

    A model and its blur component index are both None when that GMM was not fitted.
    """

    blur_component_idx: int | None
    blur_component_idx_2d: int | None
    df_grid_roi: pd.DataFrame
    gmm: GaussianMixture | None
    gmm_2d: GaussianMixture | None
    roi_threshold: float


def classify_tile_blur(
    *,
    blur_prob_threshold: float,
    min_tissue_coverage: float,
    roi_focus_score_percentile: float,
    roi_intensity_threshold: float,
    df_grid_roi: pd.DataFrame,
) -> TileBlur:
    """Percentile blur threshold of the tiles, then their 1D and 2D Gaussian-mixture blur
    classes."""
    logger.info("Calculating tile blur threshold...")
    roi_threshold = calculate_roi_blur_threshold(
        df_grid_roi,
        intensity_threshold=roi_intensity_threshold,
        focus_percentile=roi_focus_score_percentile,
    )
    logger.info(f"  Calculated threshold: {roi_threshold:.2f} (raw score units)")
    logger.info(f"  Intensity threshold: {roi_intensity_threshold}")

    # Too few tissue tiles for the 1D GMM: the percentile threshold classifies the tiles.
    logger.info("Fitting 1D GMM model for tile focus scores...")
    gmm: GaussianMixture | None
    blur_component_idx: int | None
    try:
        gmm, blur_component_idx = fit_focus_gmm(
            df_grid_roi,
            intensity_threshold=roi_intensity_threshold,
        )
        logger.info("Classifying tiles (1D GMM)...")
        df_grid_roi = classify_roi_blur(
            df_grid_roi,
            gmm=gmm,
            blur_component_idx=blur_component_idx,
            blur_prob_threshold=blur_prob_threshold,
            intensity_threshold=roi_intensity_threshold,
        )
    except InsufficientDataError as e:
        logger.warning(f"  Warning: 1D GMM not fitted: {e}")
        logger.info("  Using percentile-threshold fallback for 1D blur classification")
        gmm = None
        blur_component_idx = None
        df_grid_roi = classify_roi_blur_by_threshold(
            df_grid_roi,
            roi_threshold=roi_threshold,
            intensity_threshold=roi_intensity_threshold,
        )
    n_blurred = int(df_grid_roi["is_blurred_gmm"].sum())
    n_in_focus = int((~df_grid_roi["is_blurred_gmm"]).sum())
    logger.info(f"  Blurred: {n_blurred:,}, In-focus: {n_in_focus:,} (1D GMM)")

    gmm_2d: GaussianMixture | None = None
    blur_component_idx_2d: int | None = None
    logger.info("\nFitting 2D GMM model (focus_score + Laplacian variance)...")
    try:
        gmm_2d, blur_component_idx_2d = fit_focus_gmm_2d(
            df_grid_roi,
            min_tissue_coverage=min_tissue_coverage,
        )
        logger.info("Classifying tiles (2D GMM)...")
        df_grid_roi = classify_roi_blur_2d(
            df_grid_roi,
            gmm=gmm_2d,
            blur_component_idx=blur_component_idx_2d,
            blur_prob_threshold=blur_prob_threshold,
            min_tissue_coverage=min_tissue_coverage,
        )
        n_blurred_2d = int(df_grid_roi["is_blurred_gmm_2d"].sum())
        n_in_focus_2d = int((~df_grid_roi["is_blurred_gmm_2d"]).sum())
        logger.info(f"  Blurred: {n_blurred_2d:,}, In-focus: {n_in_focus_2d:,} (2D GMM)")
    except InsufficientDataError as e:
        logger.warning(f"  Warning: 2D GMM not fitted: {e}")
        logger.info("  Continuing with 1D GMM results only")
        gmm_2d = None
        blur_component_idx_2d = None
    return TileBlur(
        blur_component_idx, blur_component_idx_2d, df_grid_roi, gmm, gmm_2d, roi_threshold
    )


def blur_threshold_config(
    blur: TileBlur,
    *,
    blur_prob_threshold: float,
    focus_percentile: float,
    intensity_threshold: float,
) -> dict[str, Any]:
    """The tile blur rules and fitted models of ``roi_blur_threshold.json``.

    *blur* is a :func:`classify_tile_blur` result; the three cuts are the ones it used.
    """
    df_grid_roi, gmm, gmm_2d = blur.df_grid_roi, blur.gmm, blur.gmm_2d
    blur_component_idx, blur_component_idx_2d = blur.blur_component_idx, blur.blur_component_idx_2d
    roi_threshold = blur.roi_threshold
    total_rois_gmm = int(len(df_grid_roi))
    n_blurred_gmm = int(df_grid_roi["is_blurred_gmm"].sum())
    pct_blurred_gmm = ratio_percent(n_blurred_gmm, total_rois_gmm) if total_rois_gmm > 0 else 0.0

    threshold_config: dict[str, Any] = {
        "roi_focus_score_threshold": float(roi_threshold),
        "roi_intensity_threshold": float(intensity_threshold),
        "roi_focus_score_percentile": float(focus_percentile),
        "threshold_method": (
            "Percentile of tissue-tile focus scores (intensity >= threshold), "
            "plus a fixed intensity threshold"
        ),
        "units": {
            "roi_focus_score_threshold_percentile": "raw score units",
            "roi_intensity_threshold": "raw pixel intensity (16-bit, 0-65535)",
            "component_means_log1p_focus": "log1p(raw focus score)",
        },
    }

    # gmm is None when the 1D GMM did not fit; the percentile threshold then classified
    # the tiles.
    if gmm is not None:
        assert blur_component_idx is not None  # classify_tile_blur sets both or neither
        threshold_config["gmm_1d"] = {
            "n_components": int(gmm.n_components),
            "blur_component_index": int(blur_component_idx),
            "component_means_log1p_focus": [float(m) for m in gmm.means_.flatten()],
            "component_weights": [float(w) for w in gmm.weights_.flatten()],
            "blur_prob_threshold": float(blur_prob_threshold),
            "fraction_rois_blurred_gmm": float(pct_blurred_gmm),
            "features": ["log1p(dapi_focus_score)"],
        }
    else:
        threshold_config["gmm_1d"] = {
            "status": "fallback",
            "method": "percentile_threshold",
            "roi_focus_score_threshold": float(roi_threshold),
            "blur_prob_threshold": float(blur_prob_threshold),
            "fraction_rois_blurred_gmm": float(pct_blurred_gmm),
            "features": ["dapi_focus_score <= roi_focus_score_threshold"],
        }

    if "is_blurred_gmm_2d" in df_grid_roi.columns and gmm_2d is not None:
        n_blurred_gmm_2d = int(df_grid_roi["is_blurred_gmm_2d"].sum())
        pct_blurred_gmm_2d = (
            ratio_percent(n_blurred_gmm_2d, total_rois_gmm) if total_rois_gmm > 0 else 0.0
        )
        assert blur_component_idx_2d is not None  # classify_tile_blur sets both or neither
        threshold_config["gmm_2d"] = {
            "n_components": int(gmm_2d.n_components),
            "blur_component_index": int(blur_component_idx_2d),
            "component_means": [[float(m[0]), float(m[1])] for m in gmm_2d.means_],
            "component_weights": [float(w) for w in gmm_2d.weights_.flatten()],
            "blur_prob_threshold": float(blur_prob_threshold),
            "fraction_rois_blurred_gmm": float(pct_blurred_gmm_2d),
            "features": ["log1p(dapi_focus_score)", "log1p(dapi_lap_var)"],
        }
        threshold_config["units"]["component_means_2d"] = "[log1p(focus_score), log1p(lap_var)]"

    return threshold_config
