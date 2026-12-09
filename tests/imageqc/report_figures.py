"""The figures the image QC report embeds, as ``figures/<name>.png``, in report order."""

from __future__ import annotations

#: A default run writes exactly these figures, and the report embeds them in this order.
FIGURES = (
    "morphology_overview",
    "imageqc_masks",
    "distance_maps",
    "grid_roi_focus_heatmap",
    "roi_focus_vs_intensity",
    "roi_focus_distribution_tissue",
    "intensity_assessment",
    "snr_heatmap",
    "cross_section_concordance",
    "intensity_transcript_correlation",
    "nuclear_texture_vs_transcripts_log",
    "dapi_intensity_vs_transcripts_log",
    "boundary_intensity_vs_transcripts_log",
    "intrna_intensity_vs_transcripts_log",
    "gmm_focus_vs_transcripts",
    "cell_flagged_maps",
    "nuclear_texture_proportions",
    "tile_blur_proportions_roi",
)
