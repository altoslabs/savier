"""Prose of the image QC report: section explanations and reading guides.

The text is :class:`~savier.report.blocks.Text` markup. Fields in braces are filled
with :meth:`str.format` from the grading block or the metrics before the text is
shown.
"""

from __future__ import annotations

S1_EXPLAIN = (
    "QC results consolidated at sample level. Each category takes the worst verdict of the "
    "rows named below; the other rows of its section are context and do not change it.\n"
    "\n"
    "- **Morphology** — tissue-mask status, tissue coverage, edge-zone burden, hole-area "
    "burden, usable tissue, largest low-quality zone (see [Section 2.1](#sec-2-1)).\n"
    "- **Focus** — tiles in focus only (see [Section 3.2](#sec-3-2)). The focus score median, "
    "the focus-Laplacian correlation and the GMM component separation are context.\n"
    "- **Stain intensity** — the overall intensity row: WARN when a channel has too many tissue "
    "tiles, or a mean, below its intensity floor; FAIL when the tissue mask failed (see "
    "[Section 3.3](#sec-3-3)).\n"
    "- **Signal-to-noise** — every image-, transcript- and slide-level signal-to-noise part "
    "that has a verdict (see [Section 3.4](#sec-3-4)).\n"
    "- **Cell quality** — low nuclear texture, blurry cells (GMM), cells in optically dense "
    "regions, and WARN for a tile-blurriness cluster outlier (see [Section 4](#sec-4), when "
    "segmentation is available). The per-channel low-intensity rows are context.\n"
)

S1_HELP = (
    "**Status logic** — each row is the *worst* PASS / WARN / FAIL of the rows that the "
    "explanation above names for it. Components that aren’t available (typically optional "
    "dependencies or missing inputs) display as N/A and don’t affect the consolidated status. The "
    "scorecard is a triage tool — always cross-check with the relevant section before acting.\n"
    "\n"
    "- An all-PASS scorecard indicates no flagged metrics; still review the per-section figures "
    "and tissue-specific caveats before treating the slide as passed.\n"
    "- One or two WARN/FAIL rows: consult the linked section to determine whether the failure "
    "reflects sample quality, which warrants action, or tissue context, which can be noted without "
    "further action.\n"
    "- Many WARN/FAIL rows: likely a systemic issue (registration, mounting, optical setup); "
    "review the logs and inputs before re-running downstream steps.\n"
    "- A FAIL on Morphology with a WARN on Intensity but a PASS on Focus is often a tissue / "
    "sample issue rather than imaging — check tissue-type caveats in [Section 2.1](#sec-2-1) "
    "first. (Intensity is advisory and never FAILs on its own.)\n"
    "\n"
    "A FAIL status doesn’t always mean a failed experiment — many verdicts are tissue-context "
    "dependent. For example, lung tissue naturally produces a high hole-area burden and lower "
    "focus scores around airways and bronchioles, which reflect biological structure (lumens, "
    "sparse parenchyma) rather than imaging defects. Always cross-check failing rows against the "
    "tissue-specific caveats in the linked section before treating the slide as bad.\n"
)

S2_EXPLAIN = (
    "**Summary table metrics**\n"
    "\n"
    "- **Edge-zone burden** — fraction of tissue tiles whose centroid lies within ~{edge_band_um} "
    "µm of the outer tissue boundary. High values indicate edge-dominated samples. **Advisory "
    "only: PASS / WARN, never FAIL.** Edge fraction is highly tissue-variable, sparse or branching "
    "tissues (lung, intestine, lymph node) legitimately sit high, so a WARN here flags the sample "
    "for review rather than indicating poor quality. (The WARN cut sits just above the per-tissue "
    "p90 of a 160+ sample cohort.)\n"
    "- **Hole-area burden** — fraction of tissue tiles within ~{hole_band_um} µm of an internal "
    "hole/void; high values suggest tears, gaps, or many small voids spread through the tissue. "
    "**Advisory only: PASS / WARN, never FAIL.** Hole burden is highly tissue-variable, lumen-rich "
    "tissues (lung airways, blood vessels, glandular ducts) produce high hole-adjacency by design, "
    "so a WARN is biologically expected for them, not an artefact call. (The WARN cut clears the "
    "lung tissue tail of the cohort.)\n"
    "- **Usable tissue** — fraction of tissue tiles (≥ {min_coverage} tissue coverage) that are "
    "neither blurry (GMM) nor at a DAPI intensity below {dapi_floor}. Dominated by blurry-tile "
    "rate — most tissue tiles have a DAPI intensity of {dapi_floor} or more, so usable ≈ 1 − "
    "blurry fraction. **Advisory (WARN only, no FAIL):** usable is partly intensity-confounded for "
    "dim tissue, so a low value flags the sample for review rather than failing it. Thresholds: "
    "PASS ≥ {usable_warn_pct}%, WARN < {usable_warn_pct}%.\n"
    "- **Largest contiguous low-quality zone** — fraction of tissue tiles occupied by the largest "
    "single connected region of low-quality tiles (blurry (GMM), or a DAPI intensity below "
    "{dapi_floor}; tiles with a tissue coverage above 0 and below {min_coverage} count as blurry "
    "because the blur model labels them so), 4-neighbour connectivity. High values indicate a "
    "spatially concentrated artefact (fold, chip, shadow, coverslip defect) rather than diffuse "
    "degradation. Threshold: FAIL > {cluster_zone_fail}%.\n"
    "\n"
    "**Visualisations**\n"
    "\n"
    "- **Stainings** — view of DAPI, Boundary, and IntRNA channels (the optically dense region map "
    "lives in the Masks panel).\n"
    "- **Masks** — view of the three mask products this analysis uses: tissue extent, holes in "
    "sample, and optically dense regions.\n"
    "- **Distance to edge and holes** — two-panel map showing per-location distance to the nearest "
    "outer tissue boundary (left) and to the nearest internal void/hole (right). Both panels "
    "rendered in µm and masked to the tissue extent from all stains (DAPI, Boundary, IntRNA), the "
    "same mask shown in the Masks panel.\n"
)

S2_HELP = (
    "**Stainings**\n"
    "\n"
    "This is a **whole-slide overview** at low resolution; individual cells, nuclei or "
    "membrane outlines are *not* resolvable here. It shows where signal is present across the "
    "slide and how evenly it is distributed.\n"
    "\n"
    "- *DAPI:* total tissue extent and overall staining uniformity — expect signal that traces "
    "the full tissue with broadly even intensity. Watch for missing regions, large dim "
    "patches, or hard intensity gradients across the slide.\n"
    "- *Boundary:* regional membrane-stain coverage and intensity — expect signal co-located "
    "with DAPI tissue extent. A blank or near-blank panel can reflect (a) the channel missing "
    "or mis-aligned, (b) a staining failure (antibody cocktail didn’t bind / wash properly), "
    "or (c) genuinely sparse target biology — Boundary targets epithelial / immune membranes "
    "and is expected to be dim in brain and other tissues lacking these cell types (see "
    "[Section 3.3](#sec-3-3) for the tissue-specific caveat).\n"
    "- *IntRNA:* slide-scale IntRNA intensity — expect coverage that broadly tracks the DAPI "
    "footprint with some biologically expected heterogeneity (white matter, adipose and "
    "necrotic regions are dim; epithelium and pancreas are bright).\n"
    "\n"
    "**Masks**\n"
    "\n"
    "A three-panel view of the labelled mask products. In each panel the **coloured regions "
    "are the labelled features**; the dark background is everything *not* in that mask.\n"
    "\n"
    "- *Tissue mask:* coloured regions are detected tissue, found using all available stains "
    "(DAPI, plus Boundary and Interior when the slide has them), so the mask reflects tissue "
    "extent. Tissue extent metrics (coverage, edge and hole burden) use this combined mask. "
    "Focus, blur and usable-tissue metrics are computed on the DAPI nuclei mask instead, "
    "because they judge nuclear sharpness and would be misled by tissue that has few nuclei. "
    "On single-stain slides both masks are the DAPI mask.\n"
    "- *Holes in sample:* coloured regions are internal voids inside the tissue mask — tears, "
    "gaps, folds, or detached patches excluded from analysis. Multiple separate holes appear "
    "as separate colours.\n"
    "- *Optically dense regions:* coloured regions are unusually bright zones (folds, edge "
    "bleed, debris, coverslip contamination) — regions of unusually high pixel intensity not "
    "attributable to tissue staining.\n"
    "\n"
    "Unexpected mask shapes — missing tissue, spurious holes, oversized artefact regions — "
    "often account for anomalous downstream values; check the masks before interpreting the "
    "metrics.\n"
    "\n"
    "**Distance to edge and holes**\n"
    "\n"
    "- Yellow / bright regions are far from edges or holes — generally reliable tissue with "
    "good signal support.\n"
    "- Dark purple regions on the **left panel** are near edges (partial tissue, sectioning "
    "artefacts, weak signal); on the **right panel** they are near holes (potential "
    "environmental effects on nearby cells). The thin black line in both panels marks the "
    "tissue mask boundary.\n"
    "- Cells within ~40–85 µm of the edge are often excluded from downstream analysis.\n"
    "- Biological holes (blood vessels, airways, glandular lumens) may be expected; technical "
    "holes (tears, folds, processing damage) should be flagged for exclusion.\n"
    "- If poor focus / intensity failures align with dark regions in either panel, this "
    "usually reflects edge effects or local structural artefacts rather than whole-slide "
    "failure.\n"
)

S3_1_EXPLAIN = (
    "**Tile grid parameters**\n"
    "\n"
    "- **Tile size (px / µm)** — square tile edge length in pixels, plus the µm equivalent (the "
    "Xenium morphology base resolution is 0.2125 µm/pixel).\n"
    "- **Total tiles** — count of tiles laid over the capture area before any tissue masking.\n"
    "\n"
    "**Tissue coverage statistics**\n"
    "\n"
    "- **Tissue tiles** — count of tiles overlapping the tissue mask. Focus and blur metrics are "
    "computed on the DAPI nuclei tiles (those at least {min_coverage} covered by DAPI tissue); "
    "tissue extent (coverage below) uses all available stains.\n"
    "- **Tissue mask generation status** — PASS or FAIL from the mask-generation step. FAIL means "
    "no tissue mask was produced and downstream tissue-filtered metrics are unavailable.\n"
    "- **Mean tissue coverage per tile** — average fractional coverage across all tiles, "
    "continuous in [0, 1], computed from all available stains (DAPI plus Boundary and Interior "
    "when present), so it reflects true tissue extent including nuclei-sparse tissue. **Advisory "
    "(WARN only, no FAIL):** low values indicate small / partial or sparse sections, which is "
    "tissue geometry / biology rather than a data-quality failure (a genuinely empty slide is "
    "caught by the tissue-mask gate). A WARN carries an expandable biology caveat.\n"
)

S3_1_HELP = (
    "**Tile grid sanity checks**\n"
    "\n"
    "- Tile size much smaller than expected cell diameter → metrics may be noisy at the tile "
    "level; cell-level metrics in [Section 4](#sec-4) carry more weight.\n"
    "- Mean tissue coverage per tile gives a rough sense of how much of the capture area is "
    "empty / off-sample — low values indicate small or partial tissue sections relative to the "
    "capture window.\n"
)

S3_2_EXPLAIN = (
    "**Summary table metrics**\n"
    "\n"
    "- **Tiles in focus** — primary slide-level verdict. The percentage of tissue tiles classified "
    "as in-focus, where the classification comes from a two-component Gaussian Mixture Model on "
    "focus score and Laplacian variance. The GMM is trained on tissue tiles only and classifies "
    "each tile by posterior probability. Higher in-focus % is better; samples with large "
    "out-of-focus regions lose transcripts and disrupt segmentation. Brain samples often show "
    "elevated blurriness rates because lower DAPI contrast in neural nuclei mimics the dim-tissue "
    "side of the bimodality (biology-confounded — cross-check the per-channel intensity "
    "correlation in [Section 4.4.a](#sec-4-4-a) before treating brain values as a quality fail).\n"
    "- **Focus score median (tissue tiles)** — per-tile DAPI image contrast (high = sharp, "
    "in-focus tissue; low = flat or out-of-focus), summarised as the median across tissue tiles. "
    "The underlying formula is **CCFS** (Coefficient of Contrast Focus Score: variance ÷ mean of "
    "pixel intensities in a region), measuring image focus — low values indicate optical "
    "blurriness.\n"
    "- **Median Laplacian variance** (informational) — the median value of **Laplacian variance** "
    "(variance of an edge-detection filter’s output: high when sharp edges exist, low when the "
    "image is smooth or blurry) across tissue tiles. Informational: no verdict uses it on its own. "
    "Laplacian variance scales with image brightness "
    "(roughly the square of it), so an absolute floor is unreliable on dim sections; the GMM above "
    "already uses Laplacian variance as one of its two features.\n"
    "- **Focus-Laplacian correlation (Spearman)** — rank correlation between per-tile CCFS and "
    "per-tile Laplacian — two independent sharpness measures. High values indicate the two metrics "
    "agree, giving a reliable focus call; low values indicate they disagree, so one metric may be "
    "responding to intensity gradients or saturation rather than focus. `N/A` when the slide is "
    "uniformly sharp (low CV on both metrics).\n"
    "- **2D GMM Laplacian component separation** — Cohen’s *d* between the two GMM components on a "
    "`log(1 + Laplacian variance)` scale. PASS → blurry/in-focus split is meaningful; WARN → "
    "interpret cautiously; FAIL → heavy overlap, don’t use blurry (GMM) % alone. Tissues with "
    "diffuse morphology (brain neuropil, adipose) often show reduced separation even when imaging "
    "is fine.\n"
    "\n"
    "**Visualisations**\n"
    "\n"
    "- **Spatial focus-score map** — per-tile focus score laid out spatially across the Xenium "
    "region.\n"
    "- **Focus – DAPI intensity dependence** — per-tile focus score vs mean DAPI brightness.\n"
    "- **Focus score distribution** — histogram of focus scores across the tiles with more than "
    "{tile_coverage_pct} tissue coverage. The histogram x-axis and the Focus-vs-DAPI-intensity "
    "scatter both use a *normalised* focus score (RobustScaler) for cross-run comparability; the "
    "spatial map uses *raw* CCFS computed on raw camera counts (16-bit ADU).\n"
)

S3_2_HELP = (
    "**Spatial focus-score map**\n"
    "\n"
    "- Relatively uniform warm colours across tissue → consistently sharp imaging.\n"
    "- Large contiguous cool regions → systematic defocus (optical tilt, stage drift, tissue "
    "fold).\n"
    "- Gradients from sharp to soft → uneven tissue thickness, mounting issues, or optical "
    "field curvature.\n"
    "- Edge-only dips are common and usually reflect partial-tissue tiles rather than genuine "
    "blurriness.\n"
    "\n"
    "**Focus - DAPI intensity dependence**\n"
    "\n"
    "- No correlation (cloud) → focus and intensity independent; image quality is not "
    "confounded by signal level.\n"
    "- Positive correlation → dim tiles are also out of focus; understained areas may coincide "
    "with physical defocus.\n"
    "- A distinct low-intensity / low-focus cluster usually marks background or partial-tissue "
    "tiles that should be excluded by the tissue gate.\n"
    "\n"
    "**Focus score distribution**\n"
    "\n"
    "- **Single tight peak** → most tiles have similar focus — uniformly sharp (or uniformly "
    "blurry); check absolute value to distinguish.\n"
    "- **Long left tail** → a minority of tiles are notably softer; check the spatial heatmap "
    "to see if they cluster (localised) or scatter (noise).\n"
    "- **Bimodal** → two distinct populations — genuine blurry/in-focus split; check the "
    "component-separation metric in the summary table.\n"
)

S3_3_EXPLAIN_HEAD = (
    "**Per-channel metrics** (DAPI, Boundary, IntRNA).\n"
    "\n"
    "- **Status** — intensity is **advisory (WARN only, no FAIL)**: brightness does not track "
    "data quality, especially after XOA 4.0, so a dim sample is flagged for review, never "
    "failed on intensity alone. Flagged **WARN** when the below-floor % exceeds the WARN "
    "cutoff *or* the mean tile intensity itself falls below the intensity floor.\n"
    "- **Mean intensity** — average raw signal in 16-bit counts across tissue tiles.\n"
    "- **Intensity floor** — per-channel value below which a tile is counted as “below floor”. "
    "The floor is **XOA-version-specific** (XOA 4.0 images are much dimmer than 3.x), selected "
    "from the bundle’s analysis software version.\n"
    "- **Percentage of tissue tiles below threshold** — fraction of tissue tiles whose mean "
    "signal falls below the per-channel intensity floor.\n"
    "- **Mask-independent stain p99 (whole grid)** — the 99th-percentile per-tile intensity "
    "per channel, computed over the **whole tile grid with no tissue mask**, so it survives a "
    "tissue-mask-generation failure (when the masked metrics above read N/A). It is a "
    "**diagnostic, not a gate**: its Status mirrors the tissue-mask flag, and the values "
    "explain *why* a mask failed — a collapsed p99 across channels means the stain was too dim "
    "to detect tissue (e.g. faint skin), while a healthy p99 means the stain was fine and the "
    "mask failed on tissue geometry (a structural detection failure). It is **not a numeric "
    "floor** — an absolute p99 does not separate mask-PASS from mask-FAIL across the cohort, "
    "so it is read for cause, not used to pass/fail.\n"
    "\n"
    "**Threshold rationale** — defaults are tuned **per channel** to tolerate biologically "
    "expected heterogeneity (acellular stroma, adipose, necrotic areas, vessel-rich regions) "
    "where many tissue-overlapping tiles can be genuinely dim.\n"
)

S3_3_EXPLAIN_TAIL = (
    "Review against tissue context: the appropriate stringency varies significantly by tissue "
    "type and by channel, as described below.\n"
    "\n"
    "- **Boundary** is the most tissue-dependent channel and the most problematic in brain. "
    "The boundary stain cocktail (ATP1A1, E-Cadherin, CD45) targets epithelial and immune cell "
    "membranes. Brain parenchyma contains very few of these cell types across most regions — "
    "neurons, astrocytes, oligodendrocytes, and microglia do not express these markers in a "
    "way that produces clean membrane signal. Consequently, boundary stain is expected to be "
    "genuinely sparse and dim in brain tissue; this reflects biology, not assay failure. "
    "Flagging brain boundary tiles as poor quality based on standard thresholds is likely to "
    "produce false positives. Thresholds for this channel should be relaxed when processing "
    "brain samples, and QC failures here interpreted with caution.\n"
    "- **IntRNA (18S)** signal is diffuse in brain due to the complex morphology of neural "
    "cells: cytoplasmic RNA is distributed across long axonal and dendritic processes rather "
    "than concentrated in the soma. This causes 18S signal to appear fragmented and "
    "low-contrast on a per-tile basis even in well-stained tissue. Dim tiles in this channel "
    "should not be interpreted as staining failure without corroborating evidence from the "
    "other channels.\n"
)

S3_3_HELP = (
    "**Stain intensity histogram + heatmap**\n"
    "\n"
    "- A WARN on DAPI is the most actionable: weak DAPI undermines segmentation and propagates "
    "downstream. (Intensity is advisory only — it never hard-fails a sample.)\n"
    "- A WARN on Boundary or IntRNA in isolation is often tissue-driven; cross-check with the "
    "tissue composition you expect.\n"
    "\n"
    "**Intensity assessment figure**\n"
    "\n"
    "- Look for channels that are globally too dim, heavily saturated, or spatially "
    "inconsistent.\n"
    "- Use this figure and table to establish whether weak or uneven staining could affect "
    "downstream analysis — most notably cell segmentation.\n"
    "- Spatial patchiness (one area noticeably dimmer) often points to uneven illumination or "
    "tissue thickness — distinguish from sample-wide failures.\n"
)

S3_4_EXPLAIN = (
    "*dB = decibel, a logarithmic unit for expressing ratios. This analysis uses the amplitude "
    "convention `20·log₁₀(signal/noise)`, so +6 dB ≈ 2× signal, +20 dB ≈ 10× signal.*\n"
    "\n"
    "**Image SNR (tile quartile, dB)** — image-only contrast across the slide. All tissue "
    "tiles are sorted by their mean DAPI intensity, then split into the brightest 25% "
    "(foreground) and dimmest 25% (background). The score is `20·log₁₀(mean_top_quartile / "
    "std_bottom_quartile)`. Using quartile splits limits the influence of a few outlier tiles. "
    "Higher value = brighter tissue stands out more cleanly from dim regions.\n"
    "*Best used for:* slide-wide staining homogeneity and cross-sample comparison — it’s a "
    "single global aggregate and will **not** flag localised problems (use the "
    "Negative-control spatial uniformity metric and the SNR spatial heatmap for those).\n"
    "\n"
    "**Image SNR (Otsu split)** — same dB-like scoring as above, but the foreground/background "
    "split is done *per tile* on the tile’s own pixels, not across the slide. Otsu’s method "
    "picks a histogram cut-point that maximises separation between dim and bright pixels in "
    "that tile, then `20·log₁₀(mean_signal_pixels / std_background_pixels)` is computed. The "
    "slide-level value is the median across tiles. Same dB thresholds as above.\n"
    "*Best used for:* per-tile contrast quality under uneven staining — adapting the split to "
    "each tile’s local distribution is more tolerant of inter-tile intensity variation than "
    "the global tile-quartile metric, so it surfaces problems that are visible *within* tiles "
    "rather than just *between* them. Median-across-tiles still aggregates the slide; for rare "
    "localised artefacts use the Negative-control spatial uniformity metric below.\n"
    "\n"
    "**Transcript SNR (per tile)** — molecular SNR from decoded transcripts (not pixel "
    "intensity). Each decoded spot is assigned to a tile by its xy coordinates. Per tile, two "
    "quantities: `real / negative` (target-to-noise ratio) and `negative / total` "
    "(negative-probe burden). Slide-level uses the median across tiles. *Best used for:* "
    "catching molecular-side decoding problems independent of imaging quality — a slide can "
    "have high optical quality yet decode poorly (or the reverse); the image-based SNRs above "
    "do not capture this difference.\n"
    "\n"
    "**Negative-control spatial uniformity** — checks whether the negative-probe burden is "
    "spread evenly across the slide. Two measurements: - *Quadrant spread* (always computed): "
    "tiles are split into four spatial quadrants, the mean negative-probe fraction is computed "
    "in each, and a spread index summarises the disagreement across the four. High spread = "
    "noise concentrated in one region. Defaults: WARN > {qs_warn}, FAIL > {qs_fail}. - "
    "*Moran’s I* (optional, when `esda` / `libpysal` are installed): spatial autocorrelation "
    "across all tiles. Detects small contiguous noise blobs that quadrant averaging would "
    "smooth over.\n"
    "*Best used for:* localised noise concentration — folds, mounting drift, washing "
    "artefacts, debris. A high score means the *average* noise level might still pass while "
    "the noise is patchy in space; it’s the complement to Image SNR (tile quartile, dB), which "
    "can’t see such localised effects.\n"
    "\n"
    "**Note on units** — Image SNR (tile quartile, Otsu split) is reported in dB "
    "(`20·log₁₀(mean_foreground / std_background)`; same amplitude convention as the [Section "
    "3.4](#sec-3-4) intro). Transcript SNR is a unitless ratio (decoded target count / "
    "negative-control count per tile). Negative-control spatial uniformity is a unitless "
    "spread index across slide quadrants.\n"
    "\n"
    "**Visualisations**\n"
    "\n"
    "- **SNR spatial heatmap** — two-panel slide overview at tile resolution, scoped to tiles "
    "inside the tissue mask. *Left:* per-tile fraction of negative-control probes (`negative / "
    "total`); dark = clean, bright = high noise burden. *Right:* per-tile real-to-negative "
    "ratio on a `log₁₀` scale; dark = high SNR, bright = noise approaching signal. Both panels "
    "use fixed colorbars (left 0–{neg_vmax_pct}%; right {ratio_vmin}×–{ratio_vmax}× log) so "
    "colours mean the same thing across samples. Tiles past the cap saturate at the deepest red "
    "with an `extend` triangle. "
    "Dashed and solid lines on each colorbar mark WARN (orange) and FAIL (red) cut-points: "
    "{neg_warn}% / {neg_fail}% on the left, {ratio_warn}× / {ratio_fail}× on the right.\n"
    "\n"
    "  *Pseudocount note on the right panel:* the ratio is rendered as `(real+1)/(neg+1)` with "
    "an α=1 Laplace pseudocount (display-only — does not affect verdicts or JSON). Without it, "
    "tiles with `neg=0` would give `inf` and tiles with `real=0` would give `0`, both dropping "
    "out as NaN on the log axis. With it, those tiles paint at the colorbar extremes (green "
    "for “no noise detected”, red for “all noise”) instead of disappearing. Effect on "
    "well-populated tiles is negligible.\n"
)

S3_4_HELP = (
    "**Per-component SNR (image-derived)**\n"
    "\n"
    "- Lower **Image SNR (tile quartile, dB)** → weaker optical contrast between signal-rich "
    "and background-like regions.\n"
    "- Lower **Image SNR (Otsu split)** → poorer separation of tissue signal from "
    "low-intensity background.\n"
    "- Lower **Transcript SNR (per tile)** ratio (or higher negative fraction) → weak "
    "molecular separation in decoded transcript space.\n"
    "- Higher **Negative-control spatial uniformity** unevenness → localised technical "
    "artefacts rather than uniform background.\n"
    "\n"
    "\n"
    "**SNR spatial heatmap**\n"
    "\n"
    "- Red regions on the **left** panel (negative-control fraction) → high noise burden in "
    "those tiles.\n"
    "- Red regions on the **right** panel (real-to-negative ratio) → low signal separation.\n"
    "- Look for spatial overlap with focus / blurriness maps from [Section 3.2](#sec-3-2); "
    "correlated red zones suggest a single root cause (fold, optical issue) rather than "
    "independent failures.\n"
    "\n"
    "**Image-derived quality vs transcript-derived quality**\n"
    "\n"
    "These three panels test whether image quality predicts transcript quality at the tile "
    "level, each using a different image-quality axis. The **top and middle panels** share a "
    "y-axis (transcript SNR ratio, high = clean), so healthy tiles cluster in the upper-right "
    "quadrant — sharper optics or higher image contrast tend to coincide with stronger "
    "molecular signal. The **bottom panel** inverts the y-axis convention (negative-probe "
    "fraction, low = clean), so it is interpreted separately in the bottom-panel bullet below. "
    "For the top and middle panels, weak overall correlation has two interpretations: both "
    "axes uniformly high (expected for good data), or molecular quality varying independently "
    "of imaging (a concern); off-pattern clusters point to specific failure modes covered "
    "below.\n"
    "\n"
    "- *Optical sharpness vs transcript quality (top panel):* a positive correlation → "
    "out-of-focus regions also have poorer transcript detection; image focus is constraining "
    "the molecular readout. A weak correlation is decoupled imaging and transcript quality — "
    "check whether that’s because both are uniformly high (ideal) or because molecular quality "
    "varies independently of imaging (probe panel / hybridisation, not acquisition).\n"
    "- *Image SNR vs transcript quality (middle panel):* a positive correlation → tiles with "
    "poor local foreground/background contrast also have poor transcript SNR; image "
    "acquisition (contrast, staining, exposure) is limiting downstream decoding. A weak "
    "correlation → image SNR and transcript SNR are tracking independent quality axes.\n"
    "- *Signal strength vs noise contamination (bottom panel):* the y-axis (negative-probe "
    "fraction) is bounded above by the small fraction of negative-control codewords in the "
    "panel, so most tiles cluster near zero regardless of DAPI level — a roughly flat trend is "
    "the expected null. A strong positive slope is anomalous (potential contamination scaling "
    "with cell density). A strong negative slope can arise when per-area background noise "
    "dominates dim-DAPI tiles.\n"
    "\n"
    "*The quadrant patterns below apply to the **top and middle panels** only (both with y = "
    "transcript SNR ratio). The bottom panel’s interpretation is its own bullet above.*\n"
    "\n"
    "- *Upper-right cluster (high image + high transcript quality):* typical clean tissue. "
    "Most tiles fall here in a healthy sample; a sparse upper-right population indicates "
    "either poor tissue coverage or widespread low quality.\n"
    "- *Lower-left cluster (low image + low transcript quality):* tiles where both optical and "
    "molecular quality are degraded. Concentration at tissue periphery is an edge-effect; "
    "concentration in interior tissue indicates a real quality problem (folds, debris, focus "
    "drift).\n"
    "- *Upper-left — high focus but low transcript SNR:* tiles are sharp optically yet "
    "molecular noise is high. Points to probe panel design or hybridisation issues rather than "
    "acquisition; cross-check [Section 3.3](#sec-3-3) stain intensity for systematic channel "
    "underperformance.\n"
    "- *Lower-right — low focus but high transcript SNR:* unusual — out-of-focus tiles where "
    "transcripts still decode well. This usually indicates the focus metric is responding to "
    "low nuclear texture (sparse nuclei, neural tissue with diffuse chromatin) rather than "
    "genuine defocus; cross-check [Section 4.4.a](#sec-4-4-a) per-channel intensity "
    "correlation for whether DAPI is the **strongest predictor of transcript yield** in this "
    "tissue.\n"
    "- *Points coloured by blurry (GMM) classification (red = blurry, blue = in-focus):* red "
    "cluster overlapping the low-SNR region means the two QC systems agree on the same tiles "
    "being problematic. Red scattered across all SNR levels means the GMM is catching "
    "something other than what affects molecular quality (often biology, especially in neural "
    "tissue).\n"
    "- *Threshold lines:* mark WARN (orange dashed) and FAIL (red dashed) from the thresholds "
    "configuration. Most tiles should sit safely above WARN.\n"
)

S4_1_EXPLAIN = (
    "**Percentage of cells with low nuclear texture** — flags cells where the DAPI signal is "
    "too smooth/dim across the nucleus for reliable segmentation. Computed per cell as "
    "**CCFS_DAPI** (variance ÷ mean of DAPI pixel intensities inside the nucleus mask; low = "
    "smooth/uniform). *Not a blurriness metric* — captures nuclear texture quality, which "
    "depends on nuclear morphology, staining, and cell type. Routinely flags different cells "
    "to the blurry cells (GMM) metric ([Section 4.2](#sec-4-2)). *Verdict:* PASS / WARN / "
    "FAIL. A cell is flagged when CCFS_DAPI ≤ {ccfs_thr}; the row turns **WARN** above "
    "{nuc_warn}% flagged cells and **FAIL** above {nuc_fail}%, otherwise **PASS**.\n"
    "\n"
    "**Percentage of cells with low DAPI / Boundary / IntRNA intensity** — three rows, one per "
    "channel. A cell is flagged when the average channel signal (measured over the **nucleus "
    "mask** for DAPI and the **whole-cell mask** for Boundary and IntRNA) is too dim for "
    "confident downstream interpretation.\n"
    "*Cutoffs:* DAPI < {ic_dapi}, Boundary < {ic_boundary}, IntRNA < {ic_intrna}.\n"
    "\n"
    "**Percentage of cells in optically dense regions** — flags cells overlapping regions of "
    "unusually high pixel intensity not attributable to tissue staining (e.g. folds, debris, "
    "coverslip contamination — sometimes genuine densely-packed tissue). These regions degrade "
    "segmentation accuracy and intensity-based metrics for the cells inside them.\n"
    "\n"
    "**Verdict (all rows here):** advisory — **PASS or WARN only**, except low nuclear "
    "texture, which FAILs above {nuc_fail}%. Each row reports the *percentage of cells "
    "flagged* by that metric; it turns **WARN** when that percentage exceeds low nuclear "
    "texture {nuc_warn}%, low DAPI/Boundary/IntRNA intensity {int_warn}%, or cells in "
    "optically dense regions {art_warn}%; otherwise **PASS**. (The per-cell intensity floors "
    "above decide whether an individual cell is “low intensity”; the percentages here decide "
    "the row verdict.) These are flags to investigate, not sample-level gates. **Why this can "
    "differ from §3.3 (tiles):** cell-level intensity uses the same per-XOA-version floor as "
    "the tile metric, but it flags above {int_warn}% of cells (the tile metric needs more than "
    "{tile_warn}% of tissue tiles) and is measured per nucleus / whole-cell mask rather than "
    "per tile — so a channel can WARN here while §3.3 tiles PASS.\n"
)

S4_1_HELP = (
    "- **High percentage of cells with low nuclear texture**: many cells with degraded nuclear "
    "contrast. If the sample is **neural**, this can be biology (large neurons → naturally "
    "lower nuclear contrast); cross-check the per-channel intensity correlation heatmap in "
    "[Section 4.4.a](#sec-4-4-a) to see whether DAPI is the strongest predictor of transcript "
    "yield for this tissue. For non-neural tissue, look at the [Section 4.5](#sec-4-5) "
    "cell-flagged maps to localise the affected region.\n"
    "- **High percentage of cells with low DAPI/Boundary/IntRNA intensity**: a single-channel "
    "issue often co-occurs with the same channel’s tile-level intensity issue ([Section "
    "3.3](#sec-3-3)); cross-check there. For tissues where DAPI isn’t the strongest predictor "
    "of transcript yield (brain): consult the correlation heatmap in [Section "
    "4.4.a](#sec-4-4-a) — Boundary or IntRNA may correlate more strongly with transcripts, in "
    "which case a low-DAPI flag carries less weight.\n"
    "- **High percentage of cells in optically dense regions**: usually tissue folds, debris, "
    "or coverslip contamination — cross-check the optically-dense-region map in [Section "
    "2.3](#sec-2-3) Masks.\n"
    "- **Tissue-biology context**: a high percentage of low-IntRNA cells in skin, or a high "
    "percentage of cells in optically dense regions in spleen or specific brain regions, often "
    "reflects tissue biology rather than acquisition failure. Cross-check [Section "
    "4.4.a](#sec-4-4-a) before excluding cells flagged by a single channel.\n"
)

S4_2_EXPLAIN = (
    "**Blurry cells (GMM)** — inherits the tile-level blurriness classification (the 2D GMM in "
    "[Section 3.2](#sec-3-2)) for each cell via spatial overlap. Computed over **solid-tissue "
    "cells only** (tile coverage ≥ {min_coverage_fraction}), to match the tile-level “tiles in "
    "focus” in [Section 3.2](#sec-3-2). Cells in the emptiest tiles are left out because they are "
    "force-labelled blurry for coverage reasons, not optical focus, and including them pushes this "
    "% far above the tile figure. The exact cutoff is reported as "
    "`pct_blurred_gmm_2d_roi_denominator` in `image_qc_metrics.json`.\n"
    "\n"
    "**Cells in low-coverage tiles** — flags cells whose assigned tile lies in low-coverage tissue "
    "(`roi_tissue_coverage` < {tile_coverage_fraction}). This uses a different cutoff from the row "
    "above, so the two rows overlap: a cell in a tile with a coverage between the two cutoffs is "
    "counted in both, and the two counts can add up to more than the total cell count. Read each "
    "on its own rather than as a split of the cells.\n"
)

S4_2_HELP = (
    "If there is a high percentage of blurry cells, check whether Cohen’s *d* between the GMM "
    "components is a PASS in [Section 3.2](#sec-3-2). If not, the metric may not be detecting "
    "real blurriness. Also check whether there is a high percentage of cells in low-coverage "
    "tiles, which may indicate a holey tissue where cells receive a ‘blurry’ label for "
    "biological reasons.\n"
)

S4_3_EXPLAIN = (
    "WARN when an outlier cluster is detected; PASS when none are.\n"
    "\n"
    "**Outlier cluster** — a cluster with at least {min_cells} cells whose blurry-cell rate or "
    "low-nuclear texture rate is at least {floor}% and stands apart from the other clusters: "
    "its robust z-score, (rate − median) / ({mad_scale} × MAD) over the clusters with at least "
    "{min_cells} cells, exceeds {mad_z} (when the MAD is 0, the {floor}% floor alone decides). "
    "No cluster is flagged unless at least {min_clusters} clusters have {min_cells} cells or "
    "more.\n"
    "\n"
    "**Worst outlier (blurriness / low nuclear texture)** — if one or more clusters with "
    "unusually high levels of blurriness or low nuclear texture have been identified, the "
    "worst one is shown.\n"
)

S4_3_HELP = (
    "A cluster composed largely of blurry or low-nuclear-texture cells is likely defined by "
    "that image-quality defect rather than by biology. Because these metrics are sensitive to "
    "technical factors, such outlier clusters warrant caution: a cluster with high blurriness "
    "reflects a regional optical problem and is unlikely to represent a genuine cell "
    "population. A high proportion of low-nuclear-texture cells in a cluster may also indicate "
    "a technical problem, though it can also reflect genuine cell-type properties. If a "
    "technical cause is likely, the cluster can be filtered out before downstream analysis.\n"
)

S4_4_HELP = (
    "**Nuclear texture vs transcript count**\n"
    "\n"
    "The correlation is tissue-dependent. Mildly positive in most tissues, but can flip "
    "negative in tissues with large nuclei and diffuse chromatin (e.g. brain). A weak or "
    "negative correlation here is not automatically a quality problem — read against the "
    "tissue context.\n"
    "\n"
    "**Stain intensity vs transcript count**\n"
    "\n"
    "- **IntRNA** is the most consistent predictor of transcript yield — expect a strong "
    "positive correlation.\n"
    "- **DAPI** is tissue-variable. Positive in most tissues, but can flip negative in brain — "
    "large pyramidal neurons have diffuse, low-density chromatin (low DAPI signal) but high "
    "transcript counts.\n"
    "- **Boundary** is a moderate predictor. Can exceed DAPI in samples where membrane "
    "staining tracks cell density better than nuclear contrast.\n"
    "\n"
    "**Focus score vs transcript count**\n"
    "\n"
    "- The diagnostic signal is the **x-axis spread** within each focus band — imaging defects "
    "push blurry cells (red) to lower transcript counts at the same focus level.\n"
    "- Biology-driven low-count regions (white matter, adipose) stay co-located with "
    "well-focused tissue.\n"
    "- Don’t read the vertical red/blue split as a finding — the GMM uses focus scores as "
    "input.\n"
)

S4_6_HELP = (
    "- **Nuclear texture proportions by cluster**: clusters should have similar texture "
    "proportions. Cluster-specific bias may reflect nuclear morphology differences between "
    "cell types — nuclear texture captures nuclear contrast, not optical blurriness, so "
    "cluster separation may be biology rather than quality loss. Cross-check with cluster "
    "spatial distribution before excluding cells.\n"
    "- **Tile-blurriness proportions by cluster (GMM)**: clusters should have similar "
    "blurriness proportions. Cluster-specific enrichment may indicate spatially biased quality "
    "loss, likely confounded by imaging artefacts rather than real biology.\n"
    "- **Per-cluster blurriness breakdown table**: Cross-check the cell-flagged maps ([Section "
    "4.5](#sec-4-5)) for whether flagged clusters overlap blurry regions before excluding "
    "cells.\n"
    "  - High blurriness but low low-texture in a cluster: possible imaging issue localised to "
    "that cluster’s spatial position; nuclear contrast is unaffected.\n"
    "  - High low-texture but low blurriness: nuclear texture loss without an imaging defect; "
    "likely reflects cell-type-specific nuclear morphology rather than quality loss.\n"
    "  - Both high: likely indicates a real spatial quality problem. Consider excluding the "
    "affected cluster.\n"
)
CELL_BLUR_NOTE = (
    "Note: blurry cells (GMM) is measured over solid-tissue cells (tile coverage ≥ "
    "{min_coverage_fraction}) to match the tile-level 'tiles in focus' in Section 3.2; it is "
    "per-cell rather than per-tile, so small differences from the tile figure are expected."
)
S2_INTRO = (
    "The tissue analysis generates whole-sample masks and identifies problematic regions that "
    "could affect data quality.\n"
)

S2_2_INTRO = (
    "A compact view of the morphology channels used for quality assessment (DAPI, Boundary, "
    "IntRNA) plus optically dense region map.\n"
)

S2_3_INTRO = """\
Shows the mask products this analysis uses: tissue mask, holes mask, and optically dense region map.
"""

S2_4_INTRO = (
    "Two-panel map showing per-location distance to the nearest **outer tissue boundary** "
    "(left) and to the nearest **internal void/hole** (tears, gaps, folds, detached regions; "
    "right). Distances are measured over the tissue extent from all stains (DAPI, Boundary, "
    "IntRNA), so dim nuclei-sparse regions (e.g. muscle, brain) are included — the same mask "
    "shown in §2.3.\n"
)

S3_1_INTRO = (
    "This section assesses image quality at the tile level: a regular grid of square tiles "
    "laid over the capture area, where each tile receives focus score, stain intensity and "
    "signal-to-noise ratio (SNR) scores independently of cell segmentation.\n"
)

S3_2_MAP = (
    "Puts the **per-tile focus score** in **space**: each square of the grid is coloured by "
    "how sharp that patch of tissue looks, so you can see **regional** patterns (e.g. edges, "
    "folds, or a soft band across the slide).\n"
)

S3_2_VS_INTENSITY = (
    "Each point is one tissue-overlapping tile: **horizontal axis** is **mean DAPI "
    "brightness** in that tile, **vertical axis** is **focus score**. It shows whether **dim "
    "or bright** regions systematically differ in sharpness (e.g. out of focus vs simply "
    "understained).\n"
)

S3_2_DISTRIBUTION = (
    "Histogram of normalized focus scores across **the tiles with more than {tile_coverage_pct} "
    "tissue coverage**, with the **GMM 2D classification** overlaid. The spread and skew indicate "
    "whether most of the slide is similarly sharp or whether a tail of poor tiles drives concern.\n"
)

S3_3_FIGURE = (
    "Multipanel figure:\n"
    "*top row* — per-tile intensity histograms for DAPI, Boundary, and IntRNA, with dashed "
    "lines marking each channel’s intensity floor;\n"
    "*bottom row* — spatial heatmaps of the same per-tile intensities laid over the slide "
    "footprint, so the reader can see *where* any dim regions concentrate.\n"
)

S3_4_INTRO = (
    "Signal-to-noise ratio at tile resolution, computed from image-derived (DAPI contrast) and "
    "transcript-derived (decoded spots vs negative-control probes) sources. These two views "
    "are complementary: image SNR catches optical-acquisition issues, transcript SNR catches "
    "probe-decoding issues. Low SNR compromises downstream expression and neighbourhood "
    "analyses.\n"
)

S3_4_HEATMAP_INTRO = """\
Spatial distribution of transcript-level noise across the slide.
"""

S3_4_HEATMAP_LEGEND = (
    "**Left:** fraction of negative-control probes per tile — red regions have high noise "
    "burden.\n"
    "**Right:** real-to-negative transcript ratio per tile (log scale) — red regions have low "
    "signal separation. Dashed/solid lines on each colorbar mark WARN (orange dashed) and FAIL "
    "(red solid) thresholds.\n"
)

S3_4_CONCORDANCE_INTRO = """\
Per-tile relationships between image-derived and transcript-derived quality metrics.
"""

S3_4_CONCORDANCE_LEGEND = (
    "**Top:** Focus score vs transcript SNR. **Middle:** Image SNR (Otsu split, per-tile dB) "
    "vs transcript SNR. **Bottom:** DAPI intensity vs negative-probe burden.\n"
)

S4_INTRO = (
    "Per-cell metrics derived from segmentation masks — rendered only when the bundle supplies "
    "segmentation. Verdicts are advisory (PASS / WARN, except low nuclear texture, which can "
    "FAIL): candidates for review, not sample-level filtering decisions. Metric definitions and "
    "biological caveats live in the subsection callouts.\n"
)

# Explanations behind the chips of table rows.

USABLE_TISSUE_CAVEAT = (
    "**Usable tissue** is computed as the fraction of DAPI tissue tiles (those at least "
    "{min_coverage} covered by the DAPI nuclei mask) that are neither blurry (GMM) nor at a DAPI "
    "intensity below {dapi_floor}. It uses the DAPI mask, not the multi-stain extent mask, because "
    "it judges nuclear focus quality. In most samples, **out-of-focus tiles** dominate — the "
    "intensity gate rarely excludes additional tiles beyond the blurriness "
    "classification.{blur_note} See [Section 3.2](#sec-3-2) for spatial blurriness distribution "
    "and [Section 4](#sec-4) for cell-level blurriness assessment."
)
USABLE_TISSUE_FAILED_NOTE = (
    " In this sample, **{failed:.1f}%** of tissue tiles failed the combined "
    "blurriness-or-intensity gate; **{blurred:.1f}%** of tissue tiles are GMM-blurry (the primary "
    "driver). The remaining failing tiles have a DAPI intensity below {dapi_floor}."
)
USABLE_TISSUE_BLUR_NOTE = (
    " In this sample, **{blurred:.1f}%** of tissue tiles were classified as blurry by the GMM."
)
EDGE_ZONE_CAVEAT = (
    "**Tissue-type caveat — Edge-zone burden is elevated.** This is often tissue-specific "
    "rather than a quality problem. Sparse or branching tissues (lung alveoli, intestinal "
    "villi, lymph node sinuses) have proportionally more internal and external edges than "
    "compact tissues (liver, brain cortex). High edge-zone burden in these contexts does not "
    "indicate poor sample quality."
)
HOLE_AREA_CAVEAT = (
    "**Tissue-type caveat — Hole-area burden is elevated.** Distinguish biological lumens "
    "(airways, blood vessels, glandular ducts) from technical artefacts (tissue tears, "
    "detachment, processing damage). Lumen-rich tissues (lung, kidney, intestine) routinely "
    "score high here without any quality concern."
)
COVERAGE_CAVEAT = (
    "Low mean tissue coverage is usually **tissue geometry / biology**, not a quality "
    "problem: small or partial sections (biopsy, needle core, TMA core) and sparse or "
    "branching tissues (lung, intestine, lymph node, adipose) naturally occupy little of the "
    "capture window. The data on the tissue that is present is judged by the focus / "
    "intensity / SNR metrics over tissue tiles; a genuinely empty slide is caught separately "
    "by the tissue-mask generation gate. Read this as a 'small / sparse section' flag, not a "
    "sample failure."
)
TILES_IN_FOCUS_CAVEAT = (
    "**Cross-check morphology metrics in [Section 2.1](#sec-2-1)** — Tiles in focus failures "
    "can be tissue-context driven, not true imaging defects. Lumen-rich tissues (lung, "
    "intestine, glandular epithelia) and cell-poor regions (white matter, adipose) naturally "
    "produce localised low-focus zones because their tile-level CCFS is biased by tissue "
    "architecture rather than by optical sharpness. Confirm whether the blurriness is "
    "spatially concentrated (regional, often biology-driven) or diffuse (global, usually "
    "imaging-driven) before treating this as a sample-level failure."
)
MEDIAN_PASS_BLUR_CAVEAT = (
    "**Focus score median is PASS but blurry-tile fraction is {status}** — this is not "
    "contradictory. The **median** is the 50th-percentile focus score across all tissue "
    "tiles: with {in_focus:.0f}% of tiles in focus, the median falls inside the sharp "
    "population and reports a healthy value. The **blurry-tile %** counts how many tiles the "
    "GMM placed in the blurry component — a substantial minority can be blurry while the "
    "majority (and therefore the median) remains sharp — the slide has **regionally "
    "concentrated blurriness** rather than uniform degradation. Check the spatial blurriness "
    "heatmap below to locate affected zones."
)
OVERALL_INTENSITY_CAVEAT = (
    "**Overall intensity quality** is **{status}**. Status logic: **WARN** if any channel is "
    "WARN, otherwise PASS. Intensity is advisory only — there is no FAIL tier (intensity "
    "does not track quality after XOA 4.0)."
)
OVERALL_SNR_CAVEAT = (
    "**SNR verdict** is **{status}**. Aggregation: worst PASS/WARN/FAIL across **Image SNR "
    "(tile quartile, dB)**, **Image SNR (Otsu split)**, **Transcript SNR (per tile)**, "
    "**Negative-control spatial uniformity**, and the slide-level **pooled-mean log ratio** and "
    "**SpatialQM** rows below. Cross-check against [Section 3.3](#sec-3-3) "
    "(intensity) and [Section 3.2](#sec-3-2) (focus); a tile-level SNR failure often "
    "co-occurs with low DAPI intensity or out-of-focus zones."
)
OVERALL_BLURRINESS_CAVEAT = (
    "Overall blurriness is high ({pct:.1f}% of cells flagged blurry, above the {warn:.0f}% "
    "advisory level). A high sample-wide rate means image quality is a concern across the whole "
    "section, so the per-cluster table below may show no single standout while the sample is still "
    "affected. Review the focus heatmap ([Section 3.2](#sec-3-2)) and the sample-wide blurry-cells "
    "row ([Section 4.2](#sec-4-2))."
)
CLUSTER_OUTLIER_CAVEAT = (
    "**Cluster outlier: {trigger}.** This cluster's rate is far above the other clusters in "
    "this sample, which points to spatially concentrated quality loss that can affect "
    "downstream analysis of this cell population. Check the focus heatmap ([Section "
    "3.2](#sec-3-2)) to see whether the cluster sits over an out-of-focus region, then decide "
    "whether to exclude or flag its cells."
)

# Notes shown in place of a figure or a table, and under a table; then the
# failure text, the section 4.1 and slide-SNR intros and the footer.

MASKS_NOT_GENERATED = (
    "> **Tissue mask was not generated** for this sample. The following mask products are "
    "unavailable:\n"
    ">\n"
    "> - **Tissue mask:** not generated — automatic tissue segmentation could not find a "
    "foreground population\n"
    "> - **Hole mask:** not generated (depends on tissue mask)\n"
    "> - **Artefact / optically dense mask:** may still be available but cannot be interpreted "
    "without tissue context\n"
    ">\n"
    "> This typically occurs with tissue types that have very low or diffuse DAPI signal (e.g. "
    "skin, adipose, decalcified bone).\n"
)
DISTANCE_NOT_AVAILABLE = (
    "> **Not available:** tissue mask was not generated for this sample, so distance-to-edge "
    "and distance-to-holes cannot be computed. This typically occurs when none of the "
    "available stains (DAPI, Boundary, IntRNA) produce a usable tissue mask."
)
NO_MASK_FOCUS = (
    "> ⚠ **No tissue mask — focus score analysis is invalid.** Tissue mask generation failed (0 "
    "tissue tiles detected), so blurry (GMM) classification, Laplacian sharpness, and intensity QC "
    "could not distinguish tissue from background. All focus/blurriness metrics above should be "
    "treated as **N/A**. This can occur with tissue types that have very low or diffuse DAPI "
    "signal (e.g. skin, adipose, decalcified bone) where the automatic tissue segmentation cannot "
    "find a foreground population. Review the morphology overview and quality masks in [Section "
    "2](#sec-2) to understand why mask generation failed."
)
GMM_SEPARATION = (
    "> ⚠ **{level} GMM component separation ({status}):** Cohen’s d = {separation:.2f} — "
    "the GMM cannot {consequence}This can occur on uniformly well-focused slides (no real "
    "out-of-focus population) or on tissues with diffuse morphology (brain, adipose) where "
    "Laplacian variance is naturally low."
)
GMM_SEPARATION_FAIL = (
    "reliably distinguish blurry from focused tiles. **Do not use blurry cells (GMM) % for "
    "quality decisions on this sample.** "
)
GMM_SEPARATION_WARN = (
    "blurry/focused populations are not well separated. blurry cells (GMM) % should be "
    "interpreted with caution. "
)
SLIDE_FOCUS = """\
> 🔍 **Slide focus verdict (GMM unreliable):** **{label}**
>
> - Median Laplacian variance (informational, not gated): {lap}
> - Cell-level CCFS nuclear texture: **{low}** low texture (threshold = {threshold})
>
> {detail}
"""
SLIDE_FOCUS_REVIEW = (
    "A notable fraction of cells show low nuclear contrast (CCFS). This can reflect "
    "tissue-specific nuclear morphology (e.g. large neurons) or localised defocus. **Review "
    "spatial CCFS maps and focus heatmaps** to determine whether low-CCFS cells cluster in "
    "specific regions before drawing a focus conclusion."
)
SLIDE_FOCUS_INSPECT = (
    "No elevated cell-level low-texture signal, but blur cannot be assessed automatically "
    "when GMM separation is this low. **Review the spatial focus heatmaps manually** rather "
    "than relying on the blurry (GMM) % for this sample."
)
LAPLACIAN_NO_MASK = (
    "> **Note:** Laplacian sharpness metrics are not available for this sample. Tissue mask "
    "generation failed (0 tissue tiles detected), so there are no tissue tiles to compute "
    "Laplacian variance on. Laplacian sharpness requires a valid tissue mask to distinguish "
    "in-tissue focus quality from background. Review the tissue mask in [Section 2.3](#sec-2-3) "
    "and consider whether the sample type or staining quality prevented mask generation."
)
LAPLACIAN_MISSING = (
    "> **Note:** Laplacian sharpness metrics are not available for this sample: at most one tile "
    "has a tissue coverage of {min_coverage} or more, finite focus and Laplacian values, and no "
    "contact with the image boundary."
)
FOCUS_DISTRIBUTION_MISSING = (
    "*Focus distribution unavailable — tissue mask was not generated for this sample.*"
)
INTENSITY_UNIFORM = (
    "Intensity is **advisory (WARN only, no FAIL)**. WARN triggers when the **fraction of tissue "
    "tiles below the intensity floor** exceeds `{dapi}` (uniform across DAPI / Boundary / IntRNA), "
    "or when the mean tile intensity of a channel is below its floor. The intensity floor itself "
    "is XOA-version-specific (XOA 4.0 images are much dimmer than 3.x)."
)
INTENSITY_PER_CHANNEL = (
    "Intensity is **advisory (WARN only, no FAIL)**. WARN triggers on the **fraction of tissue "
    "tiles below the intensity floor**: **DAPI** `warn > {dapi}`; **Boundary** `warn > "
    "{boundary}`; **IntRNA** `warn > {intrna}`; or when the mean tile intensity of a channel is "
    "below its floor. Floors are XOA-version-specific."
)
MASK_FAILED_P99 = (
    "> ⚠ **Tissue-mask generation FAILED — sample unusable.** Intensity could not be "
    "measured on a mask, so this sample also FAILs **Stain intensity** in [Section "
    "1](#sec-1). The p99 values above are mask-independent and indicate *why*: a collapsed "
    "p99 across channels means the stain was too dim to detect tissue (e.g. faint skin); a "
    "healthy p99 means the stain was fine and the mask failed on tissue geometry (a "
    "structural detection failure). The p99 is diagnostic, not a threshold."
)
INTENSITY_ALL_NA_NO_MASK = (
    "> ⚠ **All channels are unavailable.** Tissue mask generation failed (0 tissue tiles "
    "detected), so per-channel intensity thresholds could not be evaluated — there are no "
    "tissue tiles to classify as dim or adequate. This is expected for tissue types with "
    "very low or diffuse DAPI signal (e.g. skin, adipose, decalcified bone). Cross-check "
    "with the morphology masks in [Section 2.1](#sec-2-1)."
)
INTENSITY_ALL_NA = (
    "> ⚠ **All channels are unavailable.** Intensity QC ran but could not assess any "
    "channel. Check the logs and the intensity assessment outputs for details."
)
QUARTILE_SKIPPED_NO_MASK = (
    "> **Note:** Quartile image SNR was skipped because tissue mask generation failed (0 tissue "
    "tiles detected). This metric requires tissue tiles to separate foreground from background "
    "intensity. Review the tissue mask in [Section 2.3](#sec-2-3)."
)
CONCORDANCE_MISSING = (
    "*Image-derived quality vs transcript-derived quality plot not available (requires both "
    "focus scores and transcript SNR).*"
)
CLUSTERS_MISSING = (
    "*Per-cluster detail (`cluster_blur` / `cluster_ccfs`) is not available in this run’s "
    "JSON — cluster-level breakdown skipped.*"
)
#: Section 3.3 of a failed run: the report reads no intensity data from a failed run.
INTENSITY_NOT_AVAILABLE = "*No stain intensity data: the image QC analysis failed.*"

ANALYSIS_FAILED = (
    "The image QC analysis did not complete (exit code {exit_code}), so no metrics are available "
    "for this sample. The log of the run names the error.\n"
    "\n"
    "**What to check:** DAPI/stain intensity and tissue extent for this sample, and whether the "
    "correct morphology image was supplied. Sections below render empty because the metrics were "
    "never produced."
)
S4_1_INTRO = (
    "Use this table to identify cells (or whole clusters) that may need verification or "
    "filtering before downstream analysis. Inspect flagged cells before deciding whether to "
    "filter — some will be biologically real, not QC failures."
)

SLIDE_SNR_INTRO = (
    "Signal-to-noise of the whole slide, from the cell-feature matrix (features × cells). "
    "`mean_neg` is the mean count over all negative-control probes and cells.\n"
    "\n"
    "- **Pooled-mean log ratio**: `log10(mean_real + 0.1) − log10(mean_neg + 0.1)`, where "
    "`mean_real` is the mean count over all real genes and cells. It is not the per-gene SNR of "
    "Plummer et al.; that is `snr_mean` below.\n"
    "- **SpatialQM**: for each real gene g, `snr_g = log10(mean_g + 0.1) − log10(mean_neg + "
    "0.1)`, where `mean_g` is the mean count of gene g over all cells. `pct_genes_above_neg` "
    "is the percentage of genes with `snr_g > 0`; `snr_mean` is the mean of `snr_g`.\n"
    "- `snr_mean` is the per-gene SNR after Plummer JT et al. Standardized metrics for "
    "assessment and reproducibility of imaging-based spatial transcriptomics datasets. Nat "
    "Biotechnol. 2026;44(7):1213-1225. doi:10.1038/s41587-025-02811-9; savier uses the "
    "pooled negative-control mean as the noise term.\n"
    "\n"
    "These rows are graded against the configured `snr.slide_plummer` and "
    "`snr.slide_spatialqm` thresholds and count towards the SNR verdict above and the "
    "Signal-to-noise row in [Section 1](#sec-1)."
)
