# Changelog

All notable changes to savier are recorded in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

The first release.

### Added

- Image QC of the morphology images of a Xenium bundle: focus, blur (1D and 2D Gaussian mixture), stain intensity, tissue morphology, signal-to-noise and, with cell segmentation, per-cell quality, each graded PASS, WARN or FAIL against a threshold file.
- Molecule QC of the decoded transcripts: quality values, per-FoV consistency and density, noise filtering, unassigned transcripts and per-cell counts, graded the same way.
- An HTML report for each analysis, built from the files that `evaluate` wrote and the verdicts in their `grading` block.
- The `savier` command: `imageqc` and `moleculeqc`, each with `evaluate`, `report` and `run`, and `savier run` for both analyses.
- `--full-outputs`: without it, `evaluate` writes only the files that its report reads and `report` writes only the HTML. With it, the tables, the PDF figures, the figure source tables and the MultiQC custom-content files are written too.
- A manifest per run (`image_qc_manifest.json`, `molecule_qc_manifest.json`) that lists the files the run wrote; the report embeds the figures it lists.
- `versions.yml`: the software versions of the run, which the reports show, and the run settings: the device and the number of GPUs (image QC) and the negative-control prefixes (`non_gene_prefixes`, both analyses), which the molecule QC report names.
- A GPU path for image QC (CuPy, one or more CUDA devices).
- Image QC reads `cells.zarr.zip` with zarr 2 (2.18.7 or later) or with zarr 3; there is no upper version limit.
- Threshold files packaged with savier (`imageqc_thresholds.yaml`, `moleculeqc_thresholds.yaml`); `--thresholds` reads another file.

### Output changes

- Image QC computes the Otsu SNR of each tile (`snr_image_otsu_db` and the `SNR_image_otsu` summary) with one batched function on the CPU and the GPU, also for the tiles clipped at the image edge. The values are within a few units in the last place (about `1e-14` dB) of the per-tile `skimage` computation.
- Molecule QC and image QC use one definition of a negative-control probe (`savier.feature_names`): a feature whose name starts with `NegControlProbe_`, `NegControlCodeword_`, `Blank-`, `Blank_` or `antisense_`, in any case. So molecule QC counts the `Blank` and `antisense_` features as negative controls too; on a panel with such features, these outputs include them: in `molecule_qc_metrics.json`, `neg_control_quantile`, `filtered_genes_count`, `retained_genes_count`, `min_molecules_per_cell`, `min_genes_per_cell`, `median_molecules_per_cell`, `median_genes_per_cell` and their graded values (`pct_genes_filtered`, `median_molecules_per_cell`, `median_genes_per_cell`); the tables `retained_genes.csv`, `num_molecules_per_cell.csv` and `num_genes_per_cell.csv`; and the molecules-per-feature and per-cell figures with their source tables. On a panel without such features (for example, one with only `NegControlProbe_` and `NegControlCodeword_` controls), these outputs are those of the `NegControl` controls alone. `--non-gene-prefix` (the `non_gene_prefix` parameter of `evaluate`) sets these prefixes for both analyses; image QC takes it too, and `savier run` passes it to molecule QC.
- Molecule QC labels the cell size µm², the unit of the `cell_area` column of `cells.parquet`: the median cell size row of the report and its 5.1 texts, the x axis of the cell size figures and the MultiQC column. The values are those of `cell_area`.
