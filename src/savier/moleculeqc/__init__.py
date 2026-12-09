"""Molecule quality control for Xenium decoded transcripts.

Grades the decoded transcript table and the cell-feature matrix: per-cell and
per-gene count distributions, negative-control probe rates, and
transcript-to-cell assignment statistics.

This analysis streams Parquet through pyarrow and takes no ``device`` argument.

The analysis is ``from savier.moleculeqc.evaluate import evaluate``; the report
is ``from savier.moleculeqc.report import report``.
"""
