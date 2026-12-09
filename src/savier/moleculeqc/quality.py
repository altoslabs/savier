"""Transcript quality values (QV) per codeword category."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def quality_sample(
    *,
    codeword_category_counts: pd.Series,
    df_spatial_gene: pd.DataFrame,
    df_spatial_nongene: pd.DataFrame,
) -> tuple[list[str], pd.DataFrame]:
    """Codeword categories in plot order (genes first) and the sampled molecules of both kinds."""
    categories = codeword_category_counts.index
    is_gene = categories.str.endswith("gene")
    codeword_categories_order: list[str] = (
        categories[is_gene].sort_values(ascending=False).tolist()
        + categories[~is_gene].sort_values().tolist()
    )

    samples = [df for df in (df_spatial_nongene, df_spatial_gene) if not df.empty]
    df_spatial_quality = pd.concat(samples or [df_spatial_nongene])

    logger.info(
        f"Using {len(df_spatial_nongene):,} non-gene molecules and {len(df_spatial_gene):,} "
        "gene molecules for quality values (qv) distribution"
    )
    return codeword_categories_order, df_spatial_quality
