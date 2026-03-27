"""Analysis helpers for category-level and term-level summaries."""

from __future__ import annotations


def category_polarity_summary(categories_df):
    return (
        categories_df.groupby(["category", "polarity"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )


def top_aspect_terms(aspects_df, polarity: str, top_n: int = 15):
    return aspects_df[aspects_df["polarity"] == polarity]["aspect_term"].value_counts().head(top_n)
