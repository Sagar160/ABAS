"""Task-specific dataframe preparation helpers."""

from __future__ import annotations

import re
from collections import defaultdict

import pandas as pd

from ..core.config import ASP_END, ASP_START


def mark_aspect_in_text(text: str, aspect_term: str):
    pattern = re.escape(aspect_term)
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if match:
        start, end = match.span()
        return text[:start] + f" {ASP_START} " + text[start:end] + f" {ASP_END} " + text[end:]
    return f"{ASP_START} {aspect_term} {ASP_END} " + text


def build_polarity_dataframe(aspects_df: pd.DataFrame):
    polarity_df = aspects_df.copy()
    polarity_df["marked_text"] = polarity_df.apply(
        lambda row: mark_aspect_in_text(row["text"], row["aspect_term"]), axis=1
    )

    polarity_label2id = {
        label: idx for idx, label in enumerate(sorted(polarity_df["polarity"].dropna().unique()))
    }
    polarity_id2label = {idx: label for label, idx in polarity_label2id.items()}
    polarity_df["label_id"] = polarity_df["polarity"].map(polarity_label2id)
    return polarity_df, polarity_label2id, polarity_id2label


def build_category_sentence_dataframe(sentences_df: pd.DataFrame, categories_df: pd.DataFrame):
    all_categories = sorted(categories_df["category"].unique().tolist())
    category2id = {cat: idx for idx, cat in enumerate(all_categories)}
    id2category = {idx: cat for cat, idx in category2id.items()}

    category_sentence_map = defaultdict(set)
    for _, row in categories_df.iterrows():
        category_sentence_map[row["sentence_id"]].add(row["category"])

    rows = []
    for _, row in sentences_df.iterrows():
        sid = row["sentence_id"]
        text = row["text"]
        target = [0] * len(all_categories)
        for category in category_sentence_map.get(sid, set()):
            target[category2id[category]] = 1
        rows.append({"sentence_id": sid, "text": text, "target": target})

    category_sentence_df = pd.DataFrame(rows)
    return category_sentence_df, category2id, id2category
