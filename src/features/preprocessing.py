"""Tokenization and BIO-tag generation helpers."""

from __future__ import annotations

import re

import pandas as pd


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def tokenize_with_spans(text: str):
    tokens = []
    spans = []
    for match in TOKEN_PATTERN.finditer(text):
        tokens.append(match.group())
        spans.append((match.start(), match.end()))
    return tokens, spans


def build_aspect_span_map(aspects_for_sentence: pd.DataFrame):
    spans = []
    for _, row in aspects_for_sentence.iterrows():
        spans.append((int(row["from"]), int(row["to"])))
    return spans


def spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int):
    return max(a_start, b_start) < min(a_end, b_end)


def sentence_to_bio(text: str, aspect_spans):
    tokens, token_spans = tokenize_with_spans(text)
    labels = ["O"] * len(tokens)

    for asp_start, asp_end in aspect_spans:
        inside_indices = []
        for idx, (tok_start, tok_end) in enumerate(token_spans):
            if spans_overlap(tok_start, tok_end, asp_start, asp_end):
                inside_indices.append(idx)

        if inside_indices:
            labels[inside_indices[0]] = "B-ASP"
            for idx in inside_indices[1:]:
                labels[idx] = "I-ASP"

    return tokens, labels, token_spans


def build_bio_dataframe(sentences_df: pd.DataFrame, aspects_df: pd.DataFrame):
    aspect_grouped = aspects_df.groupby("sentence_id")
    rows = []

    for _, row in sentences_df.iterrows():
        sid = row["sentence_id"]
        text = row["text"]
        spans = (
            build_aspect_span_map(aspect_grouped.get_group(sid))
            if sid in aspect_grouped.groups
            else []
        )
        tokens, labels, token_spans = sentence_to_bio(text, spans)
        rows.append(
            {
                "sentence_id": sid,
                "text": text,
                "tokens": tokens,
                "bio_labels": labels,
                "token_spans": token_spans,
            }
        )

    return pd.DataFrame(rows)
