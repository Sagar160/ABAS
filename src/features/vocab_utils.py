"""Vocabulary and label map builders."""

from __future__ import annotations

from collections import Counter

from ..core.config import PAD_TOKEN, UNK_TOKEN


def build_vocab(token_lists, min_freq: int = 1, extra_tokens=None):
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    if extra_tokens:
        for token in extra_tokens:
            if token not in vocab:
                vocab[token] = len(vocab)

    for token, freq in counter.items():
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)

    return vocab
