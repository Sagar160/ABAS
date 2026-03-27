"""PyTorch datasets and collate functions."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..core.config import UNK_TOKEN


def encode_tokens(tokens, vocab):
    return [vocab.get(token, vocab[UNK_TOKEN]) for token in tokens]


class BioDataset(Dataset):
    def __init__(self, df, vocab, label2id):
        self.samples = []
        for _, row in df.iterrows():
            token_ids = encode_tokens(row["tokens"], vocab)
            label_ids = [label2id[label] for label in row["bio_labels"]]
            self.samples.append(
                (
                    token_ids,
                    label_ids,
                    row["tokens"],
                    row["bio_labels"],
                    row["sentence_id"],
                    row["text"],
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def bio_collate_fn(batch):
    token_ids, label_ids, raw_tokens, raw_labels, sentence_ids, texts = zip(*batch)
    lengths = [len(seq) for seq in token_ids]
    max_len = max(lengths)

    x_pad = []
    y_pad = []
    mask = []

    for x_seq, y_seq in zip(token_ids, label_ids):
        pad_len = max_len - len(x_seq)
        x_pad.append(x_seq + [0] * pad_len)
        y_pad.append(y_seq + [-100] * pad_len)
        mask.append([1] * len(x_seq) + [0] * pad_len)

    return {
        "input_ids": torch.tensor(x_pad, dtype=torch.long),
        "labels": torch.tensor(y_pad, dtype=torch.long),
        "mask": torch.tensor(mask, dtype=torch.bool),
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "raw_tokens": raw_tokens,
        "raw_labels": raw_labels,
        "sentence_ids": sentence_ids,
        "texts": texts,
    }


class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, vocab, tokenizer):
        self.samples = []
        for text, label in zip(texts, labels):
            tokens, _ = tokenizer(text)
            token_ids = encode_tokens(tokens, vocab)
            self.samples.append((token_ids, label, tokens, text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def cls_collate_fn(batch):
    token_ids, labels, tokens, texts = zip(*batch)
    lengths = [len(seq) for seq in token_ids]
    max_len = max(lengths)

    x_pad = []
    mask = []

    for seq in token_ids:
        pad_len = max_len - len(seq)
        x_pad.append(seq + [0] * pad_len)
        mask.append([1] * len(seq) + [0] * pad_len)

    labels_tensor = labels
    if isinstance(labels[0], (list, np.ndarray)):
        labels_tensor = torch.tensor(np.array(labels), dtype=torch.float)
    else:
        labels_tensor = torch.tensor(labels, dtype=torch.long)

    return {
        "input_ids": torch.tensor(x_pad, dtype=torch.long),
        "labels": labels_tensor,
        "mask": torch.tensor(mask, dtype=torch.bool),
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "tokens": tokens,
        "texts": texts,
    }
