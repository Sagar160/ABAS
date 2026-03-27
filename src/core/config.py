"""Shared configuration and constants."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
ASP_START = "<ASP>"
ASP_END = "</ASP>"


@dataclass(frozen=True)
class TrainConfig:
    bio_embedding_dim: int = 64
    bio_hidden_dim: int = 128
    bio_dropout: float = 0.2
    bio_epochs: int = 10
    bio_lr: float = 1e-3

    cls_embedding_dim: int = 64
    cls_hidden_dim: int = 128
    cls_dropout: float = 0.3
    cls_epochs: int = 10
    cls_lr: float = 1e-3

    train_batch_size: int = 32
    eval_batch_size: int = 64


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
