"""Model and artifact persistence helpers."""

from __future__ import annotations

import json
import os

import torch


def save_models_and_artifacts(
    model_dir,
    bio_model,
    pol_model,
    cat_model,
    word_vocab_full,
    word_vocab_bio,
    label2id_bio,
    polarity_label2id,
    category2id,
):
    os.makedirs(model_dir, exist_ok=True)

    torch.save(bio_model.state_dict(), os.path.join(model_dir, "bilstm_bio.pt"))
    torch.save(pol_model.state_dict(), os.path.join(model_dir, "lstm_polarity.pt"))
    torch.save(cat_model.state_dict(), os.path.join(model_dir, "lstm_category.pt"))

    with open(os.path.join(model_dir, "vocabs_and_labels.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "word_vocab_full": word_vocab_full,
                "word_vocab_bio": word_vocab_bio,
                "label2id_bio": label2id_bio,
                "polarity_label2id": polarity_label2id,
                "category2id": category2id,
            },
            handle,
        )

    return model_dir
