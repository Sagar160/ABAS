"""Dataset split utilities."""

from __future__ import annotations

from sklearn.model_selection import train_test_split


def split_sentence_ids(sentence_ids, seed: int = 42, test_size: float = 0.2, val_share_of_temp: float = 0.5):
    train_ids, temp_ids = train_test_split(sentence_ids, test_size=test_size, random_state=seed)
    val_ids, test_ids = train_test_split(temp_ids, test_size=val_share_of_temp, random_state=seed)
    return set(train_ids), set(val_ids), set(test_ids)


def filter_by_sentence_ids(df, sentence_ids):
    return df[df["sentence_id"].isin(sentence_ids)].reset_index(drop=True)
