"""Inference utilities for end-to-end ABSA predictions."""

from __future__ import annotations

import torch

from ..features.preprocessing import sentence_to_bio, tokenize_with_spans
from ..features.task_builders import mark_aspect_in_text
from ..training.datasets import encode_tokens


def bio_ids_to_tags(ids, id2label_bio):
    return [id2label_bio[idx] for idx in ids]


def decode_bio_terms(tokens, tags):
    terms = []
    current = []

    for token, tag in zip(tokens, tags):
        if tag == "B-ASP":
            if current:
                terms.append(" ".join(current))
            current = [token]
        elif tag == "I-ASP":
            if current:
                current.append(token)
            else:
                current = [token]
        else:
            if current:
                terms.append(" ".join(current))
                current = []

    if current:
        terms.append(" ".join(current))

    return terms


def predict_aspects(text, model, vocab, id2label_bio, device):
    tokens, _, _ = sentence_to_bio(text, [])
    token_ids = encode_tokens(tokens, vocab)
    input_ids = torch.tensor([token_ids], dtype=torch.long).to(device)
    lengths = torch.tensor([len(token_ids)], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(input_ids, lengths)
        pred_ids = torch.argmax(logits, dim=-1)[0][: len(tokens)].cpu().tolist()

    tags = bio_ids_to_tags(pred_ids, id2label_bio)
    aspect_terms = decode_bio_terms(tokens, tags)
    return tokens, tags, aspect_terms


def predict_polarity(text, aspect_term, model, vocab, polarity_id2label, device):
    marked = mark_aspect_in_text(text, aspect_term)
    tokens, _ = tokenize_with_spans(marked)
    token_ids = encode_tokens(tokens, vocab)
    input_ids = torch.tensor([token_ids], dtype=torch.long).to(device)
    lengths = torch.tensor([len(token_ids)], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(input_ids, lengths)
        pred_id = torch.argmax(logits, dim=1).item()

    return polarity_id2label[pred_id]


def predict_categories(text, model, vocab, id2category, device, threshold=0.5):
    tokens, _ = tokenize_with_spans(text)
    token_ids = encode_tokens(tokens, vocab)
    input_ids = torch.tensor([token_ids], dtype=torch.long).to(device)
    lengths = torch.tensor([len(token_ids)], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(input_ids, lengths)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    categories = [id2category[idx] for idx, prob in enumerate(probs) if prob >= threshold]
    return categories, probs.tolist()


def end_to_end_absa(
    text,
    bio_model,
    pol_model,
    cat_model,
    bio_vocab,
    full_vocab,
    id2label_bio,
    polarity_id2label,
    id2category,
    device,
):
    tokens, tags, aspects = predict_aspects(text, bio_model, bio_vocab, id2label_bio, device)
    aspect_polarities = {
        aspect: predict_polarity(text, aspect, pol_model, full_vocab, polarity_id2label, device)
        for aspect in aspects
    }
    categories, _ = predict_categories(text, cat_model, full_vocab, id2category, device)

    return {
        "text": text,
        "tokens": tokens,
        "bio_tags": tags,
        "aspect_terms": aspects,
        "aspect_polarities": aspect_polarities,
        "aspect_categories": categories,
    }
