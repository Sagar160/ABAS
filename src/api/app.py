"""FastAPI app for ABSA model inference with a simple frontend."""

from __future__ import annotations

import json
import os
from collections import Counter

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ..core.config import TrainConfig, get_device
from ..data.data_loader import parse_restaurant_xml
from ..data.split_utils import split_sentence_ids
from ..inference.predict import end_to_end_absa
from ..models.lstm_models import BiLSTMTagger, LSTMClassifier


class AnalyzeRequest(BaseModel):
    text: str


def _compute_overall_sentiment(aspect_polarities: dict[str, str]) -> str:
    if not aspect_polarities:
        return "unknown"
    counts = Counter(aspect_polarities.values())
    return counts.most_common(1)[0][0]


def _build_test_samples(xml_path: str, seed: int = 42, limit: int = 20):
    sentences_df, aspects_df, categories_df = parse_restaurant_xml(xml_path)
    sentence_ids = sentences_df["sentence_id"].tolist()
    _, _, test_ids = split_sentence_ids(sentence_ids, seed=seed)

    test_sentences = sentences_df[sentences_df["sentence_id"].isin(test_ids)].copy()
    test_sentences = test_sentences.head(limit)

    samples = []
    for _, row in test_sentences.iterrows():
        sid = row["sentence_id"]
        text = row["text"]

        aspects_rows = aspects_df[aspects_df["sentence_id"] == sid]
        categories_rows = categories_df[categories_df["sentence_id"] == sid]

        ground_truth_aspects = aspects_rows["aspect_term"].dropna().tolist()
        ground_truth_aspect_polarities = [
            {"aspect_term": r["aspect_term"], "polarity": r["polarity"]}
            for _, r in aspects_rows.iterrows()
        ]
        ground_truth_categories = categories_rows["category"].dropna().tolist()

        samples.append(
            {
                "sentence_id": sid,
                "text": text,
                "ground_truth_aspect_terms": ground_truth_aspects,
                "ground_truth_aspect_polarities": ground_truth_aspect_polarities,
                "ground_truth_categories": ground_truth_categories,
            }
        )

    return samples


def _load_models(model_dir: str, device: torch.device):
    artifacts_path = os.path.join(model_dir, "vocabs_and_labels.json")
    bio_path = os.path.join(model_dir, "bilstm_bio.pt")
    pol_path = os.path.join(model_dir, "lstm_polarity.pt")
    cat_path = os.path.join(model_dir, "lstm_category.pt")

    required_files = [artifacts_path, bio_path, pol_path, cat_path]
    if not all(os.path.exists(path) for path in required_files):
        return None

    with open(artifacts_path, "r", encoding="utf-8") as handle:
        artifacts = json.load(handle)

    word_vocab_full = artifacts["word_vocab_full"]
    word_vocab_bio = artifacts["word_vocab_bio"]
    label2id_bio = artifacts["label2id_bio"]
    polarity_label2id = artifacts["polarity_label2id"]
    category2id = artifacts["category2id"]

    id2label_bio = {int(v): k for k, v in label2id_bio.items()}
    polarity_id2label = {int(v): k for k, v in polarity_label2id.items()}
    id2category = {int(v): k for k, v in category2id.items()}

    cfg = TrainConfig()

    bio_model = BiLSTMTagger(
        vocab_size=len(word_vocab_bio),
        embedding_dim=cfg.bio_embedding_dim,
        hidden_dim=cfg.bio_hidden_dim,
        num_labels=len(label2id_bio),
        padding_idx=0,
        dropout=cfg.bio_dropout,
    )
    pol_model = LSTMClassifier(
        vocab_size=len(word_vocab_full),
        embedding_dim=cfg.cls_embedding_dim,
        hidden_dim=cfg.cls_hidden_dim,
        num_labels=len(polarity_label2id),
        padding_idx=0,
        dropout=cfg.cls_dropout,
    )
    cat_model = LSTMClassifier(
        vocab_size=len(word_vocab_full),
        embedding_dim=cfg.cls_embedding_dim,
        hidden_dim=cfg.cls_hidden_dim,
        num_labels=len(category2id),
        padding_idx=0,
        dropout=cfg.cls_dropout,
    )

    bio_model.load_state_dict(torch.load(bio_path, map_location=device))
    pol_model.load_state_dict(torch.load(pol_path, map_location=device))
    cat_model.load_state_dict(torch.load(cat_path, map_location=device))

    bio_model.to(device).eval()
    pol_model.to(device).eval()
    cat_model.to(device).eval()

    return {
        "bio_model": bio_model,
        "pol_model": pol_model,
        "cat_model": cat_model,
        "word_vocab_bio": word_vocab_bio,
        "word_vocab_full": word_vocab_full,
        "id2label_bio": id2label_bio,
        "polarity_id2label": polarity_id2label,
        "id2category": id2category,
    }


def _load_home_html() -> str:
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    with open(html_path, "r", encoding="utf-8") as handle:
                return handle.read()


def create_app():
    app = FastAPI(title="ABSA LSTM Demo", version="1.0.0")

    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    xml_path = os.getenv("ABSA_XML_PATH", os.path.join(workspace_root, "Restaurants_Train_v2.xml"))
    model_dir = os.getenv("ABSA_MODEL_DIR", os.path.join(workspace_root, "absa_lstm_models"))
    seed = int(os.getenv("ABSA_SEED", "42"))
    device = get_device()

    samples = _build_test_samples(xml_path=xml_path, seed=seed, limit=10)
    model_bundle = _load_models(model_dir=model_dir, device=device)
    home_html = _load_home_html()

    @app.get("/", response_class=HTMLResponse)
    def home():
        return home_html

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "device": str(device),
            "models_loaded": model_bundle is not None,
            "samples_count": len(samples),
            "model_dir": model_dir,
        }

    @app.get("/api/samples")
    def get_samples(limit: int = 10):
        capped = max(1, min(limit, len(samples)))
        return {"samples": samples[:capped]}

    @app.post("/api/analyze")
    def analyze(payload: AnalyzeRequest):
        text = payload.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Text is required")

        if model_bundle is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Trained models not found. Run training first so model files are available "
                    "in ABSA_MODEL_DIR (default: ./absa_lstm_models)."
                ),
            )

        pred = end_to_end_absa(
            text=text,
            bio_model=model_bundle["bio_model"],
            pol_model=model_bundle["pol_model"],
            cat_model=model_bundle["cat_model"],
            bio_vocab=model_bundle["word_vocab_bio"],
            full_vocab=model_bundle["word_vocab_full"],
            id2label_bio=model_bundle["id2label_bio"],
            polarity_id2label=model_bundle["polarity_id2label"],
            id2category=model_bundle["id2category"],
            device=device,
        )
        pred["overall_sentiment"] = _compute_overall_sentiment(pred["aspect_polarities"])
        return pred

    return app


app = create_app()
