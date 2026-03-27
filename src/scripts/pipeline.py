"""End-to-end runner that mirrors the LSTM notebook with modular code."""

from __future__ import annotations

import argparse
import os
import warnings

from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from ..analysis.reporting import category_polarity_summary, top_aspect_terms
from ..core.config import ASP_END, ASP_START, TrainConfig, get_device, set_seed
from ..data.data_loader import parse_restaurant_xml
from ..data.split_utils import filter_by_sentence_ids, split_sentence_ids
from ..features.preprocessing import build_bio_dataframe, tokenize_with_spans
from ..features.task_builders import build_category_sentence_dataframe, build_polarity_dataframe
from ..features.vocab_utils import build_vocab
from ..inference.predict import end_to_end_absa
from ..models.lstm_models import BiLSTMTagger, LSTMClassifier
from ..persistence.save_utils import save_models_and_artifacts
from ..training.datasets import BioDataset, TextClassificationDataset, bio_collate_fn, cls_collate_fn
from ..training.train_eval import (
    collect_cls_predictions,
    collect_sequence_predictions,
    evaluate_classifier,
    evaluate_sequence_model,
    train_classifier,
    train_sequence_model,
)


def _build_bio_loaders(bio_train, bio_val, bio_test, vocab, label2id_bio, cfg):
    train_loader = DataLoader(
        BioDataset(bio_train, vocab, label2id_bio),
        batch_size=cfg.train_batch_size,
        shuffle=True,
        collate_fn=bio_collate_fn,
    )
    val_loader = DataLoader(
        BioDataset(bio_val, vocab, label2id_bio),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=bio_collate_fn,
    )
    test_loader = DataLoader(
        BioDataset(bio_test, vocab, label2id_bio),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=bio_collate_fn,
    )
    return train_loader, val_loader, test_loader


def _build_text_loaders(train_texts, train_labels, val_texts, val_labels, test_texts, test_labels, vocab, cfg):
    train_loader = DataLoader(
        TextClassificationDataset(train_texts, train_labels, vocab, tokenize_with_spans),
        batch_size=cfg.train_batch_size,
        shuffle=True,
        collate_fn=cls_collate_fn,
    )
    val_loader = DataLoader(
        TextClassificationDataset(val_texts, val_labels, vocab, tokenize_with_spans),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=cls_collate_fn,
    )
    test_loader = DataLoader(
        TextClassificationDataset(test_texts, test_labels, vocab, tokenize_with_spans),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=cls_collate_fn,
    )
    return train_loader, val_loader, test_loader


def _print_classification_report(y_true, y_pred, id2label):
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=[id2label[idx] for idx in range(len(id2label))],
        zero_division=0,
    )
    print(report_text)
    return report_text


def _format_multilabel_classification_report(y_true, y_pred, id2label):
    """Format multi-label metrics in a table similar to sklearn single-label report."""
    labels = [id2label[idx] for idx in range(len(id2label))]
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    subset_acc = accuracy_score(y_true, y_pred)
    total_support = int(support.sum())
    n_samples = int(y_true.shape[0])

    name_width = max(max(len(label) for label in labels), len("weighted avg"))
    name_width = max(name_width, 15)

    lines = [
        f"{'':>{name_width}} {'precision':>9} {'recall':>9} {'f1-score':>9} {'support':>9}",
        "",
    ]
    for idx, label in enumerate(labels):
        lines.append(f"{label:>{name_width}} {p[idx]:>9.2f} {r[idx]:>9.2f} {f1[idx]:>9.2f} {int(support[idx]):>9d}")

    lines.extend(
        [
            "",
            f"{'accuracy':>{name_width}} {'':>9} {'':>9} {subset_acc:>9.2f} {n_samples:>9d}",
            f"{'macro avg':>{name_width}} {macro_p:>9.2f} {macro_r:>9.2f} {macro_f1:>9.2f} {total_support:>9d}",
            f"{'weighted avg':>{name_width}} {weighted_p:>9.2f} {weighted_r:>9.2f} {weighted_f1:>9.2f} {total_support:>9d}",
        ]
    )
    return "\n".join(lines)


def _best_epoch(history_df, metric_key):
    best_idx = history_df[metric_key].idxmax()
    row = history_df.loc[best_idx]
    return int(row["epoch"]), float(row[metric_key])


def _write_text(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def run_pipeline(xml_path: str, model_dir: str, seed: int = 42):
    warnings.filterwarnings("ignore")
    set_seed(seed)
    device = get_device()
    cfg = TrainConfig()
    os.makedirs(model_dir, exist_ok=True)
    results_sections = []
    print("Using device:", device)

    sentences_df, aspects_df, categories_df = parse_restaurant_xml(xml_path)
    print("Sentences:", len(sentences_df))
    print("Aspect mentions:", len(aspects_df))
    print("Category annotations:", len(categories_df))

    bio_df = build_bio_dataframe(sentences_df, aspects_df)

    sentence_ids = sentences_df["sentence_id"].tolist()
    train_ids, val_ids, test_ids = split_sentence_ids(sentence_ids, seed=seed)

    bio_train = filter_by_sentence_ids(bio_df, train_ids)
    bio_val = filter_by_sentence_ids(bio_df, val_ids)
    bio_test = filter_by_sentence_ids(bio_df, test_ids)

    word_vocab = build_vocab(list(bio_train["tokens"]) + [[ASP_START, ASP_END]], min_freq=1, extra_tokens=[ASP_START, ASP_END])
    label2id_bio = {"O": 0, "B-ASP": 1, "I-ASP": 2}
    id2label_bio = {idx: label for label, idx in label2id_bio.items()}

    bio_train_loader, bio_val_loader, bio_test_loader = _build_bio_loaders(
        bio_train,
        bio_val,
        bio_test,
        word_vocab,
        label2id_bio,
        cfg,
    )

    bio_model = BiLSTMTagger(
        vocab_size=len(word_vocab),
        embedding_dim=cfg.bio_embedding_dim,
        hidden_dim=cfg.bio_hidden_dim,
        num_labels=len(label2id_bio),
        padding_idx=0,
        dropout=cfg.bio_dropout,
    )
    bio_history = train_sequence_model(
        bio_model,
        bio_train_loader,
        bio_val_loader,
        device,
        epochs=cfg.bio_epochs,
        lr=cfg.bio_lr,
    )
    print("BIO history tail:")
    print(bio_history.tail(1))

    bio_test_metrics = evaluate_sequence_model(bio_model, bio_test_loader, device)
    print("BIO test:", bio_test_metrics)

    y_true_bio, y_pred_bio = collect_sequence_predictions(bio_model, bio_test_loader, device)
    bio_report = _print_classification_report(y_true_bio, y_pred_bio, id2label_bio)
    bio_best_epoch, bio_best_score = _best_epoch(bio_history, "val_macro_f1")
    results_sections.append(
        "\n".join(
            [
                "Task: Aspect Term Extraction (BIO)",
                f"Best epoch: {bio_best_epoch}",
                f"Best val_macro_f1: {bio_best_score:.6f}",
                f"Test metrics: {bio_test_metrics}",
                "",
                "Classification report:",
                bio_report,
            ]
        )
    )

    polarity_df, polarity_label2id, polarity_id2label = build_polarity_dataframe(aspects_df)
    pol_train = filter_by_sentence_ids(polarity_df, train_ids)
    pol_val = filter_by_sentence_ids(polarity_df, val_ids)
    pol_test = filter_by_sentence_ids(polarity_df, test_ids)

    train_category_texts = categories_df[categories_df["sentence_id"].isin(train_ids)]["text"].tolist()
    word_vocab_full = build_vocab(
        list(bio_train["tokens"])
        + [tokenize_with_spans(text)[0] for text in pol_train["marked_text"].tolist()]
        + [tokenize_with_spans(text)[0] for text in train_category_texts],
        min_freq=1,
        extra_tokens=[ASP_START, ASP_END],
    )

    pol_train_loader, pol_val_loader, pol_test_loader = _build_text_loaders(
        pol_train["marked_text"].tolist(),
        pol_train["label_id"].tolist(),
        pol_val["marked_text"].tolist(),
        pol_val["label_id"].tolist(),
        pol_test["marked_text"].tolist(),
        pol_test["label_id"].tolist(),
        word_vocab_full,
        cfg,
    )

    pol_model = LSTMClassifier(
        vocab_size=len(word_vocab_full),
        embedding_dim=cfg.cls_embedding_dim,
        hidden_dim=cfg.cls_hidden_dim,
        num_labels=len(polarity_label2id),
        padding_idx=0,
        dropout=cfg.cls_dropout,
    )
    pol_history = train_classifier(
        pol_model,
        pol_train_loader,
        pol_val_loader,
        device,
        epochs=cfg.cls_epochs,
        lr=cfg.cls_lr,
        multilabel=False,
    )
    print("Polarity history tail:")
    print(pol_history.tail(1))

    pol_test_metrics = evaluate_classifier(pol_model, pol_test_loader, device, multilabel=False)
    print("Polarity test:", pol_test_metrics)

    y_true_pol, y_pred_pol = collect_cls_predictions(pol_model, pol_test_loader, device, multilabel=False)
    pol_report = _print_classification_report(y_true_pol, y_pred_pol, polarity_id2label)
    pol_best_epoch, pol_best_score = _best_epoch(pol_history, "val_macro_f1")
    results_sections.append(
        "\n".join(
            [
                "Task: Aspect Polarity Classification",
                f"Best epoch: {pol_best_epoch}",
                f"Best val_macro_f1: {pol_best_score:.6f}",
                f"Test metrics: {pol_test_metrics}",
                "",
                "Classification report:",
                pol_report,
            ]
        )
    )

    category_sentence_df, category2id, id2category = build_category_sentence_dataframe(sentences_df, categories_df)
    cat_train = filter_by_sentence_ids(category_sentence_df, train_ids)
    cat_val = filter_by_sentence_ids(category_sentence_df, val_ids)
    cat_test = filter_by_sentence_ids(category_sentence_df, test_ids)

    cat_train_loader, cat_val_loader, cat_test_loader = _build_text_loaders(
        cat_train["text"].tolist(),
        cat_train["target"].tolist(),
        cat_val["text"].tolist(),
        cat_val["target"].tolist(),
        cat_test["text"].tolist(),
        cat_test["target"].tolist(),
        word_vocab_full,
        cfg,
    )

    cat_model = LSTMClassifier(
        vocab_size=len(word_vocab_full),
        embedding_dim=cfg.cls_embedding_dim,
        hidden_dim=cfg.cls_hidden_dim,
        num_labels=len(category2id),
        padding_idx=0,
        dropout=cfg.cls_dropout,
    )
    cat_history = train_classifier(
        cat_model,
        cat_train_loader,
        cat_val_loader,
        device,
        epochs=cfg.cls_epochs,
        lr=cfg.cls_lr,
        multilabel=True,
    )
    print("Category history tail:")
    print(cat_history.tail(1))

    cat_test_metrics = evaluate_classifier(cat_model, cat_test_loader, device, multilabel=True)
    print("Category test:", cat_test_metrics)
    y_true_cat, y_pred_cat = collect_cls_predictions(cat_model, cat_test_loader, device, multilabel=True)
    cat_report = _format_multilabel_classification_report(y_true_cat, y_pred_cat, id2category)
    print(cat_report)
    cat_test_micro = f1_score(y_true_cat, y_pred_cat, average="micro", zero_division=0)
    cat_test_macro = f1_score(y_true_cat, y_pred_cat, average="macro", zero_division=0)
    print("Category test micro F1:", cat_test_micro)
    print("Category test macro F1:", cat_test_macro)
    cat_best_epoch, cat_best_score = _best_epoch(cat_history, "val_micro_f1")
    results_sections.append(
        "\n".join(
            [
                "Task: Aspect Category Detection (Multi-label)",
                f"Best epoch: {cat_best_epoch}",
                f"Best val_micro_f1: {cat_best_score:.6f}",
                f"Test metrics: {cat_test_metrics}",
                "",
                "Classification report:",
                cat_report,
            ]
        )
    )

    demo_text = "The pasta was delicious but the waiter was rude and the prices were high."
    print("Demo inference:")
    print(
        end_to_end_absa(
            demo_text,
            bio_model,
            pol_model,
            cat_model,
            word_vocab,
            word_vocab_full,
            id2label_bio,
            polarity_id2label,
            id2category,
            device,
        )
    )

    summary = category_polarity_summary(categories_df)
    print("Category polarity summary:")
    print(summary)
    print("Top positive terms:")
    print(top_aspect_terms(aspects_df, "positive"))
    print("Top negative terms:")
    print(top_aspect_terms(aspects_df, "negative"))

    save_models_and_artifacts(
        model_dir=model_dir,
        bio_model=bio_model,
        pol_model=pol_model,
        cat_model=cat_model,
        word_vocab_full=word_vocab_full,
        word_vocab_bio=word_vocab,
        label2id_bio=label2id_bio,
        polarity_label2id=polarity_label2id,
        category2id=category2id,
    )
    result_text = ("\n\n".join(results_sections)).strip() + "\n"
    combined_results_path = os.path.join(model_dir, "results.txt")
    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    root_results_path = os.path.join(workspace_root, "results.txt")

    _write_text(combined_results_path, result_text)
    # _write_text(root_results_path, result_text)
    print("Saved best models to:", model_dir)
    print("Saved combined task results:", combined_results_path)
    # print("Saved root results file:", root_results_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Run modular LSTM ABSA pipeline")
    parser.add_argument("--xml", default="Restaurants_Train_v2.xml", help="Path to restaurant XML dataset")
    parser.add_argument("--model-dir", default="absa_lstm_models", help="Directory for saved models")
    parser.add_argument("--seed", default=42, type=int, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    run_pipeline(xml_path=args.xml, model_dir=args.model_dir, seed=args.seed)


if __name__ == "__main__":
    main()
