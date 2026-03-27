"""Training and evaluation utilities for sequence tagging and classification."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def train_sequence_model(model, train_loader, val_loader, device, epochs=6, lr=1e-3):
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_score = float("-inf")
    best_epoch = -1
    best_state = None

    model.to(device)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            lengths = batch["lengths"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        val_metrics = evaluate_sequence_model(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss / max(1, len(train_loader)), **val_metrics}
        history.append(row)
        print(row)

        score = val_metrics["val_macro_f1"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best sequence checkpoint from epoch {best_epoch} (val_macro_f1={best_score:.4f})")

    return pd.DataFrame(history)


def evaluate_sequence_model(model, data_loader, device):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            lengths = batch["lengths"].to(device)
            mask = batch["mask"].to(device)

            logits = model(input_ids, lengths)
            preds = torch.argmax(logits, dim=-1)

            for idx in range(input_ids.size(0)):
                valid_len = int(mask[idx].sum().item())
                y_true.extend(labels[idx][:valid_len].cpu().tolist())
                y_pred.extend(preds[idx][:valid_len].cpu().tolist())

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    return {"val_accuracy": acc, "val_macro_f1": f1, "val_precision": p, "val_recall": r}


def collect_sequence_predictions(model, data_loader, device):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            lengths = batch["lengths"].to(device)
            mask = batch["mask"].to(device)

            logits = model(input_ids, lengths)
            preds = torch.argmax(logits, dim=-1)

            for idx in range(input_ids.size(0)):
                valid_len = int(mask[idx].sum().item())
                y_true.extend(labels[idx][:valid_len].cpu().tolist())
                y_pred.extend(preds[idx][:valid_len].cpu().tolist())

    return y_true, y_pred


def train_classifier(model, train_loader, val_loader, device, epochs=6, lr=1e-3, multilabel=False):
    criterion = nn.BCEWithLogitsLoss() if multilabel else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)

    history = []
    best_score = float("-inf")
    best_epoch = -1
    best_state = None
    metric_key = "val_micro_f1" if multilabel else "val_macro_f1"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            lengths = batch["lengths"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        val_metrics = evaluate_classifier(model, val_loader, device, multilabel=multilabel)
        row = {"epoch": epoch, "train_loss": train_loss / max(1, len(train_loader)), **val_metrics}
        history.append(row)
        print(row)

        score = val_metrics[metric_key]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best classifier checkpoint from epoch {best_epoch} ({metric_key}={best_score:.4f})")

    return pd.DataFrame(history)


def evaluate_classifier(model, data_loader, device, multilabel=False, threshold=0.5):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            lengths = batch["lengths"].to(device)

            logits = model(input_ids, lengths)
            if multilabel:
                probs = torch.sigmoid(logits)
                preds = (probs >= threshold).int().cpu().numpy()
                y_pred.append(preds)
                y_true.append(labels.int().cpu().numpy())
            else:
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                y_pred.extend(preds.tolist())
                y_true.extend(labels.cpu().numpy().tolist())

    if multilabel:
        y_true = np.vstack(y_true)
        y_pred = np.vstack(y_pred)
        micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        return {"val_micro_f1": micro_f1, "val_macro_f1": macro_f1}

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return {"val_accuracy": acc, "val_macro_f1": macro_f1}


def collect_cls_predictions(model, data_loader, device, multilabel=False, threshold=0.5):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            lengths = batch["lengths"].to(device)

            logits = model(input_ids, lengths)
            if multilabel:
                probs = torch.sigmoid(logits)
                preds = (probs >= threshold).int().cpu().numpy()
                y_pred.append(preds)
                y_true.append(labels.int().cpu().numpy())
            else:
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                y_pred.extend(preds.tolist())
                y_true.extend(labels.cpu().numpy().tolist())

    if multilabel:
        return np.vstack(y_true), np.vstack(y_pred)
    return np.array(y_true), np.array(y_pred)
