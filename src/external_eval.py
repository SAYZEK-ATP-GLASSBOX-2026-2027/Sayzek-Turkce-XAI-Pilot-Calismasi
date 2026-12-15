"""Offline external validation utilities for binary sentiment classifiers."""

import csv
import math
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_KEYS = ("berturk", "electra", "xlmr")
WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
ID2LABEL = {0: "Negative", 1: "Positive"}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the two-sided Wilson score confidence interval for k/n."""
    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer")
    if type(k) is not int or k < 0 or k > n:
        raise ValueError("k must be an integer between 0 and n")
    phat = k / n
    denom = 1.0 + (z ** 2) / n
    center = (phat + (z ** 2) / (2.0 * n)) / denom
    halfwidth = z * math.sqrt(phat * (1.0 - phat) / n + (z ** 2) / (4.0 * n ** 2)) / denom
    return max(0.0, center - halfwidth), min(1.0, center + halfwidth)


def resolve_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve repository-relative paths against the given project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def load_external_validation(
    config: dict, *, root: Path = PROJECT_ROOT,
) -> tuple[list[dict], list[dict]]:
    """Read the external validation CSV and split into binary and neutral rows."""
    if "external_validation" not in config:
        raise ValueError("Missing external_validation section in config")
    settings = config["external_validation"]
    path = resolve_path(settings["path"], root)
    if not path.is_file():
        raise FileNotFoundError(f"Missing external validation file: {path}")

    text_column = settings["text_column"]
    label_column = settings["label_column"]
    label_map = settings["label_map"]
    if label_map != {"Negative": 0, "Positive": 1}:
        raise ValueError("Expected label_map {'Negative': 0, 'Positive': 1}")
    allowed_labels = set(settings["allowed_source_labels"])
    if not set(label_map).issubset(allowed_labels):
        raise ValueError("allowed_source_labels must include Negative and Positive")
    neutral_label = settings.get("neutral_label", "Notr")
    if neutral_label is not None and neutral_label not in allowed_labels:
        raise ValueError(f"neutral_label {neutral_label!r} must be in allowed_source_labels")

    binary_rows: list[dict] = []
    neutral_rows: list[dict] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        for column in (text_column, label_column):
            if column not in fieldnames:
                raise ValueError(f"Missing configured CSV column: {column!r}")
        for index, raw in enumerate(reader, start=1):
            raw_label = (raw.get(label_column) or "").strip()
            if raw_label not in allowed_labels:
                raise ValueError(
                    f"Unexpected source label at row {index}: {raw_label!r}"
                )
            text = (raw.get(text_column) or "").strip()
            if not text:
                raise ValueError(f"Empty text at row {index}")
            record = {
                "id": f"ext{index:04d}",
                "text": text,
                "raw_label": raw_label,
                "film_name": (raw.get("film_name") or "").strip(),
                "point_num": (raw.get("point_num") or "").strip(),
            }
            if raw_label in label_map:
                record["label"] = int(label_map[raw_label])
                binary_rows.append(record)
            elif neutral_label is not None and raw_label == neutral_label:
                neutral_rows.append(record)

    if not binary_rows:
        raise ValueError(f"No binary examples found in {path}")
    return binary_rows, neutral_rows


def load_finetuned_classifier(model_source: Path, device: str | None = None):
    """Load a locally fine-tuned binary classifier strictly offline."""
    source = Path(model_source)
    if not (source / "config.json").is_file() or not any(
        (source / name).is_file() for name in WEIGHT_FILES
    ):
        raise RuntimeError(
            f"Fine-tuned weights missing: {source}; a human must run make train first."
        )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(source), local_files_only=True,
    )
    if device is not None:
        torch_device = torch.device(device)
    elif torch.cuda.is_available():
        torch_device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        torch_device = torch.device("mps")
    else:
        torch_device = torch.device("cpu")
    model = model.to(torch_device)
    model.eval()
    return model, tokenizer, torch_device


def binary_entropy_bits(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy in bits (range [0, 1] for 2 classes)."""
    safe = np.clip(probs, 1e-12, 1.0)
    terms = np.where(probs > 0.0, probs * np.log2(safe), 0.0)
    entropy = -np.sum(terms, axis=-1)
    return np.clip(entropy, 0.0, 1.0)


def score_texts(
    texts: list[str],
    tokenizer,
    model,
    device,
    *,
    max_length: int,
    batch_size: int = 32,
) -> dict:
    """Score texts in batches and record exact pre-truncation token counts."""
    if type(max_length) is not int or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not texts:
        return {
            "probs": np.empty((0, 2), dtype=float),
            "pred_labels": [],
            "confidences": [],
            "entropies_bits": [],
            "full_token_lengths": [],
            "is_truncated": [],
            "truncated_count": 0,
            "truncated_ratio": 0.0,
        }

    import torch

    all_probs = []
    full_token_lengths: list[int] = []
    is_truncated: list[bool] = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        raw_encoded = tokenizer(
            batch_texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        batch_lengths = [len(ids) for ids in raw_encoded["input_ids"]]
        full_token_lengths.extend(batch_lengths)
        is_truncated.extend(length > max_length for length in batch_lengths)

        encoded = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
        with torch.inference_mode():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        all_probs.append(probs)

    probs_arr = np.concatenate(all_probs, axis=0).astype(float)
    pred_labels = [int(label) for label in np.argmax(probs_arr, axis=-1)]
    confidences = [float(value) for value in np.max(probs_arr, axis=-1)]
    entropies_bits = [float(value) for value in binary_entropy_bits(probs_arr)]
    truncated_count = sum(1 for flag in is_truncated if flag)

    return {
        "probs": probs_arr,
        "pred_labels": pred_labels,
        "confidences": confidences,
        "entropies_bits": entropies_bits,
        "full_token_lengths": full_token_lengths,
        "is_truncated": is_truncated,
        "truncated_count": truncated_count,
        "truncated_ratio": float(truncated_count / len(texts)),
    }


def summarize_binary_metrics(
    gold_labels: list[int],
    pred_labels: list[int],
    truncated_count: int,
) -> dict:
    """Compute binary classification metrics, Wilson 95% CI, and confusion matrix."""
    if not gold_labels or len(gold_labels) != len(pred_labels):
        raise ValueError("gold_labels and pred_labels must be nonempty and equal length")
    n = len(gold_labels)
    correct = sum(1 for g, p in zip(gold_labels, pred_labels) if g == p)
    accuracy = float(accuracy_score(gold_labels, pred_labels))
    ci_lo, ci_hi = wilson_interval(correct, n)
    f1_macro = float(
        f1_score(gold_labels, pred_labels, labels=[0, 1], average="macro", zero_division=0)
    )
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        gold_labels, pred_labels, labels=[0, 1], zero_division=0,
    )
    cm = confusion_matrix(gold_labels, pred_labels, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return {
        "n_examples": n,
        "n_correct": correct,
        "accuracy": accuracy,
        "accuracy_ci95": [float(ci_lo), float(ci_hi)],
        "f1_macro": f1_macro,
        "per_class": {
            "Negative": {
                "precision": float(precision[0]),
                "recall": float(recall[0]),
                "f1": float(f1_per_class[0]),
                "support": int(support[0]),
            },
            "Positive": {
                "precision": float(precision[1]),
                "recall": float(recall[1]),
                "f1": float(f1_per_class[1]),
                "support": int(support[1]),
            },
        },
        "confusion_matrix": {
            "labels": ["Negative", "Positive"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "truncated_count": int(truncated_count),
        "truncated_ratio": float(truncated_count / n),
    }


def summarize_neutral_diagnostics(
    pred_labels: list[int],
    probs: np.ndarray,
    confidences: list[float],
    entropies_bits: list[float],
    truncated_count: int,
) -> dict:
    """Summarize binary classifier confidence, entropy, and class bias on neutral texts."""
    n = len(pred_labels)
    if n == 0:
        return {"n_examples": 0}
    n_negative = sum(1 for label in pred_labels if label == 0)
    n_positive = sum(1 for label in pred_labels if label == 1)
    conf_arr = np.asarray(confidences, dtype=float)
    ent_arr = np.asarray(entropies_bits, dtype=float)
    prob_pos = np.asarray(probs[:, 1], dtype=float)

    return {
        "n_examples": n,
        "predicted_counts": {"Negative": n_negative, "Positive": n_positive},
        "predicted_ratios": {
            "Negative": float(n_negative / n),
            "Positive": float(n_positive / n),
        },
        "confidence_mean": float(np.mean(conf_arr)),
        "confidence_median": float(np.median(conf_arr)),
        "confidence_std": float(np.std(conf_arr)),
        "confidence_min": float(np.min(conf_arr)),
        "confidence_max": float(np.max(conf_arr)),
        "high_confidence_ge_0_80_ratio": float(np.mean(conf_arr >= 0.80)),
        "high_confidence_ge_0_90_ratio": float(np.mean(conf_arr >= 0.90)),
        "entropy_bits_mean": float(np.mean(ent_arr)),
        "entropy_bits_median": float(np.median(ent_arr)),
        "entropy_bits_std": float(np.std(ent_arr)),
        "prob_positive_mean": float(np.mean(prob_pos)),
        "prob_positive_median": float(np.median(prob_pos)),
        "truncated_count": int(truncated_count),
        "truncated_ratio": float(truncated_count / n),
    }
