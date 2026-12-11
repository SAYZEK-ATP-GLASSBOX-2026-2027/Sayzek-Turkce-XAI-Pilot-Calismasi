"""Fit a LIME surrogate over the existing SHAP token masking protocol."""

import numpy as np
from lime.lime_base import LimeBase
from sklearn.metrics import pairwise_distances

from scripts.faithfulness import mask_and_predict, valid_token_indices
from src.token_alignment import align_scores_to_shap, shap_to_model_index


def perturbations(d: int, num_samples: int, random_state: int) -> np.ndarray:
    """Keep row zero intact; uniformly draw how many features to mask per row."""
    rng = np.random.RandomState(random_state)
    data = np.ones((num_samples, d), dtype=int)
    if d:
        sizes = rng.randint(1, d + 1, size=num_samples - 1)
        for row, size in enumerate(sizes, start=1):
            data[row, rng.choice(d, size=size, replace=False)] = 0
    return data


def explain_lime(
    text: str, shap_tokens: list[str], model_source: str, predict_batch,
    pred_label: int, num_samples: int = 1000, random_state: int = 42,
) -> dict:
    """Return predicted-class LIME coefficients in the saved SHAP token schema.

    predict_batch accepts a list of encoded dictionaries and returns N x 2
    probabilities. It may expose tokenizer, id2label and batch_size attributes
    to reuse already loaded resources; otherwise the tokenizer/config are read
    strictly from local files.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be nonempty")
    if type(pred_label) is not int or pred_label not in (0, 1):
        raise ValueError("pred_label must be 0 or 1")
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("num_samples must be at least 2")
    # Validate the token container before encoding or fitting.
    shap_to_model_index(shap_tokens)
    tokenizer = getattr(predict_batch, "tokenizer", None)
    id2label = getattr(predict_batch, "id2label", None)
    if tokenizer is None or id2label is None:
        from transformers import AutoConfig, AutoTokenizer

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
        if id2label is None:
            id2label = AutoConfig.from_pretrained(model_source, local_files_only=True).id2label
    batch_size = getattr(predict_batch, "batch_size", 32)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    eligible = valid_token_indices(shap_tokens, tokenizer)
    data = perturbations(len(eligible), num_samples, random_state)
    labels = []
    for start in range(0, num_samples, batch_size):
        encoded_batch = []

        def collect(encoded, label):
            # Reuse the exact shared encoder without performing scalar forwards.
            # Its finite return value is discarded; real probabilities follow
            # in a single batched model call below.
            encoded_batch.append(encoded)
            return 0.5

        for row in data[start:start + batch_size]:
            masked = [eligible[index] for index in np.flatnonzero(row == 0)]
            mask_and_predict(shap_tokens, masked, tokenizer, collect, pred_label)
        probabilities = np.asarray(predict_batch(encoded_batch), dtype=float)
        if (probabilities.shape != (len(encoded_batch), 2)
                or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1.0)):
            raise ValueError("predict_batch must return finite N x 2 probabilities")
        labels.extend(probabilities)
    labels = np.asarray(labels)
    coefficients = np.zeros(len(shap_tokens), dtype=float)
    if eligible:
        distances = pairwise_distances(data, data[:1], metric="cosine").ravel()
        width = np.sqrt(len(eligible)) * 0.75
        base = LimeBase(lambda distance: np.exp(-(distance ** 2) / width ** 2),
                        verbose=False, random_state=random_state)
        _, weights, _, _ = base.explain_instance_with_data(
            data, labels, distances, pred_label, num_features=len(eligible), feature_selection="none",
        )
        for feature, weight in weights:
            coefficients[eligible[feature]] = float(weight)
    values = align_scores_to_shap(
        shap_tokens, [coefficients[index] for index, token in enumerate(shap_tokens) if token.strip()],
    )
    return {
        "model_source": str(model_source), "text": text, "tokens": list(shap_tokens),
        "values": values, "pred_label": pred_label,
        "pred_label_name": str(id2label.get(pred_label, id2label.get(str(pred_label), pred_label))),
        "prob": float(labels[0, pred_label]), "target": "predicted", "method": "lime",
        "num_samples": num_samples, "random_state": random_state,
    }
