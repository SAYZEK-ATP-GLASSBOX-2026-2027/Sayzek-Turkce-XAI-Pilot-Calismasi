"""Fit a LIME surrogate by masking actual model subword positions."""

import numpy as np
from lime.lime_base import LimeBase
from sklearn.metrics import pairwise_distances

from src import mask_eval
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
    mapping = shap_to_model_index(shap_tokens)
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
    pieces = tokenizer.tokenize(text)
    if sum(position is not None for position in mapping) != len(pieces):
        raise mask_eval.AlignmentError("SHAP and model subword counts mismatch")
    model_ids = list(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
    if (len(model_ids) != len(pieces) + 2 or model_ids[0] != tokenizer.cls_token_id
            or model_ids[-1] != tokenizer.sep_token_id):
        raise mask_eval.AlignmentError("Tokenizer input differs from CLS/subwords/SEP layout")
    special = set(tokenizer.all_special_tokens)
    eligible = [index for index, piece in enumerate(pieces) if piece not in special
                and model_ids[index + 1] not in tokenizer.all_special_ids]
    data = perturbations(len(eligible), num_samples, random_state)
    labels = []
    for start in range(0, num_samples, batch_size):
        encoded_batch = []

        for row in data[start:start + batch_size]:
            masked = [eligible[index] for index in np.flatnonzero(row == 0)]
            encoded_batch.append(mask_eval.mask_at_positions(
                model_ids, masked, tokenizer, keep_only=False,
            ))
        probabilities = np.asarray(predict_batch(encoded_batch), dtype=float)
        if (probabilities.shape != (len(encoded_batch), 2)
                or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1.0)):
            raise ValueError("predict_batch must return finite N x 2 probabilities")
        labels.extend(probabilities)
    labels = np.asarray(labels)
    coefficients = np.zeros(len(pieces), dtype=float)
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
    values = align_scores_to_shap(shap_tokens, coefficients)
    return {
        "model_source": str(model_source), "text": text, "tokens": list(shap_tokens),
        "values": values, "pred_label": pred_label,
        "pred_label_name": str(id2label.get(pred_label, id2label.get(str(pred_label), pred_label))),
        "prob": float(labels[0, pred_label]), "target": "predicted", "method": "lime",
        "num_samples": num_samples, "random_state": random_state,
        "perturbation_space": "model_subword",
    }
