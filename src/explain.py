"""Explain binary sentiment predictions with token-level SHAP values."""

import os
from pathlib import Path

import shap
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


def explain_sentence(
    text: str,
    model_source: str,
    max_evals: int = 300,
    target: str | int = "predicted",
    device: str | None = None,
) -> dict:
    """Return token-level SHAP attributions for a sentiment classifier."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    if type(max_evals) is not int or max_evals < 2:
        raise ValueError("max_evals must be an integer of at least 2")
    if target != "predicted" and (type(target) is not int or target not in (0, 1)):
        raise ValueError("target must be 'predicted', 0, or 1")

    offline = any(
        os.environ.get(variable, "").upper() in {"1", "ON", "YES", "TRUE"}
        for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    local_files_only = Path(model_source).is_dir() or offline
    tokenizer = AutoTokenizer.from_pretrained(
        model_source, local_files_only=local_files_only,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, num_labels=2, local_files_only=local_files_only,
    )
    classifier = pipeline(
        "text-classification", model=model, tokenizer=tokenizer,
        top_k=None, function_to_apply="softmax", device=device or "cpu",
    )
    scores = classifier([text])[0]
    prediction = max(scores, key=lambda score: score["score"])
    pred_label = int(model.config.label2id[prediction["label"]])
    target_index = pred_label if target == "predicted" else target

    explainer = shap.Explainer(classifier, masker=shap.maskers.Text(tokenizer))
    explanation = explainer([text], max_evals=max_evals)
    # Preserve boundary markers together with their corresponding contributions.
    tokens = [str(token) for token in explanation.data[0]]
    values = [float(value) for value in explanation.values[0, :, target_index]]
    if len(tokens) != len(values):
        raise ValueError("SHAP returned different token and attribution counts")

    return {
        "model_source": str(model_source),
        "text": text,
        "tokens": tokens,
        "values": values,
        "pred_label": pred_label,
        "pred_label_name": str(prediction["label"]),
        "prob": float(prediction["score"]),
        "target": target,
        "max_evals": max_evals,
    }
