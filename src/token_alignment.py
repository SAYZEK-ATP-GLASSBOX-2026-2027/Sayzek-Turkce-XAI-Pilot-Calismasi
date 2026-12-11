"""Align model subword scores with saved SHAP boundary positions."""

import math


def shap_to_model_index(shap_tokens: list[str]) -> list[int | None]:
    """Map nonempty SHAP positions to consecutive model subword indices."""
    if not isinstance(shap_tokens, list) or not all(isinstance(t, str) for t in shap_tokens):
        raise ValueError("SHAP tokens must be a list of strings")
    result = []
    index = 0
    for token in shap_tokens:
        result.append(index if token.strip() else None)
        index += bool(token.strip())
    return result


def align_scores_to_shap(shap_tokens: list[str], model_subword_scores: list[float]) -> list[float]:
    """Insert zero boundary scores, rejecting mismatched counts or nonfinite data."""
    mapping = shap_to_model_index(shap_tokens)
    scores = [float(value) for value in model_subword_scores]
    if sum(index is not None for index in mapping) != len(scores):
        raise ValueError("SHAP and model subword counts mismatch")
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("Subword scores must be finite")
    return [0.0 if index is None else scores[index] for index in mapping]
