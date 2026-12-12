"""Evaluate saved attributions by masking actual model input IDs in place."""

import math
from statistics import mean

from src.faithfulness import (
    comprehensiveness, count_positive, mask_top_k_indices, random_baseline_masks, sufficiency,
)
from src.token_alignment import shap_to_model_index


MODES = ("signed", "abs")


class AlignmentError(ValueError):
    """A saved attribution cannot be mapped to the complete model input."""


def empty_skip_counts(ks, modes=MODES):
    """Allocate all skip reasons independently for each requested k/mode."""
    return {k: {mode: {
        "n_skipped_insufficient_tokens": 0,
        "n_skipped_insufficient_positive": 0,
        "n_skipped_alignment": 0,
    } for mode in modes} for k in ks}


def encoded_from_input_ids(model_ids: list[int]) -> dict:
    """Encode one unpadded, untruncated single sentence."""
    return {"input_ids": list(model_ids), "attention_mask": [1] * len(model_ids),
            "token_type_ids": [0] * len(model_ids)}


def mask_at_positions(
    model_ids: list[int], subword_positions: list[int], tokenizer, *, keep_only: bool,
) -> dict:
    """Mask subword slots (offset by one) while preserving every special ID.

    The input includes CLS/SEP; positions index tokenizer.tokenize(text),
    including any special tokens appearing literally inside the sentence.
    """
    mask_id = tokenizer.mask_token_id
    if mask_id is None:
        raise RuntimeError("Tokenizer must define mask_token_id")
    if (len(model_ids) < 2 or model_ids[0] != tokenizer.cls_token_id
            or model_ids[-1] != tokenizer.sep_token_id):
        raise ValueError("Expected a single CLS/subwords/SEP input")
    selected = set(subword_positions)
    if (len(selected) != len(subword_positions)
            or any(type(i) is not int or not 0 <= i < len(model_ids) - 2 for i in selected)):
        raise ValueError("Positions must be unique model subword indices")
    special_ids = set(tokenizer.all_special_ids) | {tokenizer.cls_token_id, tokenizer.sep_token_id}
    masked = list(model_ids)
    for position in range(len(model_ids) - 2):
        slot = position + 1
        if model_ids[slot] in special_ids:
            continue
        if (position not in selected) if keep_only else (position in selected):
            masked[slot] = mask_id
    return encoded_from_input_ids(masked)


def evaluate_example(
    text: str, shap_tokens: list[str], scores: list[float], pred_label: int,
    tokenizer, predict, ks: list[int], repeats: int = 10, seed: int = 42,
    modes: tuple[str, ...] = MODES,
) -> tuple[list[dict], dict]:
    """Return per-k/mode scores and counters using model subword positions.

    predict receives an encoded dict and scores the fixed pred_label class.
    AlignmentError is handled by the record aggregator, never silently ignored.
    """
    if not modes or any(mode not in MODES for mode in modes) or len(set(modes)) != len(modes):
        raise ValueError("modes must contain unique signed/abs modes")
    if (not ks or any(type(k) is not int or k < 1 for k in ks)
            or type(repeats) is not int or repeats < 1):
        raise ValueError("ks and repeats must be positive integers")
    if type(pred_label) is not int or pred_label not in (0, 1):
        raise ValueError("pred_label must be 0 or 1")
    mapping = shap_to_model_index(shap_tokens)
    if len(shap_tokens) != len(scores):
        raise AlignmentError("Tokens and scores have different lengths")
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("Attributions must be finite")
    pieces = tokenizer.tokenize(text)
    if sum(index is not None for index in mapping) != len(pieces):
        raise AlignmentError("SHAP and model subword counts mismatch")
    model_ids = list(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
    expected = [tokenizer.cls_token_id, *tokenizer.convert_tokens_to_ids(pieces), tokenizer.sep_token_id]
    if model_ids != expected:
        raise AlignmentError("Tokenizer input differs from CLS/subwords/SEP layout")
    scores_model = [0.0] * len(pieces)
    for index, position in enumerate(mapping):
        if position is not None:
            scores_model[position] = scores[index]
    special = set(tokenizer.all_special_tokens)
    eligible = [i for i, piece in enumerate(pieces) if piece not in special
                and model_ids[i + 1] not in tokenizer.all_special_ids]
    values = [scores_model[i] for i in eligible]

    def probability(encoded):
        value = float(predict(encoded))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Prediction must be a finite probability")
        return value

    # Compute p0 from the actual encoded sentence, once per example.
    p0 = probability(encoded_from_input_ids(model_ids))
    rows, skipped = [], empty_skip_counts(ks, modes)

    def measure(positions):
        return (
            comprehensiveness(p0, probability(mask_at_positions(
                model_ids, positions, tokenizer, keep_only=False))),
            sufficiency(p0, probability(mask_at_positions(
                model_ids, positions, tokenizer, keep_only=True))),
        )

    for k in ks:
        active = []
        for mode in modes:
            if k > len(eligible):
                skipped[k][mode]["n_skipped_insufficient_tokens"] += 1
            elif mode == "signed" and count_positive(values) < k:
                skipped[k][mode]["n_skipped_insufficient_positive"] += 1
            else:
                active.append(mode)
        if not active:
            continue
        random_scores = [measure([eligible[i] for i in mask]) for mask in
                         random_baseline_masks(len(eligible), k, repeats, seed=seed)]
        random_means = {
            "comprehensiveness_random_mean": mean(score[0] for score in random_scores),
            "sufficiency_random_mean": mean(score[1] for score in random_scores),
        }
        for mode in active:
            selected = [eligible[i] for i in mask_top_k_indices(values, k, mode)]
            comp, suff = measure(selected)
            rows.append({"k": k, "mode": mode, "comprehensiveness_score": comp,
                         "sufficiency_score": suff, **random_means, "p0": p0})
    return rows, skipped
