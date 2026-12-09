"""Check one small, offline SHAP explanation when BERTurk is cached."""

import json

import pytest

from conftest import hf_cache_has


def test_explain_contract():
    model_source = "dbmdz/bert-base-turkish-cased"
    if not hf_cache_has(model_source):
        pytest.skip(f"No complete local cache for {model_source}; a human must run make fetch.")

    import torch
    from src.explain import explain_sentence

    previous_threads = torch.get_num_threads()
    try:
        # Keep the single CPU explanation from competing with a human training run.
        torch.set_num_threads(1)
        result = explain_sentence(
            "Bu film harikaydı.", model_source,
            max_evals=20, target="predicted", device="cpu",
        )
    finally:
        torch.set_num_threads(previous_threads)

    assert isinstance(result, dict)
    assert set(result) == {
        "model_source", "text", "tokens", "values", "pred_label",
        "pred_label_name", "prob", "target", "max_evals",
    }
    assert isinstance(result["tokens"], list)
    assert result["tokens"]
    assert all(isinstance(token, str) for token in result["tokens"])
    assert isinstance(result["values"], list)
    assert len(result["tokens"]) == len(result["values"])
    assert all(isinstance(value, float) for value in result["values"])
    assert result["pred_label"] in {0, 1}
    assert isinstance(result["pred_label_name"], str)
    assert 0.0 <= result["prob"] <= 1.0
    assert result["model_source"] == model_source
    assert result["text"] == "Bu film harikaydı."
    assert result["target"] == "predicted"
    assert result["max_evals"] == 20
    json.dumps(result, allow_nan=False)
