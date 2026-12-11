"""Check attention extraction and rollout against explicit matrix arithmetic."""

from types import SimpleNamespace

import pytest
import torch

from explanation_fakes import FakeTokenizer
from src.attention_explain import (
    explain_attention_cls_last, explain_attention_rollout,
    explain_attention_variants, normalized_attention,
)


class FakeAttentionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(id2label={0: "Negative", 1: "Positive"},
                                      max_position_embeddings=32, _attn_implementation="eager",
                                      _name_or_path="local")
        self.calls = 0
        self.layers = None

    def forward(self, input_ids, output_attentions, **kwargs):
        assert output_attentions and not self.training and not torch.is_grad_enabled()
        self.calls += 1
        n = input_ids.shape[1]
        first = torch.arange(1, n*n + 1, dtype=torch.float32).reshape(n, n)
        second = first.T + 2
        matrices = [matrix / matrix.sum(dim=-1, keepdim=True) for matrix in (first, second)]
        self.layers = tuple(torch.stack([matrix, matrix]).unsqueeze(0) for matrix in matrices)
        return SimpleNamespace(attentions=self.layers, logits=torch.tensor([[0.0, 1.0]]))


def test_both_variants_single_forward_alignment_and_rollout_order():
    model = FakeAttentionModel()
    tokens = ["", "iyi ", "[PAD]", "kötü", "film", ""]
    results = explain_attention_variants("iyi [PAD] kötü film", tokens, model, FakeTokenizer(), 1)
    assert model.calls == 1
    for variant, result in results.items():
        assert len(result["values"]) == len(tokens)
        assert result["values"][0] == result["values"][-1] == result["values"][2] == 0.0
        assert all(value >= 0 for value in result["values"])
        assert result["method"] == "attn_" + variant
        assert result["target"] == "predicted"
        assert result["prob"] == pytest.approx(torch.softmax(torch.tensor([0.0, 1.0]), 0)[1])
    cls = model.layers[-1][0].mean(0)[0]
    assert results["cls_last"]["values"][1:5] == pytest.approx([cls[1], 0, cls[3], cls[4]])
    a, b = [normalized_attention(layer) for layer in model.layers]
    torch.testing.assert_close(a.sum(-1), torch.ones(6), atol=1e-6, rtol=0)
    torch.testing.assert_close(b.sum(-1), torch.ones(6), atol=1e-6, rtol=0)
    expected = (b @ a)[0]
    assert results["rollout"]["values"][1:5] == pytest.approx([expected[1], 0, expected[3], expected[4]])
    assert not torch.allclose(a @ b, b @ a)


@pytest.mark.parametrize("function", [explain_attention_cls_last, explain_attention_rollout])
def test_explicit_special_boundaries_and_nonempty_count(function):
    result = function("iyi kötü film", ["[CLS]", "iyi", "kötü", "film", "[SEP]"],
                      FakeAttentionModel(), FakeTokenizer(), 0)
    assert len(result["values"]) == 5
    assert result["values"][0] == result["values"][-1] == 0.0


def test_mismatched_shap_count_fails():
    with pytest.raises(ValueError, match="counts mismatch"):
        explain_attention_cls_last("iyi kötü", ["", "iyi", ""], FakeAttentionModel(), FakeTokenizer(), 1)


def test_non_eager_and_missing_attention_fail():
    model = FakeAttentionModel()
    model.config._attn_implementation = "sdpa"
    with pytest.raises(ValueError, match="eager"):
        explain_attention_cls_last("iyi", ["", "iyi", ""], model, FakeTokenizer(), 1)
    model.config._attn_implementation = "eager"
    model.forward = lambda **kwargs: SimpleNamespace(attentions=None, logits=None)
    with pytest.raises(ValueError, match="no attentions"):
        explain_attention_rollout("iyi", ["", "iyi", ""], model, FakeTokenizer(), 1)


def test_nonnegative_attention_assertion():
    with pytest.raises(ValueError, match="nonnegative"):
        normalized_attention(-torch.ones((1, 2, 3, 3)))
