"""Verify LIME uses the common mask encoder and deterministic subword features."""

from types import SimpleNamespace

import numpy as np
import pytest

from explanation_fakes import FakePredictor
from scripts import faithfulness
from src import explanation_runtime as runtime
from src import lime_explain


def test_lime_alignment_repeatability_signs_and_shared_mask(monkeypatch):
    tokens = ["", "[CLS]", "iyi ", "kötü", "[UNK]", "film", "[PAD]", "[SEP]", " "]
    calls = []
    original = lime_explain.mask_and_predict
    assert original is faithfulness.mask_and_predict

    def counted(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(lime_explain, "mask_and_predict", counted)
    predictor = FakePredictor()
    first = lime_explain.explain_lime("iyi kötü film", tokens, "local", predictor, 1, 100, 42)
    second = lime_explain.explain_lime("iyi kötü film", tokens, "local", FakePredictor(), 1, 100, 42)
    assert first == second
    assert first["method"] == "lime" and first["target"] == "predicted"
    assert first["pred_label_name"] == "Positive" and first["prob"] == 0.5
    assert len(first["values"]) == len(tokens)
    assert first["values"][2] > 0 and first["values"][3] < 0
    assert all(first["values"][i] == 0.0 for i in (0, 1, 4, 6, 7, 8))
    assert len(calls) == 200 and calls[0] == calls[100] == []
    assert all(set(indices) <= {2, 3, 5} for indices in calls)
    assert [len(batch) for batch in predictor.batches] == [32, 32, 32, 4]
    negative = lime_explain.explain_lime("iyi kötü film", tokens, "local", FakePredictor(), 0, 100, 42)
    assert negative["values"][2] < 0 < negative["values"][3]


def test_uniform_mask_count_sampling_matches_reference():
    rng = np.random.RandomState(42)
    sizes = rng.randint(1, 6, size=999)
    expected = np.ones((1000, 5), dtype=int)
    for row, size in enumerate(sizes, 1):
        expected[row, rng.choice(5, size=size, replace=False)] = 0
    data = lime_explain.perturbations(5, 1000, 42)
    np.testing.assert_array_equal(data, expected)
    assert set((data[1:] == 0).sum(axis=1)) == {1, 2, 3, 4, 5}


def test_cosine_kernel_and_all_features(monkeypatch):
    observed = {}
    original = lime_explain.LimeBase

    class ObservedBase(original):
        def explain_instance_with_data(self, data, labels, distances, label, **kwargs):
            observed.update({"data": data, "label": label, **kwargs})
            np.testing.assert_allclose(self.kernel_fn(distances), np.exp(-distances**2 / (3 * 0.75**2)))
            assert distances[0] == pytest.approx(0.0)
            assert distances.max() == pytest.approx(1.0)
            return super().explain_instance_with_data(data, labels, distances, label, **kwargs)

    monkeypatch.setattr(lime_explain, "LimeBase", ObservedBase)
    lime_explain.explain_lime("iyi kötü film", ["", "iyi", "kötü", "film", ""], "local", FakePredictor(), 0, 50)
    assert observed["label"] == 0 and observed["num_features"] == 3
    assert observed["feature_selection"] == "none"


def test_no_eligible_features_stays_zero():
    result = lime_explain.explain_lime("[UNK]", ["", "[UNK]", ""], "local", FakePredictor(), 1, 2)
    assert result["values"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("probabilities", [np.zeros((3, 2)), [[0.1, 0.1]], [[float("nan"), 0.5]], [[-1, 2]]])
def test_invalid_batch_predictions_fail(probabilities):
    predictor = SimpleNamespace(tokenizer=FakePredictor.tokenizer, id2label=FakePredictor.id2label)

    class Bad:
        tokenizer, id2label = predictor.tokenizer, predictor.id2label

        def __call__(self, batch):
            return probabilities

    with pytest.raises(ValueError, match="probabilities"):
        lime_explain.explain_lime("iyi", ["", "iyi", ""], "local", Bad(), 1, 2)


def test_local_predictor_pads_batches_without_truncation():
    import torch

    class Model(torch.nn.Module):
        config = SimpleNamespace(max_position_embeddings=6)

        def forward(self, **inputs):
            assert inputs["input_ids"].shape == (2, 4)
            assert inputs["attention_mask"][0].tolist() == [1, 1, 1, 0]
            return SimpleNamespace(logits=torch.tensor([[0.0, 1.0], [1.0, 0.0]]))

    predictor = runtime.LocalPredictor.__new__(runtime.LocalPredictor)
    predictor.model, predictor.tokenizer = Model(), FakePredictor.tokenizer
    predictor.device, predictor.batch_size = torch.device("cpu"), 32
    batch = [predictor.tokenizer.prepare_for_model(ids) for ids in ([1], [1, 2])]
    result = predictor(batch)
    assert result.shape == (2, 2) and result[0, 1] > result[1, 1]
    with pytest.raises(ValueError, match="refusing truncation"):
        predictor([{"input_ids": list(range(7))}])


def test_missing_weights_fail_before_dependency_import(tmp_path):
    with pytest.raises(RuntimeError, match="Fine-tuned weights missing"):
        runtime.LocalPredictor(tmp_path)
