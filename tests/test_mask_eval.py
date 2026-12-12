"""Check actual-ID masking, shared random pools, and local-model probabilities."""

from pathlib import Path

import pytest

from scripts.faithfulness import load_local_predictor
from src import mask_eval as evaluation


class FakeTokenizer:
    cls_token_id, sep_token_id, mask_token_id = 2, 3, 9
    all_special_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    all_special_ids = [0, 1, 2, 3, 9]
    vocab = {"ürün": 10, "##cu": 11, "iyi": 12,
             **dict(zip(all_special_tokens, all_special_ids))}

    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, pieces):
        return [self.vocab.get(piece, 1) for piece in pieces]

    def __call__(self, text, **kwargs):
        return evaluation.encoded_from_input_ids([2, *self.convert_tokens_to_ids(self.tokenize(text)), 3])


def fake_predict(encoded, label=1):
    probability = sum((index + 1) * value for index, value in enumerate(encoded["input_ids"])) / 1000
    return probability if label == 1 else 1 - probability


def example():
    return {"text": "ürün ##cu [UNK] iyi", "tokens": ["", "ürün ", "cu ", "[UNK]", "iyi", ""],
            "values": [0, 2, -3, 100, 4, 0], "pred_label": 1, "prob": 0.99, "target": "predicted"}


def evaluate(record=None, tokenizer=None, predict=fake_predict, **kwargs):
    record = example() if record is None else record
    return evaluation.evaluate_example(record["text"], record["tokens"], record["values"],
                                       record["pred_label"], tokenizer or FakeTokenizer(), predict,
                                       kwargs.pop("ks", [1]), **kwargs)


@pytest.mark.parametrize("keep_only", [True, False])
def test_special_ids_are_never_masked_even_inside_sentence(keep_only):
    tokenizer = FakeTokenizer()
    ids = [2, 10, 2, 1, 3, 11, 9, 0, 3]
    original = ids.copy()
    encoded = evaluation.mask_at_positions(ids, list(range(7)), tokenizer, keep_only=keep_only)
    assert ids == original
    for index in (0, 2, 3, 4, 6, 7, 8):
        assert encoded["input_ids"][index] == original[index]
    assert encoded["input_ids"][1] == (10 if keep_only else tokenizer.mask_token_id)
    assert encoded["attention_mask"] == [1] * len(ids)
    assert encoded["token_type_ids"] == [0] * len(ids)


def test_empty_selection_comprehensiveness_zero_and_sufficiency_all_masked():
    tokenizer = FakeTokenizer()
    ids = tokenizer(example()["text"])["input_ids"]
    p0 = fake_predict(evaluation.encoded_from_input_ids(ids))
    assert fake_predict(evaluation.mask_at_positions(ids, [], tokenizer, keep_only=False)) == p0
    kept = evaluation.mask_at_positions(ids, [], tokenizer, keep_only=True)
    assert kept["input_ids"] == [2, 9, 9, 1, 9, 3]
    assert p0 - fake_predict(kept) == pytest.approx(0.023)


def test_mask_id_comes_from_tokenizer_and_missing_mask_fails():
    tokenizer = FakeTokenizer()
    tokenizer.mask_token_id = 77
    assert evaluation.mask_at_positions([2, 10, 3], [0], tokenizer, keep_only=False)["input_ids"] == [2, 77, 3]
    tokenizer.mask_token_id = None
    with pytest.raises(RuntimeError, match="mask_token_id"):
        evaluation.mask_at_positions([2, 10, 3], [], tokenizer, keep_only=True)


@pytest.mark.parametrize("positions", [[-1], [4], [0, 0], [True]])
def test_invalid_positions_rejected(positions):
    with pytest.raises(ValueError, match="Positions"):
        evaluation.mask_at_positions([2, 10, 11, 1, 12, 3], positions, FakeTokenizer(), keep_only=False)


def test_actual_ids_used_once_for_p0_and_top_selection_uses_subwords():
    seen = []

    def predict(encoded):
        seen.append(encoded["input_ids"])
        return fake_predict(encoded)

    rows, _ = evaluate(predict=predict, repeats=2)
    ids = FakeTokenizer()(example()["text"])["input_ids"]
    assert seen[0] == ids
    assert seen.count(ids) == 1
    assert len(seen) == 1 + 2 * 2 + 2 * 2
    assert {row["p0"] for row in rows} == {fake_predict({"input_ids": ids})}
    assert rows[0]["comprehensiveness_score"] == pytest.approx(0.015)
    # The raw SHAP fragment would become UNK; the actual ##cu ID is retained.
    assert FakeTokenizer().convert_tokens_to_ids(["cu "]) == [1]
    assert seen[0][2] == 11


def test_random_and_method_masks_share_eligible_positions_and_seed(monkeypatch):
    original = evaluation.mask_at_positions
    masks = []

    def recording(ids, positions, tokenizer, *, keep_only):
        assert set(positions) <= {0, 1, 3}
        masks.append((positions.copy(), keep_only))
        return original(ids, positions, tokenizer, keep_only=keep_only)

    monkeypatch.setattr(evaluation, "mask_at_positions", recording)
    first, _ = evaluate(repeats=5, ks=[1, 2], seed=17)
    first_masks = masks.copy()
    masks.clear()
    second, _ = evaluate(repeats=5, ks=[1, 2], seed=17)
    assert first == second
    assert first_masks == masks
    for k in (1, 2):
        signed, absolute = [row for row in first if row["k"] == k]
        for field in ("comprehensiveness_random_mean", "sufficiency_random_mean"):
            assert signed[field] == absolute[field]


def test_skip_counts_distinguish_tokens_and_positive_support():
    rows, skipped = evaluate(ks=[3, 4])
    assert [(row["k"], row["mode"]) for row in rows] == [(3, "abs")]
    assert skipped[3]["signed"]["n_skipped_insufficient_positive"] == 1
    assert skipped[4]["signed"]["n_skipped_insufficient_tokens"] == 1
    assert skipped[4]["abs"]["n_skipped_insufficient_tokens"] == 1


def test_alignment_error_is_explicit_before_prediction():
    record = {**example(), "tokens": ["", "one", ""], "values": [0, 1, 0]}
    with pytest.raises(evaluation.AlignmentError, match="counts mismatch"):
        evaluate(record, predict=lambda _: pytest.fail("Misaligned input reached model"))


def test_tokenizer_layout_mismatch_is_an_alignment_error():
    class BadLayout(FakeTokenizer):
        def __call__(self, text, **kwargs):
            return {"input_ids": [2, 99, 3]}

    with pytest.raises(evaluation.AlignmentError, match="layout"):
        evaluate(tokenizer=BadLayout())


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_probability_fails(probability):
    with pytest.raises(ValueError, match="probability"):
        evaluate(predict=lambda _: probability)


@pytest.fixture(scope="module", params=["berturk", "electra"])
def local_classifier(request):
    source = Path(__file__).resolve().parents[1] / "outputs" / request.param
    if not (source / "config.json").is_file() or not (source / "model.safetensors").is_file():
        pytest.skip(f"No local fine-tuned weights for {request.param}; a human must cache them")
    try:
        return load_local_predictor(source)
    except RuntimeError as error:
        if "Incomplete local" in str(error):
            pytest.skip(str(error))
        raise


def test_unmasked_matches_tokenizer(local_classifier):
    tokenizer, _ = local_classifier
    text = "Bu film gerçekten çok güzeldi."
    seen = []
    evaluation.evaluate_example(text, ["", *tokenizer.tokenize(text), ""],
                                [0, *([1] * len(tokenizer.tokenize(text))), 0], 1,
                                tokenizer, lambda encoded: seen.append(encoded) or 0.5, [1], repeats=1)
    assert seen[0] == dict(tokenizer(text, add_special_tokens=True))


def test_p0_matches_direct_local_model(local_classifier):
    tokenizer, predict = local_classifier
    text = "Bu film gerçekten çok güzeldi."
    pieces = tokenizer.tokenize(text)
    expected = predict(dict(tokenizer(text, add_special_tokens=True)), 1)
    rows, _ = evaluation.evaluate_example(text, ["", *pieces, ""], [0, *([1] * len(pieces)), 0],
                                          1, tokenizer, lambda encoded: predict(encoded, 1), [1], repeats=1)
    assert all(row["p0"] == pytest.approx(expected, abs=1e-6) for row in rows)
