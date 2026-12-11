"""Test faithfulness using handwritten JSON, fake predictions, and memory streams."""

import ast
import builtins
import csv
from io import StringIO
from itertools import tee
import json
from pathlib import Path

import pytest

from scripts import faithfulness
from src.faithfulness import (
    bootstrap_ci,
    comprehensiveness,
    count_positive,
    mask_top_k_indices,
    random_baseline_masks,
    sufficiency,
)


@pytest.fixture(autouse=True)
def forbid_model_dependencies(monkeypatch):
    """Fail if any test path tries to import an inference or explanation engine."""
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "shap"}:
            pytest.fail(f"Real model dependencies are forbidden: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


class FakeTokenizer:
    mask_token = "[MASK]"
    all_special_tokens = ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]", "<extra>"]
    cls_token_id, sep_token_id, pad_token_id = 101, 102, 0
    vocab = {
        "[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102,
        "[MASK]": 103, "<extra>": 104,
        "Bu": 1, "film": 2, "##i": 3, "beğendim": 4, ".": 5,
    }

    def __init__(self):
        self.converted = []

    def convert_tokens_to_ids(self, tokens):
        self.converted.append(list(tokens))
        return [self.vocab[token] for token in tokens]

    def prepare_for_model(self, ids, **kwargs):
        assert kwargs == {
            "add_special_tokens": True, "return_attention_mask": True,
            "return_token_type_ids": True, "truncation": False,
        }
        ids = [self.cls_token_id, *ids, self.sep_token_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "token_type_ids": [0] * len(ids)}


def example():
    # The original probability deliberately differs from the fake predictor's
    # unmasked probability, making accidental recomputation detectable.
    return {
        "tokens": ["[CLS]", "Bu", "film", "##i", "beğendim", ".", "[UNK]", "[PAD]", "[SEP]"],
        "values": [99, 0.1, -0.8, 0.2, 0.5, 0.05, 99, 99, 99],
        "prob": 0.9, "pred_label": 1, "target": "predicted"
    }


def fake_predict(encoded, pred_label):
    assert pred_label == 1
    assert len(encoded["input_ids"]) == len(encoded["attention_mask"])
    return 0.2 + sum(value for value in encoded["input_ids"] if value in range(1, 6)) / 100


def test_mask_top_k_indices_basic():
    assert mask_top_k_indices([0.1, -0.5, 0.3, 0.05], k=2, mode="abs") == [1, 2]
    assert mask_top_k_indices([-0.5, 0.5, 0.5], k=2, mode="abs") == [0, 1]
    assert mask_top_k_indices([], 0) == []
    assert mask_top_k_indices([1, 3, 2], 0) == []


def test_mask_top_k_signed_vs_abs():
    values = [0.1, -0.5, 0.3, 0.05]
    assert mask_top_k_indices(values, 2) == [2, 0]
    assert mask_top_k_indices(values, 2, mode="signed") == [2, 0]
    assert mask_top_k_indices(values, 2, mode="abs") == [1, 2]


def test_mask_top_k_signed_tie_break():
    assert mask_top_k_indices([0.2, 0.2, -0.1], 1, mode="signed") == [0]


@pytest.mark.parametrize("values", [[-0.5, -0.1, 0.2], [0.0, -0.1, 0.2]])
def test_mask_top_k_signed_insufficient_positive(values):
    with pytest.raises(ValueError, match="^insufficient positive attributions for signed top-k$"):
        mask_top_k_indices(values, 2, mode="signed")


def test_mask_top_k_invalid_mode():
    with pytest.raises(ValueError, match="mode"):
        mask_top_k_indices([0.2], 1, mode="xyz")


def test_count_positive():
    assert count_positive([0.1, -0.2, 0.0, 0.3]) == 2
    assert count_positive([]) == 0


def test_random_baseline_reproducible():
    first = random_baseline_masks(7, 3)
    assert first == random_baseline_masks(7, 3)
    assert first != random_baseline_masks(7, 3, seed=43)
    assert len(first) == 10
    assert all(len(mask) == len(set(mask)) == 3 for mask in first)
    assert all(0 <= index < 7 for mask in first for index in mask)
    assert random_baseline_masks(3, 3, repeats=2) == [[0, 1, 2], [0, 1, 2]]


def test_comprehensiveness_sufficiency_formulas():
    assert comprehensiveness(0.9, 0.3) == pytest.approx(0.6)
    assert sufficiency(0.9, 0.85) == pytest.approx(0.05)
    assert comprehensiveness(0.2, 0.8) == pytest.approx(-0.6)
    assert sufficiency(0.2, 0.8) == pytest.approx(-0.6)


def test_mask_and_predict_substitution():
    tokenizer = FakeTokenizer()
    calls = []

    def predict(encoded, label):
        calls.append((encoded, label))
        return 0.4

    tokens = ["Bu", "film", "##i", "beğendim", "."]
    assert faithfulness.mask_and_predict(tokens, [1, 3], tokenizer, predict, 0) == 0.4
    assert tokenizer.converted[-1] == ["Bu", "[MASK]", "##i", "[MASK]", "."]
    assert calls[-1] == ({
        "input_ids": [101, 1, 103, 3, 103, 5, 102],
        "attention_mask": [1] * 7, "token_type_ids": [0] * 7,
    }, 0)
    faithfulness.mask_and_predict(tokens, [1, 3], tokenizer, predict, 0, keep_only=True)
    assert tokenizer.converted[-1] == ["[MASK]", "film", "[MASK]", "beğendim", "[MASK]"]
    assert tokens == ["Bu", "film", "##i", "beğendim", "."]


def test_special_tokens_excluded_from_both_mask_pools():
    tokenizer = FakeTokenizer()
    item = example()
    assert faithfulness.valid_token_indices(item["tokens"], tokenizer) == [1, 2, 3, 4, 5]
    encoded_calls = []

    def predict(encoded, label):
        encoded_calls.append(encoded)
        return fake_predict(encoded, label)

    measured, skipped = faithfulness.evaluate_example(item, tokenizer, predict, [1], repeats=3, mode="abs")
    assert skipped == {1: {"abs": {"n_skipped_insufficient_tokens": 0}}}
    assert len(encoded_calls) == 2 + 2 * 3
    assert measured[0]["comprehensiveness_shap"] == pytest.approx(0.9 - 0.33)
    assert measured[0]["sufficiency_shap"] == pytest.approx(0.9 - 0.22)
    for tokens, encoded in zip(tokenizer.converted, encoded_calls):
        assert tokens[0] == "[CLS]" and tokens[-1] == "[SEP]"
        assert tokens[6:8] == ["[UNK]", "[PAD]"]
        assert encoded["input_ids"].count(101) == encoded["input_ids"].count(102) == 1
        assert encoded["attention_mask"][-2] == 0
    assert tokenizer.converted[-2][2] == "[MASK]"
    assert faithfulness.valid_token_indices(["", " ", "<extra>", "[MASK]"], tokenizer) == []


def test_tokenizer_mask_token_is_used():
    tokenizer = FakeTokenizer()
    tokenizer.mask_token = "<extra>"
    faithfulness.mask_and_predict(["Bu", "film"], [0], tokenizer, lambda *_: 0.5, 1)
    assert tokenizer.converted[-1] == ["<extra>", "film"]


def test_short_examples_are_skipped_per_k_without_prediction():
    calls = []
    tokenizer = FakeTokenizer()
    item = {"tokens": ["[UNK]", "Bu", "[PAD]"], "values": [99, 0.1, 99], "pred_label": 1, "prob": 0.9}
    rows, skipped = faithfulness.evaluate_example(item, tokenizer, lambda *args: calls.append(args), [2, 3])
    assert rows == [] and calls == []
    for k in (2, 3):
        assert skipped[k] == {
            "signed": {"n_skipped_insufficient_tokens": 1, "n_skipped_insufficient_positive": 0},
            "abs": {"n_skipped_insufficient_tokens": 1},
        }
    rows, skipped = faithfulness.evaluate_example(item, tokenizer, fake_predict, [1, 2])
    assert [(row["k"], row["mode"]) for row in rows] == [(1, "signed"), (1, "abs")]
    for mode in faithfulness.MODES:
        assert skipped[1][mode]["n_skipped_insufficient_tokens"] == 0
        assert skipped[2][mode]["n_skipped_insufficient_tokens"] == 1
    assert rows[0]["comprehensiveness_shap"] == pytest.approx(rows[0]["comprehensiveness_random_mean"])


def test_evaluate_example_signed_mode_skips_when_insufficient_positive(monkeypatch):
    item = {"tokens": ["[CLS]", "Bu", "film", "[SEP]"], "values": [99, 0.2, -0.5, 99],
            "prob": 0.9, "pred_label": 1}
    monkeypatch.setattr(faithfulness, "valid_token_indices", lambda tokens, tokenizer: [1, 2])

    def forbidden_predict(*args):
        pytest.fail("A skipped signed example must not request predictions")

    rows, skipped = faithfulness.evaluate_example(item, FakeTokenizer(), forbidden_predict, [2], mode="signed")
    assert rows == []
    assert skipped == {2: {"signed": {
        "n_skipped_insufficient_tokens": 0, "n_skipped_insufficient_positive": 1,
    }}}


def test_bootstrap_ci_monotone():
    assert bootstrap_ci([0.5] * 5) == pytest.approx([0.5, 0.5], abs=1e-9)
    assert bootstrap_ci([0.3]) == pytest.approx([0.3, 0.3])
    assert bootstrap_ci([]) == [None, None]
    first = bootstrap_ci([-0.3, 0.1, 0.7])
    assert first == bootstrap_ci([-0.3, 0.1, 0.7])
    assert -0.3 <= first[0] <= first[1] <= 0.7


def test_summary_bootstraps_paired_example_deltas():
    rows = [
        {"comprehensiveness_shap": 0.8, "sufficiency_shap": -0.1,
         "comprehensiveness_random_mean": 0.6, "sufficiency_random_mean": 0.1},
        {"comprehensiveness_shap": 0.3, "sufficiency_shap": 0.2,
         "comprehensiveness_random_mean": 0.1, "sufficiency_random_mean": 0.3},
    ]
    summary = faithfulness.summarize(rows, skipped=2)
    assert summary["delta_mean"] == pytest.approx(0.2)
    assert summary["delta_ci95"] == pytest.approx([0.2, 0.2])
    assert summary["comprehensiveness_shap_mean"] == pytest.approx(0.55)
    assert summary["sufficiency_shap_mean"] == pytest.approx(0.05)
    assert summary["n_examples"] == 2 and summary["n_skipped_insufficient_tokens"] == 2


def test_memory_report_schema_sources_models_and_skip_counts():
    rows, summaries = [], {}
    short = {"tokens": ["[UNK]"], "values": [99], "prob": 0.6, "pred_label": 1}
    one_positive = {"tokens": ["Bu", "film"], "values": [0.1, -0.5], "prob": 0.9, "pred_label": 1}
    for source in ("synthetic", "validation"):
        summaries[source] = {}
        for model in ("berturk", "electra"):
            measured, summary = faithfulness.evaluate_records(
                [("s001", example()), ("s002", short), ("s003", one_positive)], source, model,
                FakeTokenizer(), fake_predict, [1, 2, 6], 2,
            )
            rows.extend(measured)
            summaries[source][model] = summary
            for k in (1, 2, 6):
                assert set(summary[f"k={k}"]) == {"signed", "abs"}
                for mode in faithfulness.MODES:
                    branch = summary[f"k={k}"][mode]
                    assert branch["n_examples"] == (0 if k == 6 else 1 if k == 2 and mode == "signed" else 2)
                    assert branch["n_skipped_insufficient_tokens"] == (3 if k == 6 else 1)
                    if mode == "signed":
                        assert branch["n_skipped_insufficient_positive"] == (1 if k == 2 else 0)
                    else:
                        assert "n_skipped_insufficient_positive" not in branch
                    if k == 6:
                        assert branch["comprehensiveness_shap_mean"] is None
                        assert branch["delta_ci95"] == [None, None]
    report = {"config": {"ks": [1, 2, 6], "repeats": 2, "seed": 42}, "summary": summaries}
    csv_stream, json_stream = StringIO(), StringIO()
    faithfulness.write_reports(rows, report, csv_stream, json_stream)
    assert json.loads(json_stream.getvalue()) == report
    reader = csv.DictReader(StringIO(csv_stream.getvalue()))
    assert reader.fieldnames == faithfulness.FIELDS == [
        "source", "model", "id", "k", "mode", "comprehensiveness_shap", "sufficiency_shap",
        "comprehensiveness_random_mean", "sufficiency_random_mean",
    ]
    saved = list(reader)
    assert len(saved) == 28
    assert {row["mode"] for row in saved} == {"signed", "abs"}
    assert {(row["source"], row["model"]) for row in saved} == {
        (source, model) for source in summaries for model in summaries[source]
    }
    assert {row["id"] for row in saved} == {"s001", "s003"}


def test_random_baseline_means_match_manual_fixed_class_scores(monkeypatch):
    item, tokenizer = example(), FakeTokenizer()
    calls, draws = [], []

    def predict(encoded, label):
        calls.append(encoded)
        return fake_predict(encoded, label)

    def sample(*args, **kwargs):
        draws.append((args, kwargs))
        return random_baseline_masks(*args, **kwargs)

    monkeypatch.setattr(faithfulness, "random_baseline_masks", sample)
    rows, _ = faithfulness.evaluate_example(item, tokenizer, predict, [2], repeats=10)
    assert len(calls) == 2 * 10 + 2 * 2
    assert len(draws) == 1
    assert [row["mode"] for row in rows] == ["signed", "abs"]
    token_ids = [1, 2, 3, 4, 5]
    masks = random_baseline_masks(5, 2, repeats=10, seed=42)
    comp = [0.9 - (0.2 + sum(value for index, value in enumerate(token_ids) if index not in mask) / 100) for mask in masks]
    suff = [0.9 - (0.2 + sum(token_ids[index] for index in mask) / 100) for mask in masks]
    for row in rows:
        assert row["comprehensiveness_random_mean"] == pytest.approx(sum(comp) / 10)
        assert row["sufficiency_random_mean"] == pytest.approx(sum(suff) / 10)
    assert rows[0]["comprehensiveness_shap"] == pytest.approx(0.62)
    assert rows[0]["sufficiency_shap"] == pytest.approx(0.63)
    assert rows[1]["comprehensiveness_shap"] == pytest.approx(0.61)
    assert rows[1]["sufficiency_shap"] == pytest.approx(0.64)


def test_random_pool_matches_shap_pool(monkeypatch):
    item, tokenizer = example(), FakeTokenizer()
    eligible = faithfulness.valid_token_indices(item["tokens"], tokenizer)
    sampled, shap_inputs, masked = [], [], []

    def sample(n_tokens, k, **kwargs):
        assert n_tokens == len(eligible)
        measured, observed = tee(random_baseline_masks(n_tokens, k, **kwargs))
        sampled.extend([eligible[index] for index in mask] for mask in observed)
        return measured

    def select(values, k, mode):
        shap_inputs.append(values)
        return mask_top_k_indices(values, k, mode)

    original_mask = faithfulness.mask_and_predict

    def mask(tokens, indices, *args, **kwargs):
        masked.append(list(indices))
        return original_mask(tokens, indices, *args, **kwargs)

    monkeypatch.setattr(faithfulness, "random_baseline_masks", sample)
    monkeypatch.setattr(faithfulness, "mask_top_k_indices", select)
    monkeypatch.setattr(faithfulness, "mask_and_predict", mask)
    rows, _ = faithfulness.evaluate_example(item, tokenizer, fake_predict, [1, 2, 3], repeats=20)
    assert len(rows) == 6 and len(sampled) == 60
    assert shap_inputs == [[item["values"][index] for index in eligible]] * 6
    for indices in sampled + masked:
        assert set(indices).issubset(eligible)
        assert all(item["tokens"][index] not in tokenizer.all_special_tokens for index in indices)
    assert set(index for indices in sampled for index in indices) == set(eligible)


def test_shap_and_random_use_same_mask_and_predict(monkeypatch):
    calls = []
    item, tokenizer = example(), FakeTokenizer()
    eligible = faithfulness.valid_token_indices(item["tokens"], tokenizer)
    repeats = 4

    def mask(tokens, indices, passed_tokenizer, predict, pred_label, *, keep_only=False):
        assert tokens == item["tokens"] and passed_tokenizer is tokenizer
        assert predict is fake_predict and pred_label == item["pred_label"]
        calls.append((list(indices), keep_only))
        return 0.4

    monkeypatch.setattr(faithfulness, "mask_and_predict", mask)
    rows, _ = faithfulness.evaluate_example(item, tokenizer, fake_predict, [1, 2, 3], repeats=repeats)
    assert len(rows) == 6
    offset = 0
    for k in (1, 2, 3):
        random = [[eligible[index] for index in draw]
                  for draw in random_baseline_masks(len(eligible), k, repeats=repeats)]
        shap = [[eligible[index] for index in mask_top_k_indices(
            [item["values"][index] for index in eligible], k, mode,
        )] for mode in faithfulness.MODES]
        expected = [(indices, keep) for indices in random + shap for keep in (False, True)]
        assert calls[offset:offset + len(expected)] == expected
        offset += len(expected)
    assert len(calls) == offset == 3 * (2 * repeats + 2 * len(faithfulness.MODES))


def test_random_baseline_excludes_special_tokens_explicitly(monkeypatch):
    tokens = ["[CLS]", "Bu", "[PAD]", "film", "[SEP]", "##i", "[MASK]", "beğendim", "[UNK]", "."]
    tokenizer = FakeTokenizer()
    eligible = faithfulness.valid_token_indices(tokens, tokenizer)
    assert eligible == [1, 3, 5, 7, 9]
    calls = []

    def mask(tokens, indices, *args, **kwargs):
        calls.append(list(indices))
        return 0.5

    monkeypatch.setattr(faithfulness, "mask_and_predict", mask)
    item = {"tokens": tokens, "values": [1.0] * len(tokens), "prob": 0.8, "pred_label": 1}
    for seed in (0, 42, 99):
        monkeypatch.setattr(faithfulness, "SEED", seed)
        faithfulness.evaluate_example(item, tokenizer, fake_predict, [1, 3, 5], repeats=30, mode="abs")
    assert calls
    for indices in calls:
        assert set(indices).isdisjoint({0, 2, 4, 6, 8})
        assert all(tokens[index] not in tokenizer.all_special_tokens for index in indices)


def test_cli_smoke_output_path():
    output = faithfulness.PROJECT_ROOT / "outputs"
    assert faithfulness.resolve_output_paths(max_examples=None) == (
        output / "faithfulness.csv", output / "faithfulness.json",
    )
    assert faithfulness.resolve_output_paths(max_examples=3) == (
        output / "faithfulness_smoke.csv", output / "faithfulness_smoke.json",
    )


@pytest.mark.parametrize("operation", [
    lambda: mask_top_k_indices([1], 2),
    lambda: mask_top_k_indices([1], -1),
    lambda: mask_top_k_indices([float("nan")], 1),
    lambda: random_baseline_masks(1, 2),
    lambda: random_baseline_masks(2, 1, repeats=0),
    lambda: bootstrap_ci([float("inf")]),
    lambda: bootstrap_ci([1], repeats=0),
])
def test_invalid_arithmetic_arguments(operation):
    with pytest.raises(ValueError):
        operation()


def test_invalid_mask_indices_missing_mask_and_nonfinite_prediction():
    tokenizer = FakeTokenizer()
    for indices in ([0], [1, 1], [99]):
        with pytest.raises(ValueError, match="eligible"):
            faithfulness.mask_and_predict(example()["tokens"], indices, tokenizer, fake_predict, 1)
    for probability in (float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError, match="probability"):
            faithfulness.mask_and_predict(["Bu"], [0], tokenizer, lambda *_: probability, 1)
    tokenizer.mask_token = None
    with pytest.raises(RuntimeError, match="mask_token"):
        faithfulness.evaluate_example(example(), tokenizer, fake_predict, [1])


@pytest.mark.parametrize("updates", [
    {"values": [1]}, {"prob": float("nan")}, {"pred_label": 2},
    {"target": 0}, {"values": [float("inf")] * 9},
])
def test_invalid_explanation_is_rejected(updates):
    with pytest.raises(ValueError):
        faithfulness.evaluate_example({**example(), **updates}, FakeTokenizer(), fake_predict, [1])


@pytest.mark.parametrize("args", [
    ["--ks", ""], ["--ks", "1,no"], ["--ks", "0,2"],
    ["--repeats", "0"], ["--max-examples", "-1"], ["--source", "train"],
])
def test_cli_rejects_invalid_arguments_before_io(args):
    with pytest.raises(SystemExit) as error:
        faithfulness.main(["--force-legacy", *args])
    assert error.value.code == 2


def test_missing_local_weights_raises_before_model_import(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda _: False)
    with pytest.raises(RuntimeError, match="Fine-tuned weights missing"):
        faithfulness.load_local_predictor(Path("unused-local-model"))


def test_read_records_order_limit_and_filename_ids_without_disk(monkeypatch):
    directory = Path("virtual-explanations")
    documents = {
        directory / "s002.json": json.dumps({**example(), "id": "s002"}),
        directory / "s001.json": json.dumps(example()),
    }
    reads = []
    monkeypatch.setattr(Path, "is_dir", lambda path: path == directory)
    monkeypatch.setattr(Path, "glob", lambda path, pattern: iter(documents))

    def read_text(path, **kwargs):
        reads.append(path)
        return documents[path]

    monkeypatch.setattr(Path, "read_text", read_text)
    assert faithfulness.read_records(directory, 1) == [("s001", example())]
    assert reads == [directory / "s001.json"]
    assert [sample_id for sample_id, _ in faithfulness.read_records(directory, None)] == ["s001", "s002"]
    documents[directory / "s001.json"] = json.dumps({**example(), "id": "wrong"})
    with pytest.raises(ValueError, match="filename"):
        faithfulness.read_records(directory, None)
    documents.clear()
    with pytest.raises(RuntimeError, match="No explanation JSON"):
        faithfulness.read_records(directory, None)
    with pytest.raises(RuntimeError, match="directory missing"):
        faithfulness.read_records(Path("missing-virtual-directory"), None)


def test_python_syntax():
    root = Path(__file__).resolve().parents[1]
    for name in ("src/faithfulness.py", "scripts/faithfulness.py", "tests/test_faithfulness.py"):
        ast.parse((root / name).read_text(encoding="utf-8"), filename=name)
