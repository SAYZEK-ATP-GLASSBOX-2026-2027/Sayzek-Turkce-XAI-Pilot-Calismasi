"""Check attribution agreement arithmetic, skipped alignment, and report groups."""

import csv
import json

import pytest

from scripts.compare_explanations import compare_explanations, compare_pair, summarize


def explanation(values, pred=1):
    return {
        "tokens": [f"token{index}" for index in range(len(values))],
        "values": values, "pred_label": pred, "text": "Doğrulama örneği",
    }


def write_pairs(tmp_path, pairs):
    input_dir = tmp_path / "input"
    for key in ("berturk", "electra"):
        (input_dir / key).mkdir(parents=True)
    with (input_dir / "index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "gold", "text"])
        writer.writeheader()
        for index, (first, second, gold) in enumerate(pairs, start=1):
            sample_id = f"v{index:03d}"
            writer.writerow({"id": sample_id, "gold": gold, "text": first["text"]})
            for key, item in zip(("berturk", "electra"), (first, second)):
                (input_dir / key / f"{sample_id}.json").write_text(
                    json.dumps(item), encoding="utf-8",
                )
    return input_dir


def test_token_mismatch_is_skipped(tmp_path):
    first, second = explanation([1, 2]), explanation([1, 2, 3])
    input_dir = write_pairs(tmp_path, [(first, second, 1)])
    report = compare_explanations(input_dir, tmp_path / "output")
    assert report["n_skipped_mismatched_tokens"] == 1
    assert report["n_examples"] == 0
    assert all(value is None for value in report["summary"]["all"].values())
    # Equal lengths alone cannot establish positional alignment.
    second = {**first, "tokens": ["different", "tokens"]}
    assert compare_pair(first, second) is None


def test_metrics_math():
    first = explanation([-1, 2, -3, 4, -5])
    second = explanation([5, -4, 3, -2, 1])
    result = compare_pair(first, second)
    # Reversed ranks: 1 - 6*(16+4+0+4+16)/(5*(25-1)) = -1.
    # Top-3 sets are {2,3,4} and {0,1,2}: intersection 1, union 5.
    assert result["spearman_abs"] == pytest.approx(-1.0)
    assert result["jaccard_top3"] == pytest.approx(1 / 5)
    assert result["top1_same"] is False
    assert compare_pair(first, first) == {
        "spearman_abs": pytest.approx(1.0), "jaccard_top3": 1.0, "top1_same": True,
    }


def test_constant_short_vectors_and_empty_summary():
    result = compare_pair(explanation([0, 0]), explanation([1, 1]))
    assert result == {"spearman_abs": None, "jaccard_top3": 1.0, "top1_same": True}
    assert summarize([result])["spearman_abs_mean"] is None
    assert all(value is None for value in summarize([]).values())
    json.dumps(summarize([result]), allow_nan=False)


def test_report_groups_and_serialization(tmp_path):
    input_dir = write_pairs(tmp_path, [
        (explanation([1, 2, 3]), explanation([1, 2, 3]), 1),
        (explanation([1, 2, 3]), explanation([3, 2, 1], pred=0), 1),
    ])
    output_dir = tmp_path / "output"
    report = compare_explanations(input_dir, output_dir)
    assert report["n_examples"] == 2
    assert report["summary"]["all"]["spearman_abs_mean"] == pytest.approx(0)
    assert report["summary"]["both_correct"]["top1_same_rate"] == 1
    assert report["summary"]["pred_disagree"]["top1_same_rate"] == 0
    assert json.loads((output_dir / "explanation_agreement.json").read_text()) == report
    with (output_dir / "explanation_agreement.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["correct_both"] for row in rows] == ["True", "False"]
    assert [row["pred_disagree"] for row in rows] == ["False", "True"]
