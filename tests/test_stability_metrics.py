"""Check metric arithmetic and numerical report serialization with fake data."""

import csv
import json

import pytest
import yaml

from scripts import compare_stability
from src.stability_metrics import jaccard_top_k, spearman_abs, top1_same


def test_spearman_identical_series():
    assert spearman_abs([0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]) == 1.0
    assert spearman_abs([1, 2, 3], [3, 2, 1]) == -1.0


def test_spearman_length_mismatch_raises():
    with pytest.raises(ValueError):
        spearman_abs([1], [1, 2])


@pytest.mark.parametrize("a, b", [
    ([0.5] * 5, [0.5] * 5), ([1, 1, 1], [1, 2, 3]),
    ([1, 2, 3], [1, 1, 1]), ([1], [2]), ([], []),
])
def test_spearman_constant_returns_zero(a, b):
    assert spearman_abs(a, b) == 0.0


def test_jaccard_top_k_basic():
    a = [0.9, 0.1, 0.8, 0.2, 0.3]
    assert jaccard_top_k(a, [0.8, 0.2, 0.9, 0.1, 0.4]) == 1.0
    # A={0,2,4}, B={1,3,0}; one common index out of five.
    assert jaccard_top_k(a, [0.1, 0.9, 0.1, 0.8, 0.0]) == 1 / 5


def test_jaccard_empty_union():
    assert jaccard_top_k([0] * 4, [0] * 4) == 1.0
    assert jaccard_top_k([], []) == 0.0
    assert jaccard_top_k([1, 2], [2, 1], k=0) == 0.0
    assert jaccard_top_k([1, 2], [2, 1], k=9) == 1.0


def test_top1_same_tiebreak_by_index():
    assert top1_same([0.3, -0.3, 0.1], [0.3, 0.3, 0.1]) is True
    assert top1_same([0.3, -0.3, 0.1], [0.1, -0.3, 0.3]) is False
    assert top1_same([], []) is False


@pytest.mark.parametrize("metric", [jaccard_top_k, top1_same])
def test_other_metrics_length_mismatch_raises(metric):
    with pytest.raises(ValueError):
        metric([1], [1, 2])


@pytest.mark.parametrize("metric", [spearman_abs, jaccard_top_k, top1_same])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_values_rejected(metric, value):
    with pytest.raises(ValueError, match="finite"):
        metric([value], [1])


def explanation(values):
    return {"text": "Doğrulama örneği", "tokens": [f"t{i}" for i in range(len(values))],
            "values": values}


def write_example(root, key, sample_id, item):
    directory = root / key
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{sample_id}.json").write_text(json.dumps(item), encoding="utf-8")


def test_report_arithmetic_intersection_skips_and_sources_unchanged(tmp_path):
    low, high = tmp_path / "low", tmp_path / "high"
    ascending, descending = explanation([1, 2, 3, 4, 5]), explanation([5, 4, 3, 2, 1])
    for key in ("berturk", "electra"):
        for root in (low, high):
            for sample_id in ("v001", "v002", "v003"):
                write_example(root, key, sample_id, ascending)
    write_example(high, "electra", "v001", descending)
    write_example(low, "berturk", "v002", explanation([1, 2]))
    write_example(low, "electra", "v003", {**ascending, "tokens": ["other"] * 5})
    write_example(low, "berturk", "v000", ascending)
    write_example(high, "electra", "v999", ascending)
    before = {path: path.read_bytes() for root in (low, high) for path in root.rglob("*.json")}
    prefix = tmp_path / "report/stability"
    report = compare_stability.compare_stability(low, high, prefix)
    assert report["n_examples"] == 3
    first, second, cross = [report["comparisons"][key] for key in compare_stability.COMPARISONS]
    assert first == {
        "n": 2, "skipped_mismatched_tokens": 1, "spearman_abs_mean": pytest.approx(1.0),
        "jaccard_top3_mean": 1.0, "top1_same_rate": 1.0,
    }
    assert second["n"] == 2
    assert second["skipped_mismatched_tokens"] == 1
    assert second["spearman_abs_mean"] == pytest.approx(0.0)
    assert second["jaccard_top3_mean"] == pytest.approx(0.6)
    assert second["top1_same_rate"] == 0.5
    assert cross["n"] == 3
    assert cross["spearman_abs_mean"] == pytest.approx(1 / 3)
    assert cross["jaccard_top3_mean"] == pytest.approx(2.2 / 3)
    assert cross["top1_same_rate"] == pytest.approx(2 / 3)
    assert all(value is None for key, value in report["reference_from_t006_300_vs_300"].items()
               if key != "note")
    assert json.loads(prefix.with_suffix(".json").read_text()) == report
    with prefix.with_suffix(".csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == compare_stability.FIELDS
        rows = list(reader)
    assert len(rows) == 7
    assert {row["example_id"] for row in rows} == {"v001", "v002", "v003"}
    assert before == {path: path.read_bytes() for root in (low, high) for path in root.rglob("*.json")}


def test_empty_report_has_null_means(tmp_path):
    report = compare_stability.compare_stability(tmp_path / "low", tmp_path / "high", tmp_path / "out")
    assert report["n_examples"] == 0
    for summary in report["comparisons"].values():
        assert summary["n"] == summary["skipped_mismatched_tokens"] == 0
        assert summary["spearman_abs_mean"] is None
        assert summary["jaccard_top3_mean"] is None
        assert summary["top1_same_rate"] is None


def test_compare_pair_checks_records():
    item = explanation([1, 2])
    with pytest.raises(ValueError, match="texts must match"):
        compare_stability.compare_pair(item, {**item, "text": "Other"})
    with pytest.raises(ValueError, match="aligned tokens and values"):
        compare_stability.compare_pair(item, {**item, "values": [1]})
    assert compare_stability.compare_pair(item, explanation([1, 2, 3])) is None


def test_smoke_report_cli_stays_in_smoke_root(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(compare_stability, "PROJECT_ROOT", tmp_path)
    high = tmp_path / "outputs/explanations_stability_smoke"
    low = tmp_path / "outputs/explanations_val"
    for root in (low, high):
        for key in ("berturk", "electra"):
            write_example(root, key, "v001", explanation([1, 2, 3]))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"models": {"berturk": {}, "electra": {}}}))
    compare_stability.main(["--config", str(config), "--high-dir", str(high)])
    assert json.loads(capsys.readouterr().out)["n_examples"] == 1
    assert (high / "stability.json").is_file()
    assert not (tmp_path / "outputs/stability.json").exists()
    with pytest.raises(ValueError, match="Smoke reports must stay"):
        compare_stability.compare_stability(low, high, tmp_path / "outputs/stability_smoke")


@pytest.mark.parametrize("destination", [
    "outputs/explanations_val/berturk/v001", "outputs/explanation_agreement",
    "outputs/explanations/berturk/s001", "outputs/explanations_stability/berturk/v001",
])
def test_report_cannot_overwrite_source_artifacts(tmp_path, monkeypatch, destination):
    monkeypatch.setattr(compare_stability, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="protected explanation artifacts"):
        compare_stability.compare_stability(
            tmp_path / "outputs/explanations_val", tmp_path / "outputs/explanations_stability",
            tmp_path / destination,
        )
    assert not list(tmp_path.rglob("*.json"))
