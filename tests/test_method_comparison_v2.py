"""Verify v2 report metrics, alignment counters, and isolated output safety."""

import csv
import json

import pytest
import yaml

from scripts import method_comparison as legacy
from scripts import method_comparison_v2 as comparison
from src.explanation_runtime import METHODS, MODEL_KEYS, explanation_directory


@pytest.fixture
def inputs(tmp_path):
    summary = {}
    for source in ("synthetic", "validation"):
        summary[source] = {}
        for method in METHODS:
            summary[source][method] = {}
            for model in MODEL_KEYS:
                skip = 7 if source == "validation" else 2
                stats = {"n_examples": 1, "n_skipped_alignment": skip,
                         "comprehensiveness_delta_mean": 0.2,
                         "comprehensiveness_delta_ci95": [-0.1, 0.4],
                         "sufficiency_delta_mean": -0.3,
                         "sufficiency_delta_ci95": [-0.4, -0.2]}
                modes = {mode: stats for mode in (("abs",) if method.startswith("attn_") else ("signed", "abs"))}
                summary[source][method][model] = {"n_skipped_alignment": skip, "k=1": modes, "k=2": modes}
                directory = explanation_directory(tmp_path, method, model)
                directory.mkdir(parents=True, exist_ok=True)
                record = {"id": "v001", "text": "iyi film", "tokens": ["", "iyi", "film", ""],
                          "values": [0, 0.1, 0.5, 0], "method": method}
                if method == "lime":
                    record.update({"values": [0, 0.4, -0.2, 0], "perturbation_space": "model_subword"})
                (directory / "v001.json").write_text(json.dumps(record))
    path = tmp_path / "outputs/faithfulness_v2.json"
    path.write_text(json.dumps({"summary": summary}))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/demo.yaml").write_text(yaml.safe_dump({"models": dict.fromkeys(MODEL_KEYS, {})}))
    return tmp_path, summary


def test_three_views_use_v2_deltas_and_propagate_skip_counts(inputs):
    root, summary = inputs
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report = comparison.main([], base_dir=root)
    assert report["faithfulness"] == summary
    for model in MODEL_KEYS:
        assert len(report["methods_within_model"][model]) == 6
        a, b = [json.loads((explanation_directory(root, method, model) / "v001.json").read_text())
                for method in ("shap", "lime")]
        stats = report["methods_within_model"][model]["shap__lime"]
        assert stats == legacy.aggregate_pairs({"v001": a}, {"v001": b})
    assert set(report["models_within_method"]) == set(METHODS)
    output = root / "outputs/method_comparison_v2"
    assert json.loads(output.with_suffix(".json").read_text()) == report
    with output.with_suffix(".csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames == comparison.FIELDS
    assert {row["view"] for row in rows} == set(report)
    for row in rows:
        if row["view"] == "faithfulness":
            assert int(row["n_skipped_alignment"]) == (7 if row["metric"].startswith("validation/") else 2)
        else:
            assert row["n_skipped_alignment"] == ""
    ci = next(row for row in rows if row["metric"] == "validation/k=1/abs/comprehensiveness_delta_ci95_low")
    assert float(ci["mean"]) == -0.1
    assert all(path.read_bytes() == content for path, content in before.items())
    with pytest.raises(FileExistsError):
        comparison.compute(root)


def test_model_filter_and_mismatched_token_skip(inputs):
    root, _ = inputs
    path = explanation_directory(root, "lime", "berturk") / "v001.json"
    record = json.loads(path.read_text())
    record["tokens"][1] = "iyi "
    path.write_text(json.dumps(record))
    report = comparison.main(["--models", "berturk"], base_dir=root)
    assert report["models_within_method"] == {}
    assert report["methods_within_model"]["berturk"]["shap__lime"]["n_skipped_mismatched_tokens"] == 1
    assert set(report["faithfulness"]["validation"]["shap"]) == {"berturk"}


def test_legacy_lime_is_rejected_before_outputs(inputs):
    root, _ = inputs
    path = explanation_directory(root, "lime", "berturk") / "v001.json"
    record = json.loads(path.read_text())
    record.pop("perturbation_space")
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="model_subword"):
        comparison.compute(root)
    assert not (root / "outputs/method_comparison_v2.csv").exists()


@pytest.mark.parametrize("skips", [-1, True, 1.5])
def test_invalid_alignment_totals_are_rejected(inputs, skips):
    root, summary = inputs
    summary["synthetic"]["shap"]["berturk"]["n_skipped_alignment"] = skips
    (root / "outputs/faithfulness_v2.json").write_text(json.dumps({"summary": summary}))
    with pytest.raises(ValueError, match="nonnegative integer"):
        comparison.compute(root)


def test_missing_v2_never_falls_back_to_legacy_summary(tmp_path):
    out = tmp_path / "outputs"
    out.mkdir()
    (out / "faithfulness_methods.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        comparison.compute(tmp_path)
    assert not (out / "method_comparison_v2.csv").exists()


@pytest.mark.parametrize("models", [[], ["xlmr"], ["berturk", "berturk"]])
def test_invalid_models_fail_before_io(tmp_path, models):
    with pytest.raises(ValueError, match="supported models"):
        comparison.compute(tmp_path, models=models)
    assert list(tmp_path.iterdir()) == []
