"""Exercise report arithmetic and artifact protection using synthetic local files."""

import csv
from io import StringIO
import json
from pathlib import Path

import pytest

from explanation_fakes import FakePredictor
from scripts import faithfulness
from scripts import faithfulness_methods as fm
from scripts import method_comparison as comparison
from src.explanation_runtime import METHODS, MODEL_KEYS, explanation_directory
from src.output_guards import PROTECTED, guard_output
from src.stability_metrics import jaccard_top_k, spearman_abs, top1_same


@pytest.fixture
def dataset(tmp_path):
    config = {"models": {model: {"output_dir": f"outputs/{model}"} for model in MODEL_KEYS},
              "explain": {"output_dir": "outputs/explanations"},
              "synthetic_data": {"path": "unused.csv"}}
    baseline = []
    for model_index, model in enumerate(MODEL_KEYS):
        for sample_id in ("v001", "v002"):
            for method in METHODS:
                record = {"id": sample_id, "text": "iyi kötü film", "tokens": ["", "iyi ", "kötü", "film", ""],
                          "values": [0.0, 0.4, -0.2, 0.1, 0.0], "pred_label": 1, "prob": 0.8,
                          "target": "predicted", "method": method}
                if method.startswith("attn_"):
                    record["values"] = [0.0, 0.1, 0.4, 0.2, 0.0]
                elif method == "lime":
                    record["values"] = [0.0, 0.2, -0.3, 0.4, 0.0]
                if model_index:
                    record["values"][1:4] = list(reversed(record["values"][1:4]))
                directory = explanation_directory(tmp_path, method, model)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / f"{sample_id}.json").write_text(json.dumps(record), encoding="utf-8")
                if method == "shap":
                    predictor = FakePredictor()
                    measured, _ = faithfulness.evaluate_example(record, predictor.tokenizer, predictor.predict, [1, 2, 3])
                    baseline.extend({"source": "validation", "model": model, "id": sample_id, **row} for row in measured)
    with (tmp_path / "outputs/faithfulness.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=faithfulness.FIELDS)
        writer.writeheader()
        writer.writerows(baseline)
    return tmp_path, config


def test_paired_delta_signs_and_bootstrap():
    rows = [{"comprehensiveness_score": 0.6, "comprehensiveness_random_mean": 0.2,
             "sufficiency_score": 0.1, "sufficiency_random_mean": 0.3}] * 3
    result = fm.summarize(rows, {"n_skipped_insufficient_tokens": 2})
    assert result["delta_mean"] == pytest.approx(0.4)
    assert result["delta_ci95"] == pytest.approx([0.4, 0.4])
    assert result["suff_delta_mean"] == pytest.approx(0.2)
    assert result["suff_delta_ci95"] == pytest.approx([0.2, 0.2])
    assert result["n_examples"] == 3 and result["n_skipped_insufficient_tokens"] == 2
    assert fm.summarize([], {})["suff_delta_ci95"] == [None, None]


def test_shap_csv_is_only_reshaped_without_inference(dataset, monkeypatch):
    root, _ = dataset
    monkeypatch.setattr(fm, "LocalPredictor", lambda *a: pytest.fail("SHAP reshaping must not load a model"))
    with (root / "outputs/faithfulness.csv").open(encoding="utf-8", newline="") as handle:
        saved = list(csv.DictReader(handle))
    rows = fm.load_shap_rows(root / "outputs/faithfulness.csv")
    assert len(rows) == len(saved)
    for row, original in zip(rows, saved):
        assert row["method"] == "shap"
        assert row["comprehensiveness_score"] == float(original["comprehensiveness_shap"])
        assert row["sufficiency_score"] == float(original["sufficiency_shap"])


def test_methods_share_random_pool_and_attention_abs_only():
    record = {"tokens": ["", "iyi", "[PAD]", "kötü", "film", ""],
              "values": [0, 0.1, 100, 0.3, 0.2, 0], "prob": 0.8, "pred_label": 1}
    predictor = FakePredictor()
    for method in METHODS[1:]:
        rows, skips = fm.evaluate_records([("v001", record)], predictor.tokenizer, predictor.predict, method)
        modes = {row["mode"] for row in rows}
        assert modes == ({"abs"} if method.startswith("attn_") else {"signed", "abs"})
        reference, _ = faithfulness.evaluate_example(record, predictor.tokenizer, predictor.predict, [1, 2, 3])
        for row in rows:
            original = next(r for r in reference if r["k"] == row["k"] and r["mode"] == row["mode"])
            assert row["comprehensiveness_random_mean"] == original["comprehensiveness_random_mean"]
            assert row["sufficiency_random_mean"] == original["sufficiency_random_mean"]
        assert set(skips[1]) == modes
    record["values"][1] = -0.1
    with pytest.raises(ValueError, match="nonnegative"):
        fm.evaluate_records([("v001", record)], predictor.tokenizer, predictor.predict, "attn_rollout")


def test_full_fake_reports_agreement_and_skips(dataset):
    root, config = dataset
    loaded = []

    def factory(path):
        loaded.append(path)
        return FakePredictor()

    original_shap = (root / "outputs/faithfulness.csv").read_bytes()
    summary = fm.compute(config, root=root, source="validation", predictor_factory=factory)
    assert len(loaded) == 2
    assert (root / "outputs/faithfulness.csv").read_bytes() == original_shap
    assert set(summary["validation"]) == set(METHODS)
    for model in MODEL_KEYS:
        assert summary["validation"]["shap"][model]["k=3"]["signed"]["n_skipped_insufficient_positive"] == 2
        for method in ("attn_cls_last", "attn_rollout"):
            assert set(summary["validation"][method][model]["k=1"]) == {"abs"}
    report = comparison.compute(root)
    assert set(report) == {"faithfulness", "methods_within_model", "models_within_method"}
    assert report["faithfulness"] == summary
    for model in MODEL_KEYS:
        assert len(report["methods_within_model"][model]) == 6
        for a, b in (("shap", "lime"), ("shap", "attn_rollout")):
            first, second = [json.loads((explanation_directory(root, method, model) / "v001.json").read_text())
                             for method in (a, b)]
            result = report["methods_within_model"][model][f"{a}__{b}"]
            assert result["n"] == 2
            assert result["spearman_abs"] == spearman_abs(first["values"], second["values"])
            assert result["jaccard_top3"] == jaccard_top_k(first["values"], second["values"], k=3)
            assert result["top1_same"] == top1_same(first["values"], second["values"])
    assert set(report["models_within_method"]) == set(METHODS)
    saved = json.loads((root / "outputs/method_comparison.json").read_text())
    assert saved == report
    csv_rows = list(csv.DictReader(StringIO((root / "outputs/method_comparison.csv").read_text())))
    assert set(csv_rows[0]) == set(comparison.FIELDS)
    assert {row["view"] for row in csv_rows} == set(report)
    assert any("delta_ci95_low" in row["metric"] for row in csv_rows)


def test_comparison_skips_missing_and_different_tokens():
    first = {"text": "iyi film", "tokens": ["iyi", "film"], "values": [0.1, 0.5]}
    second = {**first, "tokens": ["iyi ", "film"]}
    result = comparison.aggregate_pairs({"v001": first, "v002": first}, {"v001": second, "v003": first})
    assert result["n"] == 0 and result["n_skipped_mismatched_tokens"] == 1
    assert result["n_missing_a"] == result["n_missing_b"] == 1
    assert result["spearman_abs"] is None
    with pytest.raises(ValueError, match="texts"):
        comparison.compare_pair(first, {**first, "text": "kötü film"})


@pytest.mark.parametrize("name", [*PROTECTED, "faithfulness_suff_delta.csv", "faithfulness_suff_delta.json",
                                  "explanations/berturk/x", "explanations_val/electra/v001",
                                  "berturk/weights", "electra/config", "stability.json"])
def test_protected_comparison_paths_fail_before_reading(tmp_path, name):
    with pytest.raises(ValueError, match="^protected explanation artifacts$"):
        comparison.compute(tmp_path, out_prefix=tmp_path / "outputs" / name)
    with pytest.raises(ValueError, match="^protected explanation artifacts$"):
        fm.compute({}, root=tmp_path, out_prefix=tmp_path / "outputs" / name)


def test_resolved_symlink_and_input_paths_are_protected(tmp_path):
    protected = tmp_path / "outputs/berturk"
    protected.mkdir(parents=True)
    link = tmp_path / "alias"
    link.symlink_to(protected, target_is_directory=True)
    with pytest.raises(ValueError, match="protected explanation artifacts"):
        comparison.compute(tmp_path, out_prefix=link / "report")
    with pytest.raises(ValueError, match="protected explanation artifacts"):
        comparison.compute(tmp_path, out_prefix=tmp_path / "outputs/faithfulness_methods")
    assert guard_output(tmp_path / "outputs/explanations_lime/x.json", tmp_path)


def test_limited_report_cannot_escape_smoke_tree(tmp_path):
    with pytest.raises(ValueError, match="Smoke outputs"):
        comparison.compute(tmp_path, limit=1, out_prefix=tmp_path / "outside")
