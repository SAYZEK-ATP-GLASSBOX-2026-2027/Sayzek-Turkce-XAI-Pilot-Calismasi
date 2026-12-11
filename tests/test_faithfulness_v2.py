"""Verify v2 orchestration, report arithmetic, and preservation of existing files."""

import csv
from io import StringIO
import json

import pytest
import yaml

from scripts import faithfulness_v2 as v2
from scripts import faithfulness_suff_delta_v2 as suff
from scripts import faithfulness_compare_v1_v2 as comparison
from src.faithfulness import bootstrap_ci
from test_mask_eval import FakeTokenizer, example, fake_predict


@pytest.mark.parametrize("method", v2.METHODS)
def test_all_methods_call_same_evaluator_with_expected_modes(monkeypatch, method):
    calls = []
    original = v2.evaluate_example

    def recording(*args, **kwargs):
        calls.append(kwargs["modes"])
        return original(*args, **kwargs)

    monkeypatch.setattr(v2, "evaluate_example", recording)
    record = example()
    if method.startswith("attn_"):
        record["values"] = [abs(value) for value in record["values"]]
    rows, summary = v2.evaluate_records([("s001", record)], "synthetic", "berturk",
                                        FakeTokenizer(), fake_predict, [1], 2, method=method)
    assert calls == [("abs",) if method.startswith("attn_") else ("signed", "abs")]
    assert {row["mode"] for row in rows} == set(calls[0])
    assert set(summary["k=1"]) == set(calls[0])


@pytest.mark.parametrize("method", ["attn_cls_last", "attn_rollout"])
def test_signed_attention_is_rejected(method):
    with pytest.raises(ValueError, match="abs mode only"):
        v2.evaluate_records([], "synthetic", "berturk", FakeTokenizer(), fake_predict,
                            [1], 1, method=method, modes=("signed", "abs"))


@pytest.mark.parametrize("bad_record", [
    {**example(), "tokens": ["", "one", ""], "values": [0, 1, 0]},
    {**example(), "values": [1]},
])
def test_alignment_failure_increments_every_counter_and_retains_valid_examples(bad_record):
    rows, summary = v2.evaluate_records([("bad", bad_record), ("good", example())],
                                        "synthetic", "berturk", FakeTokenizer(), fake_predict, [1, 5], 1)
    assert {row["id"] for row in rows} == {"good"}
    assert summary["n_skipped_alignment"] == 1
    for k, modes in summary.items():
        if k == "n_skipped_alignment":
            continue
        for mode, stats in modes.items():
            assert stats["n_skipped_alignment"] == 1
            assert stats["n_skipped_insufficient_tokens"] == (1 if k == "k=5" else 0)
            assert stats["n_examples"] == (1 if k == "k=1" else 0)
            if k == "k=5":
                assert stats["p0_mean"] is None
                assert stats["sufficiency_delta_ci95"] == [None, None]


def make_inputs(root, monkeypatch, *, all_methods=False):
    config = {"models": {"berturk": {"output_dir": "outputs/berturk"}},
              "explain": {"output_dir": "outputs/explanations"}}
    (root / "configs").mkdir()
    (root / "configs/demo.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    methods = v2.METHODS if all_methods else ("shap",)
    for method in methods:
        for source, sample_id in (("synthetic", "s001"), ("validation", "v001")):
            directory = v2.explanation_directory(root, method, "berturk", source=source)
            directory.mkdir(parents=True, exist_ok=True)
            record = {**example(), "source": source, "id": sample_id, "method": method}
            if method.startswith("attn_"):
                record["values"] = [abs(value) for value in record["values"]]
            (directory / f"{sample_id}.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(v2, "load_local_predictor", lambda _: (FakeTokenizer(), fake_predict))


def test_cli_smoke_writes_only_new_smoke_paths(tmp_path, monkeypatch):
    make_inputs(tmp_path, monkeypatch, all_methods=True)
    existing = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    report = v2.main(["--models", "berturk", "--max-examples", "1", "--repeats", "1"], base_dir=tmp_path)
    out = tmp_path / "outputs"
    assert not (out / "faithfulness_v2.csv").exists()
    assert not (out / "faithfulness_v2.json").exists()
    assert json.loads((out / "faithfulness_v2_smoke.json").read_text()) == report
    with (out / "faithfulness_v2_smoke.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames == v2.FIELDS
    assert len(rows) == 2 * (3 + 2 + 3 + 2 + 3 + 3)
    assert all(row["id"].startswith("s" if row["source"] == "synthetic" else "v") for row in rows)
    assert all(row["mode"] == "abs" for row in rows if row["method"].startswith("attn_"))
    assert all(path.read_bytes() == content for path, content in existing.items())
    stats = report["summary"]["synthetic"]["shap"]["berturk"]["k=1"]["signed"]
    row = next(row for row in rows if row["source"] == "synthetic" and row["method"] == "shap"
               and row["k"] == "1" and row["mode"] == "signed")
    assert stats["p0_mean"] == float(row["p0"])
    assert stats["sufficiency_delta_mean"] == pytest.approx(
        float(row["sufficiency_random_mean"]) - float(row["sufficiency_score"]))
    with pytest.raises(FileExistsError):
        v2.main(["--models", "berturk", "--max-examples", "1"], base_dir=tmp_path)


def test_full_output_paths_only_in_isolated_test_directory(tmp_path, monkeypatch):
    make_inputs(tmp_path, monkeypatch)
    v2.main(["--models", "berturk", "--methods", "shap", "--sources", "synthetic",
             "--repeats", "1"], base_dir=tmp_path)
    assert (tmp_path / "outputs/faithfulness_v2.csv").is_file()
    assert (tmp_path / "outputs/faithfulness_v2.json").is_file()
    assert not (tmp_path / "outputs/faithfulness_v2_smoke.csv").exists()


@pytest.mark.parametrize("args", [["--ks", "0"], ["--ks", "x"], ["--max-examples", "0"],
                                  ["--methods", "bad"], ["--sources", "bad"], ["--models", "xlmr"]])
def test_cli_validation_before_io(tmp_path, args):
    with pytest.raises(SystemExit):
        v2.main(args, base_dir=tmp_path)
    assert not (tmp_path / "outputs").exists()


def test_summary_uses_paired_bootstrap_and_sign_conventions():
    rows = [{"comprehensiveness_score": comp, "sufficiency_score": sufficiency,
             "comprehensiveness_random_mean": random, "sufficiency_random_mean": random, "p0": 0.8}
            for comp, sufficiency, random in [(0.4, 0.1, 0.2), (-0.1, 0.5, 0.3)]]
    stats = v2.summarize(rows, {"n_skipped_alignment": 1})
    comp = [row["comprehensiveness_score"] - row["comprehensiveness_random_mean"] for row in rows]
    sufficiency = [row["sufficiency_random_mean"] - row["sufficiency_score"] for row in rows]
    assert stats["comprehensiveness_delta_mean"] == pytest.approx(-0.1)
    assert stats["comprehensiveness_delta_ci95"] == bootstrap_ci(comp)
    assert stats["sufficiency_delta_ci95"] == bootstrap_ci(sufficiency)
    assert stats["n_skipped_alignment"] == 1


def test_sufficiency_adapter_reuses_legacy_math_without_mixing_methods(tmp_path):
    out = tmp_path / "outputs"
    out.mkdir()
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=v2.FIELDS)
    writer.writeheader()
    for method, score in (("shap", 0.1), ("lime", 0.6), ("attn_rollout", 0.2)):
        writer.writerow({"source": "synthetic", "method": method, "model": "berturk", "id": "s001",
                         "k": 1, "mode": "abs", "sufficiency_score": score, "sufficiency_random_mean": 0.4})
    csv_input = out / "faithfulness_v2.csv"
    csv_input.write_text(stream.getvalue())
    report = suff.main([], base_dir=tmp_path)
    assert csv_input.read_bytes() == stream.getvalue().encode()
    assert len(report["groups"]) == 3
    assert report["groups"]["synthetic|shap|berturk|k=1|abs"]["delta_suff_mean"] == pytest.approx(0.3)
    assert report["groups"]["synthetic|lime|berturk|k=1|abs"]["delta_suff_mean"] == pytest.approx(-0.2)
    assert json.loads((out / "faithfulness_suff_delta_v2.json").read_text()) == report
    with (out / "faithfulness_suff_delta_v2.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 3


def test_comparison_uses_saved_paired_intervals_and_only_shap(tmp_path):
    old = {"summary": {"synthetic": {"berturk": {"k=1": {"abs": {
        "delta_mean": 0.1, "delta_ci95": [-0.1, 0.3]}}}}}}
    current = {"comprehensiveness_delta_mean": -0.2, "comprehensiveness_delta_ci95": [-0.3, -0.1],
               "sufficiency_delta_mean": 0.0, "sufficiency_delta_ci95": [0.0, 0.0]}
    new = {"summary": {"synthetic": {"shap": {"berturk": {"n_skipped_alignment": 3,
                                                         "k=1": {"abs": current}}},
                                      "lime": {"ignored": {}}}}}
    old_suff = {"groups": {"synthetic|berturk|k=1|abs": {
        "delta_suff_mean": -0.1, "delta_suff_ci95": [-0.2, -0.01]}}}
    out = tmp_path / "outputs"
    out.mkdir()
    for name, value in (("faithfulness", old), ("faithfulness_v2", new),
                        ("faithfulness_suff_delta", old_suff)):
        (out / f"{name}.json").write_text(json.dumps(value))
    report = comparison.main([], base_dir=tmp_path)
    assert len(report["rows"]) == 2
    comp, sufficient = report["rows"]
    assert all(row["v2_n_skipped_alignment"] == 3 for row in report["rows"])
    assert comp["sign_changed"] and comp["ci_covers_zero_v1"] and not comp["ci_covers_zero_v2"]
    assert sufficient["sign_changed"] and not sufficient["ci_covers_zero_v1"]
    assert sufficient["ci_covers_zero_v2"]
    assert sufficient["v1_ci_hi"] == -0.01
    assert json.loads((out / "faithfulness_v1_vs_v2.json").read_text()) == report
    with (out / "faithfulness_v1_vs_v2.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == comparison.FIELDS
        assert len(list(reader)) == 2
    current.update({"sufficiency_delta_mean": None, "sufficiency_delta_ci95": [None, None]})
    assert comparison.compare(old, new, old_suff)[1]["sign_changed"] is None


@pytest.mark.parametrize("stem", ["faithfulness_v2", "faithfulness_v2_smoke",
                                  "faithfulness_suff_delta_v2", "faithfulness_v1_vs_v2"])
def test_existing_reports_are_never_overwritten(tmp_path, stem):
    out = tmp_path / "outputs"
    out.mkdir()
    saved = out / f"{stem}.json"
    saved.write_text("protected")
    with pytest.raises(FileExistsError):
        v2.new_output_paths(tmp_path, stem)
    assert saved.read_text() == "protected"
    assert not (out / f"{stem}.csv").exists()
