"""Check validation-only sampling, local weights, limits, and resumption offline."""

import csv
import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from scripts import explain_validation
from src.validation_sampling import pick_balanced_validation_subset


def validation_rows():
    return [
        {"text": f"Doğrulama örneği {label} {index}", "label": label}
        for label in (0, 1) for index in range(20)
    ]


def test_pick_balanced_is_deterministic_and_balanced():
    rows = validation_rows()
    first = pick_balanced_validation_subset(rows, per_class=5, seed=42)
    assert first == pick_balanced_validation_subset(rows, per_class=5, seed=42)
    assert [sum(row["label"] == label for row in first) for label in (0, 1)] == [5, 5]
    assert [row["id"] for row in first] == [f"v{index:03d}" for index in range(1, 11)]
    assert all("id" not in row for row in rows)
    assert all({"text": row["text"], "label": row["label"]} in rows for row in first)


@pytest.mark.parametrize("per_class", [0, -1, 21])
def test_invalid_quota_raises(per_class):
    with pytest.raises(ValueError):
        pick_balanced_validation_subset(validation_rows(), per_class=per_class)


def test_existing_ids_are_preserved():
    rows = [{**row, "id": f"source{index}"} for index, row in enumerate(validation_rows())]
    selected = pick_balanced_validation_subset(rows, per_class=5)
    assert all(row in rows for row in selected)


def test_missing_finetuned_dir_raises(tmp_path):
    config = {"models": {"berturk": {
        "output_dir": str(tmp_path / "missing"), "hf_name": "unused/base-model",
    }}}
    with pytest.raises(RuntimeError, match="^Fine-tuned weights missing for berturk$"):
        explain_validation.resolve_model_source(config, "berturk")


def test_limit_3_and_resumption_rebuild_index(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(explain_validation, "PROJECT_ROOT", tmp_path)
    data_dir = tmp_path / "data/raw/winvoker_tr_sentiment"
    data_dir.mkdir(parents=True)
    (data_dir / "validation.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in validation_rows()), encoding="utf-8",
    )
    # No train file exists: the CLI must not open or load that split.
    models = {}
    for key in ("berturk", "electra"):
        model_dir = tmp_path / key
        model_dir.mkdir()
        models[key] = {"output_dir": str(model_dir)}
    config_path = tmp_path / "demo.yaml"
    config_path.write_text(yaml.safe_dump({
        "models": models, "finetune_data": {"cache_dir": str(data_dir)},
        "explain": {"shap_max_evals": 20},
    }), encoding="utf-8")
    calls = []

    def fake_explain(text, model_source, **kwargs):
        calls.append((text, model_source, kwargs))
        return {
            "text": text, "tokens": [text], "values": [0.1],
            "pred_label": 1, "prob": 0.75,
        }

    monkeypatch.setitem(sys.modules, "src.explain", SimpleNamespace(explain_sentence=fake_explain))
    args = ["--config", str(config_path), "--per-class", "5", "--limit", "3"]
    explain_validation.main(args)
    output_dir = tmp_path / "outputs/explanations_val"
    for key in models:
        assert len(list((output_dir / key).glob("*.json"))) == 3
    with (output_dir / "index.csv").open(encoding="utf-8", newline="") as handle:
        index = list(csv.DictReader(handle))
    assert len(index) == 3
    assert len(calls) == 6
    assert all(call[2] == {"max_evals": 20, "target": "predicted"} for call in calls)
    assert all(row["pred_berturk"] == row["pred_electra"] == "1" for row in index)
    assert all(row["correct_berturk"] == str(row["gold"] == "1") for row in index)
    first_index = (output_dir / "index.csv").read_bytes()
    explain_validation.main(args)
    assert len(calls) == 6
    assert (output_dir / "index.csv").read_bytes() == first_index
    assert "[electra 3/3] v003 pred=1 prob=0.75 (cached)" in capsys.readouterr().out
    # A smaller resumed run must not retain rows from the previous index.
    explain_validation.main(args[:-1] + ["2"])
    with (output_dir / "index.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2
