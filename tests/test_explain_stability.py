"""Check shared IDs, local model requirements, smoke routing, and resumption."""

import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from scripts import explain_stability


def write_source(root, key, sample_id, text="Doğrulama örneği"):
    directory = root / key
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{sample_id}.json"
    path.write_text(json.dumps({"text": text, "gold": 1}), encoding="utf-8")
    return path


def test_pick_first_twenty_ids(tmp_path):
    for index in reversed(range(1, 26)):
        for key in ("berturk", "electra"):
            write_source(tmp_path, key, f"v{index:03d}")
    write_source(tmp_path, "berturk", "v000")
    write_source(tmp_path, "electra", "v999")
    write_source(tmp_path, "berturk", "metadata")
    write_source(tmp_path, "electra", "metadata")
    assert explain_stability.select_target_ids(tmp_path, 20) == [
        f"v{index:03d}" for index in range(1, 21)
    ]


def test_fewer_shared_ids_and_empty_source(tmp_path):
    assert explain_stability.select_target_ids(tmp_path) == []
    for key in ("berturk", "electra"):
        write_source(tmp_path, key, "v002")
    write_source(tmp_path, "berturk", "v001")
    assert explain_stability.select_target_ids(tmp_path) == ["v002"]


def test_missing_finetuned_dir_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(explain_stability, "PROJECT_ROOT", tmp_path)
    config = {"models": {"berturk": {"output_dir": "missing", "hf_name": "unused/base"}}}
    with pytest.raises(RuntimeError, match="^Fine-tuned weights missing for berturk$"):
        explain_stability.resolve_model_source(config, "berturk")
    (tmp_path / "missing").write_text("not a directory", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Fine-tuned weights missing"):
        explain_stability.resolve_model_source(config, "berturk")


def test_smoke_output_path():
    assert explain_stability.resolve_output_root(smoke=True) == (
        explain_stability.PROJECT_ROOT / "outputs/explanations_stability_smoke"
    )
    assert explain_stability.resolve_output_root(smoke=False) == (
        explain_stability.PROJECT_ROOT / "outputs/explanations_stability"
    )


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    monkeypatch.setattr(explain_stability, "PROJECT_ROOT", tmp_path)
    models = {}
    low_dir = tmp_path / "outputs/explanations_val"
    for key in ("berturk", "electra"):
        model_dir = tmp_path / "weights" / key
        model_dir.mkdir(parents=True)
        models[key] = {"output_dir": str(model_dir)}
        for index in range(1, 4):
            write_source(low_dir, key, f"v{index:03d}", text=f"Örnek {index}")
    config_path = tmp_path / "demo.yaml"
    config_path.write_text(yaml.safe_dump({"models": models}), encoding="utf-8")
    calls = []

    def fake_explain(text, model_source, **kwargs):
        calls.append((text, model_source, kwargs))
        return {
            "text": text, "model_source": model_source, "tokens": [text],
            "values": [0.1], "pred_label": 1, "prob": 0.84,
            "max_evals": kwargs["max_evals"], "target": kwargs["target"],
        }

    monkeypatch.setitem(sys.modules, "src.explain", SimpleNamespace(explain_sentence=fake_explain))
    return tmp_path, config_path, calls


@pytest.mark.parametrize("flags, count", [(["--limit", "2"], 2), (["--smoke"], 3)])
def test_cli_limit_triggers_smoke_path(fake_run, capsys, flags, count):
    root, config_path, calls = fake_run
    low_dir = root / "outputs/explanations_val"
    before = {path: path.read_bytes() for path in low_dir.rglob("*.json")}
    args = ["--config", str(config_path), "--max-evals-high", "50", *flags]
    explain_stability.main(args)
    output_root = root / "outputs/explanations_stability_smoke"
    assert not (root / "outputs/explanations_stability").exists()
    for key in ("berturk", "electra"):
        assert len(list((output_root / key).glob("*.json"))) == count
        item = json.loads((output_root / key / "v001.json").read_text())
        assert item["text"] == "Örnek 1"
        assert item["gold"] == 1
        assert item["id"] == "v001"
    assert len(calls) == count * 2
    assert all(call[2] == {"max_evals": 50, "target": "predicted"} for call in calls)
    assert before == {path: path.read_bytes() for path in low_dir.rglob("*.json")}
    explain_stability.main(args)
    assert len(calls) == count * 2
    output = capsys.readouterr().out
    assert "Shared validation IDs available: 3/20" in output
    assert "v001 pred=1 prob=0.84 eval=50 (cached)" in output


def test_resume_rejects_different_budget(fake_run):
    _, config_path, calls = fake_run
    args = ["--config", str(config_path), "--limit", "2"]
    explain_stability.main([*args, "--max-evals-high", "50"])
    with pytest.raises(ValueError, match="Saved explanation differs"):
        explain_stability.main([*args, "--max-evals-high", "60"])
    assert len(calls) == 4


def test_different_source_text_rejected_before_writing(fake_run):
    root, config_path, calls = fake_run
    write_source(root / "outputs/explanations_val", "electra", "v001", "Different")
    with pytest.raises(ValueError, match="Source explanation texts differ"):
        explain_stability.main(["--config", str(config_path), "--limit", "2"])
    assert not calls
    assert not (root / "outputs/explanations_stability_smoke").exists()


@pytest.mark.parametrize("flags", [
    ["--limit", "0"], ["--max-evals-high", "1"], ["--models", "xlmr"], ["--models", ""],
])
def test_invalid_cli_arguments(fake_run, flags):
    _, config_path, calls = fake_run
    with pytest.raises(SystemExit):
        explain_stability.main(["--config", str(config_path), *flags])
    assert not calls
