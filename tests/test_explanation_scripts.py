"""Test offline CLI routing and checkpoint reuse without real model loading."""

import csv
import json
from types import SimpleNamespace

import pytest
import yaml

from explanation_fakes import FakePredictor, FakeTokenizer
from scripts import explain_attention, explain_lime, explain_lime_stability
from src import explanation_runtime as runtime
from test_attention_explain import FakeAttentionModel


@pytest.fixture
def cli_data(tmp_path, monkeypatch):
    config = {"models": {model: {"output_dir": f"outputs/{model}"} for model in runtime.MODEL_KEYS},
              "explain": {"output_dir": "outputs/explanations"},
              "synthetic_data": {"path": "data/synthetic.csv"},
              "lime": {"num_samples": 1000, "batch_size": 32, "random_state": 42, "stability_seeds": [42, 43]},
              "attention": {"implementation": "eager", "variants": ["cls_last", "rollout"]}}
    for model in runtime.MODEL_KEYS:
        for name, ids in (("explanations_val", ["v001", "v002"]), ("explanations", ["s001"])):
            directory = tmp_path / "outputs" / name / model
            directory.mkdir(parents=True)
            for sample_id in ids:
                record = {"id": sample_id, "text": "iyi kötü film", "tokens": ["", "iyi ", "kötü", "film", ""],
                          "pred_label": 1, "prob": 0.5, "gold": 1}
                (directory / f"{sample_id}.json").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "data").mkdir()
    with (tmp_path / "data/synthetic.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text"])
        writer.writeheader()
        writer.writerow({"id": "s001", "text": "iyi kötü film"})
    config_path = tmp_path / "demo.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    read_sources = runtime.read_sources
    monkeypatch.setattr(runtime, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(explain_attention, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runtime, "read_sources", lambda *a, **kw: read_sources(*a, **kw, root=tmp_path))
    monkeypatch.setattr(explain_attention, "read_sources", runtime.read_sources)
    return tmp_path, config_path


def test_lime_limit_smoke_resume_and_run_parameter_validation(cli_data, monkeypatch):
    root, config = cli_data
    calls = []

    def factory(*args):
        calls.append(args)
        return FakePredictor()

    monkeypatch.setattr(runtime, "LocalPredictor", factory)
    args = ["--config", str(config), "--models", "berturk", "--source", "validation",
            "--num-samples", "50", "--limit", "1", "--smoke"]
    explain_lime.main(args)
    path = root / "outputs/explanations_lime_smoke/berturk/v001.json"
    record = json.loads(path.read_text())
    assert record["num_samples"] == 50 and record["random_state"] == 42
    assert record["perturbation_space"] == "model_subword"
    assert record["gold"] == 1 and record["source"] == "validation"
    assert not (root / "outputs/explanations_lime").exists()
    assert not path.with_name("v002.json").exists()
    before = path.read_bytes()
    explain_lime.main(args)
    assert path.read_bytes() == before and len(calls) == 1
    args[args.index("50")] = "60"
    with pytest.raises(ValueError, match="Saved explanation differs"):
        explain_lime.main(args)


def test_lime_refuses_legacy_cached_perturbations(cli_data, monkeypatch):
    root, config = cli_data
    monkeypatch.setattr(runtime, "LocalPredictor", lambda *args: FakePredictor())
    args = ["--config", str(config), "--models", "berturk", "--source", "validation",
            "--num-samples", "10", "--limit", "1"]
    explain_lime.main(args)
    path = root / "outputs/explanations_lime_smoke/berturk/v001.json"
    record = json.loads(path.read_text())
    record.pop("perturbation_space")
    path.write_text(json.dumps(record))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Saved explanation differs"):
        explain_lime.main(args)
    assert path.read_bytes() == before


def test_lime_cli_skips_alignment_failure_without_writing(cli_data, monkeypatch, capsys):
    root, config = cli_data
    monkeypatch.setattr(runtime, "LocalPredictor", lambda *args: FakePredictor())
    path = root / "outputs/explanations_val/berturk/v001.json"
    record = json.loads(path.read_text())
    record["tokens"] = ["", "iyi", ""]
    path.write_text(json.dumps(record))
    explain_lime.main(["--config", str(config), "--models", "berturk", "--source", "validation",
                       "--num-samples", "10", "--limit", "1"])
    assert "skipped alignment" in capsys.readouterr().out
    assert not (root / "outputs/explanations_lime_smoke").exists()


def test_stability_two_seeds_reuses_model_and_isolates_smoke(cli_data, monkeypatch):
    root, config = cli_data
    calls = []

    def factory(*args):
        calls.append(args)
        return FakePredictor()

    monkeypatch.setattr(runtime, "LocalPredictor", factory)
    args = ["--config", str(config), "--models", "berturk", "--num-samples", "50", "--limit", "1", "--smoke"]
    explain_lime_stability.main(args)
    output = root / "outputs/explanations_lime_stability_smoke/berturk"
    assert sorted(str(p.relative_to(output)) for p in output.rglob("*.json")) == ["42/v001.json", "43/v001.json"]
    assert len(calls) == 1
    explain_lime_stability.main(args)
    assert len(calls) == 1


def test_attention_cli_one_forward_for_two_variants_resume(cli_data, monkeypatch):
    root, config = cli_data
    model = FakeAttentionModel()
    loads = []

    def factory(path, **kwargs):
        assert kwargs == {"attention": True}
        loads.append(path)
        return SimpleNamespace(model=model, tokenizer=FakeTokenizer())

    monkeypatch.setattr(explain_attention, "LocalPredictor", factory)
    args = ["--config", str(config), "--models", "berturk", "--source", "validation", "--limit", "1", "--smoke"]
    explain_attention.main(args)
    output = root / "outputs/explanations_attn_smoke/berturk"
    assert {p.parent.name for p in output.rglob("*.json")} == {"cls_last", "rollout"}
    assert model.calls == 1 and len(loads) == 1
    explain_attention.main(args)
    assert model.calls == 1 and len(loads) == 1


def test_predictor_loader_always_local_and_attention_eager(tmp_path, monkeypatch):
    import transformers

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_text("fake")
    tokenizer_calls, model_calls = [], []

    def tokenizer_loader(source, **kwargs):
        tokenizer_calls.append(kwargs)
        return FakeTokenizer()

    def model_loader(source, **kwargs):
        model_calls.append(kwargs)
        return FakeAttentionModel()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer_loader)
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", model_loader)
    runtime.LocalPredictor(tmp_path, attention=True)
    assert tokenizer_calls == [{"local_files_only": True}]
    assert model_calls == [{"local_files_only": True, "output_attentions": True, "attn_implementation": "eager"}]


@pytest.mark.parametrize("module,args", [
    (explain_lime, ["--num-samples", "1"]), (explain_lime, ["--models", "xlmr"]),
    (explain_lime, ["--limit", "0"]), (explain_lime_stability, ["--seeds", "x"]),
    (explain_lime_stability, ["--seeds", "-1"]), (explain_attention, ["--limit", "0"]),
])
def test_invalid_cli_arguments_fail_before_io(module, args):
    with pytest.raises(SystemExit) as error:
        module.main(args)
    assert error.value.code == 2
