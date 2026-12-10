"""Verify reference metrics and atomic replacement with synthetic files."""

import json

import pytest

from scripts import update_stability_reference as reference


def write_explanations(root):
    pairs = [([1, 2, 3, 4], [1, 2, 3, 4]),
             ([1, 2, 3, 4], [4, 3, 2, 1]),
             ([1, 3, 2, 4], [1, 2, 3, 4])]
    for index, pair in enumerate(pairs, 1):
        for model, values in zip(("berturk", "electra"), pair):
            directory = root / model
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"v{index:03d}.json").write_text(json.dumps({
                "tokens": ["Bu", "film", "çok", "uzun"], "values": values,
            }, ensure_ascii=False), encoding="utf-8")
    return ["v001", "v002", "v003"]


def test_computes_metrics_from_fake_json(tmp_path):
    ids = write_explanations(tmp_path)
    result = reference.compute_reference(tmp_path, ids)
    assert result["subset"] == ids
    assert result["n"] == 3 and result["skipped_mismatched_tokens"] == 0
    assert result["spearman_abs_mean"] == pytest.approx((1 - 1 + 0.8) / 3)
    assert result["jaccard_top3_mean"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert result["top1_same_rate"] == pytest.approx(2 / 3)


def test_only_target_field_is_mutated(tmp_path):
    low_dir = tmp_path / "explanations_val"
    ids = write_explanations(low_dir)
    path = tmp_path / "stability.json"
    original = {"n_examples": 3, "comparisons": {"Türkçe": {"n": 3, "values": [1, None, 0.5]}},
                reference.REFERENCE_FIELD: {"note": "eski"}}
    path.write_text(json.dumps(original, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    source_bytes = {str(item): item.read_bytes() for item in low_dir.rglob("*.json")}
    result = reference.main([
        "--stability-json", str(path), "--low-dir", str(low_dir), "--ids", ",".join(ids),
    ])
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved.pop(reference.REFERENCE_FIELD) == result
    original.pop(reference.REFERENCE_FIELD)
    assert json.dumps(saved, ensure_ascii=False).encode() == json.dumps(original, ensure_ascii=False).encode()
    assert b"T\xc3\xbcrk\xc3\xa7e" in path.read_bytes()
    assert path.read_text(encoding="utf-8").startswith('{\n  "n_examples"')
    assert source_bytes == {str(item): item.read_bytes() for item in low_dir.rglob("*.json")}
    assert not list(tmp_path.glob(".stability.json.*.tmp"))


@pytest.mark.parametrize("failure_point", ["fsync", "replace"])
def test_atomic_write(tmp_path, monkeypatch, failure_point):
    ids = write_explanations(tmp_path / "low")
    path = tmp_path / "stability.json"
    original = b'{"untouched": [1, 2, 3], "reference_from_t006_300_vs_300": null}\n'
    path.write_bytes(original)

    def fail(*args):
        if failure_point == "replace":
            temporary, destination = args
            assert temporary.parent == destination.parent == tmp_path
            assert json.loads(temporary.read_text(encoding="utf-8"))[reference.REFERENCE_FIELD]["n"] == 3
        raise OSError("simulated write failure")

    monkeypatch.setattr(reference.os, failure_point, fail)
    with pytest.raises(OSError, match="simulated"):
        reference.update_reference(path, tmp_path / "low", ids)
    assert path.read_bytes() == original


@pytest.mark.parametrize("tokens", [["Bu"], ["Bu", "film", "çok", "kısa"]])
def test_mismatched_tokens_are_counted(tmp_path, tokens):
    ids = write_explanations(tmp_path)
    path = tmp_path / "electra/v002.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["tokens"] = tokens
    path.write_text(json.dumps(document), encoding="utf-8")
    result = reference.compute_reference(tmp_path, ids)
    assert result["subset"] == ids
    assert result["n"] == 2 and result["skipped_mismatched_tokens"] == 1
    assert result["spearman_abs_mean"] == pytest.approx(0.9)


def test_all_mismatched_returns_null_metrics(tmp_path):
    write_explanations(tmp_path)
    path = tmp_path / "electra/v001.json"
    path.write_text(json.dumps({"tokens": ["different"], "values": [1]}), encoding="utf-8")
    result = reference.compute_reference(tmp_path, ["v001"])
    assert result["n"] == 0 and result["skipped_mismatched_tokens"] == 1
    assert result["spearman_abs_mean"] is None
    assert result["jaccard_top3_mean"] is None
    assert result["top1_same_rate"] is None


def test_missing_or_malformed_input_preserves_original(tmp_path):
    ids = write_explanations(tmp_path / "low")
    path = tmp_path / "stability.json"
    original = '{"comparisons": {"n": 3}}\n'
    path.write_text(original, encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        reference.update_reference(path, tmp_path / "low", ["v999"])
    malformed = tmp_path / "low/berturk/v001.json"
    malformed.write_text('{"tokens": ["Bu", "film", "çok", "uzun"], "values": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="aligned"):
        reference.update_reference(path, tmp_path / "low", ids)
    assert path.read_text(encoding="utf-8") == original
