"""Offline unit tests for the external validation pipeline."""

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from scripts import eval_external
from src.external_eval import (
    PROJECT_ROOT,
    binary_entropy_bits,
    load_external_validation,
    load_finetuned_classifier,
    score_texts,
    summarize_binary_metrics,
    summarize_neutral_diagnostics,
    wilson_interval,
)


def make_config(csv_path: Path, output_dir: Path, model_dirs: dict[str, Path] | None = None) -> dict:
    models = {
        key: {"output_dir": str(path)}
        for key, path in (model_dirs or {}).items()
    }
    return {
        "models": models,
        "external_validation": {
            "path": str(csv_path),
            "text_column": "text",
            "label_column": "label",
            "allowed_source_labels": ["Negative", "Notr", "Positive"],
            "keep_labels": ["Positive", "Negative"],
            "neutral_label": "Notr",
            "label_map": {"Negative": 0, "Positive": 1},
            "max_lengths": [64, 512],
            "batch_size": 2,
            "output_dir": str(output_dir),
        },
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["text", "label", "film_name", "point_num"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class FakeTokenizer:
    """Whitespace tokenizer that simulates subword IDs and explicit truncation."""

    def __call__(
        self,
        texts,
        *,
        add_special_tokens=True,
        truncation=False,
        max_length=None,
        padding=False,
        return_tensors=None,
    ):
        encoded = []
        for text in texts:
            words = text.split()
            ids = [101] + [1000 + i for i in range(len(words))] + [102]
            if truncation and max_length is not None:
                ids = ids[:max_length]
            encoded.append(ids)
        if padding:
            width = max(len(ids) for ids in encoded)
            padded = [ids + [0] * (width - len(ids)) for ids in encoded]
            mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids in encoded]
        else:
            padded = encoded
            mask = [[1] * len(ids) for ids in encoded]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        return {"input_ids": padded, "attention_mask": mask}


class FakeModel:
    """Deterministic binary classifier driven by active token length."""

    def __call__(self, input_ids, attention_mask=None):
        lengths = (attention_mask.sum(dim=-1) if attention_mask is not None else input_ids.ne(0).sum(dim=-1))
        rows = []
        for length in lengths.tolist():
            if length > 20:
                rows.append([-2.0, 2.0])  # Positive
            elif length > 6:
                rows.append([0.0, 0.0])  # Uniform 0.5 / 0.5
            else:
                rows.append([2.0, -2.0])  # Negative
        return SimpleNamespace(logits=torch.tensor(rows, dtype=torch.float32))


def test_load_external_validation_splits_binary_and_neutral(tmp_path):
    csv_path = tmp_path / "movie.csv"
    write_csv(csv_path, [
        {"text": "Berbat bir filmdi.", "label": "Negative", "film_name": "F1", "point_num": "1.0"},
        {"text": "Ortalama bir yapim.", "label": "Notr", "film_name": "F2", "point_num": "3.0"},
        {"text": "Cok etkileyici bir film.", "label": "Positive", "film_name": "F3", "point_num": "4.5"},
    ])
    config = make_config(csv_path, tmp_path / "outputs/external_validation")
    binary, neutral = load_external_validation(config, root=tmp_path)

    assert len(binary) == 2
    assert [row["label"] for row in binary] == [0, 1]
    assert [row["id"] for row in binary] == ["ext0001", "ext0003"]
    assert binary[0]["film_name"] == "F1"
    assert len(neutral) == 1
    assert neutral[0]["id"] == "ext0002"
    assert neutral[0]["raw_label"] == "Notr"
    assert "label" not in neutral[0]


@pytest.mark.parametrize(
    "bad_row",
    [
        {"text": "Gecersiz etiket.", "label": "Unknown", "film_name": "F", "point_num": "2.0"},
        {"text": "   ", "label": "Positive", "film_name": "F", "point_num": "4.0"},
    ],
)
def test_load_external_validation_rejects_invalid_rows(tmp_path, bad_row):
    csv_path = tmp_path / "bad.csv"
    write_csv(csv_path, [bad_row])
    config = make_config(csv_path, tmp_path / "outputs/external_validation")
    with pytest.raises(ValueError):
        load_external_validation(config, root=tmp_path)


def test_wilson_interval_bounds_and_validation():
    lo, hi = wilson_interval(50, 100)
    assert 0.40 < lo < 0.50 < hi < 0.60
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_binary_entropy_bits_extremes():
    probs = np.array([[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]])
    ent = binary_entropy_bits(probs)
    assert math.isclose(float(ent[0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(ent[1]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(ent[2]), 0.0, abs_tol=1e-6)


def test_summarize_binary_metrics_exact_values():
    gold = [0, 0, 1, 1]
    pred = [0, 1, 1, 1]
    summary = summarize_binary_metrics(gold, pred, truncated_count=1)
    assert summary["n_examples"] == 4
    assert summary["n_correct"] == 3
    assert math.isclose(summary["accuracy"], 0.75)
    assert summary["confusion_matrix"]["tn"] == 1
    assert summary["confusion_matrix"]["fp"] == 1
    assert summary["confusion_matrix"]["fn"] == 0
    assert summary["confusion_matrix"]["tp"] == 2
    assert summary["truncated_count"] == 1
    assert math.isclose(summary["truncated_ratio"], 0.25)
    assert 0.0 <= summary["accuracy_ci95"][0] < 0.75 < summary["accuracy_ci95"][1] <= 1.0


def test_summarize_neutral_diagnostics_exact_values():
    probs = np.array([[0.95, 0.05], [0.50, 0.50], [0.15, 0.85]])
    preds = [0, 0, 1]
    confs = [0.95, 0.50, 0.85]
    ents = [float(v) for v in binary_entropy_bits(probs)]
    diag = summarize_neutral_diagnostics(preds, probs, confs, ents, truncated_count=1)
    assert diag["n_examples"] == 3
    assert diag["predicted_counts"] == {"Negative": 2, "Positive": 1}
    assert math.isclose(diag["high_confidence_ge_0_80_ratio"], 2 / 3)
    assert math.isclose(diag["high_confidence_ge_0_90_ratio"], 1 / 3)
    assert math.isclose(diag["truncated_ratio"], 1 / 3)
    assert 0.0 < diag["entropy_bits_mean"] < 1.0


def test_score_texts_tracks_truncation_separately_for_64_and_512():
    short_text = "kisa yorum"  # 2 words -> 4 tokens
    medium_text = " ".join(["kelime"] * 80)  # 80 words -> 82 tokens (>64, <=512)
    long_text = " ".join(["uzun"] * 600)  # 600 words -> 602 tokens (>512)
    texts = [short_text, medium_text, long_text]

    tokenizer = FakeTokenizer()
    model = FakeModel()

    res64 = score_texts(texts, tokenizer, model, torch.device("cpu"), max_length=64, batch_size=2)
    res512 = score_texts(texts, tokenizer, model, torch.device("cpu"), max_length=512, batch_size=2)

    assert res64["full_token_lengths"] == [4, 82, 602]
    assert res64["is_truncated"] == [False, True, True]
    assert res64["truncated_count"] == 2
    assert math.isclose(res64["truncated_ratio"], 2 / 3)

    assert res512["full_token_lengths"] == [4, 82, 602]
    assert res512["is_truncated"] == [False, False, True]
    assert res512["truncated_count"] == 1
    assert math.isclose(res512["truncated_ratio"], 1 / 3)


def test_missing_finetuned_weights_raises(tmp_path):
    with pytest.raises(RuntimeError, match="Fine-tuned weights missing"):
        load_finetuned_classifier(tmp_path / "missing_model")


def test_eval_external_cli_end_to_end_and_guard(tmp_path, monkeypatch):
    csv_path = tmp_path / "data/raw/movie_test_balanced_900.csv"
    csv_path.parent.mkdir(parents=True)
    write_csv(csv_path, [
        {"text": "kotu film", "label": "Negative", "film_name": "A", "point_num": "1.0"},
        {"text": " ".join(["harika"] * 70), "label": "Positive", "film_name": "B", "point_num": "5.0"},
        {"text": " ".join(["orta"] * 8), "label": "Notr", "film_name": "C", "point_num": "3.0"},
    ])
    bert_dir = tmp_path / "outputs/berturk"
    elec_dir = tmp_path / "outputs/electra"
    xlmr_dir = tmp_path / "outputs/xlmr"
    bert_dir.mkdir(parents=True)
    elec_dir.mkdir(parents=True)
    xlmr_dir.mkdir(parents=True)

    out_dir = tmp_path / "outputs/external_validation"
    cfg_path = tmp_path / "configs/demo.yaml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(
        yaml.safe_dump(
            make_config(csv_path, out_dir, {"berturk": bert_dir, "electra": elec_dir, "xlmr": xlmr_dir})
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        eval_external,
        "load_finetuned_classifier",
        lambda source, device=None: (FakeModel(), FakeTokenizer(), torch.device("cpu")),
    )

    results = eval_external.main(["--config", str(cfg_path)], base_dir=tmp_path)
    assert results["n_binary"] == 2
    assert results["n_neutral"] == 1
    assert results["max_lengths"] == [64, 512]
    assert (out_dir / "summary.json").is_file()

    for key in ("berturk", "electra", "xlmr"):
        assert (out_dir / f"{key}_results.json").is_file()
        for ml in (64, 512):
            pred_csv = out_dir / f"{key}_maxlen{ml}_predictions.csv"
            assert pred_csv.is_file()
            with pred_csv.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == 3
            assert [r["split"] for r in rows] == ["binary", "binary", "neutral"]

        ml64 = results["models"][key]["by_max_length"]["64"]
        ml512 = results["models"][key]["by_max_length"]["512"]
        assert ml64["binary"]["truncated_count"] == 1
        assert ml512["binary"]["truncated_count"] == 0
        assert ml64["neutral_diagnostics"]["n_examples"] == 1

    # Writing into a protected directory must be rejected by output_guards.
    with pytest.raises(ValueError, match="protected explanation artifacts"):
        eval_external.main(
            ["--config", str(cfg_path), "--output-dir", str(tmp_path / "outputs/berturk")],
            base_dir=tmp_path,
        )


def test_real_movie_csv_has_expected_balanced_counts():
    config_path = PROJECT_ROOT / "configs/demo.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    csv_path = PROJECT_ROOT / config["external_validation"]["path"]
    if not csv_path.is_file():
        pytest.skip(f"External validation CSV not present: {csv_path}")
    binary, neutral = load_external_validation(config, root=PROJECT_ROOT)
    assert len(binary) == 600
    assert sum(row["label"] == 0 for row in binary) == 300
    assert sum(row["label"] == 1 for row in binary) == 300
    assert len(neutral) == 300


def test_filter_punctuation_attributions_removes_punct_and_renormalizes():
    from app.streamlit_app import filter_punctuation_attributions, is_punctuation_token

    assert is_punctuation_token(".")
    assert is_punctuation_token("▁,")
    assert is_punctuation_token("##!")
    assert is_punctuation_token("...")
    assert not is_punctuation_token("film")
    assert not is_punctuation_token("▁harika")

    tokens = ["▁film", ",", "▁harika", "!", "##.", "▁ama", "▁uzun"]
    values = [0.20, 0.30, 0.25, 0.15, 0.05, 0.02, 0.03]
    kept_tokens, kept_values = filter_punctuation_attributions(tokens, values)

    assert kept_tokens == ["▁film", "▁harika", "▁ama", "▁uzun"]
    assert math.isclose(sum(kept_values), 1.0, abs_tol=1e-6)
    assert math.isclose(kept_values[0], 0.20 / 0.50, abs_tol=1e-6)
    assert math.isclose(kept_values[1], 0.25 / 0.50, abs_tol=1e-6)


def test_build_faithfulness_texts_selects_top_20_percent_for_wordpiece_and_sentencepiece():
    from app.streamlit_app import build_faithfulness_texts

    wp_tokens = ["Bu", "film", "gerçekten", "harika", "##ydı"]
    wp_values = [0.05, 0.10, 0.20, 0.55, 0.10]
    removed, kept, k = build_faithfulness_texts(wp_tokens, wp_values, top_ratio=0.20)
    assert k == 1
    assert kept == "harika"
    assert "harika" not in removed and "Bu" in removed and "film" in removed

    sp_tokens = ["▁Bu", "▁film", "▁çok", "▁kötü", "▁ve", "▁sıkıcı", "▁idi", "▁ama", "▁kısa", "▁sürdü"]
    sp_values = [0.01, 0.02, 0.05, 0.50, 0.01, 0.35, 0.01, 0.01, 0.02, 0.02]
    removed_sp, kept_sp, k_sp = build_faithfulness_texts(sp_tokens, sp_values, top_ratio=0.20)
    assert k_sp == 2
    assert kept_sp == "kötü sıkıcı"
    assert "kötü" not in removed_sp and "sıkıcı" not in removed_sp
