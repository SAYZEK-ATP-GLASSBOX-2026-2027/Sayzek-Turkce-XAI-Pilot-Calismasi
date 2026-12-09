"""Use eight temporary examples for a two-step, strictly offline Trainer run."""

import json
import math


def test_two_step_trainer_returns_metrics(cached_berturk, tmp_path):
    from src.finetune import finetune

    # These test-only examples never enter the real fine-tuning data directory.
    rows = [
        {"text": text, "label": label}
        for text, label in (
            ("Film güzeldi.", 1), ("Film kötüydü.", 0),
            ("Yemek lezzetliydi.", 1), ("Yemek berbattı.", 0),
            ("Ürünü sevdim.", 1), ("Ürünü sevmedim.", 0),
            ("Hizmet harikaydı.", 1), ("Hizmet yetersizdi.", 0),
        )
    ]
    for split, examples in (("train", rows), ("validation", rows[:2])):
        (tmp_path / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples),
            encoding="utf-8",
        )
    config = {
        "models": {"berturk": {
            "hf_name": cached_berturk, "output_dir": str(tmp_path / "model"),
        }},
        "finetune_data": {"cache_dir": str(tmp_path)},
        "training": {
            "learning_rate": 2e-5, "weight_decay": 0.01, "warmup_ratio": 0.1,
            "per_device_train_batch_size": 2, "per_device_eval_batch_size": 2,
            "num_train_epochs": 1, "max_length": 16,
        },
    }
    # Normal mode with an explicit cap tests evaluation and serialization too.
    # The CLI smoke flag intentionally always means twenty steps.
    metrics = finetune("berturk", config, max_steps=2, smoke=False)
    assert isinstance(metrics, dict)
    assert math.isfinite(metrics["train_loss"])
    assert 0 <= metrics["eval_accuracy"] <= 1
    assert 0 <= metrics["eval_f1_macro"] <= 1
    state = json.loads((tmp_path / "model/trainer_state.json").read_text())
    assert state["global_step"] == 2
    assert (tmp_path / "model/all_results.json").is_file()
    assert (tmp_path / "model/tokenizer_config.json").is_file()
