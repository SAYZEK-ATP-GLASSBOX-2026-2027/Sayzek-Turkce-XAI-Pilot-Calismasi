"""Write an offline vocabulary comparison and five tokenized sample sentences."""

import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizers_compare import load_vocab, tokenize_sentence, vocab_equal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    models = config["models"]
    names = {key: models[key]["hf_name"] for key in ("berturk", "electra", "xlmr")}
    equal = vocab_equal(names["berturk"], names["electra"])
    sizes = {key: len(load_vocab(names[key])) for key in ("berturk", "electra")}
    third_enabled = models["xlmr"]["enabled_if_vocab_identical"] is True and equal
    active_models = ["berturk", "electra"] + (["xlmr"] if third_enabled else [])

    input_path = PROJECT_ROOT / config["synthetic_data"]["path"]
    with input_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Synthetic CSV must contain id and text columns")
        rows = list(islice(reader, 5))
    samples = [
        {
            "id": row["id"],
            "text": row["text"],
            **{key: tokenize_sentence(names[key], row["text"]) for key in active_models},
        }
        for row in rows
    ]
    report = {
        "berturk_vs_electra": {"vocab_equal": equal, "sizes": sizes},
        "third_model_enabled": third_enabled,
        "third_model": "xlmr",
        "samples": samples,
    }
    output_path = PROJECT_ROOT / "outputs/tokenizer_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"berturk == electra vocab: {equal} · vocab size: {sizes['berturk']}"
        f" · third model: xlmr {'enabled' if third_enabled else 'skipped'}"
    )


if __name__ == "__main__":
    main()
