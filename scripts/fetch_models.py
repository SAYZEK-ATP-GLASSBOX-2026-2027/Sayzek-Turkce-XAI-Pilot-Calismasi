"""Populate the Hugging Face cache; only a human runs this network command."""

import argparse
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fetch_models(config: dict, tokenizer_only: bool = False):
    """Download classifiers for BERTurk/ELECTRA and a tokenizer for XLM-R."""
    for key, settings in config["models"].items():
        name = settings["hf_name"]
        AutoTokenizer.from_pretrained(name)
        if not tokenizer_only and key != "xlmr":
            model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
            del model
        print(f"Cached {name} ({'tokenizer' if tokenizer_only or key == 'xlmr' else 'model and tokenizer'})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument(
        "--tokenizer-only", action="store_true", help="Skip weights for all configured models."
    )
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    fetch_models(config, args.tokenizer_only)


if __name__ == "__main__":
    main()
