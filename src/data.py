"""Read local fine-tuning data and tokenize without fixed-length padding."""

import json
from pathlib import Path

from datasets import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_finetune_splits(config: dict):
    """Load the downloaded JSONL splits without consulting Hugging Face."""
    directory = Path(config["finetune_data"]["cache_dir"])
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    splits = []
    for split in ("train", "validation"):
        path = directory / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. A human must run make fetch first."
            )
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if not rows or any(
            not isinstance(row.get("text"), str)
            or not row["text"].strip()
            or type(row.get("label")) is not int
            or row["label"] not in (0, 1)
            for row in rows
        ):
            raise ValueError(f"{path} must contain nonempty text and binary labels.")
        splits.append(Dataset.from_list([
            {"text": row["text"], "label": row["label"]} for row in rows
        ]))
    return tuple(splits)


def tokenize(dataset, tokenizer, max_length: int = 64):
    """Truncate examples; DataCollatorWithPadding pads each training batch."""
    return dataset.map(
        lambda batch: tokenizer(
            batch["text"], truncation=True, max_length=max_length, padding=False
        ),
        batched=True,
        remove_columns=[column for column in dataset.column_names if column != "label"],
        load_from_cache_file=False,
        keep_in_memory=True,
    )
