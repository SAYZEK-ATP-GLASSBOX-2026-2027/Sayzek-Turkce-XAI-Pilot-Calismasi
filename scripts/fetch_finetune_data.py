"""Download a balanced sentiment subset; only a human runs this command."""

# JSONL keeps the small subset inspectable without requiring a Parquet reader.
# Source: winvoker/turkish-sentiment-analysis-dataset, CC-BY-SA-4.0.
# Both splits come from the source train split; identical texts never cross splits.
import argparse
from collections import Counter
import json
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_splits(dataset, settings: dict):
    """Validate source labels and sample distinct, non-neutral texts with seed 42."""
    counts = settings["samples_per_class"]
    if any(type(counts.get(split)) is not int or counts[split] <= 0
           for split in ("train", "validation")):
        raise ValueError("samples_per_class must contain positive train/validation counts.")
    label_map = settings["label_map"]
    if label_map != {"Negative": 0, "Positive": 1}:
        raise ValueError("Expected Positive -> 1 and Negative -> 0.")
    text_column = settings["text_column"]
    label_column = settings["label_column"]
    for column in (text_column, label_column):
        if column not in dataset.features:
            raise ValueError(f"Missing configured dataset column: {column!r}")
    allowed_labels = set(settings["allowed_source_labels"])
    if not set(label_map).issubset(allowed_labels):
        raise ValueError("allowed_source_labels must include Negative and Positive.")
    min_words = settings["min_words"]
    if type(min_words) is not int or min_words <= 0:
        raise ValueError("min_words must be a positive integer.")
    needed = counts["train"] + counts["validation"]
    pools = {0: [], 1: []}
    seen = set()
    label_feature = dataset.features[label_column]
    for row in dataset.shuffle(seed=42):
        label = row[label_column]
        # Hugging Face ClassLabel features store names as integer IDs.
        if hasattr(label_feature, "int2str"):
            label = label_feature.int2str(label)
        if label not in allowed_labels:
            raise ValueError(f"Unexpected source label in {label_column!r}: {label!r}")
        if label not in label_map:
            continue
        label = label_map[label]
        text = row[text_column]
        if text is None:
            continue
        if not isinstance(text, str):
            raise ValueError(f"Expected text in {text_column!r}, got {type(text).__name__}.")
        text = text.strip()
        if (not text or len(text.split()) < min_words or text in seen
                or len(pools[label]) >= needed):
            continue
        seen.add(text)
        pools[label].append({"text": text, "label": label})
        # Keep scanning after quotas fill so no unknown source label is hidden.
    if any(len(pool) < needed for pool in pools.values()):
        raise ValueError(f"Insufficient distinct examples: need {needed} per class.")
    splits = {}
    offset = 0
    for split in ("train", "validation"):
        stop = offset + counts[split]
        # Interleave the classes so that neither output starts with one class only.
        splits[split] = [row for pair in zip(pools[0][offset:stop], pools[1][offset:stop])
                         for row in pair]
        offset = stop
    return splits


def print_counts(split_counts: dict):
    """Print the same class-count summary for new and reused outputs."""
    for split in ("train", "validation"):
        counts = dict(sorted(split_counts[split].items()))
        print(f"{split:<10}: {counts} (toplam {sum(counts.values())})")


def fetch_finetune_data(config: dict):
    """Reuse locally balanced outputs and report per-split class counts."""
    settings = config["finetune_data"]
    directory = Path(settings["cache_dir"])
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    paths = {split: directory / f"{split}.jsonl" for split in ("train", "validation")}
    if all(path.is_file() for path in paths.values()):
        split_counts = {}
        for split, path in paths.items():
            with path.open(encoding="utf-8") as handle:
                counts = Counter(json.loads(line)["label"] for line in handle if line.strip())
            expected = settings["samples_per_class"][split]
            if counts != {0: expected, 1: expected}:
                raise ValueError(f"Existing {path} has unexpected label counts: {dict(counts)}")
            split_counts[split] = counts
        print_counts(split_counts)
        return
    # Reusing the JSONL files does not require importing the download stack.
    from datasets import load_dataset

    dataset = load_dataset(settings["hf_dataset"], split="train")
    splits = build_splits(dataset, settings)
    directory.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with paths[split].open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print_counts({split: Counter(row["label"] for row in rows)
                  for split, rows in splits.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    fetch_finetune_data(config)


if __name__ == "__main__":
    main()
