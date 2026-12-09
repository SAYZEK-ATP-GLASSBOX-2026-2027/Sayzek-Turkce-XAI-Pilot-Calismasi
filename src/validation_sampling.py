"""Select reproducible, balanced examples from local validation rows."""

import random


def pick_balanced_validation_subset(
    val_rows: list[dict], per_class: int = 50, seed: int = 42,
) -> list[dict]:
    """Return a seeded, class-balanced subset of the validation split."""
    # Callers must supply validation.jsonl rows only; never sample the train split.
    # Plain dictionaries carry no provenance, so the CLI enforces the source path.
    if type(per_class) is not int or per_class < 1:
        raise ValueError("per_class must be a positive integer")
    groups = {0: [], 1: []}
    for row in val_rows:
        if (
            not isinstance(row.get("text"), str) or not row["text"].strip()
            or type(row.get("label")) is not int or row["label"] not in groups
        ):
            raise ValueError("Validation rows must contain nonempty text and binary labels")
        groups[row["label"]].append(row)
    if any(len(group) < per_class for group in groups.values()):
        raise ValueError("Not enough validation rows in each class")
    rng = random.Random(seed)
    selected = rng.sample(groups[0], per_class) + rng.sample(groups[1], per_class)
    rng.shuffle(selected)
    result = []
    seen = set()
    for index, row in enumerate(selected, start=1):
        sample = dict(row)
        sample.setdefault("id", f"v{index:03d}")
        sample_id = sample["id"]
        if (
            not isinstance(sample_id, str) or not sample_id
            or sample_id in {".", ".."} or "/" in sample_id or "\\" in sample_id
            or sample_id in seen
        ):
            raise ValueError("Validation ids must be unique, nonempty filenames")
        seen.add(sample_id)
        result.append(sample)
    return result
