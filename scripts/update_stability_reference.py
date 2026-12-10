"""Update the T006 cross-model reference using existing explanation files."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stability_metrics import jaccard_top_k, spearman_abs, top1_same


REFERENCE_FIELD = "reference_from_t006_300_vs_300"
DEFAULT_IDS = [f"v{index:03d}" for index in range(1, 21)]


def compute_reference(low_dir: Path, ids: list[str]) -> dict:
    """Compare aligned token vectors from the two T006 model directories."""
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r"v\d+", item) for item in ids):
        raise ValueError("IDs must be unique validation IDs such as v001")
    rows, skipped = [], 0
    for sample_id in ids:
        first, second = [
            json.loads((low_dir / model / f"{sample_id}.json").read_text(encoding="utf-8"))
            for model in ("berturk", "electra")
        ]
        if first.get("text") != second.get("text"):
            raise ValueError(f"Explanation texts must match: {sample_id}")
        if first["tokens"] != second["tokens"]:
            skipped += 1
            continue
        if not first["tokens"] or any(
            len(item["tokens"]) != len(item["values"]) for item in (first, second)
        ):
            raise ValueError(f"Tokens and values must be nonempty and aligned: {sample_id}")
        a, b = first["values"], second["values"]
        rows.append((spearman_abs(a, b), jaccard_top_k(a, b, k=3), top1_same(a, b)))
    try:
        source = low_dir.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        source = low_dir
    return {
        "source": f"{source.as_posix()} (max_evals=300)",
        "subset": list(ids), "n": len(rows), "skipped_mismatched_tokens": skipped,
        **{field: mean(row[index] for row in rows) if rows else None
           for index, field in enumerate(("spearman_abs_mean", "jaccard_top3_mean", "top1_same_rate"))},
    }


def atomic_write_json(path: Path, report: dict) -> None:
    """Serialize before writing and replace only after the temporary file is flushed."""
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def update_reference(stability_json: Path, low_dir: Path, ids: list[str]) -> dict:
    """Retain every existing field except the explicitly targeted reference."""
    report = json.loads(stability_json.read_text(encoding="utf-8"))
    report[REFERENCE_FIELD] = compute_reference(low_dir, ids)
    atomic_write_json(stability_json, report)
    return report[REFERENCE_FIELD]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stability-json", type=Path, default=PROJECT_ROOT / "outputs/stability.json")
    parser.add_argument("--low-dir", type=Path, default=PROJECT_ROOT / "outputs/explanations_val")
    parser.add_argument("--ids", nargs="+", default=DEFAULT_IDS, help="Validation IDs, space or comma separated")
    args = parser.parse_args(argv)
    ids = [item.strip() for value in args.ids for item in value.split(",")]
    reference = update_reference(args.stability_json, args.low_dir, ids)
    print(json.dumps(reference, ensure_ascii=False, allow_nan=False, indent=2))
    return reference


if __name__ == "__main__":
    main()
