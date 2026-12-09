"""Describe token attribution agreement between BERTurk and ELECTRA."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from scipy.stats import spearmanr
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "id", "gold", "pred_berturk", "pred_electra", "correct_both",
    "pred_disagree", "spearman_abs", "jaccard_top3", "top1_same",
]


def compare_pair(first: dict, second: dict) -> dict | None:
    """Compare aligned absolute attributions; skip differing token sequences."""
    if first["tokens"] != second["tokens"]:
        return None
    tokens = first["tokens"]
    if not tokens or any(len(item["values"]) != len(tokens) for item in (first, second)):
        raise ValueError("Explanations must contain nonempty aligned tokens and values")
    a, b = ([abs(float(value)) for value in item["values"]] for item in (first, second))
    if not all(math.isfinite(value) for value in a + b):
        raise ValueError("SHAP values must be finite")
    # Break attribution ties by token position for reproducible top-k sets.
    order_a = sorted(range(len(a)), key=lambda index: (-a[index], index))
    order_b = sorted(range(len(b)), key=lambda index: (-b[index], index))
    top_a, top_b = set(order_a[:3]), set(order_b[:3])
    # Spearman is undefined for constant vectors (including single-token cases).
    correlation = None
    if len(set(a)) > 1 and len(set(b)) > 1:
        value = float(spearmanr(a, b).statistic)
        correlation = value if math.isfinite(value) else None
    return {
        "spearman_abs": correlation,
        "jaccard_top3": len(top_a & top_b) / len(top_a | top_b),
        "top1_same": order_a[0] == order_b[0],
    }


def summarize(rows: list[dict]) -> dict:
    """Report available means; undefined correlations do not enter their mean."""
    result = {}
    for name, field in (
        ("spearman_abs_mean", "spearman_abs"),
        ("jaccard_top3_mean", "jaccard_top3"), ("top1_same_rate", "top1_same"),
    ):
        values = [row[field] for row in rows if row[field] is not None]
        result[name] = mean(values) if values else None
    return result


def compare_explanations(input_dir: Path, output_dir: Path) -> dict:
    """Compare completed pairs listed in the validation index and write reports."""
    with (input_dir / "index.csv").open(encoding="utf-8", newline="") as handle:
        index = list(csv.DictReader(handle))
    rows = []
    skipped = 0
    for record in index:
        sample_id = record["id"]
        if not sample_id or sample_id in {".", ".."} or "/" in sample_id or "\\" in sample_id:
            raise ValueError("Index ids must be nonempty filenames")
        paths = [input_dir / key / f"{sample_id}.json" for key in ("berturk", "electra")]
        if not all(path.is_file() for path in paths):
            continue
        first, second = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        if first["text"] != record["text"] or second["text"] != record["text"]:
            raise ValueError(f"Explanation text differs from index for {sample_id}")
        metrics = compare_pair(first, second)
        if metrics is None:
            skipped += 1
            continue
        gold = int(record["gold"])
        pred_a, pred_b = first["pred_label"], second["pred_label"]
        rows.append({
            "id": sample_id, "gold": gold, "pred_berturk": pred_a,
            "pred_electra": pred_b, "correct_both": pred_a == pred_b == gold,
            "pred_disagree": pred_a != pred_b, **metrics,
        })
    report = {
        "n_examples": len(rows), "n_skipped_mismatched_tokens": skipped,
        "summary": {
            "all": summarize(rows),
            "both_correct": summarize([row for row in rows if row["correct_both"]]),
            "pred_disagree": summarize([row for row in rows if row["pred_disagree"]]),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "explanation_agreement.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "explanation_agreement.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/explanations_val"))
    args = parser.parse_args(argv)
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not all(key in config["models"] for key in ("berturk", "electra")):
        parser.error("config must define berturk and electra")
    report = compare_explanations(PROJECT_ROOT / args.input_dir, PROJECT_ROOT / "outputs")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
