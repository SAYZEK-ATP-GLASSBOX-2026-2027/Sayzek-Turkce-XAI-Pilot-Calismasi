"""Compute seed-pair agreement for LIME explanations (seeds 42 vs 43).

Reads outputs/explanations_lime_stability/<model>/<seed>/<id>.json and writes
outputs/lime_stability.json. Does not touch existing files. Pure JSON I/O
plus src.stability_metrics; no model is loaded.
"""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stability_metrics import jaccard_top_k, spearman_abs, top1_same


def load_values(path: Path) -> tuple[list[str], list[float]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return document["tokens"], document["values"]


def collect_pairs(base: Path, model: str, seed_a: int, seed_b: int) -> list[tuple[str, dict, dict]]:
    """Return (id, record_a, record_b) tuples for ids present under both seeds."""
    dir_a = base / model / str(seed_a)
    dir_b = base / model / str(seed_b)
    ids = sorted({p.stem for p in dir_a.glob("*.json")} & {p.stem for p in dir_b.glob("*.json")})
    pairs = []
    for sample_id in ids:
        tokens_a, values_a = load_values(dir_a / f"{sample_id}.json")
        tokens_b, values_b = load_values(dir_b / f"{sample_id}.json")
        pairs.append((sample_id, tokens_a, values_a, tokens_b, values_b))
    return pairs


def summarize(pairs: list) -> dict:
    """Return per-example rows plus aggregate means over aligned pairs."""
    per_example = []
    skipped_mismatched_tokens = 0
    for sample_id, tokens_a, values_a, tokens_b, values_b in pairs:
        if tokens_a != tokens_b or len(values_a) != len(values_b):
            skipped_mismatched_tokens += 1
            continue
        per_example.append({
            "id": sample_id,
            "spearman_abs": spearman_abs(values_a, values_b),
            "jaccard_top3": jaccard_top_k(values_a, values_b, k=3),
            "top1_same": top1_same(values_a, values_b),
        })
    if not per_example:
        return {
            "n": 0,
            "skipped_mismatched_tokens": skipped_mismatched_tokens,
            "spearman_abs_mean": None,
            "jaccard_top3_mean": None,
            "top1_same_rate": None,
            "per_example": [],
        }
    return {
        "n": len(per_example),
        "skipped_mismatched_tokens": skipped_mismatched_tokens,
        "spearman_abs_mean": sum(row["spearman_abs"] for row in per_example) / len(per_example),
        "jaccard_top3_mean": sum(row["jaccard_top3"] for row in per_example) / len(per_example),
        "top1_same_rate": sum(1 for row in per_example if row["top1_same"]) / len(per_example),
        "per_example": per_example,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=PROJECT_ROOT / "outputs/explanations_lime_stability")
    parser.add_argument("--models", default="berturk,electra")
    parser.add_argument("--seeds", default="42,43")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/lime_stability.json")
    args = parser.parse_args(argv)
    seed_values = [int(value.strip()) for value in args.seeds.split(",")]
    if len(seed_values) != 2:
        parser.error("--seeds must list exactly two integers")
    seed_a, seed_b = seed_values
    report = {
        "source": str(args.base.relative_to(PROJECT_ROOT) if args.base.is_absolute() else args.base),
        "seeds": [seed_a, seed_b],
        "method": "lime",
        "perturbation_space": "model_subword",
        "models": {},
    }
    for model in [name.strip() for name in args.models.split(",") if name.strip()]:
        pairs = collect_pairs(args.base, model, seed_a, seed_b)
        report["models"][model] = summarize(pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for model, summary in report["models"].items():
        print(
            f"{model}: n={summary['n']} "
            f"spearman={summary['spearman_abs_mean']} "
            f"jaccard3={summary['jaccard_top3_mean']} "
            f"top1={summary['top1_same_rate']}"
        )


if __name__ == "__main__":
    main()
