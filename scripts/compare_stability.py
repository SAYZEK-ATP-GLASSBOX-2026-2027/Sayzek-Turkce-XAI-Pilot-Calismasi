"""Report within-model and between-model absolute SHAP attribution metrics."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stability_metrics import jaccard_top_k, spearman_abs, top1_same


FIELDS = ["comparison", "example_id", "spearman_abs", "jaccard_top3", "top1_same"]
MODEL_KEYS = ("berturk", "electra")
COMPARISONS = ("berturk_300_vs_1000", "electra_300_vs_1000", "berturk_vs_electra_1000")


def compare_pair(first: dict, second: dict) -> dict | None:
    """Skip unaligned tokens and reject inconsistent explanation records."""
    if first["text"] != second["text"]:
        raise ValueError("Explanation texts must match")
    if first["tokens"] != second["tokens"]:
        return None
    if not first["tokens"] or any(
        len(item["values"]) != len(item["tokens"]) for item in (first, second)
    ):
        raise ValueError("Explanations must contain nonempty aligned tokens and values")
    a, b = first["values"], second["values"]
    return {
        "spearman_abs": spearman_abs(a, b),
        "jaccard_top3": jaccard_top_k(a, b, k=3),
        "top1_same": top1_same(a, b),
    }


def resolve_output_prefix(low_dir: Path, high_dir: Path, out_prefix: Path | None) -> Path:
    """Protect source artifacts and keep all smoke reports in the smoke root."""
    smoke_root = (PROJECT_ROOT / "outputs/explanations_stability_smoke").resolve()
    smoke = high_dir.resolve() == smoke_root or smoke_root in high_dir.resolve().parents
    prefix = (PROJECT_ROOT / out_prefix if out_prefix is not None else
              smoke_root / "stability" if smoke else PROJECT_ROOT / "outputs/stability")
    prefix = prefix.resolve()
    paths = [Path(f"{prefix}.{suffix}") for suffix in ("csv", "json")]
    if smoke and any(smoke_root not in path.parents for path in paths):
        raise ValueError("Smoke reports must stay in outputs/explanations_stability_smoke")
    protected_dirs = [
        low_dir.resolve(),
        (PROJECT_ROOT / "outputs/explanations_val").resolve(),
        (PROJECT_ROOT / "outputs/explanations").resolve(),
        *[(high_dir / key).resolve() for key in MODEL_KEYS],
    ]
    protected_files = {
        (PROJECT_ROOT / f"outputs/explanation_agreement.{suffix}").resolve()
        for suffix in ("csv", "json")
    }
    if any(path in protected_files or any(root in path.parents for root in protected_dirs)
           for path in paths):
        raise ValueError("Report output overlaps protected explanation artifacts")
    return prefix


def compare_stability(low_dir: Path, high_dir: Path, out_prefix: Path | None = None) -> dict:
    """Compare IDs present in all four directories and write numerical reports."""
    prefix = resolve_output_prefix(low_dir, high_dir, out_prefix)
    id_sets = [
        {path.stem for path in (root / key).glob("v*.json") if path.is_file()}
        for root in (low_dir, high_dir) for key in MODEL_KEYS
    ]
    ids = sorted(set.intersection(*id_sets))
    rows = []
    skipped = dict.fromkeys(COMPARISONS, 0)
    for sample_id in ids:
        low_a, low_b, high_a, high_b = [
            json.loads((root / key / f"{sample_id}.json").read_text(encoding="utf-8"))
            for root in (low_dir, high_dir) for key in MODEL_KEYS
        ]
        for name, first, second in zip(
            COMPARISONS, (low_a, low_b, high_a), (high_a, high_b, high_b),
        ):
            metrics = compare_pair(first, second)
            if metrics is None:
                skipped[name] += 1
                continue
            rows.append({"comparison": name, "example_id": sample_id, **metrics})
    comparisons = {}
    for name in COMPARISONS:
        subset = [row for row in rows if row["comparison"] == name]
        comparisons[name] = {
            "n": len(subset), "skipped_mismatched_tokens": skipped[name],
            **{summary: mean(row[field] for row in subset) if subset else None
               for summary, field in (
                   ("spearman_abs_mean", "spearman_abs"),
                   ("jaccard_top3_mean", "jaccard_top3"),
                   ("top1_same_rate", "top1_same"),
               )},
        }
    report = {
        "n_examples": len(ids), "comparisons": comparisons,
        "reference_from_t006_300_vs_300": {
            "note": "T006 outputs/explanation_agreement.json 'all' subset'inden alınmalı; bu scriptin kapsamı dışında",
            "spearman_abs_mean": None, "jaccard_top3_mean": None, "top1_same_rate": None,
        },
    }
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with Path(f"{prefix}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    Path(f"{prefix}.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--low-dir", type=Path, default=Path("outputs/explanations_val"))
    parser.add_argument("--high-dir", type=Path, default=Path("outputs/explanations_stability"))
    parser.add_argument("--out-prefix", type=Path)
    args = parser.parse_args(argv)
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not all(key in config["models"] for key in MODEL_KEYS):
        parser.error("config must define berturk and electra")
    report = compare_stability(
        PROJECT_ROOT / args.low_dir, PROJECT_ROOT / args.high_dir, args.out_prefix,
    )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
