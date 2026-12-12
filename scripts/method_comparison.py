"""Describe faithfulness and attribution agreement across methods and models."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deprecation import enforce_legacy_opt_in
from src.explanation_runtime import METHODS, MODEL_KEYS, explanation_directory
from src.output_guards import guard_output, guard_smoke_output
from src.stability_metrics import jaccard_top_k, spearman_abs, top1_same


FIELDS = ["view", "model", "method_a", "method_b", "metric", "mean", "n"]
METRICS = ("spearman_abs", "jaccard_top3", "top1_same")


def compare_pair(first, second):
    """Use only aligned saved tokens; report differing tokenizations as skips."""
    if first["text"] != second["text"]:
        raise ValueError("Explanation texts must match")
    if first["tokens"] != second["tokens"]:
        return None
    if not first["tokens"] or any(len(r["tokens"]) != len(r["values"]) for r in (first, second)):
        raise ValueError("Explanations must contain aligned token values")
    a, b = first["values"], second["values"]
    return {"spearman_abs": spearman_abs(a, b), "jaccard_top3": jaccard_top_k(a, b, k=3),
            "top1_same": float(top1_same(a, b))}


def aggregate_pairs(first, second, limit=None):
    """Aggregate shared IDs, exposing missing and unaligned example counts."""
    ids = sorted(set(first) & set(second))
    if limit is not None:
        ids = ids[:limit]
    measured = [compare_pair(first[sample_id], second[sample_id]) for sample_id in ids]
    valid = [row for row in measured if row is not None]
    return {"n": len(valid), "n_skipped_mismatched_tokens": len(measured) - len(valid),
            "n_missing_a": len(set(second) - set(first)), "n_missing_b": len(set(first) - set(second)),
            **{metric: mean(row[metric] for row in valid) if valid else None for metric in METRICS}}


def compute(root: Path = PROJECT_ROOT, *, models=MODEL_KEYS, limit=None, out_prefix=None,
            faithfulness_path=None, smoke=False) -> dict:
    """Compile three numerical views without running models or changing sources."""
    root = Path(root)
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    default = root / "outputs" / ("method_comparison_smoke/method_comparison" if smoke or limit is not None
                                  else "method_comparison")
    prefix = Path(out_prefix) if out_prefix is not None else default
    summary_path = (Path(faithfulness_path) if faithfulness_path is not None else root / "outputs" /
                    ("faithfulness_methods_smoke/faithfulness_methods.json" if smoke else "faithfulness_methods.json"))
    directories = {(model, method): explanation_directory(root, method, model, smoke=smoke)
                   for model in models for method in METHODS}
    inputs = [summary_path, *directories.values()]
    paths = [guard_output(Path(f"{prefix}.{suffix}"), root, inputs) for suffix in ("csv", "json")]
    if smoke or limit is not None:
        for path in paths:
            guard_smoke_output(path, default.parent)
    faithful = json.loads(summary_path.read_text(encoding="utf-8"))
    faithful = faithful.get("summary", faithful)
    faithful = {source: {method: {model: values for model, values in branches.items() if model in models}
                         for method, branches in methods.items()} for source, methods in faithful.items()}
    report = {"faithfulness": faithful, "methods_within_model": {}, "models_within_method": {}}
    rows = []
    # Encode source/k/mode in metric because the requested long schema has no
    # separate columns for them. CI endpoints remain inspectable CSV metrics.
    for source, methods in faithful.items():
        for method, model_summaries in methods.items():
            for model, ks in model_summaries.items():
                for k, modes in ks.items():
                    for mode, summary in modes.items():
                        for metric in ("delta_mean", "suff_delta_mean", "delta_ci95", "suff_delta_ci95"):
                            value = summary[metric]
                            items = [(metric + suffix, bound) for suffix, bound in zip(("_low", "_high"), value)] if isinstance(value, list) else [(metric, value)]
                            for name, number in items:
                                rows.append({"view": "faithfulness", "model": model, "method_a": method,
                                             "method_b": "random", "metric": f"{source}/{k}/{mode}/{name}",
                                             "mean": number, "n": summary["n_examples"]})
    records = {}
    for key, directory in directories.items():
        if not directory.is_dir():
            raise RuntimeError(f"Explanation directory missing: {directory}")
        paths_in = sorted(directory.glob("v*.json"))
        if not paths_in:
            raise RuntimeError(f"No validation explanations in {directory}")
        records[key] = {}
        for path in paths_in:
            record = json.loads(path.read_text(encoding="utf-8"))
            if str(record.get("id", path.stem)) != path.stem:
                raise ValueError("Explanation id differs from filename")
            records[key][path.stem] = record
    for model in models:
        report["methods_within_model"][model] = {}
        for a, b in combinations(METHODS, 2):
            summary = aggregate_pairs(records[model, a], records[model, b], limit)
            report["methods_within_model"][model][f"{a}__{b}"] = summary
            rows.extend({"view": "methods_within_model", "model": model, "method_a": a, "method_b": b,
                         "metric": metric, "mean": summary[metric], "n": summary["n"]} for metric in METRICS)
    for a, b in combinations(models, 2):
        for method in METHODS:
            summary = aggregate_pairs(records[a, method], records[b, method], limit)
            report["models_within_method"].setdefault(method, {})[f"{a}__{b}"] = summary
            rows.extend({"view": "models_within_method", "model": f"{a}__{b}", "method_a": method,
                         "method_b": method, "metric": metric, "mean": summary[metric], "n": summary["n"]}
                        for metric in METRICS)
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    with paths[0].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    paths[1].write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    enforce_legacy_opt_in("method_comparison.py", sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-legacy", action="store_true", help="Allow deprecated masking")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(args.models.split(",")))
    if any(m not in MODEL_KEYS for m in models) or (args.limit is not None and args.limit < 1):
        parser.error("Valid models and a positive limit are required")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if any(m not in config["models"] for m in models):
        parser.error("Selected model missing from config")
    compute(models=models, limit=args.limit)


if __name__ == "__main__":
    main()
