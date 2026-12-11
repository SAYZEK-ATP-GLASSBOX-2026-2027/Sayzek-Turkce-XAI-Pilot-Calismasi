"""Report v2 faithfulness and saved attribution agreement without inference."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.faithfulness_v2 import new_output_paths
from scripts.method_comparison import METRICS, aggregate_pairs
from src.explanation_runtime import METHODS, MODEL_KEYS, explanation_directory


FIELDS = ["view", "model", "method_a", "method_b", "metric", "mean", "n", "n_skipped_alignment"]
DELTA_METRICS = ("comprehensiveness_delta_mean", "comprehensiveness_delta_ci95",
                 "sufficiency_delta_mean", "sufficiency_delta_ci95")


def compute(root: Path = PROJECT_ROOT, *, models=MODEL_KEYS, faithfulness_path=None) -> dict:
    """Read the v2 summary and validation explanations into three report views.

    Alignment skips are copied once per source/method/model, never summed
    across k/mode groups. Agreement uses the same definitions as the v1 report.
    """
    root = Path(root)
    models = tuple(models)
    if not models or len(set(models)) != len(models) or any(m not in MODEL_KEYS for m in models):
        raise ValueError("Select unique supported models")
    csv_path, json_path = new_output_paths(root, "method_comparison_v2")
    source_path = Path(faithfulness_path) if faithfulness_path is not None else root / "outputs/faithfulness_v2.json"
    if source_path.resolve() in (csv_path.resolve(), json_path.resolve()):
        raise ValueError("Input and output paths must be distinct")
    saved = json.loads(source_path.read_text(encoding="utf-8"))["summary"]
    faithful = {source: {method: {model: groups for model, groups in by_model.items() if model in models}
                         for method, by_model in methods.items()} for source, methods in saved.items()}
    report = {"faithfulness": faithful, "methods_within_model": {}, "models_within_method": {}}
    rows = []
    for source, methods in faithful.items():
        for method, by_model in methods.items():
            for model, groups in by_model.items():
                skipped = groups["n_skipped_alignment"]
                if type(skipped) is not int or skipped < 0:
                    raise ValueError("n_skipped_alignment must be a nonnegative integer")
                for k, modes in groups.items():
                    if k == "n_skipped_alignment":
                        continue
                    for mode, stats in modes.items():
                        for metric in DELTA_METRICS:
                            value = stats[metric]
                            bounds = zip((metric + "_low", metric + "_high"), value) if metric.endswith("_ci95") else [(metric, value)]
                            rows.extend({"view": "faithfulness", "model": model, "method_a": method,
                                         "method_b": "random", "metric": f"{source}/{k}/{mode}/{name}",
                                         "mean": number, "n": stats["n_examples"],
                                         "n_skipped_alignment": skipped} for name, number in bounds)

    records = {}
    for model in models:
        for method in METHODS:
            directory = explanation_directory(root, method, model)
            paths = sorted(directory.glob("v*.json"))
            if not paths:
                raise RuntimeError(f"No validation explanations in {directory}")
            records[model, method] = {}
            for path in paths:
                record = json.loads(path.read_text(encoding="utf-8"))
                if str(record.get("id", path.stem)) != path.stem:
                    raise ValueError("Explanation id differs from filename")
                if method == "lime" and record.get("perturbation_space") != "model_subword":
                    raise ValueError("LIME explanations must use model_subword perturbations")
                records[model, method][path.stem] = record

    def agreement(view, model, a, b, first, second):
        stats = aggregate_pairs(first, second)
        rows.extend({"view": view, "model": model, "method_a": a, "method_b": b,
                     "metric": metric, "mean": stats[metric], "n": stats["n"],
                     "n_skipped_alignment": None} for metric in METRICS)
        return stats

    for model in models:
        report["methods_within_model"][model] = {
            f"{a}__{b}": agreement("methods_within_model", model, a, b,
                                   records[model, a], records[model, b])
            for a, b in combinations(METHODS, 2)
        }
    for a, b in combinations(models, 2):
        for method in METHODS:
            report["models_within_method"].setdefault(method, {})[f"{a}__{b}"] = agreement(
                "models_within_method", f"{a}__{b}", method, method,
                records[a, method], records[b, method],
            )
    serialized = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    return report


def main(argv=None, *, base_dir=None):
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/demo.yaml")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--faithfulness", type=Path, default=root / "outputs/faithfulness_v2.json")
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(item.strip() for item in args.models.split(",")))
    if not models or any(model not in MODEL_KEYS for model in models):
        parser.error("--models must select berturk and/or electra")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if any(model not in config["models"] for model in models):
        parser.error("Selected model missing from config")
    return compute(root, models=models, faithfulness_path=args.faithfulness)


if __name__ == "__main__":
    main()
