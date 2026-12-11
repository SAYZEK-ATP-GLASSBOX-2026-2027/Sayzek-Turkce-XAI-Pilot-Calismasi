"""Reevaluate saved explanations using real token IDs, strictly offline."""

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

from scripts.faithfulness import load_local_predictor, read_records
from src.explanation_runtime import METHODS, MODEL_KEYS, explanation_directory
from src.faithfulness import bootstrap_ci
from src.mask_eval import AlignmentError, empty_skip_counts, evaluate_example


FIELDS = ["source", "method", "model", "id", "k", "mode", "comprehensiveness_score",
          "sufficiency_score", "comprehensiveness_random_mean", "sufficiency_random_mean", "p0"]


def new_output_paths(root, stem):
    """Refuse overwrites, including existing v2 reports and smoke artifacts."""
    paths = tuple(Path(root) / "outputs" / f"{stem}.{suffix}" for suffix in ("csv", "json"))
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    return paths


def method_modes(method, modes=None):
    """Explicitly reject signed attention rather than silently dropping it."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    allowed = ("abs",) if method.startswith("attn_") else ("signed", "abs")
    requested = allowed if modes is None else tuple(modes)
    if not requested or any(mode not in allowed for mode in requested):
        raise ValueError("Attention supports abs mode only" if method.startswith("attn_")
                         else "Unknown attribution mode")
    return requested


def summarize(rows, skipped):
    """Bootstrap paired deltas with comp=method-random, suff=random-method."""
    result = {"n_examples": len(rows), **skipped}
    values_by_metric = {field: [row[field] for row in rows] for field in FIELDS[6:]}
    values_by_metric.update({
        "comprehensiveness_delta": [row["comprehensiveness_score"] -
                                     row["comprehensiveness_random_mean"] for row in rows],
        "sufficiency_delta": [row["sufficiency_random_mean"] - row["sufficiency_score"] for row in rows],
    })
    for metric, values in values_by_metric.items():
        result[metric if metric.endswith("_mean") else metric + "_mean"] = mean(values) if values else None
        result[metric.removesuffix("_mean") + "_ci95"] = bootstrap_ci(values, seed=42)
    return result


def evaluate_records(records, source, model, tokenizer, predict, ks, repeats,
                     *, method="shap", modes=None):
    """Aggregate one source/method/model, counting alignment failures per k/mode."""
    modes = method_modes(method, modes)
    rows, skipped = [], empty_skip_counts(ks, modes)
    n_skipped_alignment = 0
    for sample_id, record in records:
        label = record["pred_label"]
        if record.get("target", "predicted") not in ("predicted", label):
            raise ValueError("Attributions must target the saved predicted class")
        if method.startswith("attn_") and any(value < 0 for value in record["values"]):
            raise ValueError("Attention scores must be nonnegative")
        try:
            measured, counts = evaluate_example(
                record["text"], record["tokens"], record["values"], label,
                tokenizer, lambda encoded: predict(encoded, label), ks, repeats, modes=modes,
            )
        except AlignmentError:
            n_skipped_alignment += 1
            measured, counts = [], empty_skip_counts(ks, modes)
            for mode_counts in counts.values():
                for reasons in mode_counts.values():
                    reasons["n_skipped_alignment"] += 1
        rows.extend({"source": source, "method": method, "model": model, "id": sample_id, **row}
                    for row in measured)
        for k, mode_counts in counts.items():
            for mode, reasons in mode_counts.items():
                for reason, count in reasons.items():
                    skipped[k][mode][reason] += count
    return rows, {"n_skipped_alignment": n_skipped_alignment, **{f"k={k}": {mode: summarize(
        [row for row in rows if row["k"] == k and row["mode"] == mode], skipped[k][mode],
    ) for mode in modes} for k in ks}}


def main(argv=None, *, base_dir=None):
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/demo.yaml")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--sources", default="synthetic,validation")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--ks", default="1,2,3")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-examples", type=int)
    args = parser.parse_args(argv)

    def choices(value, allowed, flag):
        selected = list(dict.fromkeys(item.strip() for item in value.split(",")))
        if not selected or any(item not in allowed for item in selected):
            parser.error(f"{flag} must select from {','.join(allowed)}")
        return selected

    methods = choices(args.methods, METHODS, "--methods")
    sources = choices(args.sources, ("synthetic", "validation"), "--sources")
    models = choices(args.models, MODEL_KEYS, "--models")
    try:
        ks = list(dict.fromkeys(int(item) for item in args.ks.split(",")))
    except ValueError:
        parser.error("--ks must contain positive integers")
    if (not ks or min(ks) < 1 or args.repeats < 1
            or (args.max_examples is not None and args.max_examples < 1)):
        parser.error("ks, repeats and max-examples must be positive")
    stem = "faithfulness_v2_smoke" if args.max_examples is not None else "faithfulness_v2"
    csv_path, json_path = new_output_paths(root, stem)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = {"config": {"ks": ks, "repeats": args.repeats, "seed": 42,
                         "methods": methods, "sources": sources, "models": models,
                         "max_examples": args.max_examples}, "summary": {source: {} for source in sources}}
    rows = []
    for model in models:
        inputs = {}
        for source in sources:
            for method in methods:
                directory = explanation_directory(root, method, model, source=source)
                if method == "shap" and source == "synthetic":
                    directory = root / config["explain"]["output_dir"] / model
                # Read the complete mixed-method directory before filtering/limiting.
                records = read_records(directory, None)
                if method != "shap":
                    records = [(sample_id, record) for sample_id, record in records
                               if record.get("source") == source]
                    if not records:
                        raise RuntimeError(f"No {source} explanations in {directory}")
                    if any(record.get("method") != method for _, record in records):
                        raise ValueError(f"Saved method differs from directory: {directory}")
                if args.max_examples is not None:
                    records = records[:args.max_examples]
                inputs[source, method] = records
        tokenizer, predict = load_local_predictor(root / config["models"][model]["output_dir"])
        for (source, method), records in inputs.items():
            measured, summary = evaluate_records(
                records, source, model, tokenizer, predict, ks, args.repeats, method=method,
            )
            rows.extend(measured)
            report["summary"][source].setdefault(method, {})[model] = summary
        del predict, tokenizer
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    print(json.dumps({"n_rows": len(rows), "csv": str(csv_path), "json": str(json_path)}))
    return report


if __name__ == "__main__":
    main()
