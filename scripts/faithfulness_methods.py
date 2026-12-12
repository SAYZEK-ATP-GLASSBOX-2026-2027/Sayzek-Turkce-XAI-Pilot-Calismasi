"""Measure additional methods with the existing masking and random baseline protocol."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deprecation import enforce_legacy_opt_in
from scripts.faithfulness import empty_skip_counts, evaluate_example, valid_token_indices
from src.explanation_runtime import LocalPredictor, METHODS, MODEL_KEYS, explanation_directory, read_sources
from src.faithfulness import bootstrap_ci, count_positive
from src.output_guards import guard_output, guard_smoke_output


FIELDS = [
    "source", "method", "model", "id", "k", "mode", "comprehensiveness_score", "sufficiency_score",
    "comprehensiveness_random_mean", "sufficiency_random_mean",
]
KS = (1, 2, 3)


def method_modes(method):
    """Attention is nonnegative and is evaluated only in absolute mode."""
    return ("abs",) if method.startswith("attn_") else ("signed", "abs")


def load_shap_rows(path: Path) -> list[dict]:
    """Reshape saved SHAP scores without any tokenizer or model forward calls."""
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for saved in csv.DictReader(handle):
            row = {key: saved[key] for key in ("source", "model", "id", "mode")}
            row.update({"method": "shap", "k": int(saved["k"])})
            for field in FIELDS[6:]:
                old_field = field.replace("_score", "_shap")
                value = float(saved[old_field])
                if not math.isfinite(value):
                    raise ValueError("Saved SHAP scores must be finite")
                row[field] = value
            rows.append(row)
    identities = [(r["source"], r["model"], r["id"], r["k"], r["mode"]) for r in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate SHAP faithfulness rows")
    return rows


def summarize(rows, skipped):
    """Use paired example deltas with the established two sign conventions."""
    comp = [row["comprehensiveness_score"] - row["comprehensiveness_random_mean"] for row in rows]
    suff = [row["sufficiency_random_mean"] - row["sufficiency_score"] for row in rows]
    return {
        "delta_mean": mean(comp) if comp else None, "delta_ci95": bootstrap_ci(comp, repeats=1000, seed=42),
        "suff_delta_mean": mean(suff) if suff else None,
        "suff_delta_ci95": bootstrap_ci(suff, repeats=1000, seed=42),
        "n_examples": len(rows), **skipped,
    }


def skip_counts(records, tokenizer, method):
    """Count ineligible examples without recomputing any SHAP predictions."""
    skipped = empty_skip_counts(list(KS), method_modes(method))
    for _, record in records:
        eligible = valid_token_indices(record["tokens"], tokenizer)
        n_positive = count_positive([record["values"][index] for index in eligible])
        for k in KS:
            for mode, counts in skipped[k].items():
                if len(eligible) < k:
                    counts["n_skipped_insufficient_tokens"] += 1
                elif mode == "signed" and n_positive < k:
                    counts["n_skipped_insufficient_positive"] += 1
    return skipped


def evaluate_records(records, tokenizer, predict, method):
    """Reuse the original evaluator, including its seed=42 random mask pool."""
    rows = []
    counts = empty_skip_counts(list(KS), method_modes(method))
    for sample_id, record in records:
        if method.startswith("attn_") and any(value < 0 for value in record["values"]):
            raise ValueError("Attention scores must be nonnegative")
        measured, skipped = evaluate_example(record, tokenizer, predict, list(KS), repeats=10,
                                             mode="abs" if method.startswith("attn_") else None)
        for row in measured:
            row["comprehensiveness_score"] = row.pop("comprehensiveness_shap")
            row["sufficiency_score"] = row.pop("sufficiency_shap")
            rows.append({"id": sample_id, **row})
        for k, modes in skipped.items():
            for mode, reasons in modes.items():
                for reason, count in reasons.items():
                    counts[k][mode][reason] += count
    return rows, counts


def compute(config: dict, *, root=PROJECT_ROOT, models=MODEL_KEYS, source="both", limit=None,
            smoke=False, out_prefix=None, predictor_factory=LocalPredictor) -> dict:
    """Combine saved SHAP scores and newly measured LIME/attention faithfulness."""
    root = Path(root)
    smoke = smoke or limit is not None
    default = root / "outputs" / ("faithfulness_methods_smoke/faithfulness_methods" if smoke else "faithfulness_methods")
    prefix = Path(out_prefix) if out_prefix is not None else default
    paths = [guard_output(Path(f"{prefix}.{suffix}"), root) for suffix in ("csv", "json")]
    if smoke:
        for path in paths:
            guard_smoke_output(path, default.parent)
    shap_rows = load_shap_rows(root / "outputs/faithfulness.csv")
    sources = ("synthetic", "validation") if source == "both" else (source,)
    rows, report = [], {name: {method: {} for method in METHODS} for name in sources}
    for model in models:
        inputs = {}
        for name in sources:
            originals = [(sample_id, record) for _, sample_id, record in read_sources(
                config, model, name, limit, root=root,
            )]
            inputs[name] = {"shap": originals}
            for method in METHODS[1:]:
                directory = explanation_directory(root, method, model, source=name, smoke=smoke)
                records = []
                for sample_id, original in originals:
                    path = directory / f"{sample_id}.json"
                    record = json.loads(path.read_text(encoding="utf-8"))
                    expected = {"text": original["text"], "tokens": original["tokens"],
                                "pred_label": original["pred_label"], "method": method, "target": "predicted"}
                    if any(record.get(field) != value for field, value in expected.items()):
                        raise ValueError(f"Method explanation differs from SHAP reference: {path}")
                    records.append((sample_id, record))
                inputs[name][method] = records
        predictor = predictor_factory(root / config["models"][model]["output_dir"])
        for name in sources:
            for method, records in inputs[name].items():
                if method == "shap":
                    ids = {sample_id for sample_id, _ in records}
                    measured = [row for row in shap_rows if row["source"] == name
                                and row["model"] == model and row["id"] in ids]
                    skipped = skip_counts(records, predictor.tokenizer, method)
                    expected_n = sum(len(records) - sum(reasons.values())
                                     for modes in skipped.values() for reasons in modes.values())
                    if len(measured) != expected_n:
                        raise ValueError("Saved SHAP faithfulness rows do not cover the selected examples")
                else:
                    measured, skipped = evaluate_records(records, predictor.tokenizer, predictor.predict, method)
                    measured = [{"source": name, "method": method, "model": model, **row} for row in measured]
                rows.extend(measured)
                report[name][method][model] = {
                    f"k={k}": {mode: summarize(
                        [r for r in measured if r["k"] == k and r["mode"] == mode], skipped[k][mode],
                    ) for mode in method_modes(method)} for k in KS
                }
        del predictor
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    with paths[0].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    paths[1].write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    enforce_legacy_opt_in("faithfulness_methods.py", sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-legacy", action="store_true", help="Allow deprecated masking")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--source", choices=("synthetic", "validation", "both"), default="both")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(args.models.split(",")))
    if any(model not in MODEL_KEYS for model in models) or (args.limit is not None and args.limit < 1):
        parser.error("Valid model names and a positive limit are required")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    compute(config, models=models, source=args.source, limit=args.limit, smoke=args.smoke)


if __name__ == "__main__":
    main()
