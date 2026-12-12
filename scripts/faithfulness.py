"""Measure token attribution faithfulness using local fine-tuned classifiers."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deprecation import enforce_legacy_opt_in
from src.faithfulness import (
    bootstrap_ci,
    comprehensiveness,
    count_positive,
    mask_top_k_indices,
    random_baseline_masks,
    sufficiency,
)


FIELDS = [
    "source", "model", "id", "k", "mode", "comprehensiveness_shap", "sufficiency_shap",
    "comprehensiveness_random_mean", "sufficiency_random_mean",
]
SEED = 42
MODES = ("signed", "abs")
Predict = Callable[[dict[str, list[int]], int], float]


def resolve_output_paths(max_examples: int | None) -> tuple[Path, Path]:
    """Keep limited smoke runs separate from the full evaluation reports."""
    stem = "faithfulness_smoke" if max_examples is not None else "faithfulness"
    return tuple(PROJECT_ROOT / "outputs" / f"{stem}.{suffix}" for suffix in ("csv", "json"))


def empty_skip_counts(ks: list[int], modes=MODES) -> dict[int, dict[str, dict[str, int]]]:
    """Allocate independent skip counters for each k and attribution mode."""
    return {
        k: {
            mode: {
                "n_skipped_insufficient_tokens": 0,
                **({"n_skipped_insufficient_positive": 0} if mode == "signed" else {}),
            }
            for mode in modes
        }
        for k in ks
    }


def valid_token_indices(tokens: list[str], tokenizer) -> list[int]:
    """Exclude every tokenizer special token and empty SHAP boundary markers."""
    special = set(tokenizer.all_special_tokens)
    return [index for index, token in enumerate(tokens) if token.strip() and token.strip() not in special]


def mask_and_predict(
    tokens: list[str], indices: list[int], tokenizer, predict: Predict,
    pred_label: int, *, keep_only: bool = False,
) -> float:
    """Substitute raw token pieces, encode once, and score the fixed JSON class."""
    mask_token = tokenizer.mask_token
    if mask_token is None:
        raise RuntimeError("Tokenizer must define mask_token")
    eligible = set(valid_token_indices(tokens, tokenizer))
    selected = set(indices)
    if len(selected) != len(indices) or not selected.issubset(eligible):
        raise ValueError("Mask indices must be unique eligible token positions")
    masked = [
        mask_token if index in eligible and ((index not in selected) if keep_only else (index in selected))
        else token
        for index, token in enumerate(tokens)
    ]
    # SHAP may include empty boundary markers; they are not vocabulary entries.
    input_ids = tokenizer.convert_tokens_to_ids([token for token in masked if token.strip()])
    # Avoid duplicate CLS/SEP when the JSON already carries explicit boundaries.
    if input_ids and input_ids[0] == tokenizer.cls_token_id:
        input_ids = input_ids[1:]
    if input_ids and input_ids[-1] == tokenizer.sep_token_id:
        input_ids = input_ids[:-1]
    encoded = tokenizer.prepare_for_model(
        input_ids, add_special_tokens=True, return_attention_mask=True,
        return_token_type_ids=True, truncation=False,
    )
    # Preserve existing PAD tokens while keeping them out of model attention.
    if tokenizer.pad_token_id is not None:
        encoded["attention_mask"] = [int(value != tokenizer.pad_token_id) for value in encoded["input_ids"]]
    probability = float(predict(dict(encoded), pred_label))
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Prediction must be a finite probability")
    return probability


def evaluate_example(
    explanation: dict, tokenizer, predict: Predict, ks: list[int], repeats: int = 10,
    *, mode: str | None = None,
) -> tuple[list[dict], dict[int, dict[str, dict[str, int]]]]:
    """Measure both modes (or one requested mode) with one random baseline per k."""
    if mode is not None and mode not in MODES:
        raise ValueError("mode must be 'signed' or 'abs'")
    modes = MODES if mode is None else (mode,)
    tokens, values = explanation["tokens"], explanation["values"]
    if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
        raise ValueError("tokens must be a list of strings")
    if len(tokens) != len(values) or not all(math.isfinite(value) for value in values):
        raise ValueError("Tokens and finite attributions must have matching lengths")
    pred_label, p0 = explanation["pred_label"], explanation["prob"]
    if type(pred_label) is not int or pred_label not in (0, 1):
        raise ValueError("pred_label must be 0 or 1")
    if not math.isfinite(p0) or not 0 <= p0 <= 1:
        raise ValueError("prob must be a finite probability")
    target = explanation.get("target", "predicted")
    if target != "predicted" and target != pred_label:
        raise ValueError("Attributions must target the JSON predicted class")
    if tokenizer.mask_token is None:
        raise RuntimeError("Tokenizer must define mask_token")
    if type(repeats) is not int or repeats < 1 or not ks or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("ks and repeats must be positive integers")
    eligible = valid_token_indices(tokens, tokenizer)
    eligible_values = [values[index] for index in eligible]
    n_positive = count_positive(eligible_values)
    rows, skipped = [], empty_skip_counts(ks, modes)
    for k in ks:
        if k > len(eligible):
            for counts in skipped[k].values():
                counts["n_skipped_insufficient_tokens"] += 1
            continue
        active_modes = []
        for current_mode in modes:
            if current_mode == "signed" and n_positive < k:
                skipped[k][current_mode]["n_skipped_insufficient_positive"] += 1
            else:
                active_modes.append(current_mode)
        if not active_modes:
            continue

        def measure(indices):
            return (
                comprehensiveness(p0, mask_and_predict(tokens, indices, tokenizer, predict, pred_label)),
                sufficiency(p0, mask_and_predict(tokens, indices, tokenizer, predict, pred_label, keep_only=True)),
            )

        random_scores = [
            measure([eligible[index] for index in mask])
            for mask in random_baseline_masks(len(eligible), k, repeats=repeats, seed=SEED)
        ]
        random_means = {
            "comprehensiveness_random_mean": float(np.mean([score[0] for score in random_scores])),
            "sufficiency_random_mean": float(np.mean([score[1] for score in random_scores])),
        }
        for current_mode in active_modes:
            top = [eligible[index] for index in mask_top_k_indices(eligible_values, k, mode=current_mode)]
            comp, suff = measure(top)
            rows.append({
                "k": k, "mode": current_mode,
                "comprehensiveness_shap": comp, "sufficiency_shap": suff,
                **random_means,
            })
    return rows, skipped


def summarize(rows: list[dict], skipped: int) -> dict:
    """Report raw example means and paired-delta bootstrap intervals only."""
    result = {"n_examples": len(rows), "n_skipped_insufficient_tokens": skipped}
    for field in FIELDS[5:]:
        values = [row[field] for row in rows]
        prefix = field if field.endswith("_mean") else f"{field}_mean"
        result[prefix] = float(np.mean(values)) if values else None
        result[field.removesuffix("_mean") + "_ci95"] = bootstrap_ci(values, seed=SEED)
    deltas = [row["comprehensiveness_shap"] - row["comprehensiveness_random_mean"] for row in rows]
    result["delta_mean"] = float(np.mean(deltas)) if deltas else None
    result["delta_ci95"] = bootstrap_ci(deltas, seed=SEED)
    return result


def evaluate_records(
    records: list[tuple[str, dict]], source: str, model: str,
    tokenizer, predict: Predict, ks: list[int], repeats: int,
) -> tuple[list[dict], dict]:
    """Aggregate one source/model independently with per-k, per-mode skips."""
    rows, skipped = [], empty_skip_counts(ks)
    for sample_id, explanation in records:
        measured, counts = evaluate_example(explanation, tokenizer, predict, ks, repeats)
        rows.extend({"source": source, "model": model, "id": sample_id, **row} for row in measured)
        for k, mode_counts in counts.items():
            for mode, reasons in mode_counts.items():
                for reason, count in reasons.items():
                    skipped[k][mode][reason] += count
    summary = {
        f"k={k}": {
            mode: {
                **summarize(
                    [row for row in rows if row["k"] == k and row["mode"] == mode],
                    skipped[k][mode]["n_skipped_insufficient_tokens"],
                ),
                **skipped[k][mode],
            }
            for mode in MODES
        }
        for k in ks
    }
    return rows, summary


def read_records(directory: Path, max_examples: int | None) -> list[tuple[str, dict]]:
    """Read saved explanations in deterministic filename order without SHAP."""
    if not directory.is_dir():
        raise RuntimeError(f"Explanation directory missing: {directory}")
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise RuntimeError(f"No explanation JSON files in {directory}")
    if max_examples is not None:
        paths = paths[:max_examples]
    records = []
    for path in paths:
        explanation = json.loads(path.read_text(encoding="utf-8"))
        sample_id = str(explanation.get("id", path.stem))
        if sample_id != path.stem:
            raise ValueError(f"Explanation id differs from filename: {path}")
        records.append((sample_id, explanation))
    return records


def load_local_predictor(model_path: Path):
    """Load only local fine-tuned weights, with no network or base fallback."""
    weight_names = (
        "model.safetensors", "pytorch_model.bin",
        "model.safetensors.index.json", "pytorch_model.bin.index.json",
    )
    if not (model_path / "config.json").is_file() or not any((model_path / name).is_file() for name in weight_names):
        raise RuntimeError(f"Fine-tuned weights missing: {model_path}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # Lazy imports keep unit tests entirely independent of torch/transformers.
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        if tokenizer.mask_token is None:
            raise RuntimeError("Tokenizer must define mask_token")
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path), local_files_only=True)
    except OSError as error:
        raise RuntimeError(f"Incomplete local fine-tuned model/tokenizer: {model_path}") from error
    model.eval()

    def predict(encoded: dict[str, list[int]], pred_label: int) -> float:
        if len(encoded["input_ids"]) > model.config.max_position_embeddings:
            raise ValueError("Explanation exceeds model context; refusing to truncate token positions")
        inputs = {key: torch.tensor([value], dtype=torch.long) for key, value in encoded.items()}
        with torch.inference_mode():
            return float(model(**inputs).logits.softmax(dim=-1)[0, pred_label].item())

    return tokenizer, predict


def write_reports(rows: list[dict], report: dict, csv_handle, json_handle) -> None:
    """Serialize reports to caller-owned streams so tests need no output files."""
    writer = csv.DictWriter(csv_handle, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    json.dump(report, json_handle, ensure_ascii=False, allow_nan=False, indent=2)
    json_handle.write("\n")


def main(argv=None):
    enforce_legacy_opt_in("faithfulness.py", sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-legacy", action="store_true", help="Allow deprecated masking")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--source", choices=("synthetic", "validation", "both"), default="both")
    parser.add_argument("--ks", default="1,2,3")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-examples", type=int)
    args = parser.parse_args(argv)
    try:
        ks = list(dict.fromkeys(int(value.strip()) for value in args.ks.split(",")))
    except ValueError:
        parser.error("--ks must contain comma-separated positive integers")
    if not ks or min(ks) < 1 or args.repeats < 1 or (args.max_examples is not None and args.max_examples < 1):
        parser.error("--ks, --repeats and --max-examples must be positive")
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    sources = {
        "synthetic": PROJECT_ROOT / config["explain"]["output_dir"],
        "validation": PROJECT_ROOT / "outputs/explanations_val",
    }
    if args.source != "both":
        sources = {args.source: sources[args.source]}
    report = {"config": {"ks": ks, "repeats": args.repeats, "seed": SEED}, "summary": {source: {} for source in sources}}
    rows = []
    for model in ("berturk", "electra"):
        # Reuse each model across sources and release it before the next model.
        tokenizer, predict = load_local_predictor(PROJECT_ROOT / config["models"][model]["output_dir"])
        for source, directory in sources.items():
            measured, summary = evaluate_records(
                read_records(directory / model, args.max_examples), source, model,
                tokenizer, predict, ks, args.repeats,
            )
            rows.extend(measured)
            report["summary"][source][model] = summary
        del predict, tokenizer
    csv_path, json_path = resolve_output_paths(args.max_examples)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        with json_path.open("w", encoding="utf-8") as json_handle:
            write_reports(rows, report, csv_handle, json_handle)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
