"""Evaluate locally fine-tuned models on the external validation CSV offline."""

import argparse
import csv
import json
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.external_eval import (
    ID2LABEL,
    MODEL_KEYS,
    load_external_validation,
    load_finetuned_classifier,
    resolve_path,
    score_texts,
    summarize_binary_metrics,
    summarize_neutral_diagnostics,
)
from src.output_guards import guard_output


PREDICTION_FIELDS = [
    "id",
    "split",
    "raw_label",
    "gold",
    "pred_label",
    "pred_label_name",
    "prob_negative",
    "prob_positive",
    "confidence",
    "entropy_bits",
    "correct",
    "full_token_length",
    "truncated",
    "film_name",
    "point_num",
]


def parse_max_lengths(raw: str | None, config: dict) -> list[int]:
    """Parse CLI max_lengths override or fall back to config settings."""
    if raw is not None:
        values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    else:
        values = list(config["external_validation"].get("max_lengths", [64, 512]))
    values = list(dict.fromkeys(values))
    if not values or any(type(v) is not int or v < 1 for v in values):
        raise ValueError("max_lengths must contain positive integers")
    return values


def write_predictions_csv(
    path: Path,
    binary_rows: list[dict],
    binary_scores: dict,
    neutral_rows: list[dict],
    neutral_scores: dict,
) -> None:
    """Write per-row external validation predictions for both binary and neutral rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for index, row in enumerate(binary_rows):
            pred = binary_scores["pred_labels"][index]
            probs = binary_scores["probs"][index]
            writer.writerow({
                "id": row["id"],
                "split": "binary",
                "raw_label": row["raw_label"],
                "gold": row["label"],
                "pred_label": pred,
                "pred_label_name": ID2LABEL[pred],
                "prob_negative": f"{float(probs[0]):.6f}",
                "prob_positive": f"{float(probs[1]):.6f}",
                "confidence": f"{binary_scores['confidences'][index]:.6f}",
                "entropy_bits": f"{binary_scores['entropies_bits'][index]:.6f}",
                "correct": pred == row["label"],
                "full_token_length": binary_scores["full_token_lengths"][index],
                "truncated": binary_scores["is_truncated"][index],
                "film_name": row["film_name"],
                "point_num": row["point_num"],
            })
        for index, row in enumerate(neutral_rows):
            pred = neutral_scores["pred_labels"][index]
            probs = neutral_scores["probs"][index]
            writer.writerow({
                "id": row["id"],
                "split": "neutral",
                "raw_label": row["raw_label"],
                "gold": "",
                "pred_label": pred,
                "pred_label_name": ID2LABEL[pred],
                "prob_negative": f"{float(probs[0]):.6f}",
                "prob_positive": f"{float(probs[1]):.6f}",
                "confidence": f"{neutral_scores['confidences'][index]:.6f}",
                "entropy_bits": f"{neutral_scores['entropies_bits'][index]:.6f}",
                "correct": "",
                "full_token_length": neutral_scores["full_token_lengths"][index],
                "truncated": neutral_scores["is_truncated"][index],
                "film_name": row["film_name"],
                "point_num": row["point_num"],
            })


def evaluate_model(
    model_key: str,
    model_source: Path,
    binary_rows: list[dict],
    neutral_rows: list[dict],
    max_lengths: list[int],
    batch_size: int,
    output_dir: Path,
    *,
    root: Path = PROJECT_ROOT,
    device: str | None = None,
) -> dict:
    """Evaluate one fine-tuned model across all requested max_length settings."""
    model, tokenizer, torch_device = load_finetuned_classifier(model_source, device=device)
    binary_texts = [row["text"] for row in binary_rows]
    binary_gold = [row["label"] for row in binary_rows]
    neutral_texts = [row["text"] for row in neutral_rows]

    by_max_length: dict[str, dict] = {}
    for max_length in max_lengths:
        binary_scores = score_texts(
            binary_texts, tokenizer, model, torch_device,
            max_length=max_length, batch_size=batch_size,
        )
        neutral_scores = score_texts(
            neutral_texts, tokenizer, model, torch_device,
            max_length=max_length, batch_size=batch_size,
        )
        binary_summary = summarize_binary_metrics(
            binary_gold, binary_scores["pred_labels"], binary_scores["truncated_count"],
        )
        neutral_summary = summarize_neutral_diagnostics(
            neutral_scores["pred_labels"],
            neutral_scores["probs"],
            neutral_scores["confidences"],
            neutral_scores["entropies_bits"],
            neutral_scores["truncated_count"],
        )
        total_rows = len(binary_rows) + len(neutral_rows)
        total_truncated = binary_scores["truncated_count"] + neutral_scores["truncated_count"]

        pred_path = guard_output(
            output_dir / f"{model_key}_maxlen{max_length}_predictions.csv", root,
        )
        write_predictions_csv(
            pred_path, binary_rows, binary_scores, neutral_rows, neutral_scores,
        )
        by_max_length[str(max_length)] = {
            "max_length": max_length,
            "binary": binary_summary,
            "neutral_diagnostics": neutral_summary,
            "overall_truncated_count": total_truncated,
            "overall_truncated_ratio": float(total_truncated / total_rows) if total_rows else 0.0,
            "predictions_csv": str(pred_path),
        }

    del model
    return {
        "model": model_key,
        "model_source": str(model_source),
        "n_binary": len(binary_rows),
        "n_neutral": len(neutral_rows),
        "by_max_length": by_max_length,
    }


def main(argv=None, *, base_dir: Path | None = None) -> dict:
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/demo.yaml")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--max-lengths", help="Comma-separated token length limits (e.g. 64,512)")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")

    keys = list(dict.fromkeys(key.strip() for key in args.models.split(",") if key.strip()))
    if not keys or any(key not in MODEL_KEYS for key in keys):
        parser.error("--models must contain berturk, electra, and/or xlmr")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if any(key not in config["models"] for key in keys):
        parser.error("Selected model missing from config")

    try:
        max_lengths = parse_max_lengths(args.max_lengths, config)
    except ValueError as error:
        parser.error(str(error))

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else int(config["external_validation"].get("batch_size", 32))
    )
    output_dir = (
        resolve_path(args.output_dir, root)
        if args.output_dir is not None
        else resolve_path(config["external_validation"]["output_dir"], root)
    )
    guard_output(output_dir / "summary.json", root)

    binary_rows, neutral_rows = load_external_validation(config, root=root)
    if args.limit is not None:
        binary_rows = binary_rows[:args.limit]
        neutral_rows = neutral_rows[:args.limit]

    results = {
        "dataset_path": str(resolve_path(config["external_validation"]["path"], root)),
        "n_total_evaluated": len(binary_rows) + len(neutral_rows),
        "n_binary": len(binary_rows),
        "n_neutral": len(neutral_rows),
        "max_lengths": max_lengths,
        "models": {},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for key in keys:
        model_source = resolve_path(config["models"][key]["output_dir"], root)
        model_report = evaluate_model(
            key,
            model_source,
            binary_rows,
            neutral_rows,
            max_lengths,
            batch_size,
            output_dir,
            root=root,
            device=args.device,
        )
        model_json_path = guard_output(output_dir / f"{key}_results.json", root)
        model_json_path.write_text(
            json.dumps(model_report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        results["models"][key] = model_report

    summary_path = guard_output(output_dir / "summary.json", root)
    summary_path.write_text(
        json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))
    return results


if __name__ == "__main__":
    main()
