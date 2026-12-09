"""Write resumable SHAP explanations using only the local validation split."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.validation_sampling import pick_balanced_validation_subset


def resolve_model_source(config: dict, key: str) -> str:
    """Require local fine-tuned weights without falling back to a base model."""
    source = PROJECT_ROOT / config["models"][key]["output_dir"]
    if not source.is_dir():
        raise RuntimeError(f"Fine-tuned weights missing for {key}")
    return str(source)


def write_index(rows: list[dict], output_dir: Path) -> None:
    """Rebuild the index from saved JSON, including only this run's subset."""
    fields = ["id", "gold", "text"] + [
        f"{field}_{key}" for key in ("berturk", "electra")
        for field in ("pred", "prob", "correct")
    ]
    with (output_dir / "index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {"id": row["id"], "gold": row["label"], "text": row["text"]}
            for key in ("berturk", "electra"):
                path = output_dir / key / f"{row['id']}.json"
                if not path.is_file():
                    continue
                explanation = json.loads(path.read_text(encoding="utf-8"))
                if explanation["text"] != row["text"]:
                    raise ValueError(f"Saved explanation text differs from validation row: {path}")
                record.update({
                    f"pred_{key}": explanation["pred_label"],
                    f"prob_{key}": explanation["prob"],
                    f"correct_{key}": explanation["pred_label"] == row["label"],
                })
            writer.writerow(record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--models", default="berturk,electra")
    parser.add_argument("--max-evals", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--per-class", type=int, default=50)
    args = parser.parse_args(argv)
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    keys = list(dict.fromkeys(key.strip() for key in args.models.split(",")))
    if not all(key in ("berturk", "electra") and key in config["models"] for key in keys):
        parser.error("--models must contain berturk and/or electra")
    max_evals = args.max_evals if args.max_evals is not None else config["explain"]["shap_max_evals"]
    if type(max_evals) is not int or max_evals < 2:
        parser.error("--max-evals / shap_max_evals must be an integer of at least 2")
    if args.per_class < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--per-class and --limit must be positive")
    sources = {key: resolve_model_source(config, key) for key in keys}
    # Use exactly the held-out file consumed by src.data; never open train.jsonl.
    input_path = PROJECT_ROOT / config["finetune_data"]["cache_dir"] / "validation.jsonl"
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing {input_path}; a human must cache validation.jsonl")
    with input_path.open(encoding="utf-8") as handle:
        val_rows = [json.loads(line) for line in handle if line.strip()]
    rows = pick_balanced_validation_subset(val_rows, args.per_class, seed=42)
    if args.limit is not None:
        rows = rows[:args.limit]

    # Set offline flags before importing transformers or SHAP, also for direct CLI use.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from src.explain import explain_sentence

    output_dir = PROJECT_ROOT / "outputs/explanations_val"
    for key, source in sources.items():
        (output_dir / key).mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(rows, start=1):
            path = output_dir / key / f"{row['id']}.json"
            resumed = path.is_file()
            if resumed:
                explanation = json.loads(path.read_text(encoding="utf-8"))
                if explanation["text"] != row["text"]:
                    raise ValueError(f"Saved explanation text differs from validation row: {path}")
            else:
                explanation = explain_sentence(
                    row["text"], source, max_evals=max_evals, target="predicted",
                )
                explanation.update({"id": row["id"], "gold": row["label"]})
                path.write_text(
                    json.dumps(explanation, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            print(
                f"[{key} {index}/{len(rows)}] {row['id']} "
                f"pred={explanation['pred_label']} prob={explanation['prob']:.2f}"
                + (" (cached)" if resumed else ""), flush=True,
            )
    write_index(rows, output_dir)


if __name__ == "__main__":
    main()
