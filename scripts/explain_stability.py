"""Write resumable, offline SHAP explanations for shared validation IDs."""

import argparse
import json
import os
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_KEYS = ("berturk", "electra")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def select_target_ids(low_dir: Path, limit: int = 20) -> list[str]:
    """Select sorted IDs shared by both models, capped at the requested size."""
    if limit < 1:
        raise ValueError("limit must be positive")
    id_sets = [
        {path.stem for path in (low_dir / key).glob("v*.json") if path.is_file()}
        for key in MODEL_KEYS
    ]
    return sorted(set.intersection(*id_sets))[:limit]


def resolve_model_source(config: dict, key: str) -> str:
    """Require a local fine-tuned directory, without a base-model fallback."""
    source = PROJECT_ROOT / config["models"][key]["output_dir"]
    if not source.is_dir():
        raise RuntimeError(f"Fine-tuned weights missing for {key}")
    return str(source)


def resolve_output_root(smoke: bool = False) -> Path:
    """Keep smoke explanations separate from the full run."""
    name = "explanations_stability_smoke" if smoke else "explanations_stability"
    return PROJECT_ROOT / "outputs" / name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--max-evals-high", type=int, default=1000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids-source", type=Path, default=Path("outputs/explanations_val"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    keys = list(dict.fromkeys(key.strip() for key in args.models.split(",")))
    if not all(key in MODEL_KEYS and key in config["models"] for key in keys):
        parser.error("--models must contain berturk and/or electra")
    if args.max_evals_high < 2:
        parser.error("--max-evals-high must be at least 2")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    sources = {key: resolve_model_source(config, key) for key in keys}
    low_dir = PROJECT_ROOT / args.ids_source
    ids = select_target_ids(low_dir, 20)
    if len(ids) < 20:
        print(f"Shared validation IDs available: {len(ids)}/20", flush=True)
    if not ids:
        raise RuntimeError(f"No shared validation IDs in {low_dir}")
    if args.limit is not None:
        ids = ids[:args.limit]

    # Validate the shared text before producing any new explanation.
    records = {}
    for sample_id in ids:
        pair = [json.loads((low_dir / key / f"{sample_id}.json").read_text(
            encoding="utf-8",
        )) for key in MODEL_KEYS]
        if pair[0]["text"] != pair[1]["text"]:
            raise ValueError(f"Source explanation texts differ for {sample_id}")
        records[sample_id] = pair[0]

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from src.explain import explain_sentence

    output_root = resolve_output_root(args.smoke or args.limit is not None)
    for key, source in sources.items():
        (output_root / key).mkdir(parents=True, exist_ok=True)
        for index, sample_id in enumerate(ids, start=1):
            path = output_root / key / f"{sample_id}.json"
            record = records[sample_id]
            resumed = path.is_file()
            if resumed:
                explanation = json.loads(path.read_text(encoding="utf-8"))
                if any(explanation.get(field) != value for field, value in {
                    "text": record["text"], "model_source": source,
                    "max_evals": args.max_evals_high, "target": "predicted",
                }.items()):
                    raise ValueError(f"Saved explanation differs from requested run: {path}")
            else:
                explanation = explain_sentence(
                    record["text"], source, max_evals=args.max_evals_high,
                    target="predicted",
                )
                explanation.update({"id": sample_id})
                if "gold" in record:
                    explanation["gold"] = record["gold"]
                path.write_text(
                    json.dumps(explanation, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            print(
                f"[{key} {index}/{len(ids)}] {sample_id} "
                f"pred={explanation['pred_label']} prob={explanation['prob']:.2f} "
                f"eval={args.max_evals_high}" + (" (cached)" if resumed else ""),
                flush=True,
            )


if __name__ == "__main__":
    main()
