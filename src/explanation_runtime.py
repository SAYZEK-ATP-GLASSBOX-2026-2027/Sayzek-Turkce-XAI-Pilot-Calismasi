"""Shared offline loading, input validation, and resumable explanation writing."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

from scripts.faithfulness import read_records
from src.output_guards import guard_output, guard_smoke_output


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_KEYS = ("berturk", "electra")
METHODS = ("shap", "lime", "attn_cls_last", "attn_rollout")


class LocalPredictor:
    """Load one local classifier and support scalar or padded batch scoring."""

    def __init__(self, model_source: Path, batch_size: int = 32, *, attention=False, device="cpu"):
        source = Path(model_source)
        weights = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json",
                   "pytorch_model.bin.index.json")
        if not (source / "config.json").is_file() or not any((source / w).is_file() for w in weights):
            raise RuntimeError(f"Fine-tuned weights missing: {source}; a human must cache them")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
        kwargs = {"output_attentions": True, "attn_implementation": "eager"} if attention else {}
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(source), local_files_only=True, **kwargs,
        ).to(device)
        self.model.eval()
        self.device, self.batch_size = torch.device(device), batch_size
        self.id2label = self.model.config.id2label

    def __call__(self, encoded_batch: list[dict]) -> np.ndarray:
        import torch

        if not encoded_batch:
            return np.empty((0, 2))
        if any(len(item["input_ids"]) > self.model.config.max_position_embeddings for item in encoded_batch):
            raise ValueError("Explanation exceeds model context; refusing truncation")
        probabilities = []
        for start in range(0, len(encoded_batch), self.batch_size):
            inputs = self.tokenizer.pad(encoded_batch[start:start + self.batch_size],
                                        padding=True, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.inference_mode():
                probabilities.append(self.model(**inputs).logits.softmax(dim=-1).cpu().numpy())
        return np.concatenate(probabilities)

    def predict(self, encoded: dict, pred_label: int) -> float:
        """Adapt batched inference to the shared faithfulness function."""
        return float(self([encoded])[0, pred_label])


def explanation_directory(root: Path, method: str, model: str, *, source="validation", smoke=False) -> Path:
    """Resolve the common source layout used by all new analysis scripts."""
    if method == "shap":
        name = "explanations_val" if source == "validation" else "explanations"
        return root / "outputs" / name / model
    name = "explanations_lime" if method == "lime" else "explanations_attn"
    directory = root / "outputs" / (name + ("_smoke" if smoke else "")) / model
    return directory if method == "lime" else directory / method.removeprefix("attn_")


def read_sources(config: dict, model: str, source: str, limit=None, *, root=PROJECT_ROOT) -> list[tuple]:
    """Read existing SHAP tokens, checking synthetic text against the source CSV."""
    sources = ("synthetic", "validation") if source == "both" else (source,)
    records = []
    for name in sources:
        directory = (root / config["explain"]["output_dir"] / model if name == "synthetic"
                     else root / "outputs/explanations_val" / model)
        items = read_records(directory, None)
        if name == "synthetic":
            with (root / config["synthetic_data"]["path"]).open(encoding="utf-8", newline="") as handle:
                texts = {row["id"]: row["text"] for row in csv.DictReader(handle)}
            if any(texts.get(sample_id) != record["text"] for sample_id, record in items):
                raise ValueError("Synthetic SHAP text differs from source CSV")
        records.extend((name, sample_id, record) for sample_id, record in items)
    return records if limit is None else records[:limit]


def save_explanation(path: Path, explanation: dict, record: dict, sample_id: str, source: str,
                     *, root=PROJECT_ROOT, smoke_root=None) -> None:
    """Write a new artifact exclusively, preserving saved SHAP metadata."""
    path = guard_output(path, root)
    if smoke_root is not None:
        guard_smoke_output(path, smoke_root)
    if len(explanation["values"]) != len(record["tokens"]) or explanation["tokens"] != record["tokens"]:
        raise ValueError("New explanation must preserve SHAP token alignment")
    explanation.update({"id": sample_id, "source": source})
    if "gold" in record:
        explanation["gold"] = record["gold"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(explanation, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def cached_explanation(path: Path, record: dict, expected: dict) -> bool:
    """Resume only artifacts whose inputs, method and run parameters match."""
    if not path.is_file():
        return False
    saved = json.loads(path.read_text(encoding="utf-8"))
    expected = {"text": record["text"], "tokens": record["tokens"],
                "pred_label": record["pred_label"], "target": "predicted", **expected}
    if any(saved.get(field) != value for field, value in expected.items()):
        raise ValueError(f"Saved explanation differs from requested run: {path}")
    values = saved.get("values", [])
    if (len(values) != len(record["tokens"]) or not all(math.isfinite(v) for v in values)
            or any(v != 0.0 for t, v in zip(saved["tokens"], values) if not t.strip())):
        raise ValueError(f"Saved explanation has invalid aligned values: {path}")
    return True


def explanation_parser(description: str, *, stability=False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    if not stability:
        parser.add_argument("--source", choices=("synthetic", "validation", "both"), default="both")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser


def parse_config_models(parser, args):
    """Validate CLI limits before opening files or loading any models."""
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    keys = list(dict.fromkeys(key.strip() for key in args.models.split(",")))
    if not keys or any(key not in MODEL_KEYS for key in keys):
        parser.error("--models must contain berturk and/or electra")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if any(key not in config["models"] for key in keys):
        parser.error("Selected model missing from config")
    return config, keys


def run_lime(args, config, keys, *, stability=False):
    """Generate LIME explanations with one loaded classifier per model."""
    from src.lime_explain import explain_lime
    from src.mask_eval import AlignmentError

    samples = args.num_samples if args.num_samples is not None else config["lime"]["num_samples"]
    smoke = args.smoke or args.limit is not None
    seeds = (list(dict.fromkeys(int(s.strip()) for s in args.seeds.split(",")))
             if stability and args.seeds is not None else config["lime"]["stability_seeds"]
             if stability else [config["lime"]["random_state"]])
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Seeds must be integers between 0 and 2**32-1")
    name = "explanations_lime_stability" if stability else "explanations_lime"
    output = PROJECT_ROOT / "outputs" / (name + ("_smoke" if smoke else ""))
    shared_ids = None
    if stability:
        sets = [{p.stem for p in (PROJECT_ROOT / "outputs/explanations_val" / key).glob("v*.json")}
                for key in MODEL_KEYS]
        shared_ids = set(sorted(set.intersection(*sets))[:20])
        if not shared_ids:
            raise RuntimeError("No shared validation explanations for LIME stability")
    for key in keys:
        records = read_sources(config, key, "validation" if stability else args.source)
        if stability:
            records = [item for item in records if item[1] in shared_ids]
        if args.limit is not None:
            records = records[:args.limit]
        predictor = None
        source_path = str(PROJECT_ROOT / config["models"][key]["output_dir"])
        for seed in seeds:
            for source, sample_id, record in records:
                path = output / key / str(seed) / f"{sample_id}.json" if stability else output / key / f"{sample_id}.json"
                guard_output(path, PROJECT_ROOT)
                expected = {"model_source": source_path, "method": "lime", "num_samples": samples,
                            "random_state": seed, "source": source, "id": sample_id,
                            "perturbation_space": "model_subword"}
                if cached_explanation(path, record, expected):
                    print(f"[{key}/{seed}] {sample_id} (cached)", flush=True)
                    continue
                if predictor is None:
                    predictor = LocalPredictor(Path(source_path), config["lime"]["batch_size"])
                try:
                    explanation = explain_lime(record["text"], record["tokens"], source_path, predictor,
                                               record["pred_label"], samples, seed)
                except AlignmentError as error:
                    print(f"[{key}/{seed}] {sample_id} skipped alignment: {error}", flush=True)
                    continue
                save_explanation(path, explanation, record, sample_id, source,
                                 smoke_root=output if smoke else None)
                print(f"[{key}/{seed}] {sample_id} samples={samples}", flush=True)
        del predictor
