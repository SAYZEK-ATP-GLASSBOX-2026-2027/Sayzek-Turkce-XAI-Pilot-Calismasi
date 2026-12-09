"""Write SHAP explanations for each configured model and synthetic sentence."""

import argparse
import csv
import json
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import explain_sentence


def project_path(value: str) -> Path:
    """Resolve relative data and output paths against the repository root."""
    return PROJECT_ROOT / value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--models", default="berturk,electra")
    parser.add_argument("--max-evals", type=int)
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    model_keys = [key.strip() for key in args.models.split(",")]
    if not all(key in config["models"] for key in model_keys):
        parser.error("--models must contain configured model keys separated by commas")
    explain_config = config["explain"]
    max_evals = (
        args.max_evals if args.max_evals is not None
        else explain_config["shap_max_evals"]
    )
    if type(max_evals) is not int or max_evals < 2:
        parser.error("--max-evals / shap_max_evals must be an integer of at least 2")
    input_path = project_path(config["synthetic_data"]["path"])
    with input_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Synthetic CSV must contain id and text columns")
        rows = list(reader)
    for row in rows:
        sample_id = row["id"]
        if not sample_id or sample_id in {".", ".."} or Path(sample_id).name != sample_id:
            raise ValueError("Each synthetic id must be a nonempty filename")

    for key in model_keys:
        model_config = config["models"][key]
        model_path = project_path(model_config["output_dir"])
        if model_path.is_dir():
            model_source = str(model_path)
        else:
            model_source = model_config["hf_name"]
            print(f"{key}: {model_path} is missing; using base model {model_source}")
        output_dir = project_path(explain_config["output_dir"]) / key
        output_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            explanation = explain_sentence(
                row["text"], model_source, max_evals=max_evals,
                target=explain_config["target_class"],
            )
            output_path = output_dir / f"{row['id']}.json"
            output_path.write_text(
                json.dumps(explanation, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"{key}: wrote {output_path}")


if __name__ == "__main__":
    main()
