"""Train one configured classifier; full runs are started by a human."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.finetune import finetune


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--model", choices=("berturk", "electra", "xlmr"), required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    # Trainer prints progress dictionaries; reserve stdout for the final JSON.
    with redirect_stdout(sys.stderr):
        metrics = finetune(args.model, config, args.max_steps, args.smoke)
    print(json.dumps(metrics, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
