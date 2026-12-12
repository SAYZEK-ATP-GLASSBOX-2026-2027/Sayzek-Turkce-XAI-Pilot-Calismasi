"""Generate LIME explanations for the first twenty shared validation IDs."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explanation_runtime import explanation_parser, parse_config_models, run_lime


def main(argv=None):
    parser = explanation_parser(__doc__, stability=True)
    parser.add_argument("--seeds")
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args(argv)
    if args.num_samples is not None and args.num_samples < 2:
        parser.error("--num-samples must be at least 2")
    if args.seeds is not None:
        try:
            seeds = [int(value.strip()) for value in args.seeds.split(",")]
        except ValueError:
            parser.error("--seeds must contain comma-separated integers")
        if any(not 0 <= seed < 2**32 for seed in seeds):
            parser.error("--seeds must be between 0 and 2**32-1")
    config, keys = parse_config_models(parser, args)
    run_lime(args, config, keys, stability=True)


if __name__ == "__main__":
    main()
