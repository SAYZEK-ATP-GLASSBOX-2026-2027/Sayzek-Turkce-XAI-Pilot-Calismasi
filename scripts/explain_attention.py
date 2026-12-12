"""Generate eager CLS-last and rollout attention scores using saved SHAP tokens."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explanation_runtime import (
    LocalPredictor, cached_explanation, explanation_parser, parse_config_models,
    read_sources, save_explanation,
)
from src.output_guards import guard_output


def main(argv=None):
    parser = explanation_parser(__doc__)
    parser.add_argument("--variants")
    args = parser.parse_args(argv)
    config, keys = parse_config_models(parser, args)
    variants = (list(dict.fromkeys(v.strip() for v in args.variants.split(",")))
                if args.variants is not None else config["attention"]["variants"])
    if not variants or any(v not in ("cls_last", "rollout") for v in variants):
        parser.error("--variants must contain cls_last and/or rollout")
    if config["attention"]["implementation"] != "eager":
        parser.error("attention.implementation must be eager")
    from src.attention_explain import explain_attention_variants

    smoke = args.smoke or args.limit is not None
    output = PROJECT_ROOT / "outputs" / ("explanations_attn_smoke" if smoke else "explanations_attn")
    for key in keys:
        predictor = None
        source_path = str(PROJECT_ROOT / config["models"][key]["output_dir"])
        for source, sample_id, record in read_sources(config, key, args.source, args.limit):
            pending = []
            for variant in variants:
                path = output / key / variant / f"{sample_id}.json"
                guard_output(path, PROJECT_ROOT)
                expected = {"model_source": source_path, "method": f"attn_{variant}",
                            "source": source, "id": sample_id}
                if not cached_explanation(path, record, expected):
                    pending.append(variant)
            if not pending:
                print(f"[{key}] {sample_id} (cached)", flush=True)
                continue
            if predictor is None:
                predictor = LocalPredictor(Path(source_path), attention=True)
            explanations = explain_attention_variants(record["text"], record["tokens"],
                                                       predictor.model, predictor.tokenizer,
                                                       record["pred_label"], pending)
            for variant, explanation in explanations.items():
                explanation["model_source"] = source_path
                save_explanation(output / key / variant / f"{sample_id}.json", explanation,
                                 record, sample_id, source, smoke_root=output if smoke else None)
            print(f"[{key}] {sample_id} variants={','.join(pending)}", flush=True)
        del predictor


if __name__ == "__main__":
    main()
