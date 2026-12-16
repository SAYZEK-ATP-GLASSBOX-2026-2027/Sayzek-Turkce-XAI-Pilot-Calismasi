"""Batch faithfulness (Comprehensiveness & Sufficiency) evaluation on 30 reviews."""

import os

# Prevent Windows OpenMP/DLL conflicts before importing torch or native libs.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch  # noqa: E402

import argparse  # noqa: E402
from contextlib import nullcontext  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import random  # noqa: E402
from statistics import mean  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import shap  # noqa: E402
import yaml  # noqa: E402
from lime.lime_base import LimeBase  # noqa: E402
from sklearn.metrics import pairwise_distances  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.external_eval import MODEL_KEYS, load_external_validation, resolve_path  # noqa: E402
from src.lime_explain import perturbations  # noqa: E402
from src.output_guards import guard_output  # noqa: E402

MODEL_LABELS = {"berturk": "BERTurk", "electra": "ELECTRA", "xlmr": "XLM-RoBERTa"}
METHOD_LABELS = {"shap": "SHAP", "lime": "LIME", "attn_cls_last": "Attention (CLS Last)"}
RESULT_FIELDS = [
    "id",
    "model",
    "method",
    "gold",
    "pred_label",
    "correct",
    "prob_orig",
    "prob_removed",
    "prob_kept",
    "comprehensiveness",
    "sufficiency",
    "n_tokens",
    "top_k",
    "word_count",
    "film_name",
]


def select_device(device: str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def sample_balanced_mixed_length(
    binary_rows: list[dict], per_class: int = 15, seed: int = 42,
) -> list[dict]:
    """Select a reproducible, class-balanced sample mixing short, medium, and long reviews."""
    rng = random.Random(seed)
    selected = []
    for label in (0, 1):
        pool = [row for row in binary_rows if row["label"] == label]
        pool.sort(key=lambda row: (len(row["text"].split()), row["id"]))
        n = len(pool)
        if n < per_class:
            raise ValueError(f"Need at least {per_class} rows for class {label}, got {n}")
        # Split into 3 length tertiles (short, medium, long) and draw equally from each.
        third = n // 3
        buckets = [pool[:third], pool[third:2 * third], pool[2 * third:]]
        base_quota, rem = divmod(per_class, 3)
        for idx, bucket in enumerate(buckets):
            quota = base_quota + (1 if idx < rem else 0)
            selected.extend(rng.sample(bucket, quota))
    rng.shuffle(selected)
    return selected


def reconstruct_text_subset(tokens: list[str], keep_indices: set[int]) -> str:
    """Rebuild readable text from a subset of WordPiece, SentencePiece, or SHAP tokens."""
    wordpiece = any(token.startswith("##") for token in tokens)
    sentencepiece = any(token.startswith("▁") for token in tokens)
    raw_spacing = any(any(ch.isspace() for ch in token) for token in tokens)
    parts = []
    for index, token in enumerate(tokens):
        if index not in keep_indices:
            continue
        prefix = ""
        if wordpiece:
            continuation = token.startswith("##")
            piece = token[2:] if continuation else token
            if parts and not continuation and piece and piece[0].isalnum():
                prefix = " "
        elif sentencepiece:
            prefix = " " if parts and token.startswith("▁") else ""
            piece = token.removeprefix("▁")
        else:
            piece = token
            if not raw_spacing and parts and piece and piece[0].isalnum():
                prefix = " "
        if piece:
            parts.append(prefix + piece)
    return "".join(parts).strip()


def build_faithfulness_texts(
    tokens: list[str], values: list[float], top_ratio: float = 0.20,
) -> tuple[str, str, int, int]:
    """Return (text_removed, text_kept, n_eligible, top_k) for top-20% supporting tokens."""
    eligible = [idx for idx, token in enumerate(tokens) if token.strip()]
    if not eligible:
        return "", "", 0, 0
    k = max(1, math.ceil(len(eligible) * top_ratio))
    ranked = sorted(eligible, key=lambda idx: float(values[idx]), reverse=True)
    top_set = set(ranked[:k])
    all_set = set(eligible)
    return (
        reconstruct_text_subset(tokens, all_set - top_set),
        reconstruct_text_subset(tokens, top_set),
        len(eligible),
        k,
    )


def batched_predict_proba(
    texts,
    model,
    tokenizer,
    device: torch.device,
    *,
    max_length: int,
    batch_size: int,
) -> np.ndarray:
    """Score texts in batches with dynamic padding and FP16 on CUDA."""
    text_list = [str(t) for t in texts]
    if not text_list:
        return np.empty((0, 2), dtype=np.float32)
    chunks = []
    for start in range(0, len(text_list), batch_size):
        batch = text_list[start:start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode(), autocast_ctx(device):
            probs = model(**encoded).logits.float().softmax(dim=-1).cpu().numpy()
        chunks.append(probs)
    return np.concatenate(chunks, axis=0)


def explain_shap_one(
    text: str, predict_fn, tokenizer, pred_label: int, *, budget: int,
) -> tuple[list[str], list[float]]:
    explainer = shap.Explainer(predict_fn, masker=shap.maskers.Text(tokenizer))
    explanation = explainer([text], max_evals=budget)
    tokens = [str(tok) for tok in explanation.data[0]]
    values = [float(val) for val in explanation.values[0, :, pred_label]]
    return tokens, values


def explain_lime_one(
    text: str,
    model,
    tokenizer,
    device: torch.device,
    pred_label: int,
    *,
    max_length: int,
    budget: int,
    batch_size: int,
    seed: int = 42,
) -> tuple[list[str], list[float]]:
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_special_tokens_mask=True,
    )
    ids = list(encoded["input_ids"])
    special_mask = list(encoded["special_tokens_mask"])
    content_positions = [i for i, flag in enumerate(special_mask) if not flag]
    raw_tokens = tokenizer.convert_ids_to_tokens(ids)
    tokens = [str(raw_tokens[i]) for i in content_positions]
    mask_id = tokenizer.mask_token_id if tokenizer.mask_token_id is not None else tokenizer.pad_token_id

    data = perturbations(len(content_positions), budget, seed)
    probs_list = []
    for start in range(0, budget, batch_size):
        batch_ids = []
        for row in data[start:start + batch_size]:
            seq = list(ids)
            for feat_idx, keep in enumerate(row):
                if keep == 0:
                    seq[content_positions[feat_idx]] = mask_id
            batch_ids.append(seq)
        input_tensor = torch.tensor(batch_ids, dtype=torch.long, device=device)
        attn_mask = torch.ones_like(input_tensor)
        with torch.inference_mode(), autocast_ctx(device):
            logits = model(input_ids=input_tensor, attention_mask=attn_mask).logits
            probs_list.append(logits.float().softmax(dim=-1).cpu().numpy())
    labels = np.concatenate(probs_list, axis=0)

    values = [0.0] * len(tokens)
    if content_positions:
        distances = pairwise_distances(data, data[:1], metric="cosine").ravel()
        width = np.sqrt(len(content_positions)) * 0.75
        base = LimeBase(
            lambda d: np.exp(-(d ** 2) / width ** 2),
            verbose=False,
            random_state=seed,
        )
        _, weights, _, _ = base.explain_instance_with_data(
            data, labels, distances, pred_label,
            num_features=len(content_positions), feature_selection="none",
        )
        for feat_idx, weight in weights:
            values[int(feat_idx)] = float(weight)
    return tokens, values


def explain_attention_cls_last_one(
    text: str, model, tokenizer, device: torch.device, *, max_length: int,
) -> tuple[list[str], list[float]]:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        return_special_tokens_mask=True,
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    special_mask = encoded.pop("special_tokens_mask")[0].tolist()
    ids = encoded["input_ids"][0].tolist()
    inputs = {k: v.to(device) for k, v in encoded.items()}
    with torch.inference_mode(), autocast_ctx(device):
        output = model(**inputs, output_attentions=True)
        scores_row = output.attentions[-1].float()[0].mean(dim=0)[0]
    raw_tokens = tokenizer.convert_ids_to_tokens(ids)
    tokens, values = [], []
    for idx, (tok, is_special) in enumerate(zip(raw_tokens, special_mask)):
        if is_special:
            continue
        tokens.append(str(tok))
        values.append(float(scores_row[idx].item()))
    total = sum(values)
    if total > 0:
        values = [v / total for v in values]
    return tokens, values


def print_summary_table(rows: list[dict], models: list[str]) -> None:
    print("\n=== 30 Cümlelik Toplu Sadakat (Faithfulness) Özeti ===")
    header = f"{'Model':<14} | {'Yöntem':<22} | {'n':>3} | {'Comp. (↑)':>10} | {'Suff. (↓)':>10}"
    print(header)
    print("-" * len(header))
    for model_key in models:
        for method_key in ("shap", "lime", "attn_cls_last"):
            subset = [r for r in rows if r["model"] == model_key and r["method"] == method_key]
            if not subset:
                continue
            avg_comp = mean(r["comprehensiveness"] for r in subset)
            avg_suff = mean(r["sufficiency"] for r in subset)
            print(
                f"{MODEL_LABELS[model_key]:<14} | {METHOD_LABELS[method_key]:<22} "
                f"| {len(subset):>3} | {avg_comp:>+9.4f}  | {avg_suff:>+9.4f}"
            )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/demo.yaml")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--per-class", type=int, default=15)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/faithfulness_30_results.csv")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    output_path = guard_output(resolve_path(args.output, PROJECT_ROOT), PROJECT_ROOT)
    device = select_device(args.device)
    batch_size = 64 if device.type == "cuda" else 16

    binary_rows, _ = load_external_validation(config, root=PROJECT_ROOT)
    sample = sample_balanced_mixed_length(binary_rows, per_class=args.per_class, seed=args.seed)
    word_counts = [len(r["text"].split()) for r in sample]
    print(
        f"Device: {device} (batch_size={batch_size}) | Sample: n={len(sample)} "
        f"(Neg={sum(r['label'] == 0 for r in sample)}, Pos={sum(r['label'] == 1 for r in sample)}, "
        f"words min/med/max={min(word_counts)}/{sorted(word_counts)[len(word_counts)//2]}/{max(word_counts)}) "
        f"| max_length={args.max_length}, budget={args.budget}",
        flush=True,
    )

    all_results: list[dict] = []
    t_global = time.perf_counter()

    for model_key in models:
        t_model = time.perf_counter()
        model_dir = resolve_path(config["models"][model_key]["output_dir"], PROJECT_ROOT)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True,
        ).to(device)
        model.eval()

        def predict_fn(batch_texts):
            return batched_predict_proba(
                batch_texts, model, tokenizer, device,
                max_length=args.max_length, batch_size=batch_size,
            )

        base_probs_all = predict_fn([row["text"] for row in sample])

        # 1) SHAP and LIME using fast model
        for idx, row in enumerate(sample, start=1):
            probs = base_probs_all[idx - 1]
            pred_label = int(np.argmax(probs))
            p_orig = float(probs[pred_label])
            wc = len(row["text"].split())

            for method_key in ("shap", "lime"):
                if method_key == "shap":
                    tokens, values = explain_shap_one(
                        row["text"], predict_fn, tokenizer, pred_label, budget=args.budget,
                    )
                else:
                    tokens, values = explain_lime_one(
                        row["text"], model, tokenizer, device, pred_label,
                        max_length=args.max_length, budget=args.budget,
                        batch_size=batch_size, seed=args.seed,
                    )
                text_rem, text_kept, n_tok, top_k = build_faithfulness_texts(tokens, values, top_ratio=0.20)
                pert_probs = predict_fn([text_rem, text_kept])
                p_rem = float(pert_probs[0, pred_label])
                p_kept = float(pert_probs[1, pred_label])
                all_results.append({
                    "id": row["id"],
                    "model": model_key,
                    "method": method_key,
                    "gold": row["label"],
                    "pred_label": pred_label,
                    "correct": pred_label == row["label"],
                    "prob_orig": round(p_orig, 6),
                    "prob_removed": round(p_rem, 6),
                    "prob_kept": round(p_kept, 6),
                    "comprehensiveness": round(p_orig - p_rem, 6),
                    "sufficiency": round(p_orig - p_kept, 6),
                    "n_tokens": n_tok,
                    "top_k": top_k,
                    "word_count": wc,
                    "film_name": row["film_name"],
                })
            if idx % 10 == 0 or idx == len(sample):
                print(
                    f"[{MODEL_LABELS[model_key]}] SHAP+LIME {idx}/{len(sample)} "
                    f"({time.perf_counter() - t_model:.1f}s)",
                    flush=True,
                )

        # 2) Attention (CLS Last) using eager attention
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        attn_model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir),
            output_attentions=True,
            attn_implementation="eager",
            local_files_only=True,
        ).to(device)
        attn_model.eval()

        def attn_predict_fn(batch_texts):
            return batched_predict_proba(
                batch_texts, attn_model, tokenizer, device,
                max_length=args.max_length, batch_size=batch_size,
            )

        for idx, row in enumerate(sample, start=1):
            probs = base_probs_all[idx - 1]
            pred_label = int(np.argmax(probs))
            p_orig = float(probs[pred_label])
            wc = len(row["text"].split())
            tokens, values = explain_attention_cls_last_one(
                row["text"], attn_model, tokenizer, device, max_length=args.max_length,
            )
            text_rem, text_kept, n_tok, top_k = build_faithfulness_texts(tokens, values, top_ratio=0.20)
            pert_probs = attn_predict_fn([text_rem, text_kept])
            p_rem = float(pert_probs[0, pred_label])
            p_kept = float(pert_probs[1, pred_label])
            all_results.append({
                "id": row["id"],
                "model": model_key,
                "method": "attn_cls_last",
                "gold": row["label"],
                "pred_label": pred_label,
                "correct": pred_label == row["label"],
                "prob_orig": round(p_orig, 6),
                "prob_removed": round(p_rem, 6),
                "prob_kept": round(p_kept, 6),
                "comprehensiveness": round(p_orig - p_rem, 6),
                "sufficiency": round(p_orig - p_kept, 6),
                "n_tokens": n_tok,
                "top_k": top_k,
                "word_count": wc,
                "film_name": row["film_name"],
            })

        print(
            f"[{MODEL_LABELS[model_key]}] Tamamlandı ({time.perf_counter() - t_model:.1f}s)",
            flush=True,
        )
        del attn_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nKaydedildi: {output_path} ({len(all_results)} satır, toplam {time.perf_counter() - t_global:.1f}s)")
    print_summary_table(all_results, models)


if __name__ == "__main__":
    main()
