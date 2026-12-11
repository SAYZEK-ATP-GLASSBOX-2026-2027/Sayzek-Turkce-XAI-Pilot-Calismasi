"""Extract nonnegative attention scores aligned to saved SHAP tokens."""

import torch

from src.token_alignment import align_scores_to_shap


def normalized_attention(layer: torch.Tensor) -> torch.Tensor:
    """Average heads, mix equally with identity, and normalize each row."""
    attention = layer[0].mean(dim=0)
    if not torch.isfinite(attention).all() or (attention < 0).any():
        raise ValueError("Attention must be finite and nonnegative")
    attention = 0.5 * attention + 0.5 * torch.eye(
        attention.shape[0], device=attention.device, dtype=attention.dtype,
    )
    return attention / attention.sum(dim=-1, keepdim=True)


def explain_attention_variants(text, shap_tokens, model, tokenizer, pred_label,
                               variants=("cls_last", "rollout")) -> dict[str, dict]:
    """Compute requested variants from one eager, deterministic forward pass."""
    if not text.strip() or type(pred_label) is not int or pred_label not in (0, 1):
        raise ValueError("A nonempty text and binary pred_label are required")
    if not variants or any(v not in ("cls_last", "rollout") for v in variants):
        raise ValueError("Unknown attention variant")
    if getattr(model.config, "_attn_implementation", "eager") != "eager":
        raise ValueError("Attention extraction requires eager implementation")
    encoded = tokenizer(text, return_tensors="pt", return_special_tokens_mask=True, truncation=False)
    special_mask = encoded.pop("special_tokens_mask")[0].tolist()
    ids = encoded["input_ids"][0].tolist()
    if len(ids) > model.config.max_position_embeddings:
        raise ValueError("Explanation exceeds model context; refusing truncation")
    cls_positions = [i for i, token_id in enumerate(ids) if token_id == tokenizer.cls_token_id]
    if not cls_positions:
        raise ValueError("Tokenizer must provide a CLS position")
    cls_index = cls_positions[0]
    positions = [i for i, special in enumerate(special_mask) if not special]
    device = next(model.parameters(), torch.empty(0)).device
    inputs = {key: value.to(device) for key, value in encoded.items()}
    model.eval()
    with torch.inference_mode():
        output = model(**inputs, output_attentions=True)
        if not output.attentions or any(layer is None for layer in output.attentions):
            raise ValueError("Model returned no attentions; eager implementation is required")
        rows = {}
        if "cls_last" in variants:
            rows["cls_last"] = output.attentions[-1][0].mean(dim=0)[cls_index]
        if "rollout" in variants:
            rollout = torch.eye(len(ids), device=device, dtype=output.attentions[0].dtype)
            for layer in output.attentions:
                rollout = normalized_attention(layer) @ rollout
            rows["rollout"] = rollout[cls_index]
        probability = float(output.logits.softmax(dim=-1)[0, pred_label].item())
        result = {}
        special_ids = set(tokenizer.all_special_ids)
        special_tokens = set(tokenizer.all_special_tokens)
        for variant, row in rows.items():
            scores = [0.0 if ids[index] in special_ids else float(row[index].item()) for index in positions]
            # Some saved token lists carry explicit CLS/SEP boundaries instead
            # of empty markers. Insert their zeros without shifting content.
            if sum(bool(t.strip()) for t in shap_tokens) != len(scores):
                content_scores = [float(row[i].item()) for i in positions if ids[i] not in special_ids]
                eligible = [t for t in shap_tokens if t.strip() and t.strip() not in special_tokens]
                if len(content_scores) != len(eligible):
                    raise ValueError("SHAP and model subword counts mismatch")
                score_iter = iter(content_scores)
                scores = [0.0 if t.strip() in special_tokens else next(score_iter)
                          for t in shap_tokens if t.strip()]
            values = align_scores_to_shap(shap_tokens, scores)
            values = [0.0 if token.strip() in special_tokens else value
                      for token, value in zip(shap_tokens, values)]
            assert all(value >= 0 for value in values), "Attention scores must be nonnegative"
            result[variant] = {
                "model_source": str(getattr(model.config, "_name_or_path", "")),
                "text": text, "tokens": list(shap_tokens), "values": values,
                "pred_label": pred_label, "pred_label_name": str(model.config.id2label[pred_label]),
                "prob": probability, "target": "predicted", "method": f"attn_{variant}",
            }
    return result


def explain_attention_cls_last(text, shap_tokens, model, tokenizer, pred_label) -> dict:
    """Return the last-layer head-averaged CLS row, excluding special tokens."""
    return explain_attention_variants(text, shap_tokens, model, tokenizer, pred_label, ("cls_last",))["cls_last"]


def explain_attention_rollout(text, shap_tokens, model, tokenizer, pred_label) -> dict:
    """Return the CLS row of A_L @ ... @ A_1 with normalized residual mixing."""
    return explain_attention_variants(text, shap_tokens, model, tokenizer, pred_label, ("rollout",))["rollout"]
