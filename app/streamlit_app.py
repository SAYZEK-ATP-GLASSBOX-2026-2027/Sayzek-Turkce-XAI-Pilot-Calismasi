"""Corporate Streamlit dashboard for Turkish sentiment XAI and validation."""

import os

# Avoid Windows OpenMP/DLL load conflicts (WinError 1114 on c10.dll) by
# initializing torch before Streamlit and other native extensions.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch  # noqa: F401,E402

from contextlib import nullcontext  # noqa: E402
import csv  # noqa: E402
import html  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import string  # noqa: E402
import sys  # noqa: E402
from threading import RLock  # noqa: E402
import unicodedata  # noqa: E402

import streamlit as st  # noqa: E402
import yaml  # noqa: E402

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:  # pragma: no cover - graceful fallback before pip install
    px = None
    go = None
    PLOTLY_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_TITLE = "GlassBox — Türkçe Duygu Analizi ve Açıklanabilirlik"
MODEL_LABELS = {"berturk": "BERTurk", "electra": "ELECTRA", "xlmr": "XLM-RoBERTa"}
MAIN_MODELS = ("berturk", "electra")
ALL_MODELS = ("berturk", "electra", "xlmr")
MODEL_COLORS = {"BERTurk": "#2563EB", "ELECTRA": "#059669", "XLM-RoBERTa": "#7C3AED"}
TOKEN_LIMIT_OPTIONS = {"64 token": 64, "512 token": 512}
BUDGET_OPTIONS = {
    "120 (Hızlı)": 120,
    "300 (Dengeli)": 300,
    "500 (Detaylı)": 500,
    "1000 (Yüksek Kararlılık)": 1000,
}
METHOD_OPTIONS = {
    "shap": "SHAP",
    "lime": "LIME",
    "attn_cls_last": "Attention Tabanlı Önem Skoru (CLS Last)",
    "attn_rollout": "Attention Tabanlı Önem Skoru (Rollout)",
}

THEME_CSS = """
<style>
  .block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
  }
  h1 {
    text-align: left;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin-bottom: 0.2rem;
  }
  .hero-subtitle {
    color: #475569;
    font-size: 0.98rem;
    margin-bottom: 1.2rem;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin: 0.5rem 0 1.4rem 0;
  }
  .kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 16px 18px;
    color: #0F172A;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
  }
  .kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #475569;
    font-weight: 700;
    margin-bottom: 6px;
  }
  .kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
  }
  .kpi-sub {
    font-size: 0.83rem;
    color: #475569;
    margin-top: 6px;
  }
  .kpi-accent-sky { border-top: 4px solid #2563EB; }
  .kpi-accent-emerald { border-top: 4px solid #059669; }
  .kpi-accent-amber { border-top: 4px solid #D97706; }
  .kpi-accent-rose { border-top: 4px solid #DC2626; }
  .section-heading {
    font-size: 1.18rem;
    font-weight: 700;
    color: #0F172A;
    margin: 1.2rem 0 0.45rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 2px solid #E2E8F0;
  }
  .chart-note {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #2563EB;
    border-radius: 8px;
    padding: 10px 14px;
    color: #1E293B;
    font-size: 0.92rem;
    line-height: 1.5;
    margin: 0.25rem 0 0.85rem 0;
  }
  .fallback-card {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #2563EB;
    border-radius: 10px;
    padding: 14px 18px;
    color: #0F172A;
    margin: 0.75rem 0;
  }
  .fallback-card code {
    background: #E2E8F0;
    color: #0F172A;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 0.88em;
  }
  .status-pill {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin: 2px 4px 2px 0;
  }
  .pill-ok { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
  .pill-warn { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
  .xai-heatmap {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 12px 14px;
    color: #0F172A;
    white-space: pre-wrap;
    line-height: 2.1;
    overflow-wrap: anywhere;
    font-size: 0.96rem;
    margin: 0.45rem 0;
  }
  .xai-token {
    border-radius: 4px;
    padding: 2px 4px;
    margin: 0 1px;
    cursor: help;
  }
  .dataset-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 14px 16px;
    color: #1E293B;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    height: 100%;
  }
  .dataset-card h4 {
    margin: 0 0 8px 0;
    color: #0F172A;
    font-size: 1.02rem;
  }
  .dataset-card ul {
    margin: 0;
    padding-left: 1.15rem;
    color: #334155;
    font-size: 0.9rem;
    line-height: 1.55;
  }
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 16px;
    font-weight: 600;
  }
</style>
"""


def config_path(arguments: list[str]) -> Path:
    """Extract only the app's config argument, ignoring host runner arguments."""
    for index, argument in enumerate(arguments):
        if argument.startswith("--config="):
            return resolve_path(argument.split("=", 1)[1])
        if argument == "--config" and index + 1 < len(arguments):
            return resolve_path(arguments[index + 1])
    return PROJECT_ROOT / "configs/demo.yaml"


def resolve_path(value: str) -> Path:
    """Resolve repository-relative paths independently of Streamlit's cwd."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path: Path) -> dict | None:
    """Read optional local output without retaining stale files in a cache."""
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def example_groups(rows: list[dict]) -> list[list[dict]]:
    """Keep minimal pairs together, promoting the group containing s016."""
    pairs = {}
    singles = []
    for row in rows:
        pair_id = row.get("pair_id", "").strip()
        if pair_id:
            pairs.setdefault(pair_id, []).append(row)
        else:
            singles.append([row])
    groups = [group for group in pairs.values() if len(group) > 1]
    groups.sort(key=lambda group: not any(row["id"] == "s016" for row in group))
    return groups + [group for group in pairs.values() if len(group) == 1] + singles


def example_label(group: list[dict]) -> str:
    """Expose both sentence identifiers and the linguistic phenomenon."""
    identifiers = " ↔ ".join(row["id"] for row in group)
    tags = ", ".join(dict.fromkeys(row.get("tag", "") for row in group))
    return f"{identifiers} · [{tags}]"


def is_punctuation_token(token: str) -> bool:
    """Return True when a subword token consists solely of punctuation."""
    cleaned = token.strip()
    if cleaned.startswith("##"):
        cleaned = cleaned[2:]
    elif cleaned.startswith("▁"):
        cleaned = cleaned[1:]
    cleaned = cleaned.strip()
    if not cleaned:
        return False
    return all(
        ch in string.punctuation or unicodedata.category(ch).startswith("P")
        for ch in cleaned
    )


def filter_punctuation_attributions(
    tokens: list[str], values: list[float],
) -> tuple[list[str], list[float]]:
    """Exclude punctuation tokens and re-normalize remaining scores to sum to 1."""
    if len(tokens) != len(values):
        raise ValueError("Token and attribution counts must match")
    kept_tokens = []
    kept_values = []
    for token, value in zip(tokens, values):
        if is_punctuation_token(token):
            continue
        kept_tokens.append(token)
        kept_values.append(float(value))
    if not kept_tokens:
        return list(tokens), [float(v) for v in values]
    total = sum(abs(v) for v in kept_values)
    if total > 0:
        kept_values = [v / total for v in kept_values]
    return kept_tokens, kept_values


FAITHFULNESS_HELP = (
    "Kapsamlılık Farkı yüksekse yöntem doğru kelimeleri yakalamıştır; "
    "Yeterlilik Farkı 0'a yakınsa sadece bu kelimeler kararı açıklamaya yeterlidir."
)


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
) -> tuple[str, str, int]:
    """Build comprehensiveness (top-k removed) and sufficiency (top-k only) texts."""
    if len(tokens) != len(values):
        raise ValueError("Token and attribution counts must match")
    eligible = [idx for idx, token in enumerate(tokens) if token.strip()]
    if not eligible:
        return "", "", 0
    k = max(1, math.ceil(len(eligible) * top_ratio))
    ranked = sorted(eligible, key=lambda idx: float(values[idx]), reverse=True)
    top_set = set(ranked[:k])
    all_set = set(eligible)
    text_removed = reconstruct_text_subset(tokens, all_set - top_set)
    text_kept = reconstruct_text_subset(tokens, top_set)
    return text_removed, text_kept, k


def resolve_device(device: str | None = None) -> torch.device:
    """Select CUDA when available, then MPS, otherwise CPU."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def inference_batch_size(device: torch.device) -> int:
    """Use larger batches on CUDA and conservative batches on CPU."""
    return 64 if device.type == "cuda" else 16


def autocast_context(device: torch.device):
    """Enable FP16 mixed precision on CUDA and no-op on other devices."""
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


@st.cache_data(show_spinner=False)
def compute_live_faithfulness(
    model_source: str,
    tokens: tuple[str, ...],
    values: tuple[float, ...],
    pred_label: int,
    orig_prob: float,
    max_length: int = 512,
    device: str | None = None,
) -> dict:
    """Measure Comprehensiveness and Sufficiency in two dynamically padded forward passes."""
    text_removed, text_kept, k = build_faithfulness_texts(list(tokens), list(values), top_ratio=0.20)
    if k == 0:
        return {"comprehensiveness": 0.0, "sufficiency": 0.0, "k": 0}
    model, tokenizer, torch_device, lock = load_live_resources(model_source, device)
    with lock:
        encoded = tokenizer(
            [text_removed, text_kept],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: val.to(torch_device) for key, val in encoded.items()}
        with torch.inference_mode(), autocast_context(torch_device):
            probs = model(**encoded).logits.float().softmax(dim=-1).cpu().numpy()
    p_removed = float(probs[0, pred_label])
    p_kept = float(probs[1, pred_label])
    return {
        "comprehensiveness": float(orig_prob) - p_removed,
        "sufficiency": float(orig_prob) - p_kept,
        "k": k,
    }


def render_heatmap(tokens, values, base_value=None, *, method: str = "shap") -> str:
    """Escape token text and render a green/red XAI heatmap with score tooltips."""
    if len(tokens) != len(values):
        raise ValueError("Token and attribution counts must match")
    values = [float(value) for value in values]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Attributions must be finite")
    max_abs = max((abs(value) for value in values), default=0) or 1
    wordpiece = any(token.startswith("##") for token in tokens)
    sentencepiece = any(token.startswith("▁") for token in tokens)
    raw_spacing = any(any(character.isspace() for character in token) for token in tokens)
    label = METHOD_OPTIONS.get(method, method.upper())
    pieces = []
    for token, value in zip(tokens, values):
        prefix = ""
        if wordpiece:
            continuation = token.startswith("##")
            token = token[2:] if continuation else token
            if pieces and not continuation and token and token[0].isalnum():
                prefix = " "
        elif sentencepiece:
            prefix = " " if pieces and token.startswith("▁") else ""
            token = token.removeprefix("▁")
        elif not raw_spacing and pieces and token and token[0].isalnum():
            prefix = " "
        if not token:
            continue
        intensity = abs(value) / max_abs
        alpha = 0.08 + 0.77 * intensity if intensity > 0 else 0.0
        # Emerald for positive support, rose-red for negative opposition.
        color = "16,185,129" if value >= 0 else "239,68,68"
        foreground = "color:#ffffff;font-weight:600;" if alpha >= 0.52 else "color:#0F172A;"
        border = f"border:1px solid rgba({color},{min(alpha + 0.2, 0.95):.3f});" if alpha > 0.12 else ""
        pieces.append(
            f'{prefix}<span class="xai-token" title="{html.escape(label)}: {value:+.3f}" '
            f'style="background:rgba({color},{alpha:.4f});{foreground}{border}">'
            f"{html.escape(token)}</span>"
        )
    return '<div class="xai-heatmap">' + "".join(pieces) + "</div>"


def render_tokens(tokens: list[str]) -> str:
    """Display raw tokenizer pieces as wrapping inline boxes."""
    return '<div style="display:flex;flex-wrap:wrap;gap:5px;">' + "".join(
        '<span style="border:1px solid #CBD5E1;background:#F8FAFC;color:#0F172A;'
        'border-radius:5px;padding:3px 8px;font-size:0.85rem;overflow-wrap:anywhere;">'
        f"{html.escape(token)}</span>"
        for token in tokens
    ) + "</div>"


@st.cache_resource(show_spinner=False)
def load_live_resources(model_source: str, device: str | None = None):
    """Keep one offline classifier and tokenizer resident in memory per model."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch_device = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, num_labels=2, local_files_only=True,
    ).to(torch_device)
    model.eval()
    return model, tokenizer, torch_device, RLock()


def batched_predict_proba(
    texts,
    model,
    tokenizer,
    torch_device: torch.device,
    *,
    max_length: int,
    batch_size: int,
):
    """Score a batch of texts using dynamic padding and CUDA FP16 when available."""
    import numpy as np

    text_list = [str(item) for item in texts]
    if not text_list:
        return np.empty((0, 2), dtype=np.float32)
    outputs = []
    for start in range(0, len(text_list), batch_size):
        chunk = text_list[start:start + batch_size]
        encoded = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: val.to(torch_device) for key, val in encoded.items()}
        with torch.inference_mode(), autocast_context(torch_device):
            probs = model(**encoded).logits.float().softmax(dim=-1).cpu().numpy()
        outputs.append(probs)
    return np.concatenate(outputs, axis=0)


@st.cache_data(show_spinner=False)
def explain_sentence(
    text: str, model_source: str, max_evals: int = 120,
    target: str | int = "predicted", device: str | None = None,
    max_length: int = 512,
) -> dict:
    """Run batched, dynamically padded offline SHAP on cached model resources."""
    import numpy as np
    import shap

    model, tokenizer, torch_device, lock = load_live_resources(model_source, device)
    batch_size = inference_batch_size(torch_device)

    def predict_fn(batch_texts):
        return batched_predict_proba(
            batch_texts, model, tokenizer, torch_device,
            max_length=max_length, batch_size=batch_size,
        )

    with lock:
        base_probs = predict_fn([text])[0]
        pred_label = int(np.argmax(base_probs))
        prob = float(base_probs[pred_label])
        target_index = pred_label if target == "predicted" else target
        explainer = shap.Explainer(predict_fn, masker=shap.maskers.Text(tokenizer))
        explanation = explainer([text], max_evals=max_evals)
        tokens = [str(token) for token in explanation.data[0]]
        values = [float(value) for value in explanation.values[0, :, target_index]]
    if len(tokens) != len(values):
        raise ValueError("SHAP returned different token and attribution counts")
    return {
        "model_source": model_source, "text": text,
        "tokens": tokens, "values": values, "pred_label": pred_label,
        "prob": prob, "target": target,
        "max_evals": max_evals, "max_length": max_length,
    }


@st.cache_resource(show_spinner=False)
def load_attention_resources(model_source: str, device: str | None = None):
    """Load an eager-attention classifier locally for live attention scoring."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch_device = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=2,
        output_attentions=True,
        attn_implementation="eager",
        local_files_only=True,
    ).to(torch_device)
    model.eval()
    return model, tokenizer, torch_device, RLock()


@st.cache_data(show_spinner=False)
def explain_sentence_attention(
    text: str, model_source: str, variant: str = "cls_last",
    max_length: int = 512, device: str | None = None,
) -> dict:
    """Compute live offline Attention Tabanlı Önem Skoru with dynamic length."""
    from src.attention_explain import normalized_attention

    model, tokenizer, torch_device, lock = load_attention_resources(model_source, device)
    with lock:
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
        inputs = {k: v.to(torch_device) for k, v in encoded.items()}
        with torch.inference_mode(), autocast_context(torch_device):
            output = model(**inputs, output_attentions=True)
            probs = output.logits.float().softmax(dim=-1)[0]
            pred_label = int(torch.argmax(probs).item())
            prob = float(probs[pred_label].item())
            cls_index = 0
            if variant == "rollout":
                rollout = torch.eye(len(ids), device=torch_device, dtype=torch.float32)
                for layer in output.attentions:
                    rollout = normalized_attention(layer.float()) @ rollout
                scores_row = rollout[cls_index]
            else:
                scores_row = output.attentions[-1].float()[0].mean(dim=0)[cls_index]
        raw_tokens = tokenizer.convert_ids_to_tokens(ids)
        tokens = []
        values = []
        for idx, (tok, is_special) in enumerate(zip(raw_tokens, special_mask)):
            if is_special:
                continue
            tokens.append(str(tok))
            values.append(float(scores_row[idx].item()))
    total = sum(values)
    if total > 0:
        values = [v / total for v in values]
    return {
        "model_source": model_source, "text": text,
        "tokens": tokens, "values": values, "pred_label": pred_label,
        "prob": prob, "target": "predicted", "method": f"attn_{variant}",
        "max_length": max_length,
    }


@st.cache_data(show_spinner=False)
def explain_sentence_lime(
    text: str, model_source: str, num_samples: int = 120,
    max_length: int = 512, device: str | None = None, random_state: int = 42,
) -> dict:
    """Compute batched, dynamically padded offline LIME attributions."""
    import numpy as np
    from lime.lime_base import LimeBase
    from sklearn.metrics import pairwise_distances
    from src.lime_explain import perturbations

    model, tokenizer, torch_device, lock = load_live_resources(model_source, device)
    batch_size = inference_batch_size(torch_device)
    with lock:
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

        data = perturbations(len(content_positions), num_samples, random_state)
        probs_list = []
        for start in range(0, num_samples, batch_size):
            batch_ids = []
            for row in data[start:start + batch_size]:
                seq = list(ids)
                for feat_idx, keep in enumerate(row):
                    if keep == 0:
                        seq[content_positions[feat_idx]] = mask_id
                batch_ids.append(seq)
            input_tensor = torch.tensor(batch_ids, dtype=torch.long, device=torch_device)
            attn_mask = torch.ones_like(input_tensor)
            with torch.inference_mode(), autocast_context(torch_device):
                logits = model(input_ids=input_tensor, attention_mask=attn_mask).logits
                probs_list.append(logits.float().softmax(dim=-1).cpu().numpy())
        labels = np.concatenate(probs_list, axis=0)
        pred_label = int(np.argmax(labels[0]))
        prob = float(labels[0, pred_label])

        values = [0.0] * len(tokens)
        if content_positions:
            distances = pairwise_distances(data, data[:1], metric="cosine").ravel()
            width = np.sqrt(len(content_positions)) * 0.75
            base = LimeBase(
                lambda d: np.exp(-(d ** 2) / width ** 2),
                verbose=False,
                random_state=random_state,
            )
            _, weights, _, _ = base.explain_instance_with_data(
                data, labels, distances, pred_label,
                num_features=len(content_positions), feature_selection="none",
            )
            for feat_idx, weight in weights:
                values[int(feat_idx)] = float(weight)

    return {
        "model_source": model_source, "text": text,
        "tokens": tokens, "values": values, "pred_label": pred_label,
        "prob": prob, "target": "predicted", "method": "lime",
        "num_samples": num_samples, "max_length": max_length,
    }


@st.cache_data(show_spinner=False)
def token_pieces(name: str, text: str) -> list[str]:
    """Use the shared offline tokenizer API and cache each text's pieces."""
    from src.tokenizers_compare import tokenize_sentence

    return tokenize_sentence(name, text)


@st.cache_data(show_spinner=False)
def same_vocabulary(first: str, second: str) -> bool:
    """Compare locally available vocabularies if there is no saved report."""
    from src.tokenizers_compare import vocab_equal

    return vocab_equal(first, second)


@st.cache_data(show_spinner=False)
def load_external_csv_stats(csv_path_str: str) -> list[dict] | None:
    """Read external movie CSV metadata for fast, model-free dataset charts."""
    path = Path(csv_path_str)
    if not path.is_file():
        return None
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            text = (row.get("text") or "").strip()
            rows.append({
                "label": (row.get("label") or "").strip(),
                "word_count": len(text.split()),
                "film_name": (row.get("film_name") or "").strip(),
            })
    return rows


@st.cache_data(show_spinner=False)
def load_predictions_csv(csv_path_str: str) -> list[dict] | None:
    """Read per-row external validation predictions for interactive diagnostics."""
    path = Path(csv_path_str)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def model_source(settings: dict) -> tuple[str, bool]:
    """Prefer fine-tuned outputs, falling back to the cached base model."""
    output = resolve_path(settings["output_dir"])
    return (str(output), False) if output.is_dir() else (settings["hf_name"], True)


def cached_explanation_path(config: dict, method: str, model_key: str, sample_id: str) -> Path:
    """Resolve pre-computed explanation JSON path for SHAP, LIME, or Attention."""
    if method == "shap":
        return resolve_path(config["explain"]["output_dir"]) / model_key / f"{sample_id}.json"
    if method == "lime":
        return PROJECT_ROOT / "outputs/explanations_lime" / model_key / f"{sample_id}.json"
    variant = method.removeprefix("attn_")
    return PROJECT_ROOT / "outputs/explanations_attn" / model_key / variant / f"{sample_id}.json"


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion."""
    phat = k / n
    denom = 1 + z ** 2 / n
    center = (phat + z ** 2 / (2 * n)) / denom
    halfwidth = z * math.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / denom
    return center - halfwidth, center + halfwidth


def rows_to_columns(rows: list[dict]) -> dict[str, list]:
    """Convert a list of uniform row dicts into column lists for Plotly Express."""
    if not rows:
        return {}
    return {key: [row[key] for row in rows] for key in rows[0]}


def style_plotly_figure(fig, title: str = "", height: int = 380):
    """Apply clean white Plotly styling with dark typography and bottom legend."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=15, color="#0F172A"), x=0, xanchor="left") if title else None,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#0F172A", size=13),
        margin=dict(l=48, r=24, t=54 if title else 28, b=88),
        height=height,
        legend=dict(
            orientation="h",
            y=-0.22,
            x=0.5,
            xanchor="center",
            yanchor="top",
            bgcolor="rgba(255,255,255,0)",
            font=dict(color="#0F172A", size=12),
            title_text="",
        ),
    )
    fig.update_xaxes(
        tickfont=dict(color="#0F172A", size=12),
        title_font=dict(color="#0F172A", size=13),
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
    )
    fig.update_yaxes(
        tickfont=dict(color="#0F172A", size=12),
        title_font=dict(color="#0F172A", size=13),
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
    )
    return fig


def chart_note(text: str) -> None:
    """Render a plain-language explanation box directly above a chart."""
    st.markdown(f'<div class="chart-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def fmt_dec(value: float | None, decimals: int = 3) -> str:
    return f"{float(value):.{decimals}f}" if value not in (None, "") else "—"


def fallback_card(title: str, detail: str, command: str | None = None) -> None:
    """Render a clean, non-crashing guidance card when local artifacts are missing."""
    cmd_html = f"<div style='margin-top:8px;'>Çalıştırılacak komut: <code>{html.escape(command)}</code></div>" if command else ""
    st.markdown(
        f'<div class="fallback-card">'
        f"<strong>{html.escape(title)}</strong><br/>"
        f"<span style='color:#334155;font-size:0.9rem;'>{html.escape(detail)}</span>"
        f"{cmd_html}</div>",
        unsafe_allow_html=True,
    )


def collect_in_domain_metrics(config: dict) -> dict[str, dict | None]:
    """Read saved fine-tuning validation metrics for all configured models."""
    return {
        key: read_json(resolve_path(config["models"][key]["output_dir"]) / "all_results.json")
        for key in ALL_MODELS
        if key in config.get("models", {})
    }


def load_external_summary(config: dict) -> dict | None:
    """Read combined external validation summary JSON if available."""
    ext_cfg = config.get("external_validation")
    if not ext_cfg:
        return None
    return read_json(resolve_path(ext_cfg["output_dir"]) / "summary.json")


def fmt_pct(value: float | None, decimals: int = 1) -> str:
    return f"%{value * 100:.{decimals}f}" if value is not None else "—"


def render_kpi_strip(
    config: dict,
    in_domain: dict[str, dict | None],
    ext_summary: dict | None,
    movie_rows: list[dict] | None,
) -> None:
    """Display top-level executive KPI cards comparing In-Domain and External runs."""
    n_val = config["finetune_data"]["samples_per_class"]["validation"] * 2
    in_accs = []
    in_f1s = []
    for key in ALL_MODELS:
        m = in_domain.get(key) or {}
        acc = m.get("eval_accuracy", m.get("accuracy"))
        f1 = m.get("eval_f1_macro", m.get("f1_macro"))
        if acc is not None:
            in_accs.append((MODEL_LABELS[key], float(acc)))
        if f1 is not None:
            in_f1s.append((MODEL_LABELS[key], float(f1)))

    if in_accs:
        best_name, best_acc = max(in_accs, key=lambda item: item[1])
        kpi1_val = fmt_pct(best_acc)
        kpi1_sub = " · ".join(f"{name}: {fmt_pct(val)}" for name, val in in_accs) + f" (n={n_val})"
    else:
        kpi1_val = "Bekleniyor"
        kpi1_sub = f"n={n_val} doğrulama · make train gerekli"

    ext_models = (ext_summary or {}).get("models", {})
    ext_accs_512 = []
    trunc_64_vals = []
    trunc_512_vals = []
    notr_hi90_items = []
    n_notr = (ext_summary or {}).get("n_neutral", 300)
    for key in ALL_MODELS:
        by_ml = (ext_models.get(key) or {}).get("by_max_length", {})
        if "512" in by_ml:
            b512 = by_ml["512"].get("binary", {})
            if b512.get("accuracy") is not None:
                ext_accs_512.append((MODEL_LABELS[key], float(b512["accuracy"]), float(b512.get("f1_macro", 0.0))))
            if by_ml["512"].get("overall_truncated_ratio") is not None:
                trunc_512_vals.append(float(by_ml["512"]["overall_truncated_ratio"]))
            nd = by_ml["512"].get("neutral_diagnostics", {})
            if nd.get("high_confidence_ge_0_90_ratio") is not None:
                notr_hi90_items.append((MODEL_LABELS[key], float(nd["high_confidence_ge_0_90_ratio"])))
        if "64" in by_ml and by_ml["64"].get("overall_truncated_ratio") is not None:
            trunc_64_vals.append(float(by_ml["64"]["overall_truncated_ratio"]))

    if ext_accs_512:
        best_ext = max(ext_accs_512, key=lambda item: item[1])
        kpi2_val = f"{fmt_pct(best_ext[1])} / {best_ext[2]:.3f}"
        kpi2_sub = " · ".join(f"{n}: {fmt_pct(a)}" for n, a, _ in ext_accs_512) + " (n=600, @512)"
    else:
        kpi2_val = "Bekleniyor"
        kpi2_sub = "Beyazperde n=600 binary · make eval-external"

    if trunc_64_vals or trunc_512_vals:
        t64 = sum(trunc_64_vals) / len(trunc_64_vals) if trunc_64_vals else None
        t512 = sum(trunc_512_vals) / len(trunc_512_vals) if trunc_512_vals else None
        kpi3_val = f"{fmt_pct(t64)} → {fmt_pct(t512)}"
        kpi3_sub = "Kırpılan satır oranı: 64 token → 512 token"
    elif movie_rows:
        over_50 = sum(1 for row in movie_rows if row["word_count"] > 50) / len(movie_rows)
        kpi3_val = f"~{fmt_pct(over_50)}"
        kpi3_sub = "50+ kelimelik yorum oranı (kesin token için make eval-external)"
    else:
        kpi3_val = "—"
        kpi3_sub = "64 vs 512 token kırpılma oranı"

    if notr_hi90_items:
        avg_hi90 = sum(val for _, val in notr_hi90_items) / len(notr_hi90_items)
        kpi4_val = fmt_pct(avg_hi90)
        kpi4_sub = (
            " · ".join(f"{name}: {fmt_pct(val)}" for name, val in notr_hi90_items)
            + f" (n={n_notr}, @512)"
        )
    else:
        kpi4_val = "Bekleniyor"
        kpi4_sub = "300 Nötr yorumda aşırı özgüven (≥%90)"

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card kpi-accent-sky">
            <div class="kpi-label">In-Domain Doğrulama (Acc)</div>
            <div class="kpi-value">{html.escape(kpi1_val)}</div>
            <div class="kpi-sub">{html.escape(kpi1_sub)}</div>
          </div>
          <div class="kpi-card kpi-accent-emerald">
            <div class="kpi-label">External Validation (Acc / F1)</div>
            <div class="kpi-value">{html.escape(kpi2_val)}</div>
            <div class="kpi-sub">{html.escape(kpi2_sub)}</div>
          </div>
          <div class="kpi-card kpi-accent-amber">
            <div class="kpi-label">Kırpılma Oranı (64 vs 512)</div>
            <div class="kpi-value">{html.escape(kpi3_val)}</div>
            <div class="kpi-sub">{html.escape(kpi3_sub)}</div>
          </div>
          <div class="kpi-card kpi-accent-rose">
            <div class="kpi-label">Nötr Aşırı Özgüven (≥%90)</div>
            <div class="kpi-value">{html.escape(kpi4_val)}</div>
            <div class="kpi-sub">{html.escape(kpi4_sub)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_explanation(
    result: dict, *, method: str = "shap", exclude_punctuation: bool = False,
) -> None:
    """Render the predicted class and green/red token contributions."""
    positive = int(result["pred_label"]) == 1
    label = "Pozitif" if positive else "Negatif"
    color = "#059669" if positive else "#dc2626"
    method_title = METHOD_OPTIONS.get(method, method.upper())
    tokens = result["tokens"]
    values = result["values"]
    filtered_note = ""
    if method.startswith("attn_") and exclude_punctuation:
        tokens, values = filter_punctuation_attributions(tokens, values)
        filtered_note = " · Noktalama hariç (normalize)"
    st.markdown(
        f'<span style="background:{color};color:white;border-radius:6px;'
        f'padding:4px 11px;font-weight:600;font-size:0.88rem;">{label}</span>'
        f'<span style="margin-left:8px;color:#94a3b8;font-size:0.82rem;">'
        f"Yöntem: {html.escape(method_title + filtered_note)}</span>",
        unsafe_allow_html=True,
    )
    probability = float(result["prob"])
    st.progress(probability, text=f"Tahmin olasılığı: %{probability * 100:.1f}")
    st.markdown(render_heatmap(tokens, values, method=method), unsafe_allow_html=True)
    faith = result.get("faithfulness")
    if faith is not None:
        comp = float(faith["comprehensiveness"])
        suff = float(faith["sufficiency"])
        comp_str = f"{'+' if comp >= 0 else '-'}%{abs(comp) * 100:.1f}"
        suff_str = f"{'-' if suff < 0 else ''}%{abs(suff) * 100:.1f}"
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.metric("Kapsamlılık Farkı (Comp. ↑)", comp_str, help=FAITHFULNESS_HELP)
        with f_col2:
            st.metric("Yeterlilik Farkı (Suff. ↓)", suff_str, help=FAITHFULNESS_HELP)
    base = result.get("base_value")
    st.caption(f"base: {float(base):.3f}" if base is not None else "base: —")


def show_tokenizers(config: dict, examples: list[dict]) -> None:
    """Compare all three tokenizers for both members of the selected pair."""
    with st.expander("Tokenizer görünümü"):
        try:
            report = read_json(PROJECT_ROOT / "outputs/tokenizer_report.json")
            equal = (report or {}).get("berturk_vs_electra", {}).get("vocab_equal")
            if equal is None:
                equal = same_vocabulary(*(config["models"][key]["hf_name"] for key in MAIN_MODELS))
            if equal:
                st.success("BERTurk ≡ ELECTRA sözlük")
            else:
                st.warning("BERTurk ve ELECTRA sözlükleri farklı")
        except (OSError, ValueError) as error:
            st.info(f"Sözlük karşılaştırması kullanılamıyor; yerel tokenizer önbelleğini kontrol edin. {error}")
        for row in examples:
            st.write(f"{row['id']} · {row['text']}" if row.get("id") else row["text"])
            for column, key in zip(st.columns(3), MODEL_LABELS):
                with column:
                    st.markdown(f"**{MODEL_LABELS[key]}**")
                    try:
                        tokens = token_pieces(config["models"][key]["hf_name"], row["text"])
                        st.markdown(render_tokens(tokens), unsafe_allow_html=True)
                    except (OSError, ValueError) as error:
                        st.info(f"Tokenizer önbellekte yok veya okunamadı. {error}")


def show_metrics(config: dict) -> None:
    """Display In-Domain fine-tuning metrics for all configured models."""
    n = config["finetune_data"]["samples_per_class"]["validation"] * 2
    st.markdown('<div class="section-heading">Kendi Alanı (E-Ticaret) Doğrulama Metrikleri</div>', unsafe_allow_html=True)
    st.caption(f"İnce ayar sonuçları — pilot, n={n} doğrulama.")
    rows = []
    for key in ALL_MODELS:
        if key not in config.get("models", {}):
            continue
        metrics = read_json(resolve_path(config["models"][key]["output_dir"]) / "all_results.json")
        if metrics is None:
            st.caption(f"{MODEL_LABELS[key]}: metrik yok — ince ayar henüz çalıştırılmadı")
        accuracy = (metrics or {}).get("eval_accuracy", (metrics or {}).get("accuracy"))
        f1_val = (metrics or {}).get("eval_f1_macro", (metrics or {}).get("f1_macro"))
        interval = "—"
        if accuracy is not None:
            lo, hi = wilson_interval(round(float(accuracy) * n), n)
            interval = f"[{lo:.3f}, {hi:.3f}]"
        rows.append({
            "Model": MODEL_LABELS[key],
            "Accuracy": fmt_dec(accuracy, 3),
            "Acc 95% CI": interval,
            "F1 (macro)": fmt_dec(f1_val, 3),
        })
    st.table(rows)
    st.caption("n=500 doğrulama örneği; BERTurk ve ELECTRA arasındaki fark istatistiksel olarak anlamlı değildir.")


def render_tab_data_overview(
    config: dict,
    movie_rows: list[dict] | None,
    ext_summary: dict | None,
) -> None:
    """Tab 1: Clear dataset comparison and 64-token truncation bar chart."""
    n_train = config["finetune_data"]["samples_per_class"]["train"] * 2
    n_val = config["finetune_data"]["samples_per_class"]["validation"] * 2
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="dataset-card">
              <h4>Eğitim &amp; Doğrulama — E-Ticaret (Winvoker)</h4>
              <ul>
                <li><strong>Kaynak:</strong> <code>{html.escape(config["finetune_data"]["hf_dataset"])}</code></li>
                <li><strong>Bölünme:</strong> {n_train:,} eğitim + <strong>{n_val} doğrulama</strong> (250 Negatif / 250 Pozitif)</li>
                <li><strong>Etiket Politikası:</strong> İkili sınıflandırma (<code>Notr</code> eğitimde dışlandı)</li>
                <li><strong>Eğitim Token Limiti:</strong> <code>max_length = {config["training"]["max_length"]}</code></li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        ext_count = len(movie_rows) if movie_rows else 900
        st.markdown(
            f"""
            <div class="dataset-card">
              <h4>Dış Test — Beyazperde Film Yorumları</h4>
              <ul>
                <li><strong>Dosya:</strong> <code>{html.escape(config.get("external_validation", {}).get("path", "data/raw/movie_test_balanced_900.csv"))}</code></li>
                <li><strong>Yapı:</strong> Toplam <strong>{ext_count} benzersiz yorum</strong> (300 Negatif, 300 Pozitif, 300 Nötr)</li>
                <li><strong>Değerlendirme:</strong> 600 ikili yorum (ana skor) + 300 Nötr (aşırı özgüven testi)</li>
                <li><strong>Bağlam Kıyaslaması:</strong> <code>64 token</code> vs <code>512 token</code></li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not PLOTLY_AVAILABLE:
        fallback_card(
            "Plotly paketi bulunamadı",
            "İnteraktif grafikleri görüntülemek için requirements.txt içindeki plotly paketini kurun.",
            "pip install -r requirements.txt",
        )
        return

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown('<div class="section-heading">Eğitim ve Dış Test Veri Setleri</div>', unsafe_allow_html=True)
        chart_note(
            "Modeller 4.500 e-ticaret yorumuyla eğitilip 500 yorumla doğrulandı. "
            "Gerçek dünya testi için hiç görmedikleri 900 Beyazperde film yorumu "
            "(300 Negatif, 300 Pozitif, 300 Nötr) kullanıldı."
        )
        dist_rows = [
            {"Veri Seti": "E-Ticaret Doğrulama (n=500)", "Sınıf": "Negatif", "Adet": n_val // 2},
            {"Veri Seti": "E-Ticaret Doğrulama (n=500)", "Sınıf": "Pozitif", "Adet": n_val // 2},
            {"Veri Seti": "E-Ticaret Doğrulama (n=500)", "Sınıf": "Nötr", "Adet": 0},
        ]
        if movie_rows:
            label_tr = {"Negative": "Negatif", "Positive": "Pozitif", "Notr": "Nötr"}
            for raw_lbl, tr_lbl in label_tr.items():
                dist_rows.append({
                    "Veri Seti": "Beyazperde Film Testi (n=900)",
                    "Sınıf": tr_lbl,
                    "Adet": sum(1 for r in movie_rows if r["label"] == raw_lbl),
                })
        fig_dist = px.bar(
            rows_to_columns(dist_rows),
            x="Sınıf",
            y="Adet",
            color="Veri Seti",
            barmode="group",
            text="Adet",
            color_discrete_map={
                "E-Ticaret Doğrulama (n=500)": "#2563EB",
                "Beyazperde Film Testi (n=900)": "#059669",
            },
        )
        fig_dist.update_traces(textposition="outside", cliponaxis=False)
        fig_dist.update_yaxes(range=[0, 360], title="Yorum Adedi")
        fig_dist.update_xaxes(title="")
        st.plotly_chart(
            style_plotly_figure(fig_dist, "Eğitim ve Dış Test Veri Setleri"),
            use_container_width=True,
        )

    with col_right:
        st.markdown(
            '<div class="section-heading">64 Token Sınırında Yarım Kalan Yorum Oranı (%)</div>',
            unsafe_allow_html=True,
        )
        chart_note(
            "Eğitimde cümleler 64 token'dan kesildiği için uzun film yorumlarının yaklaşık üçte biri "
            "yarım kalıyor. XLM-RoBERTa Türkçe kelimeleri daha çok parçaladığı için en fazla "
            "kırpılmayı (%34.8) yaşıyor."
        )
        if ext_summary and ext_summary.get("models"):
            trunc_rows = []
            for key in ALL_MODELS:
                by_ml = (ext_summary["models"].get(key) or {}).get("by_max_length", {})
                if "64" not in by_ml:
                    continue
                ratio = by_ml["64"].get("overall_truncated_ratio")
                if ratio is None:
                    ratio = by_ml["64"]["binary"]["truncated_ratio"]
                pct = float(ratio) * 100.0
                trunc_rows.append({
                    "Model": MODEL_LABELS[key],
                    "Kırpılma (%)": round(pct, 1),
                    "Etiket": f"%{pct:.1f}",
                })
            if trunc_rows:
                max_pct = max(r["Kırpılma (%)"] for r in trunc_rows)
                fig_trunc = px.bar(
                    rows_to_columns(trunc_rows),
                    x="Model",
                    y="Kırpılma (%)",
                    color="Model",
                    text="Etiket",
                    color_discrete_map=MODEL_COLORS,
                )
                fig_trunc.update_traces(textposition="outside", cliponaxis=False)
                fig_trunc.update_yaxes(range=[0, max(45.0, max_pct * 1.25)], title="Kırpılan Yorum (%)")
                fig_trunc.update_xaxes(title="")
                st.plotly_chart(
                    style_plotly_figure(fig_trunc, "64 Token Sınırında Yarım Kalan Yorum Oranı (%)"),
                    use_container_width=True,
                )
        else:
            fallback_card(
                "Token kırpılma raporu henüz oluşturulmadı",
                "64 ve 512 token sınırlarında kesin kırpılma oranlarını hesaplamak için External Validation script'ini çalıştırın.",
                "make eval-external",
            )


def render_tab_live_xai(
    config: dict,
    examples: list[dict],
    free_text: str,
    max_evals: int,
    max_length: int,
    compute_missing: bool,
    selected_method: str,
    exclude_punctuation: bool,
) -> None:
    """Tab 2: Clean side-by-side BERTurk, ELECTRA, and XLM-RoBERTa XAI comparison."""
    active_models = [key for key in ALL_MODELS if key in config.get("models", {})]
    if selected_method.startswith("attn_"):
        st.markdown(
            '<div class="section-heading">Attention Tabanlı Önem Skoru</div>',
            unsafe_allow_html=True,
        )

    # Check whether any pre-computed JSON or session-cached live result exists.
    live_cache = st.session_state.setdefault("live_xai_cache", {})
    faith_cache = st.session_state.setdefault("live_faith_cache", {})
    has_any_cached = False
    if examples:
        for key in active_models:
            for row in examples:
                cache_key = (key, row["text"], selected_method, max_length, max_evals)
                if cache_key in live_cache:
                    has_any_cached = True
                    break
                if not free_text and row.get("id") and cached_explanation_path(config, selected_method, key, row["id"]).is_file():
                    has_any_cached = True
                    break

    if not free_text and not compute_missing and not has_any_cached:
        st.info(
            "Sol menüye bir cümle yazıp 'Canlı XAI hesapla' butonuna tıklayarak "
            "3 modelin kararını yan yana görebilirsiniz."
        )
        columns = st.columns(len(active_models))
        for column, key in zip(columns, active_models):
            with column:
                st.subheader(MODEL_LABELS[key])
                st.caption("Henüz hesaplama yapılmadı.")
    else:
        st.caption(
            f"Token Isı Haritası: yeşil tahmini destekler (+), kırmızı tahmine karşıdır (−). "
            f"Aktif parametreler: {max_length} token · SHAP/LIME bütçesi: {max_evals}."
        )
        columns = st.columns(len(active_models))
        for column, key in zip(columns, active_models):
            with column:
                st.subheader(MODEL_LABELS[key])
                for row in examples:
                    st.write(f"{row['id']} · {row['text']}" if row.get("id") else row["text"])
                    try:
                        active_method = selected_method
                        cache_key = (key, row["text"], active_method, max_length, max_evals)
                        result = live_cache.get(cache_key)
                        from_live = result is not None
                        if result is None and row.get("id") and not free_text:
                            path = cached_explanation_path(config, active_method, key, row["id"])
                            result = read_json(path)
                        if result is None and (free_text or compute_missing):
                            source, is_base = model_source(config["models"][key])
                            if is_base:
                                st.warning(
                                    "İnce ayarlı model yok; önbellekteki taban model kullanılıyor. "
                                    "Sınıflandırıcı başlığı eğitimsiz olabilir."
                                )
                            with st.spinner(f"Canlı {METHOD_OPTIONS[active_method]} hesaplanıyor…"):
                                if active_method == "shap":
                                    result = explain_sentence(
                                        row["text"], source, max_evals=max_evals,
                                        target="predicted", device=None, max_length=max_length,
                                    )
                                elif active_method == "lime":
                                    result = explain_sentence_lime(
                                        row["text"], source, num_samples=max_evals,
                                        max_length=max_length, device=None,
                                    )
                                else:
                                    variant = active_method.removeprefix("attn_")
                                    result = explain_sentence_attention(
                                        row["text"], source, variant=variant,
                                        max_length=max_length, device=None,
                                    )
                            if result is not None:
                                live_cache[cache_key] = result
                                from_live = True
                        if result is not None:
                            display_result = dict(result)
                            if from_live:
                                source, _ = model_source(config["models"][key])
                                faith_key = (*cache_key, bool(exclude_punctuation and active_method.startswith("attn_")))
                                faith = faith_cache.get(faith_key)
                                if faith is None:
                                    f_tokens, f_values = result["tokens"], result["values"]
                                    if active_method.startswith("attn_") and exclude_punctuation:
                                        f_tokens, f_values = filter_punctuation_attributions(f_tokens, f_values)
                                    faith = compute_live_faithfulness(
                                        source,
                                        tuple(f_tokens),
                                        tuple(float(v) for v in f_values),
                                        int(result["pred_label"]),
                                        float(result["prob"]),
                                        max_length=max_length,
                                        device=None,
                                    )
                                    faith_cache[faith_key] = faith
                                display_result["faithfulness"] = faith
                            show_explanation(
                                display_result,
                                method=active_method,
                                exclude_punctuation=exclude_punctuation,
                            )
                    except (OSError, ValueError, KeyError, RuntimeError) as error:
                        st.info(f"Açıklama kullanılamıyor. Yerel model dosyalarını kontrol edin. {error}")

    show_tokenizers(config, examples)
    st.divider()
    st.caption("Pilot: 30 sentetik cümle. Sonuçlar istatistiksel olarak ayırt edici değildir; sayı artırımı için ileri çalışma gerekir.")


def render_confusion_matrix_figure(cm_data: dict, title: str):
    """Build a crisp light-theme Plotly confusion matrix with Turkish labels."""
    matrix = cm_data["matrix"]
    total = sum(sum(row) for row in matrix) or 1
    annotations = [[f"<b>{val}</b><br>(%{val / total * 100:.1f})" for val in row] for row in matrix]
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Tahmin Negatif", "Tahmin Pozitif"],
            y=["Gerçek Negatif", "Gerçek Pozitif"],
            text=annotations,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#0F172A"),
            colorscale=[[0.0, "#F8FAFC"], [0.5, "#BAE6FD"], [1.0, "#38BDF8"]],
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig = style_plotly_figure(fig, title, height=330)
    fig.update_layout(margin=dict(l=110, r=20, t=54, b=48))
    return fig


def render_tab_metrics_and_faithfulness(
    config: dict,
    in_domain: dict[str, dict | None],
    ext_summary: dict | None,
) -> None:
    """Tab 3: Plain-language External Validation, Confusion Matrices, and Notr Overconfidence."""
    show_metrics(config)

    st.markdown(
        '<div class="section-heading">Kendi Alanı vs. Film Yorumları: Doğruluk (Accuracy) Değişimi</div>',
        unsafe_allow_html=True,
    )
    if not ext_summary or not ext_summary.get("models"):
        fallback_card(
            "External Validation sonuçları henüz bulunamadı",
            "outputs/external_validation/summary.json dosyası mevcut değil. Değerlendirmeyi çalıştırmak için:",
            "make eval-external",
        )
        return

    chart_note(
        "Modeller hiç görmedikleri film yorumlarına geçince doğruluk %90 bandından %84–86'ya düşüyor. "
        "Yorumun tamamı (512 token) verildiğinde BERTurk ve XLM-RoBERTa yükselirken ELECTRA hafifçe düşüyor."
    )

    comparison_rows = []
    chart_rows = []
    for key in ALL_MODELS:
        in_m = in_domain.get(key) or {}
        in_acc = in_m.get("eval_accuracy", in_m.get("accuracy"))
        if in_acc is not None:
            chart_rows.append({
                "Model": MODEL_LABELS[key],
                "Senaryo": "E-Ticaret (Kendi Alanı)",
                "Doğruluk": float(in_acc),
                "Etiket": f"%{float(in_acc) * 100:.1f}",
            })
        by_ml = (ext_summary["models"].get(key) or {}).get("by_max_length", {})
        for ml in ("64", "512"):
            if ml not in by_ml:
                continue
            b = by_ml[ml]["binary"]
            ci = b.get("accuracy_ci95", [0.0, 0.0])
            delta_acc = (float(b["accuracy"]) - float(in_acc)) if in_acc is not None else None
            comparison_rows.append({
                "Model": MODEL_LABELS[key],
                "Bağlam": f"{ml} Token",
                "Doğruluk": fmt_dec(b["accuracy"], 3),
                "%95 Güven Aralığı": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                "F1 (macro)": fmt_dec(b["f1_macro"], 3),
                "Alan Farkı (Δ)": f"{delta_acc:+.3f}" if delta_acc is not None else "—",
                "Kırpılan": fmt_pct(b["truncated_ratio"], 1),
            })
            chart_rows.append({
                "Model": MODEL_LABELS[key],
                "Senaryo": f"Film Yorumları ({ml} Token)",
                "Doğruluk": float(b["accuracy"]),
                "Etiket": f"%{float(b['accuracy']) * 100:.1f}",
            })

    if PLOTLY_AVAILABLE and chart_rows:
        fig_perf = px.bar(
            rows_to_columns(chart_rows),
            x="Senaryo",
            y="Doğruluk",
            color="Model",
            barmode="group",
            text="Etiket",
            color_discrete_map=MODEL_COLORS,
        )
        fig_perf.update_traces(textposition="outside", cliponaxis=False)
        fig_perf.update_yaxes(range=[0, 1.12], tickformat=".0%", title="Doğruluk (Accuracy)")
        fig_perf.update_xaxes(title="")
        st.plotly_chart(
            style_plotly_figure(fig_perf, "Kendi Alanı vs. Film Yorumları: Doğruluk (Accuracy) Değişimi"),
            use_container_width=True,
        )

    st.dataframe(comparison_rows, use_container_width=True, hide_index=True)

    available_lengths = [str(v) for v in ext_summary.get("max_lengths", [64, 512])]
    selected_ml = st.radio(
        "Hata Dağılımı ve Nötr Analizi için token limiti",
        options=available_lengths,
        index=len(available_lengths) - 1,
        horizontal=True,
    )

    present_ext_models = [key for key in ALL_MODELS if key in ext_summary.get("models", {})]
    if PLOTLY_AVAILABLE and present_ext_models:
        st.markdown(
            '<div class="section-heading">Hata Dağılımı: Modeller Hangi Yorumlarda Yanılıyor?</div>',
            unsafe_allow_html=True,
        )
        chart_note(
            "Tüm modeller negatif film yorumlarını ~%95 başarıyla yakalıyor; ancak pozitif yorumların "
            "yaklaşık %25'ini yanlışlıkla negatif olarak etiketliyor."
        )
        cm_cols = st.columns(len(present_ext_models))
        for col, key in zip(cm_cols, present_ext_models):
            entry = ((ext_summary["models"].get(key) or {}).get("by_max_length", {})).get(selected_ml)
            with col:
                if entry and entry.get("binary", {}).get("confusion_matrix"):
                    fig_cm = render_confusion_matrix_figure(
                        entry["binary"]["confusion_matrix"],
                        f"{MODEL_LABELS[key]} ({selected_ml} Token)",
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)
                else:
                    fallback_card(f"{MODEL_LABELS[key]} matrisi yok", "Bu model için sonuç bulunamadı.")

    st.markdown(
        '<div class="section-heading">Kararsız (Nötr) Yorumlarda Aşırı Özgüven Analizi (n=300)</div>',
        unsafe_allow_html=True,
    )
    chart_note(
        "Modeller sadece Pozitif/Negatif öğrendiği için, 300 kararsız (Nötr) yorumda 'emin değilim' "
        "demek yerine çoğunlukla %90'ın üzerinde bir güvenle keskin karar veriyor. En dengeli "
        "(en az aşırı güvenen) model XLM-RoBERTa oldu."
    )

    neutral_bar_rows = []
    neutral_table = []
    for key in ALL_MODELS:
        entry = ((ext_summary["models"].get(key) or {}).get("by_max_length", {})).get(selected_ml)
        if not entry:
            continue
        nd = entry.get("neutral_diagnostics", {})
        if nd.get("n_examples", 0) > 0:
            hi90_pct = float(nd["high_confidence_ge_0_90_ratio"]) * 100.0
            neutral_bar_rows.append({
                "Model": MODEL_LABELS[key],
                "Oran (%)": round(hi90_pct, 1),
                "Etiket": f"%{hi90_pct:.1f}",
            })
            neutral_table.append({
                "Model": MODEL_LABELS[key],
                "≥%90 Keskin Karar": f"%{hi90_pct:.1f}",
                "Ortalama Güven": fmt_dec(nd["confidence_mean"], 3),
                "Belirsizlik (Entropi)": fmt_dec(nd["entropy_bits_mean"], 3),
                "Negatif / Pozitif": f"{fmt_pct(nd['predicted_ratios']['Negative'], 1)} / {fmt_pct(nd['predicted_ratios']['Positive'], 1)}",
            })

    n_left, n_right = st.columns([1.25, 1.0])
    with n_left:
        if PLOTLY_AVAILABLE and neutral_bar_rows:
            fig_notr = px.bar(
                rows_to_columns(neutral_bar_rows),
                x="Model",
                y="Oran (%)",
                color="Model",
                text="Etiket",
                color_discrete_map=MODEL_COLORS,
            )
            fig_notr.update_traces(textposition="outside", cliponaxis=False)
            fig_notr.update_yaxes(range=[0, 105], title="≥%90 Güvenle Karar Oranı (%)")
            fig_notr.update_xaxes(title="")
            st.plotly_chart(
                style_plotly_figure(fig_notr, "%90+ Güvenle Keskin Karar Verme Oranı (%)", height=360),
                use_container_width=True,
            )
    with n_right:
        if neutral_table:
            st.markdown("**Özet İstatistikler (300 Nötr Yorum)**")
            st.dataframe(neutral_table, use_container_width=True, hide_index=True)

    faithfulness = read_json(PROJECT_ROOT / "outputs/faithfulness_v2.json")
    if faithfulness:
        st.markdown('<div class="section-heading">XAI Sadakat Özeti (Faithfulness v2)</div>', unsafe_allow_html=True)
        st.caption("outputs/faithfulness_v2.json dosyası tespit edildi ve rapora dahil edilebilir.")


def build_export_artifacts(
    config: dict,
    in_domain: dict[str, dict | None],
    ext_summary: dict | None,
) -> tuple[str, str, str, list[dict]]:
    """Assemble JSON, CSV, and Markdown executive reports from local metrics."""
    n_val = config["finetune_data"]["samples_per_class"]["validation"] * 2
    flat_rows = []
    for key in ALL_MODELS:
        in_m = in_domain.get(key) or {}
        in_acc = in_m.get("eval_accuracy", in_m.get("accuracy"))
        in_f1 = in_m.get("eval_f1_macro", in_m.get("f1_macro"))
        flat_rows.append({
            "model": MODEL_LABELS[key],
            "dataset": "Winvoker In-Domain",
            "max_length": config["training"]["max_length"],
            "n_binary": n_val,
            "accuracy": in_acc,
            "f1_macro": in_f1,
            "truncated_ratio": "",
            "neutral_ge_0_90_ratio": "",
            "neutral_entropy_bits": "",
        })
        by_ml = ((ext_summary or {}).get("models", {}).get(key) or {}).get("by_max_length", {})
        for ml, entry in by_ml.items():
            b = entry.get("binary", {})
            nd = entry.get("neutral_diagnostics", {})
            flat_rows.append({
                "model": MODEL_LABELS[key],
                "dataset": "Beyazperde External",
                "max_length": int(ml),
                "n_binary": b.get("n_examples"),
                "accuracy": b.get("accuracy"),
                "f1_macro": b.get("f1_macro"),
                "truncated_ratio": b.get("truncated_ratio"),
                "neutral_ge_0_90_ratio": nd.get("high_confidence_ge_0_90_ratio"),
                "neutral_entropy_bits": nd.get("entropy_bits_mean"),
            })

    payload = {
        "project": APP_TITLE,
        "in_domain": in_domain,
        "external_validation": ext_summary,
        "comparison_table": flat_rows,
    }
    json_text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    buf = io.StringIO()
    fields = list(flat_rows[0].keys()) if flat_rows else ["model"]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(flat_rows)
    csv_text = buf.getvalue()

    md_lines = [
        f"# {APP_TITLE} — Değerlendirme Raporu",
        "",
        "| Model | Veri Seti | max_length | n | Accuracy | F1 (macro) | Kırpılma | Nötr ≥%90 Güven | Nötr Entropi (bit) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    preview_rows = []
    for row in flat_rows:
        acc_s = fmt_dec(row["accuracy"], 3)
        f1_s = fmt_dec(row["f1_macro"], 3)
        tr_s = fmt_pct(float(row["truncated_ratio"]), 1) if row["truncated_ratio"] not in (None, "") else "—"
        hi_s = fmt_pct(float(row["neutral_ge_0_90_ratio"]), 1) if row["neutral_ge_0_90_ratio"] not in (None, "") else "—"
        en_s = fmt_dec(row["neutral_entropy_bits"], 3)
        md_lines.append(
            f"| {row['model']} | {row['dataset']} | {row['max_length']} | {row['n_binary']} "
            f"| {acc_s} | {f1_s} | {tr_s} | {hi_s} | {en_s} |"
        )
        preview_rows.append({
            "Model": row["model"],
            "Veri Seti": row["dataset"],
            "Token": row["max_length"],
            "n": row["n_binary"],
            "Doğruluk": acc_s,
            "F1 (macro)": f1_s,
            "Kırpılma": tr_s,
            "Nötr ≥%90": hi_s,
            "Entropi": en_s,
        })
    md_text = "\n".join(md_lines) + "\n"
    return json_text, csv_text, md_text, preview_rows


def render_tab_export(
    config: dict,
    in_domain: dict[str, dict | None],
    ext_summary: dict | None,
) -> None:
    """Tab 4: One-click JSON, CSV, and Markdown report downloads."""
    st.markdown('<div class="section-heading">Rapor Dışa Aktarma</div>', unsafe_allow_html=True)
    json_text, csv_text, md_text, flat_rows = build_export_artifacts(config, in_domain, ext_summary)
    if all(v is None for v in in_domain.values()) and ext_summary is None:
        fallback_card(
            "Henüz üretilmiş metrik dosyası yok",
            "Şablon rapor yine de indirilebilir; gerçek sonuçlar için eğitim ve external validation adımlarını çalıştırın.",
            "make train && make eval-external",
        )

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "JSON Raporu İndir",
            data=json_text.encode("utf-8"),
            file_name="konu31_degerlendirme_raporu.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "CSV Karşılaştırma İndir",
            data=csv_text.encode("utf-8"),
            file_name="konu31_metrik_karsilastirma.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "Markdown Özet İndir",
            data=md_text.encode("utf-8"),
            file_name="konu31_yonetici_ozeti.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown('<div class="section-heading">Önizleme</div>', unsafe_allow_html=True)
    st.dataframe(flat_rows, use_container_width=True, hide_index=True)
    st.code(md_text, language="markdown")


def main() -> None:
    """Build the four-tab dashboard without loading classifiers on initial render."""
    with config_path(sys.argv[1:]).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    st.title(APP_TITLE)
    st.markdown(
        '<div class="hero-subtitle">Türkçe Duygu Analizi Modelleri (BERTurk · ELECTRA · XLM-RoBERTa) · '
        "In-Domain &amp; External Validation · Token Düzeyinde Açıklanabilirlik (XAI)</div>",
        unsafe_allow_html=True,
    )

    with resolve_path(config["synthetic_data"]["path"]).open(encoding="utf-8", newline="") as stream:
        groups = example_groups(list(csv.DictReader(stream)))

    in_domain = collect_in_domain_metrics(config)
    ext_summary = load_external_summary(config)
    ext_csv_path = config.get("external_validation", {}).get("path", "data/raw/movie_test_balanced_900.csv")
    movie_rows = load_external_csv_stats(str(resolve_path(ext_csv_path)))

    with st.sidebar:
        st.markdown("### 🎛️ XAI Kontrol Paneli")
        selection = st.selectbox(
            "Örnek seçici",
            range(len(groups)),
            format_func=lambda index: example_label(groups[index]),
        )
        free_text = st.text_area("Veya serbest metin", placeholder="Türkçe bir cümle yazın…").strip()
        token_limit_label = st.radio(
            "Token Sınırı",
            options=list(TOKEN_LIMIT_OPTIONS.keys()),
            index=1,
            horizontal=True,
        )
        live_max_length = TOKEN_LIMIT_OPTIONS[token_limit_label]
        budget_label = st.selectbox(
            "SHAP / LIME Bütçesi",
            options=list(BUDGET_OPTIONS.keys()),
            index=0,
        )
        preset_budget = BUDGET_OPTIONS[budget_label]
        max_evals = st.slider(
            "Canlı SHAP / LIME · bütçe ince ayarı",
            min_value=20,
            max_value=1000,
            value=preset_budget,
            step=20,
            key=f"budget_slider_{preset_budget}",
        )
        compute_missing = st.button(
            "Canlı XAI hesapla",
            help="Hazır açıklaması olmayan örnekler için seçili yöntemle canlı hesaplamayı başlatır.",
            use_container_width=True,
        )
        selected_method = st.radio(
            "Açıklama yöntemi",
            options=list(METHOD_OPTIONS.keys()),
            format_func=lambda key: METHOD_OPTIONS[key],
            index=0,
        )
        exclude_punctuation = st.checkbox(
            "Noktalama İşaretlerini Dışla (Keşifsel)",
            value=False,
            help="Attention Tabanlı Önem Skoru görselleştirmesinde noktalama token'larını çıkarır ve kalan skorları toplamı 1 olacak şekilde yeniden normalize eder.",
        )
        st.divider()
        st.markdown("### 📦 Yerel Çıktı Durumu")
        active_device = resolve_device()
        device_label = (
            "GPU: CUDA" if active_device.type == "cuda"
            else ("GPU: MPS" if active_device.type == "mps" else "CPU")
        )
        statuses = [
            (device_label, active_device.type != "cpu"),
            ("BERTurk", resolve_path(config["models"]["berturk"]["output_dir"]).is_dir()),
            ("ELECTRA", resolve_path(config["models"]["electra"]["output_dir"]).is_dir()),
            ("XLM-RoBERTa", "xlmr" in config.get("models", {}) and resolve_path(config["models"]["xlmr"]["output_dir"]).is_dir()),
            ("External Eval", ext_summary is not None),
            ("Beyazperde CSV", movie_rows is not None),
        ]
        pills = "".join(
            f'<span class="status-pill {"pill-ok" if ok else "pill-warn"}">'
            f'{"✓" if ok else "•"} {html.escape(label)}</span>'
            for label, ok in statuses
        )
        st.markdown(pills, unsafe_allow_html=True)

    render_kpi_strip(config, in_domain, ext_summary, movie_rows)

    examples = [{"text": free_text}] if free_text else (groups[selection] if selection is not None else [])
    tab_data, tab_xai, tab_metrics, tab_export = st.tabs([
        "📊 Veri & Test Özeti",
        "🔬 Canlı Tek Cümle XAI",
        "🌐 Alan Dışı Değerlendirme (External Validation)",
        "📥 Rapor Dışa Aktarma",
    ])
    with tab_data:
        render_tab_data_overview(config, movie_rows, ext_summary)
    with tab_xai:
        render_tab_live_xai(
            config, examples, free_text, max_evals, live_max_length,
            compute_missing, selected_method, exclude_punctuation,
        )
    with tab_metrics:
        render_tab_metrics_and_faithfulness(config, in_domain, ext_summary)
    with tab_export:
        render_tab_export(config, in_domain, ext_summary)


if __name__ == "__main__":
    main()
