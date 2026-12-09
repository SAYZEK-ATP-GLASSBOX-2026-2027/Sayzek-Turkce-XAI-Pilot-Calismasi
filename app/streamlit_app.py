"""Present cached sentiment explanations and optional offline live SHAP."""

import csv
import html
import json
import math
import os
from pathlib import Path
import sys
from threading import RLock

# Set offline flags before importing any Hugging Face clients.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_LABELS = {"berturk": "BERTurk", "electra": "ELECTRA", "xlmr": "XLM-R"}
MAIN_MODELS = ("berturk", "electra")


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


def render_heatmap(tokens, values, base_value=None) -> str:
    """Escape token text and preserve SHAP, WordPiece, and SentencePiece spacing."""
    if len(tokens) != len(values):
        raise ValueError("Token and attribution counts must match")
    values = [float(value) for value in values]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Attributions must be finite")
    max_abs = max((abs(value) for value in values), default=0) or 1
    wordpiece = any(token.startswith("##") for token in tokens)
    sentencepiece = any(token.startswith("▁") for token in tokens)
    raw_spacing = any(any(character.isspace() for character in token) for token in tokens)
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
        alpha = abs(value) / max_abs
        color = "220,38,38" if value >= 0 else "37,99,235"
        foreground = "color:white;" if alpha >= 0.55 else ""
        pieces.append(
            f'{prefix}<span title="SHAP: {value:+.4f}" '
            f'style="background:rgba({color},{alpha:.4f});{foreground}'
            f'border-radius:3px;padding:2px 0;">{html.escape(token)}</span>'
        )
    return '<div style="white-space:pre-wrap;line-height:2;overflow-wrap:anywhere;">' + "".join(pieces) + "</div>"


def render_tokens(tokens: list[str]) -> str:
    """Display raw tokenizer pieces as wrapping inline boxes."""
    return '<div style="display:flex;flex-wrap:wrap;gap:5px;">' + "".join(
        '<span style="border:1px solid #808080;border-radius:4px;'
        f'padding:3px 7px;overflow-wrap:anywhere;">{html.escape(token)}</span>'
        for token in tokens
    ) + "</div>"


@st.cache_resource(show_spinner=False)
def load_live_resources(model_source: str, device: str | None = None):
    """Keep classifiers and SHAP maskers alive across different input texts."""
    import shap
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, num_labels=2, local_files_only=True,
    )
    classifier = pipeline(
        "text-classification", model=model, tokenizer=tokenizer,
        top_k=None, function_to_apply="softmax", device=device or "cpu",
    )
    explainer = shap.Explainer(classifier, masker=shap.maskers.Text(tokenizer))
    # SHAP maskers and pipelines are shared resources across Streamlit sessions.
    return classifier, explainer, model.config.label2id, RLock()


@st.cache_data(show_spinner=False)
def explain_sentence(
    text: str, model_source: str, max_evals: int = 200,
    target: str | int = "predicted", device: str | None = None,
) -> dict:
    """Apply src.explain's algorithm to resources cached by the app.

    The shared API constructs its own classifier on every call and does not
    accept a preloaded backend. Keep this adapter local to the UI so the shared
    source stays unchanged while model resources can be reused across texts.
    """
    classifier, explainer, label2id, lock = load_live_resources(model_source, device)
    with lock:
        prediction = max(classifier([text])[0], key=lambda score: score["score"])
        pred_label = int(label2id[prediction["label"]])
        target_index = pred_label if target == "predicted" else target
        explanation = explainer([text], max_evals=max_evals)
        tokens = [str(token) for token in explanation.data[0]]
        values = [float(value) for value in explanation.values[0, :, target_index]]
    if len(tokens) != len(values):
        raise ValueError("SHAP returned different token and attribution counts")
    return {
        "model_source": model_source, "text": text,
        "tokens": tokens, "values": values, "pred_label": pred_label,
        "prob": float(prediction["score"]), "target": target, "max_evals": max_evals,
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


def model_source(settings: dict) -> tuple[str, bool]:
    """Prefer fine-tuned outputs, falling back to the cached base model."""
    output = resolve_path(settings["output_dir"])
    return (str(output), False) if output.is_dir() else (settings["hf_name"], True)


def show_explanation(result: dict) -> None:
    """Render the predicted class and contributions towards that prediction."""
    positive = int(result["pred_label"]) == 1
    label = "Pozitif" if positive else "Negatif"
    color = "#166534" if positive else "#991b1b"
    st.markdown(
        f'<span style="background:{color};color:white;border-radius:4px;'
        f'padding:4px 10px;font-weight:600;">{label}</span>',
        unsafe_allow_html=True,
    )
    probability = float(result["prob"])
    st.progress(probability, text=f"Tahmin olasılığı: %{probability * 100:.1f}")
    st.markdown(render_heatmap(result["tokens"], result["values"]), unsafe_allow_html=True)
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


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion."""
    # phat = k / n
    # denom = 1 + z^2 / n
    # center = (phat + z^2 / (2n)) / denom
    # halfwidth = z * sqrt(phat*(1-phat)/n + z^2/(4n^2)) / denom
    # lo, hi = center - halfwidth, center + halfwidth
    phat = k / n
    denom = 1 + z ** 2 / n
    center = (phat + z ** 2 / (2 * n)) / denom
    halfwidth = z * math.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / denom
    return center - halfwidth, center + halfwidth


def show_metrics(config: dict) -> None:
    """Accept both plain metric names and Trainer's evaluation prefixes."""
    n = config["finetune_data"]["samples_per_class"]["validation"] * 2
    st.caption(f"İnce ayar sonuçları — pilot, n={n} doğrulama.")
    st.subheader("İnce ayar metrikleri")
    rows = []
    for key in MAIN_MODELS:
        metrics = read_json(resolve_path(config["models"][key]["output_dir"]) / "all_results.json")
        if metrics is None:
            st.caption(f"{MODEL_LABELS[key]}: metrik yok — ince ayar henüz çalıştırılmadı")
        accuracy = (metrics or {}).get("eval_accuracy", (metrics or {}).get("accuracy"))
        interval = "—"
        if accuracy is not None:
            lo, hi = wilson_interval(round(accuracy * n), n)
            interval = f"[{lo:.3f}, {hi:.3f}]"
        rows.append({
            "Model": MODEL_LABELS[key],
            "Accuracy": accuracy,
            "Acc 95% CI": interval,
            "F1 (macro)": (metrics or {}).get("eval_f1_macro", (metrics or {}).get("f1_macro")),
        })
    st.table(rows)
    st.caption("n=500 doğrulama örneği; iki modelin doğruluğu arasındaki fark istatistiksel olarak anlamlı değildir.")


def main() -> None:
    """Build the comparison page without loading classifiers on initial render."""
    with config_path(sys.argv[1:]).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    st.set_page_config(page_title=config["app"]["title"], layout="wide")
    st.markdown("<style>h1{text-align:center;}</style>", unsafe_allow_html=True)
    st.title(config["app"]["title"])
    with resolve_path(config["synthetic_data"]["path"]).open(encoding="utf-8", newline="") as stream:
        groups = example_groups(list(csv.DictReader(stream)))

    with st.sidebar:
        selection = st.selectbox("Örnek seçici", range(len(groups)), format_func=lambda index: example_label(groups[index]))
        free_text = st.text_area("Veya serbest metin", placeholder="Türkçe bir cümle yazın…").strip()
        max_evals = st.slider("Canlı SHAP · max_evals", min_value=20, max_value=1000, value=200, step=20)
        compute_missing = st.button("Canlı SHAP hesapla", help="Hazır açıklaması olmayan örnekler için hesaplamayı başlatır.")

    examples = [{"text": free_text}] if free_text else (groups[selection] if selection is not None else [])
    if not examples:
        st.info("Örnek bulunamadı. Serbest metin girerek devam edebilirsiniz.")
    st.caption("SHAP: kırmızı tahmini destekler (+), mavi tahmine karşıdır (−). Yoğunluk katkı büyüklüğünü gösterir.")
    columns = st.columns(2)
    for column, key in zip(columns, MAIN_MODELS):
        with column:
            st.subheader(MODEL_LABELS[key])
            for row in examples:
                st.write(f"{row['id']} · {row['text']}" if row.get("id") else row["text"])
                try:
                    result = None
                    if row.get("id"):
                        path = resolve_path(config["explain"]["output_dir"]) / key / f"{row['id']}.json"
                        result = read_json(path)
                        if result is None:
                            if compute_missing:
                                st.info("pre-computed yok, canlı hesaplanıyor")
                            else:
                                st.info("pre-computed yok — başlatmak için 'Canlı SHAP hesapla' düğmesini kullanın.")
                    if result is None and (free_text or compute_missing):
                        source, is_base = model_source(config["models"][key])
                        if is_base:
                            st.warning("İnce ayarlı model yok; önbellekteki taban model kullanılıyor. Sınıflandırıcı başlığı eğitimsiz olabilir.")
                        with st.spinner("Canlı SHAP hesaplanıyor…"):
                            result = explain_sentence(
                                row["text"], source, max_evals=max_evals,
                                target="predicted", device=None,
                            )
                    if result is not None:
                        show_explanation(result)
                except (OSError, ValueError, KeyError, RuntimeError) as error:
                    st.info(f"Açıklama kullanılamıyor. Yerel model dosyalarını ve açıklama JSON'unu kontrol edin. {error}")
    show_tokenizers(config, examples)
    st.divider()
    st.caption("Pilot: 30 sentetik cümle. Sonuçlar istatistiksel olarak ayırt edici değildir; sayı artırımı için ileri çalışma gerekir.")
    show_metrics(config)


if __name__ == "__main__":
    main()
