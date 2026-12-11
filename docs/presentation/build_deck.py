"""Build the 11 Dec 2026 demo deck from live outputs; never hard-code numbers.

Reads outputs/*.json plus the synthetic ground truth, asserts every headline
number is within +/-0.001 of the reviewer-provided expectations, and emits
docs/presentation/SAYZEK_Konu31_Demo_Sunumu.pptx. Run from the repo root:
    .venv/bin/python docs/presentation/build_deck.py
"""

import csv
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "docs/presentation"
SCREENS_DIR = OUTPUT_DIR / "screens"
DECK_PATH = OUTPUT_DIR / "SAYZEK_Konu31_Demo_Sunumu.pptx"
PDF_PATH = DECK_PATH.with_suffix(".pdf")

DARK = RGBColor.from_string("101C2E")
LIGHT = RGBColor.from_string("F6F5F1")
TEAL = RGBColor.from_string("19697A")
AMBER = RGBColor.from_string("E09F3E")
MUTED = RGBColor.from_string("4A5563")
WHITE = RGBColor.from_string("FFFFFF")

SLIDE_WIDTH = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)

FONT_HEAD = "Calibri"


# ---------- helpers -----------------------------------------------------------

def wilson_ci(accuracy: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Mirror app/streamlit_app.py:wilson_interval so the deck matches the UI."""
    k = round(accuracy * n)
    phat = k / n
    denom = 1 + z ** 2 / n
    center = (phat + z ** 2 / (2 * n)) / denom
    halfwidth = z * math.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / denom
    return center - halfwidth, center + halfwidth


def must_be_close(label: str, actual: float, expected: float, tol: float = 0.001) -> str | None:
    if abs(actual - expected) <= tol:
        return None
    return f"{label}: actual={actual:.6f} expected={expected:.4f} (diff={abs(actual-expected):.4f})"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metrics() -> dict:
    """Read every number the slides need from outputs/ and synthetic ground truth."""
    bk = read_json(ROOT / "outputs/berturk/all_results.json")
    el = read_json(ROOT / "outputs/electra/all_results.json")
    agreement = read_json(ROOT / "outputs/explanation_agreement.json")["summary"]["all"]
    stability = read_json(ROOT / "outputs/stability.json")
    faith = read_json(ROOT / "outputs/faithfulness.json")["summary"]["validation"]

    # Synthetic correctness from explanations/<model>/<id>.json vs synthetic CSV.
    gold = {}
    with (ROOT / "data/synthetic/sentiment_tr.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            gold[row["id"]] = int(row["label"])
    synthetic_correct = {}
    for model in ("berturk", "electra"):
        correct = total = 0
        for sid in sorted(gold):
            exp_path = ROOT / f"outputs/explanations/{model}/{sid}.json"
            if not exp_path.is_file():
                raise FileNotFoundError(exp_path)
            pred = read_json(exp_path)["pred_label"]
            total += 1
            if pred == gold[sid]:
                correct += 1
        synthetic_correct[model] = (correct, total)

    # Validation prediction agreement from the T006 index.
    with (ROOT / "outputs/explanations_val/index.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    agree = sum(1 for row in rows if row["pred_berturk"] == row["pred_electra"])

    n_val = 500  # Config: samples_per_class.validation (250) * 2 classes.
    return {
        "n_val": n_val,
        "berturk": {
            "accuracy": bk["eval_accuracy"],
            "f1": bk["eval_f1_macro"],
            "wilson": wilson_ci(bk["eval_accuracy"], n_val),
            "synthetic": synthetic_correct["berturk"],
        },
        "electra": {
            "accuracy": el["eval_accuracy"],
            "f1": el["eval_f1_macro"],
            "wilson": wilson_ci(el["eval_accuracy"], n_val),
            "synthetic": synthetic_correct["electra"],
        },
        "agreement": {
            "n": 100,
            "pred_agree": agree,
            "spearman": agreement["spearman_abs_mean"],
            "jaccard": agreement["jaccard_top3_mean"],
            "top1": agreement["top1_same_rate"],
        },
        "stability": {
            "bk_300_1000": stability["comparisons"]["berturk_300_vs_1000"]["spearman_abs_mean"],
            "el_300_1000": stability["comparisons"]["electra_300_vs_1000"]["spearman_abs_mean"],
            "bk_el_1000": stability["comparisons"]["berturk_vs_electra_1000"]["spearman_abs_mean"],
            "bk_el_300": stability["reference_from_t006_300_vs_300"]["spearman_abs_mean"],
            "n": 20,
        },
        "faithfulness": {
            model: {
                k: {
                    "delta": faith[model][k]["signed"]["delta_mean"],
                    "lo": faith[model][k]["signed"]["delta_ci95"][0],
                    "hi": faith[model][k]["signed"]["delta_ci95"][1],
                }
                for k in ("k=1", "k=2", "k=3")
            }
            for model in ("berturk", "electra")
        },
    }


def assert_expected(metrics: dict) -> None:
    """Halt if any live number deviates from the reviewer's expected values."""
    checks: list[str | None] = []
    checks.append(must_be_close("bk_acc", metrics["berturk"]["accuracy"], 0.892))
    checks.append(must_be_close("bk_f1", metrics["berturk"]["f1"], 0.892))
    checks.append(must_be_close("bk_wilson_lo", metrics["berturk"]["wilson"][0], 0.862))
    checks.append(must_be_close("bk_wilson_hi", metrics["berturk"]["wilson"][1], 0.916))
    checks.append(must_be_close("el_acc", metrics["electra"]["accuracy"], 0.908))
    checks.append(must_be_close("el_f1", metrics["electra"]["f1"], 0.908))
    checks.append(must_be_close("el_wilson_lo", metrics["electra"]["wilson"][0], 0.880))
    checks.append(must_be_close("el_wilson_hi", metrics["electra"]["wilson"][1], 0.930))
    if metrics["berturk"]["synthetic"] != (28, 30):
        checks.append(f"synthetic berturk: {metrics['berturk']['synthetic']} != (28,30)")
    if metrics["electra"]["synthetic"] != (27, 30):
        checks.append(f"synthetic electra: {metrics['electra']['synthetic']} != (27,30)")
    if (metrics["agreement"]["pred_agree"], metrics["agreement"]["n"]) != (97, 100):
        checks.append(f"pred_agree: {metrics['agreement']['pred_agree']}/{metrics['agreement']['n']} != 97/100")
    checks.append(must_be_close("agree_spearman", metrics["agreement"]["spearman"], 0.488))
    checks.append(must_be_close("agree_jaccard", metrics["agreement"]["jaccard"], 0.397))
    checks.append(must_be_close("agree_top1", metrics["agreement"]["top1"], 0.54))
    checks.append(must_be_close("stab_bk_300_1000", metrics["stability"]["bk_300_1000"], 0.846))
    checks.append(must_be_close("stab_el_300_1000", metrics["stability"]["el_300_1000"], 0.813))
    checks.append(must_be_close("stab_bk_el_1000", metrics["stability"]["bk_el_1000"], 0.460))
    checks.append(must_be_close("stab_bk_el_300", metrics["stability"]["bk_el_300"], 0.449))
    faith_expected = {
        "berturk": {"k=1": (0.034, 0.011, 0.061), "k=2": (0.093, 0.058, 0.127), "k=3": (0.106, 0.067, 0.146)},
        "electra": {"k=1": (0.066, 0.029, 0.105), "k=2": (0.112, 0.068, 0.157), "k=3": (0.101, 0.062, 0.141)},
    }
    for model, ks in faith_expected.items():
        for k, (em, elo, ehi) in ks.items():
            obs = metrics["faithfulness"][model][k]
            checks.append(must_be_close(f"{model}_{k}_delta", obs["delta"], em))
            checks.append(must_be_close(f"{model}_{k}_lo", obs["lo"], elo))
            checks.append(must_be_close(f"{model}_{k}_hi", obs["hi"], ehi))
    fails = [item for item in checks if item]
    if fails:
        print("ASSERTION FAILURES:")
        for item in fails:
            print(" -", item)
        sys.exit(2)


# ---------- layout primitives -------------------------------------------------

def add_background(slide, color: RGBColor) -> None:
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_WIDTH, SLIDE_HEIGHT)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    # Send the background rectangle behind everything else.
    spTree = shape._element.getparent()
    spTree.remove(shape._element)
    spTree.insert(2, shape._element)


def add_title(slide, text: str, color: RGBColor = DARK, top: float = 0.45, size: int = 40) -> None:
    box = slide.shapes.add_textbox(Inches(0.6), Inches(top), Inches(12.1), Inches(1.1))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = text
    run.font.name = FONT_HEAD
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.color.rgb = color


def add_accent_bar(slide, color: RGBColor = TEAL) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(0.4), Inches(0.18), Inches(1.0))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()


def add_footer(slide, text: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.1), Inches(0.35))
    tf = box.text_frame
    tf.margin_left = tf.margin_right = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = text
    run.font.name = FONT_HEAD
    run.font.size = Pt(14)
    run.font.color.rgb = MUTED


def add_body_text(
    slide, lines: list[str], left: float, top: float, width: float, height: float,
    size: int = 24, color: RGBColor = DARK, bold_first: bool = False,
) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top = tf.margin_bottom = Inches(0.1)
    for index, line in enumerate(lines):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = line
        run.font.name = FONT_HEAD
        run.font.size = Pt(size)
        run.font.color.rgb = color
        if bold_first and index == 0:
            run.font.bold = True


def add_speaker_notes(slide, text: str) -> None:
    notes_tf = slide.notes_slide.notes_text_frame
    notes_tf.text = text


# ---------- slide builders ---------------------------------------------------

def slide_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, DARK)
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.4), Inches(0.18), Inches(1.6))
    accent.fill.solid(); accent.fill.fore_color.rgb = AMBER; accent.line.fill.background()

    title = slide.shapes.add_textbox(Inches(0.95), Inches(1.4), Inches(11.4), Inches(2.0))
    tf = title.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = "Türkçe Metinlerde Dil Modeli\nKararlarının Açıklanabilirliği"
    r.font.name = FONT_HEAD; r.font.size = Pt(44); r.font.bold = True; r.font.color.rgb = LIGHT

    sub = slide.shapes.add_textbox(Inches(0.95), Inches(3.5), Inches(11.4), Inches(0.8))
    tf = sub.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = "BERTurk ve ELECTRA’nın SHAP ile karşılaştırmalı incelenmesi"
    r.font.name = FONT_HEAD; r.font.size = Pt(26); r.font.italic = True; r.font.color.rgb = AMBER

    meta = slide.shapes.add_textbox(Inches(0.95), Inches(4.6), Inches(11.4), Inches(2.2))
    tf = meta.text_frame; tf.word_wrap = True
    for index, line in enumerate([
        "Bertuğ Taş  ·  Halil Umut Koç",
        "Mentor: Ahmet Ömer Arslan",
        "Danışman: Doç. Dr. Muhammet Damar",
        "SAYZEK-ATP 2026-2027  ·  Konu 31",
        "11 Aralık 2026",
    ]):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(6)
        r = p.add_run(); r.text = line
        r.font.name = FONT_HEAD; r.font.size = Pt(22); r.font.color.rgb = LIGHT

    add_speaker_notes(slide,
        "Herkese merhaba. Konumuz, Türkçe metinlerde dil modeli kararlarının "
        "açıklanabilirliği. İki modelli bir pilot çalışmanın bulgularını paylaşacağız. "
        "On dakika planladık; sorular için sonunda zaman bırakacağız.")


def slide_questions(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, LIGHT)
    add_accent_bar(slide)
    add_title(slide, "Üç soruya cevap arıyoruz")

    questions = [
        ("1", "Modeller ayırt edilebilir mi?", "Doğrulukları istatistiksel olarak farklı mı?"),
        ("2", "Gerekçeleri aynı mı?", "Aynı karar verdiklerinde aynı kelimelere mi bakıyorlar?"),
        ("3", "Açıklamaya güvenebilir miyiz?", "SHAP’ın işaret ettiği kelimeler modelin kararında gerçekten etkili mi?"),
    ]
    top = 1.9
    for num, head, body in questions:
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.8), Inches(top), Inches(0.9), Inches(0.9))
        badge.fill.solid(); badge.fill.fore_color.rgb = TEAL; badge.line.fill.background()
        tf = badge.text_frame; tf.margin_top = tf.margin_bottom = Inches(0)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = num
        r.font.name = FONT_HEAD; r.font.size = Pt(32); r.font.bold = True; r.font.color.rgb = WHITE
        head_box = slide.shapes.add_textbox(Inches(2.0), Inches(top - 0.05), Inches(10.5), Inches(0.6))
        ptf = head_box.text_frame; ptf.word_wrap = True
        p = ptf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = head
        r.font.name = FONT_HEAD; r.font.size = Pt(26); r.font.bold = True; r.font.color.rgb = DARK
        sub_box = slide.shapes.add_textbox(Inches(2.0), Inches(top + 0.5), Inches(10.5), Inches(0.5))
        stf = sub_box.text_frame; stf.word_wrap = True
        p = stf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = body
        r.font.name = FONT_HEAD; r.font.size = Pt(20); r.font.color.rgb = MUTED
        top += 1.5

    add_footer(slide, "Pilot kapsamı: iki Türkçe modelin SHAP temelli karşılaştırması")
    add_speaker_notes(slide,
        "Pilotu üç soru çerçeveliyor. Birincisi, modelleri doğrulukla "
        "ayırt edebilir miyiz. İkincisi, aynı kararı verdiklerinde aynı kelimeleri "
        "önemli bulurlar mı. Üçüncüsü, SHAP açıklamaları gerçekten kararı taşıyor "
        "mu. Slaytlar bu üç soruya sırayla cevap verecek.")


def slide_method(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, LIGHT)
    add_accent_bar(slide)
    add_title(slide, "Aynı veri, aynı ayarlar, iki model")

    labels = [
        ("Veri", "5.000 dengeli örnek", "4.500 eğitim / 500 doğrulama"),
        ("Modeller", "BERTurk · ELECTRA", "tohum 42 · 2 epoch · lr 2e-5"),
        ("SHAP", "Text masker + pipeline", "bütçe max_evals=300"),
        ("Ölçüm", "Doğruluk · Wilson GA", "Uyum · Kararlılık · Sadakat"),
    ]
    left = 0.6
    width = 3.0
    top = 1.95
    for head, main, sub in labels:
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(2.8))
        card.fill.solid(); card.fill.fore_color.rgb = WHITE; card.line.color.rgb = TEAL; card.line.width = Pt(1.5)
        tf = card.text_frame; tf.margin_left = Inches(0.25); tf.margin_right = Inches(0.25); tf.margin_top = Inches(0.25)
        tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = head
        r.font.name = FONT_HEAD; r.font.size = Pt(18); r.font.bold = True; r.font.color.rgb = AMBER
        p2 = tf.add_paragraph(); p2.space_before = Pt(6)
        r2 = p2.add_run(); r2.text = main
        r2.font.name = FONT_HEAD; r2.font.size = Pt(22); r2.font.bold = True; r2.font.color.rgb = DARK
        p3 = tf.add_paragraph(); p3.space_before = Pt(4)
        r3 = p3.add_run(); r3.text = sub
        r3.font.name = FONT_HEAD; r3.font.size = Pt(18); r3.font.color.rgb = MUTED
        left += width + 0.15

    add_body_text(slide, [
        "Not: BERTurk ve ELECTRA aynı tokenizer sözlüğünü paylaşıyor (32.000 parça);",
        "aradaki farklar mimari ve ön-eğitim kaynaklı olabilir.",
    ], left=0.6, top=5.1, width=12.1, height=1.2, size=20, color=DARK)

    add_footer(slide, "Veri kaynağı: winvoker/turkish-sentiment-analysis-dataset  ·  Lisans: CC-BY-SA-4.0")
    add_speaker_notes(slide,
        "Karşılaştırmanın adil olması için iki modeli aynı veri, aynı tohum, aynı "
        "hiperparametre ve aynı bütçeli SHAP ile değerlendirdik. Tokenizer sözlükleri "
        "özdeş olduğu için gözlediğimiz farklar, tokenizer kaynaklı olmak zorunda değil; "
        "mimari ve ön-eğitim seçimleri de rol oynuyor.")


def slide_accuracy(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, LIGHT)
    add_accent_bar(slide)
    add_title(slide, "İki model bu örneklemle ayırt edilemiyor")

    bk = metrics["berturk"]; el = metrics["electra"]
    headers = ["Model", "Doğruluk", "Wilson %95 GA", "F1 (makro)"]
    rows = [
        ["BERTurk", f"{bk['accuracy']:.3f}", f"[{bk['wilson'][0]:.3f}, {bk['wilson'][1]:.3f}]", f"{bk['f1']:.3f}"],
        ["ELECTRA", f"{el['accuracy']:.3f}", f"[{el['wilson'][0]:.3f}, {el['wilson'][1]:.3f}]", f"{el['f1']:.3f}"],
    ]
    table_left = Inches(1.6); table_top = Inches(2.1)
    col_widths = [Inches(2.4), Inches(2.0), Inches(3.6), Inches(2.0)]
    table_width = Emu(sum(w.emu for w in col_widths))
    shape = slide.shapes.add_table(rows=3, cols=4, left=table_left, top=table_top, width=table_width, height=Inches(2.1))
    table = shape.table
    for index, width in enumerate(col_widths):
        table.columns[index].width = width
    for col_index, header in enumerate(headers):
        cell = table.cell(0, col_index)
        cell.fill.solid(); cell.fill.fore_color.rgb = TEAL
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = header
        r.font.name = FONT_HEAD; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = WHITE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for row_index, row in enumerate(rows, start=1):
        for col_index, text in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.fill.solid(); cell.fill.fore_color.rgb = WHITE
            p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = text
            r.font.name = FONT_HEAD; r.font.size = Pt(24); r.font.color.rgb = DARK
            if col_index == 0:
                r.font.bold = True
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE

    add_body_text(slide, [
        "Güven aralıkları örtüşüyor; iki modelden birinin daha doğru olduğunu söyleyemeyiz.",
    ], left=0.9, top=4.8, width=11.5, height=0.8, size=22, color=TEAL, bold_first=True)

    add_footer(slide, f"n = {metrics['n_val']} doğrulama örneği · tek tohum (42) · pilot")
    add_speaker_notes(slide,
        "Doğrulama kümesinde iki modelin doğruluk aralıkları belirgin biçimde örtüşüyor. "
        "Beş yüz örnek ve tek tohumla, iki modelden hangisinin daha doğru olduğunu "
        "söyleyecek güç yok. Bu, çalışmanın bilinçli bir sınırı; sonraki sprintlerde "
        "örneklemi büyütmek ve çoklu tohum ortalaması almak önceliğimiz.")


def slide_synthetic(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, LIGHT)
    add_accent_bar(slide)
    add_title(slide, "30 cümlelik kontrollü sette hatalar tek yerde")

    bk_c, bk_t = metrics["berturk"]["synthetic"]
    el_c, el_t = metrics["electra"]["synthetic"]
    for index, (name, correct, total) in enumerate((
        ("BERTurk", bk_c, bk_t), ("ELECTRA", el_c, el_t),
    )):
        left = 0.9 + index * 6.3
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(1.9), Inches(5.6), Inches(2.9))
        card.fill.solid(); card.fill.fore_color.rgb = WHITE; card.line.color.rgb = TEAL; card.line.width = Pt(1.5)
        tf = card.text_frame; tf.margin_top = Inches(0.25); tf.margin_left = Inches(0.25); tf.margin_right = Inches(0.25)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = name
        r.font.name = FONT_HEAD; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = TEAL
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER; p2.space_before = Pt(10)
        r2 = p2.add_run(); r2.text = f"{correct}/{total}"
        r2.font.name = FONT_HEAD; r2.font.size = Pt(72); r2.font.bold = True; r2.font.color.rgb = DARK
        p3 = tf.add_paragraph(); p3.alignment = PP_ALIGN.CENTER; p3.space_before = Pt(10)
        r3 = p3.add_run(); r3.text = "hatalar yalnızca ironi"
        r3.font.name = FONT_HEAD; r3.font.size = Pt(20); r3.font.color.rgb = MUTED

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(5.1), Inches(11.5), Inches(0.9))
    strip.fill.solid(); strip.fill.fore_color.rgb = AMBER; strip.line.fill.background()
    tf = strip.text_frame; tf.margin_left = Inches(0.4); tf.margin_top = Inches(0.1)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = "▶  Canlı demo: Streamlit arayüzü — minimal çiftler ve SHAP ısı haritası"
    r.font.name = FONT_HEAD; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = DARK

    add_body_text(slide, [
        "Fark bir cümlelik; bu örneklemde istatistiksel olarak anlamlı değil.",
    ], left=0.9, top=6.15, width=11.5, height=0.7, size=20, color=DARK)

    screens = sorted(SCREENS_DIR.glob("slide5*.png"))
    if screens:
        slide.shapes.add_picture(str(screens[0]), Inches(9.5), Inches(2.1), width=Inches(3.0), height=Inches(2.6))

    add_footer(slide, "Kontrollü set: 30 cümle, 15 minimal çift · olumsuzluk / ironi / uzun eklemeli")
    add_speaker_notes(slide,
        "Kontrollü otuz cümlelik sette iki model çok yakın: 28 ve 27 doğru. Hataların "
        "hepsi ironi örneklerinden geliyor; olumsuzluk ekleri ve uzun eklemeli kelimeler "
        "başarıyla ayrıştırılıyor. Burada canlı demoya geçeceğim ve SHAP ısı haritasında "
        "modellerin aynı cümleye farklı tepkisini göstereceğim.")


def slide_agreement(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, LIGHT)
    add_accent_bar(slide)
    add_title(slide, "Aynı karar, farklı gerekçe")

    agr = metrics["agreement"]
    big_box = slide.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(5.6), Inches(3.4))
    tf = big_box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = f"{agr['pred_agree']}/{agr['n']}"
    r.font.name = FONT_HEAD; r.font.size = Pt(96); r.font.bold = True; r.font.color.rgb = TEAL
    p2 = tf.add_paragraph()
    r2 = p2.add_run(); r2.text = "örnekte iki model aynı tahmini verdi"
    r2.font.name = FONT_HEAD; r2.font.size = Pt(24); r2.font.color.rgb = DARK
    p3 = tf.add_paragraph(); p3.space_before = Pt(10)
    r3 = p3.add_run(); r3.text = "Ama gerekçeleri genellikle aynı değil."
    r3.font.name = FONT_HEAD; r3.font.size = Pt(22); r3.font.italic = True; r3.font.color.rgb = AMBER

    metric_card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(2.0), Inches(5.9), Inches(3.4))
    metric_card.fill.solid(); metric_card.fill.fore_color.rgb = WHITE; metric_card.line.color.rgb = TEAL; metric_card.line.width = Pt(1.5)
    tf = metric_card.text_frame; tf.margin_left = Inches(0.35); tf.margin_top = Inches(0.25); tf.margin_right = Inches(0.35)
    for index, (label, value) in enumerate((
        ("|SHAP| Spearman", f"{agr['spearman']:.2f}"),
        ("Top-3 Jaccard", f"{agr['jaccard']:.2f}"),
        ("Top-1 aynı", f"%{int(round(agr['top1']*100))}"),
    )):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT; p.space_after = Pt(10)
        r = p.add_run(); r.text = label + "  "
        r.font.name = FONT_HEAD; r.font.size = Pt(24); r.font.color.rgb = MUTED
        r2 = p.add_run(); r2.text = value
        r2.font.name = FONT_HEAD; r2.font.size = Pt(28); r2.font.bold = True; r2.font.color.rgb = DARK

    add_footer(slide, f"n = {agr['n']} doğrulama örneği · aynı 100 cümlede token hizalı karşılaştırma")
    add_speaker_notes(slide,
        "Yüz örnekten doksan yedisinde iki model aynı etiketi veriyor; neredeyse "
        "ikizler. Ama token bazında önem sıralamasına baktığımızda Spearman yalnızca "
        "0,49, Jaccard 0,40 ve en önemli tek token sadece yüzde elli dört örtüşüyor. "
        "Yani ortak karara farklı yollardan varıyorlar; bu, açıklama katmanının karar "
        "katmanıyla aynı şey olmadığını gösteriyor.")


def slide_stability(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, LIGHT)
    add_accent_bar(slide)
    add_title(slide, "Açıklama farkı, SHAP bütçesinden büyük")

    stb = metrics["stability"]
    categories = [
        "BERTurk içi (300 vs 1000)",
        "ELECTRA içi (300 vs 1000)",
        "BERTurk vs ELECTRA (1000)",
        "BERTurk vs ELECTRA (300)",
    ]
    values = [stb["bk_300_1000"], stb["el_300_1000"], stb["bk_el_1000"], stb["bk_el_300"]]
    group_label = ["Model içi", "Model içi", "Modeller arası", "Modeller arası"]

    chart_data = CategoryChartData()
    chart_data.categories = categories
    chart_data.add_series("Spearman |SHAP|", values)
    chart = slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.9), Inches(1.9), Inches(11.5), Inches(4.4), chart_data,
    ).chart
    chart.has_legend = False
    plot = chart.plots[0]
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.font.size = Pt(18); labels.font.name = FONT_HEAD; labels.font.bold = True
    labels.number_format = "0.00"; labels.position = XL_LABEL_POSITION.OUTSIDE_END
    series = plot.series[0]
    fills = [TEAL, TEAL, AMBER, AMBER]
    for index, point in enumerate(series.points):
        fill = point.format.fill
        fill.solid(); fill.fore_color.rgb = fills[index]
        point.format.line.fill.background()
    value_axis = chart.value_axis
    value_axis.minimum_scale = 0.0; value_axis.maximum_scale = 1.0
    value_axis.tick_labels.font.size = Pt(16); value_axis.tick_labels.font.name = FONT_HEAD
    cat_axis = chart.category_axis
    cat_axis.tick_labels.font.size = Pt(18); cat_axis.tick_labels.font.name = FONT_HEAD

    add_body_text(slide, [
        "Model içi tutarlılık ~0.83; modeller arası ~0.45–0.46. Fark SHAP bütçesine duyarlılıktan büyük;",
        "bulgu model kaynaklı farkla tutarlı, kesin nedeni iddia etmiyoruz.",
    ], left=0.9, top=6.1, width=11.5, height=0.9, size=18, color=DARK)

    add_footer(slide, f"n = {stb['n']} örnek · 300 ve 1000 bağımsız tekrar değil, aynı veri üzerinde iki bütçe")
    add_speaker_notes(slide,
        "Aynı modelde SHAP bütçesini 300'den 1000'e çıkardığımızda Spearman korelasyonu "
        "0,85 ve 0,81; yani tek bir model kendi içinde oldukça tutarlı. Fakat iki model "
        "arasında, her ikisinde de 1000 bütçeyle hesaplasak bile uyum 0,46'ya düşüyor. "
        "Üç yüz ve bin aynı veriyle çalıştığı için bu değerler bağımsız tekrar değildir; "
        "yine de modeller-arası farkın bütçe gürültüsünün ötesinde bir sinyal olduğunu "
        "işaret ediyor.")


def slide_faithfulness(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, LIGHT)
    add_accent_bar(slide)
    add_title(slide, "SHAP’ın seçtiği token’lar rastgeleden daha etkili")

    headers = ["Model", "k=1", "k=2", "k=3"]
    f = metrics["faithfulness"]
    rows = [
        ["BERTurk",
         f"{f['berturk']['k=1']['delta']:.3f}  [{f['berturk']['k=1']['lo']:.3f}, {f['berturk']['k=1']['hi']:.3f}]",
         f"{f['berturk']['k=2']['delta']:.3f}  [{f['berturk']['k=2']['lo']:.3f}, {f['berturk']['k=2']['hi']:.3f}]",
         f"{f['berturk']['k=3']['delta']:.3f}  [{f['berturk']['k=3']['lo']:.3f}, {f['berturk']['k=3']['hi']:.3f}]"],
        ["ELECTRA",
         f"{f['electra']['k=1']['delta']:.3f}  [{f['electra']['k=1']['lo']:.3f}, {f['electra']['k=1']['hi']:.3f}]",
         f"{f['electra']['k=2']['delta']:.3f}  [{f['electra']['k=2']['lo']:.3f}, {f['electra']['k=2']['hi']:.3f}]",
         f"{f['electra']['k=3']['delta']:.3f}  [{f['electra']['k=3']['lo']:.3f}, {f['electra']['k=3']['hi']:.3f}]"],
    ]
    col_widths = [Inches(1.8), Inches(3.3), Inches(3.3), Inches(3.3)]
    table_width = Emu(sum(w.emu for w in col_widths))
    shape = slide.shapes.add_table(rows=3, cols=4, left=Inches(0.75), top=Inches(2.0), width=table_width, height=Inches(2.3))
    table = shape.table
    for index, width in enumerate(col_widths):
        table.columns[index].width = width
    for col_index, header in enumerate(headers):
        cell = table.cell(0, col_index)
        cell.fill.solid(); cell.fill.fore_color.rgb = TEAL
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = header
        r.font.name = FONT_HEAD; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = WHITE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for row_index, row in enumerate(rows, start=1):
        for col_index, text in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.fill.solid(); cell.fill.fore_color.rgb = WHITE
            p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = text
            r.font.name = FONT_HEAD; r.font.size = Pt(18); r.font.color.rgb = DARK
            if col_index == 0:
                r.font.bold = True; r.font.size = Pt(22)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE

    add_body_text(slide, [
        "Her güven aralığı sıfırı dışlıyor (fark pozitif).",
        "Etki küçük (0,03–0,11); SHAP’ın top-k’sı rastgeleden daha etkili, ama model mantığını kanıtlamaz.",
    ], left=0.75, top=4.9, width=12.0, height=1.5, size=20, color=DARK)

    add_footer(slide, "Validation, signed top-k · ∆ = comprehensiveness(SHAP) − comprehensiveness(rastgele) · bootstrap %95 GA")
    add_speaker_notes(slide,
        "Sadakat testi şunu soruyor: SHAP’ın işaret ettiği en önemli k token’ı "
        "maskelediğimizde model ne kadar sarsılıyor, aynı sayıda rastgele token’ı "
        "maskelediğimizde ne kadar sarsılıyor; fark ne kadar? Hem BERTurk hem de "
        "ELECTRA için üç k değerinde de güven aralıkları sıfırın üzerinde. Yani "
        "SHAP seçimi rastgeleden ölçülebilir biçimde daha etkili. Ancak etki küçük; "
        "bu bize ‘SHAP işe yarıyor’ dedirtir, ‘modelin mantığını okuduk’ dedirtmez.")


def slide_limits(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, LIGHT)
    add_accent_bar(slide)
    add_title(slide, "Pilot çalışma: sınırlar ve sırada ne var")

    limits_card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.9), Inches(5.8), Inches(4.7))
    limits_card.fill.solid(); limits_card.fill.fore_color.rgb = WHITE; limits_card.line.color.rgb = AMBER; limits_card.line.width = Pt(1.5)
    tf = limits_card.text_frame; tf.margin_top = Inches(0.25); tf.margin_left = Inches(0.3); tf.margin_right = Inches(0.3); tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = "Sınırlar"
    r.font.name = FONT_HEAD; r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = AMBER
    for text in [
        "Tek tohum, 500 doğrulama örneği",
        "Tek görev (duygu); tek açıklama yöntemi (SHAP)",
        "Uyum n=100, kararlılık n=20, kontrollü n=30",
        "Ayrı test bölmesi yok; doğrulama tek kullanımlık",
    ]:
        p = tf.add_paragraph(); p.space_before = Pt(10); p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = f"•  {text}"
        r.font.name = FONT_HEAD; r.font.size = Pt(20); r.font.color.rgb = DARK

    next_card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.9), Inches(5.9), Inches(4.7))
    next_card.fill.solid(); next_card.fill.fore_color.rgb = WHITE; next_card.line.color.rgb = TEAL; next_card.line.width = Pt(1.5)
    tf = next_card.text_frame; tf.margin_top = Inches(0.25); tf.margin_left = Inches(0.3); tf.margin_right = Inches(0.3); tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = "Sırada"
    r.font.name = FONT_HEAD; r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = TEAL
    for text in [
        "LIME ve attention karşılaştırması",
        "Çoklu tohum, ayrı test bölmesi, anlamlılık testi",
        "İkinci görev (haber / nefret söylemi)",
        "Daha büyük kontrollü set ve etiketleme arayüzü",
    ]:
        p = tf.add_paragraph(); p.space_before = Pt(10); p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = f"•  {text}"
        r.font.name = FONT_HEAD; r.font.size = Pt(20); r.font.color.rgb = DARK

    add_footer(slide, "Pilot amacı: yöntemi uçtan uca kurmak ve sonraki sprintler için temel atmak")
    add_speaker_notes(slide,
        "Her bulguyu sınırlarıyla birlikte sunuyoruz. Tek tohum ve 500 örnek, güçlü "
        "iddialar için yeterli değil. SHAP tek yöntem; LIME ve dikkat tabanlı yöntemler "
        "farklı bir pencereden bakabilir. Sırada çoklu tohum, bağımsız test bölmesi, "
        "anlamlılık testleri, ikinci görev ve daha büyük bir kontrollü set var.")


def slide_findings(prs: Presentation, metrics: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, DARK)
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(0.5), Inches(0.18), Inches(1.0))
    accent.fill.solid(); accent.fill.fore_color.rgb = AMBER; accent.line.fill.background()

    title_box = slide.shapes.add_textbox(Inches(0.95), Inches(0.5), Inches(12.0), Inches(1.0))
    tf = title_box.text_frame
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = "Üç bulgu"
    r.font.name = FONT_HEAD; r.font.size = Pt(44); r.font.bold = True; r.font.color.rgb = LIGHT

    findings = [
        ("1", "Ayırt edilemiyor",
         "Doğruluk güven aralıkları örtüşüyor; bu örneklemle iki model farklı değil."),
        ("2", "Açıklamalar belirgin farklı",
         "Modeller-arası Spearman ≈ 0,45; model-içi gürültü tabanı ≈ 0,83."),
        ("3", "SHAP rastgeleden daha etkili",
         "Comprehensiveness farkı pozitif; etki küçük (0,03–0,11), ancak ölçülebilir."),
    ]
    top = 1.9
    for num, head, body in findings:
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.95), Inches(top), Inches(0.9), Inches(0.9))
        badge.fill.solid(); badge.fill.fore_color.rgb = AMBER; badge.line.fill.background()
        tf = badge.text_frame; tf.margin_top = tf.margin_bottom = Inches(0)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = num
        r.font.name = FONT_HEAD; r.font.size = Pt(32); r.font.bold = True; r.font.color.rgb = DARK

        head_box = slide.shapes.add_textbox(Inches(2.1), Inches(top - 0.05), Inches(10.5), Inches(0.6))
        ptf = head_box.text_frame
        p = ptf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = head
        r.font.name = FONT_HEAD; r.font.size = Pt(26); r.font.bold = True; r.font.color.rgb = LIGHT

        body_box = slide.shapes.add_textbox(Inches(2.1), Inches(top + 0.5), Inches(10.5), Inches(0.9))
        btf = body_box.text_frame; btf.word_wrap = True
        p = btf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = body
        r.font.name = FONT_HEAD; r.font.size = Pt(20); r.font.color.rgb = LIGHT
        top += 1.5

    q_box = slide.shapes.add_textbox(Inches(0.95), Inches(6.3), Inches(12.0), Inches(0.7))
    tf = q_box.text_frame; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = "Sorular"
    r.font.name = FONT_HEAD; r.font.size = Pt(32); r.font.bold = True; r.font.color.rgb = AMBER

    add_speaker_notes(slide,
        "Özetle: bu örneklemde iki model doğrulukla ayırt edilemiyor; aynı kararı "
        "verdiklerinde bile açıklamaları belirgin biçimde farklı; ve SHAP’ın işaret "
        "ettiği token’lar rastgeleden daha etkili olsa da fark küçük. Sorularınızı "
        "memnuniyetle alırız.")


# ---------- main --------------------------------------------------------------

def build() -> None:
    metrics = load_metrics()
    assert_expected(metrics)

    prs = Presentation()
    prs.slide_width = SLIDE_WIDTH
    prs.slide_height = SLIDE_HEIGHT

    slide_cover(prs)
    slide_questions(prs)
    slide_method(prs, metrics)
    slide_accuracy(prs, metrics)
    slide_synthetic(prs, metrics)
    slide_agreement(prs, metrics)
    slide_stability(prs, metrics)
    slide_faithfulness(prs, metrics)
    slide_limits(prs)
    slide_findings(prs, metrics)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(DECK_PATH))
    print(f"wrote {DECK_PATH.relative_to(ROOT)}")

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(OUTPUT_DIR), str(DECK_PATH)],
            check=True,
        )
        print(f"wrote {PDF_PATH.relative_to(ROOT)}")
    else:
        print("soffice/libreoffice not available: skipping PDF export and slide screenshots")
        print("Text sizes were kept conservative (title >=40pt, body 18-24pt) to reduce overflow risk,")
        print("but visual overflow could not be auto-verified.")


if __name__ == "__main__":
    build()
