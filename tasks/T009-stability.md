# T009 — SHAP Kararlılık (Gürültü Tabanı) Ölçümü

## Amaç
`max_evals=300` (mevcut, `outputs/explanations_val/*`) ile `max_evals=1000`
açıklamalarını aynı model/örnek üzerinde karşılaştırarak **SHAP'ın kendi
gürültü tabanını** ölç. Bu, T006'daki iki model arası uyum (Spearman
0.488 / Jaccard 0.397 / top-1 0.54) rakamlarını yorumlayabilmek için
bir **kıyas çizgisi** verir: aynı yöntemin kendisi ne kadar tutarlı?

Aynı 20 örnekte (`v001..v020`) iki model için yüksek-eval açıklamaları
hesaplanır; metrikler model-içi (300 vs 1000) ve modeller-arası (1000 vs
1000) iki boyutta raporlanır.

**Uzun koşu uyarısı:** `make stability` 20 × 2 = 40 SHAP hesabı, max_evals
~3× normal → ~45-120 dk CPU. İnsan `caffeinate -di make stability` ile
koşar. Codex **tam koşu yapmaz**; önbellek + ince ayarlı ağırlıklar varsa
`--limit 2 --max-evals-high 50` ile smoke test koşturabilir.

## Dokunulacak Dosyalar (yalnızca bunlar)
- `scripts/explain_stability.py` (yeni)
- `scripts/compare_stability.py` (yeni)
- `src/stability_metrics.py` (yeni — ortak metrik fonksiyonları, test edilir)
- `tests/test_explain_stability.py` (yeni)
- `tests/test_stability_metrics.py` (yeni)
- `Makefile` (güncelle — `stability` hedefi)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `outputs/explanations_val/*` — T006 çıktıları **okunur, yazılmaz**.
- `outputs/explanations/*` — T003 çıktıları (bu görevin kapsamı değil).
- `scripts/compare_explanations.py` — içindeki fonksiyonları yeniden
  implemente et VEYA dokunmadan import et (import tercih edilir; aşağı bak).
- `configs/demo.yaml`, `src/explain.py`, `src/data.py`, `src/models.py`,
  `src/finetune.py`, `src/validation_sampling.py`, `src/faithfulness.py`,
  `scripts/*.py` (yeni iki hariç), `app/*`, `AGENTS.md`, `CLAUDE.md`,
  diğer `docs/*`, diğer `tests/*`, diğer `tasks/*`.

## Yapılacak İş

### 1) src/stability_metrics.py — ortak metrik modülü
`scripts/compare_explanations.py`'deki üç metriği buraya taşımak yerine
**yeniden implemente et** (aynı sözleşmeyle, doğrudan kod dışına çıkarma
yapmıyoruz — scripts dosyası dokunulmaz kalsın):

```python
def spearman_abs(values_a: list[float], values_b: list[float]) -> float:
    """Spearman rank correlation of |values_a| vs |values_b|."""

def jaccard_top_k(values_a: list[float], values_b: list[float], k: int = 3) -> float:
    """Jaccard overlap of the top-k |value| index sets."""

def top1_same(values_a: list[float], values_b: list[float]) -> bool:
    """argmax(|values_a|) == argmax(|values_b|), index ties broken by position."""
```

- Her fonksiyon `len(values_a) == len(values_b)` istiyor; değilse
  `ValueError`.
- `spearman_abs`: `scipy.stats.spearmanr` kullan. Tüm değerler sabit ise
  (sıra tanımsız) `0.0` döndür — scipy warning olsa da sayı dönsün.
- `jaccard_top_k`: eşitlikte indeks küçüğü önce; birleşim boşsa `0.0`.
- Modül birim test edilir; import `scripts/*` ve `app/*`'dan bağımsız olur.

### 2) scripts/explain_stability.py — yüksek-eval indirici
CLI:
- `--config` (varsayılan `configs/demo.yaml`)
- `--models` (varsayılan `berturk,electra`)
- `--max-evals-high INT` (varsayılan **1000**)
- `--limit INT` (opsiyonel; smoke için)
- `--ids-source` (varsayılan `outputs/explanations_val`) — hangi klasördeki
  v001..v020 örneklerini seçecek.
- `--smoke` (bayrak) — smoke moduna geçer; bkz. smoke yolu.

Akış:
1. `configs/demo.yaml` okunur.
2. `--ids-source` içindeki her modelin JSON'larından ortak ID kümesi
   belirlenir. **İlk 20 örnek** (`sorted(id)[:20]`, yani `v001..v020`
   mevcut T006 koşusunda) seçilir. T006 koşusu 20'den az tamamlandıysa
   mevcut ortak IDs kullanılır (Codex bunu stdout'a yazar).
3. Her model için:
   - `model_source = Path(PROJECT_ROOT / config['models'][key]['output_dir'])`.
   - **`model_source.is_dir()` değilse `RuntimeError("Fine-tuned weights
     missing for <key>")`. Base'e düşme.**
4. Her örnek × model için:
   - `src.explain.explain_sentence(text, model_source, max_evals=high,
     target="predicted")` çağır.
   - Çıktı: `outputs/explanations_stability/<model>/<id>.json` (smoke
     değilse) veya `outputs/explanations_stability_smoke/<model>/<id>.json`
     (smoke ise).
   - Devam edilebilir: hedef dosya varsa atla.
   - İlerleme: `[berturk 7/20] v007 pred=1 prob=0.84 eval=1000`.
5. `text` değerini `--ids-source`'taki mevcut JSON'un `text` alanından al
   (tutarlılık).

Smoke yolu:
- `--smoke` **veya** `--limit` verilirse çıktılar `*_smoke/` altına gider;
  ana `outputs/explanations_stability/` dokunulmaz.
- Codex yalnızca `--limit 2 --max-evals-high 50 --smoke` tarzı bir koşuyu
  deneyebilir; tam koşu yapılmaz.

### 3) scripts/compare_stability.py — iki boyutlu karşılaştırma
CLI: `--config`, `--low-dir` (varsayılan `outputs/explanations_val`),
`--high-dir` (varsayılan `outputs/explanations_stability`),
`--out-prefix` (varsayılan `outputs/stability`; smoke için
`outputs/stability_smoke` geçirilebilir).

Hesapla (ortak ID kümesi × her iki model üzerinde):
1. **Model-içi 300 vs 1000** (per model, per example):
   - `spearman_abs(values_300, values_1000)`
   - `jaccard_top_k(..., k=3)`
   - `top1_same`
   - Token uzunluk farklıysa örnek atla, say.
2. **Modeller-arası 1000 vs 1000** (per example, BERTurk vs ELECTRA):
   - Aynı üç metrik.

Çıktılar:

`<out-prefix>.csv`:
- Kolonlar: `comparison, example_id, spearman_abs, jaccard_top3, top1_same`.
- `comparison` ∈ `{"berturk_300_vs_1000", "electra_300_vs_1000", "berturk_vs_electra_1000"}`.

`<out-prefix>.json`:
```json
{
  "n_examples": 20,
  "comparisons": {
    "berturk_300_vs_1000": {
      "n": 20, "skipped_mismatched_tokens": 0,
      "spearman_abs_mean": ...,
      "jaccard_top3_mean": ...,
      "top1_same_rate": ...
    },
    "electra_300_vs_1000": {...},
    "berturk_vs_electra_1000": {...}
  },
  "reference_from_t006_300_vs_300": {
    "note": "T006 outputs/explanation_agreement.json 'all' subset'inden alınmalı; bu scripttin kapsamı dışında",
    "spearman_abs_mean": null,
    "jaccard_top3_mean": null,
    "top1_same_rate": null
  }
}
```

- `reference_from_t006_300_vs_300` alanları `null` kalır — insan elle
  doldurur veya T009 sonrası hızlı bir r1 ile eklenir. **Yorum yok**.
- Hiçbir dilde "A daha tutarlı" vb. ifade yok.

### 4) Makefile hedefi
```make
stability:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/explain_stability.py --config $(CONFIG)
	$(PY) scripts/compare_stability.py --config $(CONFIG)
```
`help` ve `.PHONY` güncelle; diğer hedefleri değiştirme.

### 5) Testler

#### tests/test_stability_metrics.py — hepsi saf
- `test_spearman_identical_series`:
  - `spearman_abs([0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]) == 1.0` (|.| alınır).
- `test_spearman_length_mismatch_raises`.
- `test_spearman_constant_returns_zero`:
  - `spearman_abs([0.5]*5, [0.5]*5) == 0.0`.
- `test_jaccard_top_k_basic`:
  - `values_a=[0.9,0.1,0.8,0.2,0.3], values_b=[0.8,0.2,0.9,0.1,0.4], k=3`
  - Top-3 A = {0,2,4}, B = {0,2,4} → jaccard = 1.0.
  - `values_b=[0.1,0.9,0.1,0.8,0.0], k=3` → B={1,3, ...} farklı; elle hesapla.
- `test_jaccard_empty_union`:
  - `values_a=[0]*4`, `values_b=[0]*4`, k=3 → birleşim boş değil (ilk 3 index
    alınır, eşitlikte küçük indeks): jaccard = 1.0 beklenir.
- `test_top1_same_tiebreak_by_index`:
  - `values_a=[0.3, -0.3, 0.1]`, `values_b=[0.3, 0.3, 0.1]` → iki ayrı
    tiebreak: ikisi de indeks 0'ı seçmeli; `top1_same == True`.

#### tests/test_explain_stability.py — sahte explain_sentence
- `test_pick_first_twenty_ids`:
  - Sahte `outputs/explanations_val/berturk/v*.json` ve `electra/v*.json`
    kümesi (monkeypatch veya tmp_path); `select_target_ids(low_dir, 20)` →
    `v001..v020` döner, `sorted` ve kesişim mantığı test edilir.
- `test_missing_finetuned_dir_raises`:
  - Script içindeki `resolve_model_source(config, key)` benzeri yardımcı →
    yerel klasör yoksa `RuntimeError`.
- `test_smoke_output_path`:
  - `resolve_output_root(smoke=True) == PROJECT_ROOT / "outputs/explanations_stability_smoke"`
  - `resolve_output_root(smoke=False) == PROJECT_ROOT / "outputs/explanations_stability"`
- `test_cli_limit_triggers_smoke_path`:
  - `--limit 2` verildiğinde script smoke yoluna yazar (monkeypatch'li
    `explain_sentence` + tmp outputs ile).
- Gerçek model yükleme yok; explain_sentence'ı `monkeypatch.setitem(
  sys.modules, "src.explain", ...)` ile sahtele.

## Kabul Kriterleri
- Yeni dosyalar oluştu; Makefile'da `stability` hedefi var.
- AST, `make -n stability` kuru koşu başarılı.
- `.venv/bin/python -m pytest -q tests/test_stability_metrics.py
  tests/test_explain_stability.py` — tüm testler yeşil.
- Tam test suite: `.venv/bin/python -m pytest -q` yeşil (eski testler
  bozulmaz; cache-gated olanlar hâlâ geçerli).
- `outputs/explanations_val/` ve `outputs/explanation_agreement.*`
  **DOKUNULMADI**.
- Kodda hiçbir yerde üstünlük ifadesi yok.
- HANDOFF'a T009 girdisi eklendi.
- Codex yalnızca `--limit 2 --max-evals-high 50 --smoke` smoke'u koşturabilir
  (önbellek + ince ayarlı ağırlıklar hazırsa). Tam koşu yasak.

## Yasak
- `make stability`, `make train`, `make faithfulness`, `make explain-val`,
  `make compare-expl`, `make demo`, `pip install` çalıştırma.
- Base modele düşme.
- `outputs/explanations_val/` ve `outputs/explanation_agreement.*`
  dosyalarına **yazma**.
- `configs/demo.yaml`, `scripts/compare_explanations.py`, diğer korunan
  dosyalara dokunma.
- Dosya silme, `git push`.

## Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in ['src/stability_metrics.py','scripts/explain_stability.py','scripts/compare_stability.py','tests/test_stability_metrics.py','tests/test_explain_stability.py']]; print('syntax ok')"
make -n stability
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
# Opsiyonel smoke (önbellek + ince ayarlı ağırlıklar varsa):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/explain_stability.py --config configs/demo.yaml \
    --limit 2 --max-evals-high 50 --smoke
```
