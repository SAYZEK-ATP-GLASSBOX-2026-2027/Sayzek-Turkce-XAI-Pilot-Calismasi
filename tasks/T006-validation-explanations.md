# T006 — Gerçek Doğrulama Verisinde Açıklama + Model Karşılaştırması

## Amaç
Sentetik 30 cümleyi geride bırakıp **gerçek doğrulama bölmesinden** 100
dengeli örnekte iki modelin (BERTurk, ELECTRA) SHAP açıklamalarını üret.
BERTurk/ELECTRA sözlükleri özdeş olduğu için token hizalı karşılaştırma
yap: örnek başına |SHAP| Spearman, top-3 örtüşme (Jaccard), en önemli
token eşleşmesi.

**Uzun koşu uyarısı:** `make explain-val` 100 × 2 = 200 SHAP hesabı
yapar; Codex çalıştırmaz. Codex yalnızca `--limit 3` ile smoke test
koşturur. İnsan `caffeinate -di make explain-val` ile tam koşuyu
başlatır.

## Dokunulacak Dosyalar (yalnızca bunlar)
- `scripts/explain_validation.py` (yeni)
- `scripts/compare_explanations.py` (yeni)
- `src/validation_sampling.py` (yeni — küçük yardımcı; `src/data.py`'ı
  bozmamak için ayrı dosya)
- `tests/test_explain_validation.py` (yeni)
- `tests/test_compare_explanations.py` (yeni)
- `Makefile` (güncelle — `explain-val`, `compare-expl` hedefleri)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `configs/demo.yaml`, `src/explain.py`, `src/data.py`, `src/models.py`,
  `src/finetune.py`, `scripts/*` (yeni script'ler hariç), `app/*`,
  `AGENTS.md`, `CLAUDE.md`, diğer `docs/*`, diğer `tests/*`, diğer `tasks/*`.
- `data/raw/`.

## Yapılacak İş

### 1) src/validation_sampling.py
Küçük, test edilebilir yardımcı:

```python
def pick_balanced_validation_subset(
    val_rows: list[dict],
    per_class: int = 50,
    seed: int = 42,
) -> list[dict]:
    """Return a seeded, class-balanced subset of the validation split."""
```

- Girdi her satır `{"text": ..., "label": 0|1}` (JSONL'den okunan).
- Çıktı: 50 label=0 + 50 label=1 = 100 kayıt, deterministik.
- `src/data.py`'daki bölme mantığıyla **aynı kaynaklı** olmalı: yalnızca
  `data/raw/winvoker_tr_sentiment/validation.jsonl`'den okunan satırları
  kabul eder. **Train kümesinden örnek almak kesinlikle yasak** — bunu
  kodda yorumla belirt.
- Fonksiyon `id` kolonu eksikse ekler: `v{index:03d}` biçiminde
  (`v001`..`v100`).

### 2) scripts/explain_validation.py
CLI: `--config`, `--models berturk,electra`, `--max-evals INT` (yoksa
`configs/demo.yaml` → `explain.shap_max_evals`), `--limit INT` (opsiyonel,
smoke için), `--per-class INT` (varsayılan 50).

Akış:
1. `configs/demo.yaml` okunur.
2. `data/raw/winvoker_tr_sentiment/validation.jsonl` yüklenir.
3. `pick_balanced_validation_subset(val_rows, per_class, seed=42)` ile 100
   örnek seçilir.
4. Her model için:
   - `model_source = configs/demo.yaml -> models.<key>.output_dir`.
   - **Zorunlu kural:** `Path(model_source).is_dir()` olmak zorunda.
     Değilse `RuntimeError("Fine-tuned weights missing for <key>")` fırlat.
     Base modele düşme.
5. Her örnek için `explain_sentence(text, model_source, max_evals=...,
   target="predicted")` çağır.
6. Çıktı: `outputs/explanations_val/<model_key>/<id>.json` — mevcut JSON
   varsa atla (devam edilebilirlik).
7. İlerleme göstergesi: stdout'a `[berturk 23/100] v023 pred=1 prob=0.87`.
8. `--limit N` verilirse ilk N örnekle sınırlı kalır (smoke test).

### 3) Index CSV
Script sonunda `outputs/explanations_val/index.csv` yazılır:
- Kolonlar: `id,gold,text,pred_berturk,prob_berturk,correct_berturk,
  pred_electra,prob_electra,correct_electra`.
- Mevcut JSON'lar okunarak doldurulur.
- Idempotent: her çalıştırmada yeniden üretilir (üzerine yazar).
- `--limit` durumunda yalnızca hesaplanan örnekler index'e girer.

### 4) scripts/compare_explanations.py
CLI: `--config`, `--input-dir` (varsayılan `outputs/explanations_val`).

İki ana model için (`berturk`, `electra`) **tokenizer'ların özdeş**
olduğunu kabul et (T004 raporundan). Örnek başına:

- **Token hizası:** İki JSON'daki `tokens` listesi aynı uzunlukta olmak
  zorunda. Değilse bu örneği `skipped_mismatched_tokens` sayacına ekle.
- **|SHAP| Spearman:** `scipy.stats.spearmanr(abs_values_a, abs_values_b)`.
- **Top-3 Jaccard:** her modelin en büyük 3 `|SHAP|` indeksinin kesişim /
  birleşim oranı.
- **Most important same:** `argmax(|SHAP|)` iki modelde aynı mı (bool).

Çıktı dosyaları:

`outputs/explanation_agreement.csv`:
- Kolonlar: `id, gold, pred_berturk, pred_electra,
  correct_both, pred_disagree, spearman_abs, jaccard_top3, top1_same`.

`outputs/explanation_agreement.json`:
```json
{
  "n_examples": 100,
  "n_skipped_mismatched_tokens": 0,
  "summary": {
    "all": {"spearman_abs_mean": ..., "jaccard_top3_mean": ..., "top1_same_rate": ...},
    "both_correct": {...},
    "pred_disagree": {...}
  }
}
```

**Dil:** JSON ve CSV'de hiçbir yerde "A, B'den iyi/üstün" ifadesi yok.
Yalnızca tanımsal istatistikler.

### 5) Makefile hedefleri
```make
explain-val:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/explain_validation.py --config $(CONFIG)

compare-expl:
	$(PY) scripts/compare_explanations.py --config $(CONFIG)
```
`help` ve `.PHONY` güncelle; diğer hedefleri değiştirme.

### 6) Testler

#### tests/test_explain_validation.py
- `test_pick_balanced_is_deterministic_and_balanced`:
  - Küçük sahte doğrulama listesi (örn. 20 pozitif + 20 negatif) ile
    `pick_balanced_validation_subset(per_class=5, seed=42)` iki kere
    çağrıldığında aynı çıktı; her sınıftan 5 kayıt.
  - Sahte listede train kaynaklı metin kullanma — zaten yardımcı yalnızca
    verilen listeye bakmalı.
- `test_missing_finetuned_dir_raises`:
  - `scripts.explain_validation` modülünden ilgili fonksiyonu import et
    (ör. `resolve_model_source`).
  - Olmayan `output_dir` ile `RuntimeError` beklenir (base'e düşmez).
- (Opsiyonel) `test_smoke_limit_3_runs`:
  - Önbellekte BERTurk + ince ayarlı ağırlıklar yoksa **skip**.
  - Küçük geçici konfig ile `scripts/explain_validation.py --limit 3`
    çalışır; `outputs/explanations_val/<key>/<id>.json` 3 örnek üretir.
  - Geçici dizine yaz, repo altına sızma yok.
  - `max_evals=20` ile hızlı.

#### tests/test_compare_explanations.py
- `test_token_mismatch_is_skipped`:
  - İki JSON (farklı token listesi uzunluğu) sağlanır; fonksiyon bu
    örneği skip sayacına ekler, hata vermez.
- `test_metrics_math`:
  - Elle hesaplanmış küçük bir örnek (5 token, iki sahte değer dizisi):
    Spearman, Jaccard, top1_same değerlerini kod ile elle hesabı karşılaştır.
- Testler ağa çıkmaz, önbellek gerektirmez.

## Kabul Kriterleri
- Tüm yeni dosyalar oluştu; Makefile'da `explain-val` ve `compare-expl`
  hedefleri var.
- `python3 -c "import ast; [ast.parse(open(p).read()) for p in [...]]"`
  başarılı.
- `make -n explain-val compare-expl` kuru koşu hatasız.
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q`:
  önceki testler + yeni testler geçer / cache yok ise skip.
- Codex **yalnızca `--limit 3` smoke**'u koşar (varsa önbellek dolu);
  tam 100 örneklik koşu insan tarafından yapılır. Önbellek yoksa Codex
  smoke'u atlar ve NEEDS_HUMAN notu düşer, ama kod hazır olur.
- **Üstünlük ifadesi yok** — tüm raporlarda nötr dil.
- HANDOFF'a T006 girdisi eklendi.

## Yasak
- `make train`, `make fetch`, `make explain`, `make demo`, `pip install`
  çalıştırma.
- Base modele düşme — ince ayarlı ağırlıklar yoksa hata ver.
- Train bölmesinden örnek almak.
- `configs/demo.yaml`, `src/explain.py`, `src/data.py`'ı değiştirmek.
- Dosya silme, `git push`.

## Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in ['src/validation_sampling.py','scripts/explain_validation.py','scripts/compare_explanations.py','tests/test_explain_validation.py','tests/test_compare_explanations.py']]; print('syntax ok')"
make -n explain-val compare-expl
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
# Opsiyonel smoke (önbellek dolu ve ince ayarlı ağırlıklar varsa):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/explain_validation.py --config configs/demo.yaml --limit 3 --max-evals 20
```
