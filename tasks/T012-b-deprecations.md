# T012-b — Komut Zinciri + Bağımlılık Doğrulaması

## Audit Bulguları (grep kanıtlı)

### Bozuk yolu kullanan kod
```
scripts/faithfulness.py:65        def mask_and_predict(...)         # SHAP token string → id (bozuk)
scripts/faithfulness_methods.py:17 from scripts.faithfulness import evaluate_example
src/lime_explain.py:7              from scripts.faithfulness import mask_and_predict, valid_token_indices
src/lime_explain.py:68             mask_and_predict(shap_tokens, masked, ...)  ← LIME pertürbasyonu da bozuktu
```

### Dolaylı bozuk girdiye bağlı
```
scripts/faithfulness_suff_delta.py  → reads outputs/faithfulness.csv  (bozuk)
scripts/method_comparison.py        → reads outputs/faithfulness_methods.json  (bozuk)
```

### Etkilenmeyen (kanıt aşağıda — Codex doğrulayacak)
- `src/finetune.py` / `src/data.py` → Trainer `tokenizer(text)` kullanır, SHAP tokenları yok.
- `scripts/compare_explanations.py` → sadece SHAP `values` listesinin sayısal karşılaştırması; `mask_and_predict` çağrısı yok.
- `scripts/explain_stability.py`, `scripts/compare_stability.py`, `src/stability_metrics.py` → SHAP tekrar koşusu + Spearman/Jaccard/top1; maskeleme yok.
- `scripts/update_stability_reference.py` → sadece JSON hesap.
- `src/explain.py` → SHAP açıklama üretimi; `shap.Explainer` + `pipeline` kullanır, kendi `mask_and_predict`'i yoktur.
- `src/attention_explain.py` → forward pass + attention tensörleri; maskeleme yok.
- `app/streamlit_app.py` → `outputs/berturk/all_results.json` okur, maskeleme yapmaz.

## Dal / Kurallar
- Dal: **`feat/lime-attention`** (üstüne). Yerel commit. **Push yok, silme yok, --force yok.**
- numpy 1.26.4 sabit, `pip install` yok. Baseline: **235 passed / 1 skipped**.
- Mevcut `outputs/` dosyaları dokunulmaz. (v1 smoke dizinleri — `outputs/explanations_lime_smoke/`, `outputs/explanations_attn_smoke/` — bozuk LIME smoke'u içeriyor; silme yok, Codex üzerine yazmaz. İnsan dilerse manuel siler.)

## Dokunulacak Dosyalar
- `src/lime_explain.py` (düzelt — mask_at_positions'a geç)
- `scripts/faithfulness.py` (başına deprecation guard — EK, mevcut fonksiyonlar silinmez)
- `scripts/faithfulness_methods.py` (deprecation guard)
- `scripts/faithfulness_suff_delta.py` (deprecation guard)
- `scripts/method_comparison.py` (deprecation guard)
- `scripts/method_comparison_v2.py` (yeni — `faithfulness_v2.json` okur; n_skipped_alignment propagate eder)
- `scripts/faithfulness_v2.py` (**küçük ekleme** — `n_skipped_alignment` zaten summary'de var; model × yöntem × örnek bazında ayrıntıya ekle)
- `scripts/faithfulness_compare_v1_v2.py` (**ekle** — n_skipped_alignment ayrı kolonda çıktıya; v2 summary'den okur)
- `Makefile` (yeni `method-compare-v2` hedefi; eski hedefler `FORCE_LEGACY=1` env ile açık)
- `.gitignore` (`.claude/` ekle)
- `tests/test_lime_explain.py` (ekle — LIME pertürbasyonu string→id yapmıyor assert'i)
- `tests/test_deprecation_guards.py` (yeni — eski scriptler default'ta `sys.exit(2)`; `--force-legacy` izin verir)
- `docs/HANDOFF.md` (sona rapor)
- `docs/PROJECT_PLAN.md` veya yeni `docs/LIMITATIONS.md` (yeni — maske tokenı [MASK] sınırlaması)

## Dokunulmayacak
- `src/mask_eval.py`, `scripts/faithfulness_v2.py` sözleşmeleri (küçük `n_skipped_alignment` propagasyonu hariç).
- `configs/demo.yaml`, `app/*`, mevcut `src/explain.py`, `src/attention_explain.py`, `src/token_alignment.py` fonksiyon sözleşmeleri.
- Mevcut `outputs/` dosyaları.

---

## 1) `src/lime_explain.py` — String→id yolunun kaldırılması

Mevcut (bozuk):
```python
from scripts.faithfulness import mask_and_predict, valid_token_indices
...
mask_and_predict(shap_tokens, masked, tokenizer, collect, pred_label)
```

Yeni:
```python
from src.mask_eval import mask_at_positions, shap_to_model_pool
```
(Gerekirse `src/mask_eval.py` içine küçük yardımcılar ekle — `shap_to_model_pool(shap_tokens, tokenizer) -> (model_pieces, shap_to_model, eligible_model)` gibi.)

Akış:
1. `model_pieces = tokenizer.tokenize(text)`.
2. `shap_to_model = shap_to_model_index(shap_tokens)`; `n_non_empty = sum(1 for m in shap_to_model if m is not None)`. `n_non_empty != len(model_pieces)` → `ValueError` (alignment skip). LIME çağıranı bunu yakalar.
3. Eligible model pozisyonları: tüm model_pieces indeksleri; `tokenizer.all_special_tokens` içerenleri çıkar.
4. LIME pertürbasyonu: her örnek **model subword pozisyonlarının** {0,1} vektörü; "0" olanlar `mask_at_positions` ile maskelenir (`keep_only=False`), predict.
5. LIME katsayıları model-space'te hesaplanır; **sonra** `align_scores_to_shap` ile tekrar SHAP-space'e döndürülüp JSON'a yazılır (`len(values) == len(shap_tokens)`, boş pozisyonlarda 0.0). Yani JSON şeması değişmez.

### Doğrulama (test)
`tests/test_lime_explain.py` içine ekle:
- `test_lime_perturbation_uses_mask_at_positions`: monkeypatch ile
  `scripts.faithfulness.mask_and_predict` çağrı sayacı 0; `src.mask_eval.mask_at_positions`
  çağrı sayacı pozitif.
- `test_lime_no_string_to_id_in_perturbation`: `tokenizer.convert_tokens_to_ids`
  mock sayacı; LIME akışı sırasında SHAP tokenları için bu çağrı **yapılmıyor**
  (yalnızca `mask_at_positions` içinde predict için zaten model_ids var).

### JSON uyumluluğu
- `len(values) == len(shap_tokens)` korunur.
- Boş SHAP pozisyonları → 0.0.
- `method="lime"`, `num_samples`, `random_state` alanları korunur.
- **Yeni alan:** `perturbation_space="model_subword"` (eski olsaydı "shap_token" demek doğru olurdu — yeni dosyalar için işaretle).

---

## 2) Deprecation Guard'ları

### Ortak yardımcı
`src/deprecation.py` yeni (küçük):
```python
def enforce_legacy_opt_in(script_name: str, argv: list[str]) -> None:
    """Exit(2) with DEPRECATED message unless --force-legacy is present.

    Also honors FORCE_LEGACY=1 env var for Makefile convenience.
    """
```
Mesaj metni:
```
DEPRECATED: T012 öncesi hatalı maskeleme (SHAP token string→id). Bu çıktılar
analizlerde kullanılmamalıdır. Güncel yol: make faithfulness-v2 ve
make method-compare-v2. Eski davranışı açmak için --force-legacy veya
FORCE_LEGACY=1.
```

### Uygulanacak scripts
Her birinin `main()` başlangıcında (argparse parse'tan ÖNCE):
- `scripts/faithfulness.py`
- `scripts/faithfulness_methods.py`
- `scripts/faithfulness_suff_delta.py`
- `scripts/method_comparison.py`

`--force-legacy` bayrağı argparse'a eklenir (mevcut argümanları değiştirmeden). `FORCE_LEGACY=1` env var veya bayrak varsa `enforce_legacy_opt_in` sadece `print` + devam; yoksa `sys.exit(2)`.

### Makefile
Mevcut hedefler değiştirilmez (script çağrısı aynı). Guard script içinde uygulandığı için `make faithfulness` otomatik olarak exit 2 dönecek. İnsan çalıştırmak isterse:
```bash
FORCE_LEGACY=1 make faithfulness
```
Yeni hedef:
```make
method-compare-v2:
	$(PY) scripts/method_comparison_v2.py --config $(CONFIG)
```
`help` ve `.PHONY` güncelle.

### Test
`tests/test_deprecation_guards.py`:
- Her 4 script için `subprocess.run([python, script, "--config", path])` → `returncode == 2`,
  stderr içinde "DEPRECATED".
- `--force-legacy` ile `returncode != 2` (gerçek koşu başarısız olabilir ama guard geçer; monkeypatch'li minimal env).

---

## 3) `scripts/method_comparison_v2.py`

`scripts/method_comparison.py`'nin **birebir kopyası değil** — minimal, yeni:
- Girdi: `outputs/faithfulness_v2.json`, LIME/SHAP/attention JSON klasörleri.
- Üç görünüm (faithfulness delta/CI, yöntemler-arası uyum, modeller-arası uyum) aynı tanım.
- **Ek kolon/alan: `n_skipped_alignment`** — model × yöntem başına toplam. JSON'da: `faithfulness[source][method][model]` altında `n_skipped_alignment` bulunur.
- Çıktılar: `outputs/method_comparison_v2.{csv,json}`.
- Mevcut `scripts/method_comparison.py` korunur (guard'lı).

---

## 4) `scripts/faithfulness_v2.py` — küçük ekleme

`summary` bloğunda model × yöntem × k × mode seviyesinde zaten
`n_skipped_alignment` var mı? (T012'den sonra: `evaluate_example`
alignment skip'ı atıyor, ama örnek satırına değil, example-level skip
sayacı — `scripts/faithfulness_v2.py`'de summary seviyesine
eklendiğinden emin ol).

**Sözleşme eklemesi:** `faithfulness_v2.json["summary"][source][method][model]`
seviyesine `n_skipped_alignment: int` ekle (k/mode'dan bağımsız;
alignment hatası bir örneği tüm k × mode kombinasyonları için düşürür).

Eğer T012 kodu bunu zaten yapıyorsa → doğrula + rapor, dokunma. Yapmıyorsa küçük ekleme.

---

## 5) `scripts/faithfulness_compare_v1_v2.py` — küçük ekleme

CSV ve JSON çıktısına ek kolon:
- `v2_n_skipped_alignment` (yöntem × model × k × mode için ilgili sayı).

`sign_changed`, `ci_covers_zero_v1`, `ci_covers_zero_v2` kalır.

---

## 6) `.gitignore`

Yeni satır:
```
.claude/
```
Mevcut sıralama ile tutarlı yerleştir (örn. "deney çıktıları" ile "İşletim sistemi" arasına ".claude/ — editor state" olarak).

---

## 7) `docs/LIMITATIONS.md` (yeni)

Türkçe. İçerik:

- **Maskeleme token'ı [MASK] ve dağılım dışılık.** Faithfulness
  değerlendirmesinde maskeleme BERT tokenizer'ının `[MASK]` token'ı ile
  yapılır. BERTurk için bu doğal çünkü BERTurk MLM hedefiyle ön-eğitilmiştir.
  **ELECTRA discriminator için [MASK] tokenı ön-eğitim dağılımı dışıdır;**
  discriminator "replaced token detection" ile eğitilir, [MASK] görmez.
  Bu nedenle ELECTRA'nın maskelenmiş örneklere verdiği olasılıklar
  BERTurk'ünkine kıyasla sistematik biçimde farklı davranabilir.
  **Yorum:** modeller arası faithfulness farkı yorumlanırken bu dağılım
  dışılık fark akılda tutulmalı; "ELECTRA daha az sadık" gibi yorum
  bu pilot verisinden yapılamaz.
- Alternatifler: `<pad>` ile maskeleme, token silme (yeniden tokenize),
  ortalama embedding ile değiştirme. Pilot sonrası denenebilir.

## 8) Koşu Zinciri (gerçekçi süreler)

### Forward sayı hesabı (yeniden)
- Her örnek başına `evaluate_example` forward sayısı
  = `1 (p0)` + sum_k [ 2 (shap top + sufficiency) + 2 × repeats (random comp + suff) ] × modes_for_method.
- shap/lime: 2 mode (signed+abs). attn: 1 mode (abs).
- 3 k × (2 + 20) × modes = 66 × modes forward per example per method.
- Toplam: 4 method × 2 model × 130 example × 66 × avg(modes≈1.5) + 2 × 130 × 1 (p0) × ... ≈ **~103k forward** (CPU forward tek örnek ~30-80ms Mac Apple Silicon).

### LIME ayrı: pertürbasyon forwardları
- 1000 pertürbasyon / 32 batch ≈ 32 batches × ~100-300ms/batch = 3-10s/example.
- 260 example × 2 model → **~25-90 dk CPU; MPS ~5-20 dk**.

### Attention forwardları
- 260 example × 2 model × 2 variant (tek forward paylaşır) = **~2-5 dk**.

### LIME stability
- 20 × 2 seed × 2 model = 80 LIME koşusu. **~8-30 dk CPU; MPS ~2-8 dk**.

### faithfulness-v2 forwardları
- CPU: ~1-2 saat. MPS: ~15-30 dk. (Uzun ama batch'siz tek-örnek forwardlar.)

### Zincir (insan `caffeinate -i` ile)
```bash
# 1. LIME tam koşu (DÜZELTİLMİŞ; eski bozuk LIME smoke silinebilir — manuel)
caffeinate -i make explain-lime          # ~25-90 dk CPU | 5-20 dk MPS

# 2. Attention (bağımsız, paralel çalışabilir)
caffeinate -i make explain-attn           # ~2-5 dk

# 3. LIME kararlılık (eski bozuk LIME smoke'u önce temizle — insan)
caffeinate -i make explain-lime-stability # ~8-30 dk CPU

# 4. Yeniden faithfulness değerlendirme (tüm yöntemler)
caffeinate -i make faithfulness-v2        # ~60-120 dk CPU | 15-30 dk MPS

# 5. Sufficiency delta (CSV okur; <1 dk)
make faithfulness-suff-v2

# 6. v1↔v2 karşılaştırma (CSV okur; <1 dk)
make faithfulness-compare-v1-v2

# 7. Yöntemler + modeller arası uyum (v2 girdili)
make method-compare-v2                    # ~2 dk
```
Toplam gerçekçi: **CPU ~2-4 saat; MPS ~30-60 dk** (tek koşu).

---

## Kabul Kriterleri
- `src/lime_explain.py` `scripts.faithfulness` import etmiyor; `mask_at_positions` kullanıyor. `convert_tokens_to_ids` SHAP tokenları için çağrılmıyor.
- 4 eski script `--force-legacy` olmadan `exit 2` döner ve "DEPRECATED" mesajı basar.
- `FORCE_LEGACY=1 make faithfulness` guard'ı geçer (gerçek koşu başarısız olabilir — testimiz guard'ı doğrular, eski koşu çıktısı önemsiz).
- `scripts/method_comparison_v2.py` yeni; eski `scripts/method_comparison.py` korunur.
- `faithfulness_v2.json` summary → `source → method → model` altında
  `n_skipped_alignment` görünür.
- `faithfulness_v1_vs_v2.csv` çıktısında `v2_n_skipped_alignment` kolonu.
- `method_comparison_v2.json` faithfulness görünümünde `n_skipped_alignment`.
- `.gitignore`'da `.claude/` satırı.
- `docs/LIMITATIONS.md` oluşturuldu; [MASK] + ELECTRA notu.
- Testler: **≥ 235 passed / 1 skipped**. Yeni testler + guard testleri.
- Mevcut `outputs/` dosyaları değişmedi (Codex SHA-256 doğrular).
- numpy 1.26.4 korundu; `pip install` yok.
- HANDOFF'a T012-b girdisi: audit özeti, guard testi, LIME düzeltme doğrulaması, baseline üstü test sayısı.

## Yasak
- Push, --force, dosya silme.
- `make train`, `make explain`, `make explain-val`, `make faithfulness`,
  `make faithfulness-methods`, `make faithfulness-suff`,
  `make method-compare`, `make explain-lime`, `make explain-attn`,
  `make explain-lime-stability`, `make faithfulness-v2`,
  `make faithfulness-suff-v2`, `make faithfulness-compare-v1-v2`,
  `make method-compare-v2`, `make stability`, `make demo` çalıştırma.
  **Smoke bile hayır** — bu tur yalnızca kod + testler.
- `pip install`; numpy sürümünü değiştirme.
- `configs/demo.yaml` dokunma.
- Mevcut `outputs/` dosyalarına yazma.
- `src/mask_eval.py` ve `scripts/faithfulness_v2.py` sözleşmelerini
  **genişletme dışında** değiştirme (yeni alan `n_skipped_alignment`
  propagasyonu izinli).

## Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in [
  'src/lime_explain.py',
  'src/deprecation.py',
  'scripts/method_comparison_v2.py',
  'tests/test_deprecation_guards.py',
]]; print('syntax ok')"
make -n method-compare-v2 faithfulness-v2 faithfulness-suff-v2 faithfulness-compare-v1-v2
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
# Guard self-test (bir eski script):
.venv/bin/python scripts/faithfulness.py --config configs/demo.yaml; echo "exit=$?"
# Beklenen: exit=2, stderr "DEPRECATED".
```
