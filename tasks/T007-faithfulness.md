# T007 — Sadakat (Faithfulness) Testi

## Amaç
SHAP açıklamalarının modelin gerçek kararıyla ne kadar örtüştüğünü ölç.
**Comprehensiveness** (en önemli k token'ı maskele → düşüş) ve
**Sufficiency** (yalnızca top-k token'ı bırak → düşüş). Taban: aynı k
için rastgele token maskeleme (10 tekrar). Yöntem: DeYoung et al. (2020)
ERASER ölçütleri — SHAP değerlerine agnostik, herhangi bir ithaf yöntemi
için uygulanabilir.

**Önemli bağlam:**
- Gürültülü SHAP sonuçları bu testte **düşük sadakat** olarak görünür.
- Bu kart yalnızca **raporlama** gerektirir, **yorum yapma** yasak.
- T006 çıktıları (`outputs/explanations_val/*`) ve sentetik 30 cümle
  (`outputs/explanations/*`) iki ayrı kaynak olarak değerlendirilir.

## Dokunulacak Dosyalar (yalnızca bunlar)
- `scripts/faithfulness.py` (yeni)
- `src/faithfulness.py` (yeni — saf hesap fonksiyonları, test edilebilir)
- `tests/test_faithfulness.py` (yeni)
- `Makefile` (güncelle — `faithfulness` hedefi)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `configs/demo.yaml`, `src/explain.py`, `src/data.py`, `src/models.py`,
  `src/finetune.py`, `src/validation_sampling.py` (T006'dan),
  `scripts/explain_*.py` (T003/T006), `scripts/compare_explanations.py`,
  `app/*`, `AGENTS.md`, `CLAUDE.md`, diğer `docs/*`, diğer `tests/*`,
  diğer `tasks/*`.

## Yapılacak İş

### 1) src/faithfulness.py — saf hesaplamalar

```python
def mask_top_k_indices(values: list[float], k: int) -> list[int]:
    """Return indices of the k largest |value| entries, ties broken by index."""

def comprehensiveness(
    prob_original: float,
    prob_masked_top_k: float,
) -> float:
    """Original probability for predicted class minus probability after masking top-k."""

def sufficiency(
    prob_original: float,
    prob_only_top_k: float,
) -> float:
    """Original probability minus probability when only top-k tokens remain."""

def random_baseline_masks(
    n_tokens: int, k: int, repeats: int = 10, seed: int = 42,
) -> list[list[int]]:
    """Return `repeats` random index sets of size k (without replacement)."""
```

Saf Python + NumPy; model yüklemez, I/O yok. Birim test edilebilir.

### 2) scripts/faithfulness.py — çıkarım + ölçüm

CLI: `--config`, `--source {synthetic,validation,both}`
(varsayılan `both`), `--ks "1,2,3"`, `--repeats 10`, `--max-examples INT`
(opsiyonel smoke).

Akış, her kaynak ve her model için:

1. Açıklama JSON'larını oku (`outputs/explanations/` sentetik ve/veya
   `outputs/explanations_val/` doğrulama).
2. Modeli yükle (ince ayarlı yerel ağırlıklar; yoksa `RuntimeError` —
   base'e düşme).
3. Her örnek için:
   a. **Orijinal olasılık** = JSON'daki `prob` (aynı tahmin sınıfı için).
      Yeniden hesaplamana gerek yok ama tutarlılık için istersen
      yeniden hesaplayabilirsin — testler için tek bir yol seç ve
      yorumla belirt.
   b. Her `k` için:
      - **Comprehensiveness:** top-k token'ları tokenizer'ın `mask_token`
        ile değiştirip softmax olasılığı al; `comprehensiveness(p0, p_mask)`.
      - **Sufficiency:** yalnızca top-k token'ı tut, diğerlerini `mask_token`
        ile değiştir; `sufficiency(p0, p_keep)`.
      - **Random baseline (10 tekrar, seed=42):** her tekrar için rastgele
        k indeks seç, yukarıdakileri uygula. Tekrar ortalaması baz olur.

4. Çıktı dosyaları:

`outputs/faithfulness.csv`:
- Kolonlar: `source, model, id, k, comprehensiveness_shap,
  sufficiency_shap, comprehensiveness_random_mean,
  sufficiency_random_mean`.

`outputs/faithfulness.json`:
```json
{
  "config": {"ks": [1,2,3], "repeats": 10, "seed": 42},
  "summary": {
    "<source>": {
      "<model>": {
        "k=1": {
          "comprehensiveness_shap_mean": ...,
          "comprehensiveness_shap_ci95": [lo, hi],
          "comprehensiveness_random_mean": ...,
          "delta_mean": ...,
          "delta_ci95": [lo, hi],
          "sufficiency_shap_mean": ...,
          "sufficiency_shap_ci95": [lo, hi]
        },
        "k=2": {...},
        "k=3": {...}
      }
    }
  }
}
```

- Bootstrap %95 güven aralığı: 1000 tekrar, seed=42, numpy.random.default_rng.
- `delta = comprehensiveness_shap - comprehensiveness_random_mean`
  (model başına, örnek başına; sonra örnek-bazlı CI).
- Sayılar ham; **yorum yok**. Dosyada "A, B'den sadık" veya "SHAP
  işe yarıyor" gibi ifade **yasak**.

### 3) Mask token kuralı
- BERTurk: `tokenizer.mask_token` = `[MASK]` (doğrulanacak).
- ELECTRA: aynı tokenizer olduğundan aynı.
- Kodda: `mask_token = tokenizer.mask_token`; None ise `RuntimeError`.

### 4) Maskeleme yolu (önemli detay)
`explain_sentence` çıktısındaki `tokens` listesi tokenizer'ın ham çıkışıdır
(`##` önekleri dahil). Maskeleme bu seviyede yapılır:
- `tokens = ["Bu", "film", "##i", "beğendim", "."]` ve `top_k=[1, 3]` ise
  maskelenmiş dizi: `["Bu", "[MASK]", "##i", "[MASK]", "."]`.
- Yeniden kodlamak için `tokenizer.convert_tokens_to_ids(masked_tokens)`
  ile input_ids üret, `special_tokens`'ı ekle (CLS/SEP), modele ver.
- Bu detayı scriptte bir yardımcı fonksiyona (örn. `mask_and_predict`)
  çıkar; testlerde `mask_token` ikame mantığını kontrol et (gerçek modeli
  yüklemeden).

### 5) Makefile
```make
faithfulness:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/faithfulness.py --config $(CONFIG)
```
`help` ve `.PHONY` güncelle.

### 6) Testler (hiçbiri ağa çıkmaz)

#### tests/test_faithfulness.py
- `test_mask_top_k_indices_basic`:
  - `mask_top_k_indices([0.1, -0.5, 0.3, 0.05], k=2)` → `[1, 2]` (indeksler,
    |değer| sıralaması).
- `test_random_baseline_reproducible`:
  - Aynı seed ile iki çağrı aynı liste listesini döner.
  - Her iç liste `k` uzunluğunda ve benzersiz indeksler içerir.
- `test_comprehensiveness_sufficiency_formulas`:
  - `comprehensiveness(0.9, 0.3) == 0.6`; `sufficiency(0.9, 0.85) ≈ 0.05`.
- `test_mask_and_predict_substitution`:
  - `tokenizer` mock'u (minimal: `mask_token="[MASK]"`,
    `convert_tokens_to_ids` sahte); `mask_and_predict` çağrısında
    verilen indekslerin gerçekten `[MASK]` ile değiştirildiğini doğrula.
- `test_bootstrap_ci_monotone`:
  - Tekdüze liste üzerinde CI sıfıra yakın (örn. tüm değerler 0.5 →
    CI [0.5, 0.5] ±1e-9).
- Büyük entegrasyon testi YOK; T006 smoke gibi gerçek model çağrısı
  yok (bu testler saflığı korur).

## Kabul Kriterleri
- Tüm yeni dosyalar oluştu; Makefile'da `faithfulness` hedefi.
- AST başarılı, `make -n faithfulness` kuru koşu hatasız.
- `.venv/bin/python -m pytest -q` içinde yeni birim testler geçer; eski
  testler bozulmaz.
- `outputs/faithfulness.json` ve `.csv` şemaları spec'e uygun (Codex
  yalnızca kod yazar; dosyalar insan `make faithfulness` koştuğunda
  oluşacak).
- Hiçbir çıktıda "SHAP işe yarıyor", "A model daha sadık" vb. yorum yok.
- HANDOFF'a T007 girdisi eklendi; T006 bittikten sonra verilmelidir.

## Yasak
- `make faithfulness`, `make explain-val`, `make train`, `make fetch`,
  `make demo` çalıştırma.
- Base modele düşme.
- Önceki görev dosyalarını değiştirme.
- Dosya silme, `git push`.

## Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in ['src/faithfulness.py','scripts/faithfulness.py','tests/test_faithfulness.py']]; print('syntax ok')"
make -n faithfulness
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
```
