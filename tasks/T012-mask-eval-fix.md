# T012 — Faithfulness Değerlendirme: mask_and_predict Token-ID Düzeltmesi

## Kanıt (tartışmasız)

### Hatanın yeri
`scripts/faithfulness.py:85-87`:
```python
input_ids = tokenizer.convert_tokens_to_ids([token for token in masked if token.strip()])
```

Mevcut kod SHAP maskerinin ürettiği **ham string parçalarını** doğrudan
`tokenizer.convert_tokens_to_ids` ile id'ye çevirir. SHAP token listesi
`shap.maskers.Text(tokenizer)` çıktısıdır — `##` öneklerini atar, kelime
sonlarına boşluk ekler, baş/sona boundary marker koyar. Model vocab'ında
`'##cu'` vardır ama `'cu'` yoktur; `'ürün'` vardır ama `'ürün '` yoktur.
Eşleşmeyen her parça **UNK (id=1)** döner.

### Gerçek veride ölçüm (130 örnek × 2 model, maske YOK)

| Model | Dosya uyumsuzluğu | UNK oranı | p0 fark ortalaması | p0 fark medyanı | p0 fark max |
|---|---|---|---|---|---|
| BERTurk | **130/130** | 2619/4069 (**%64.4**) | **0.326** | 0.200 | **0.965** |
| ELECTRA | **130/130** | 2619/4069 (**%64.4**) | **0.199** | 0.049 | **0.874** |

En kötü örnekler:
- BERTurk `s026.json`: 5 UNK, p_real=0.986, p_built=**0.021** (fark 0.965).
- BERTurk `v100.json`: 3 UNK, p_real=0.991, p_built=0.029 (fark 0.962).
- BERTurk `v050.json`: 17 UNK, p_real=0.985, p_built=0.027 (fark 0.958).

### Sonuç
Maskelenmemiş pozisyonlar da yanlış id ile yüklendiği için:
- p0 çarpık (maskesiz forward bile).
- Maskelenmiş vs maskelenmemiş skorlar aynı çarpıklığı taşısa da **yöntemler
  aynı boyut ve dağılımda sapıyorsa delta güvenli** derdik; ancak SHAP, LIME
  ve attention çıktıları aynı eligible havuzdan **farklı** top-k seçtiği için
  her yöntemin "aynı yanlış kodlama üzerinde" karşılaştırması anlamlı olmaz.
  Özellikle UNK'lerin konumu her örnekte farklı → kalıcı sistematik
  çarpıklık ≠ tekdüze iptal.

T011 raporunun "p0 cebirsel olarak iptal olur" argümanı **sadece** random
baseline ile yöntem aynı eligible havuzdan örneklendiğinde ve maskelenmemiş
tokenlar her iki koşulda aynı yanlış id'lere sahipken geçerli. Ancak
`comp_score = p0 − p_mask` ve `suff_score = p0 − p_keep` **mutlak değerler**
mevcut `faithfulness.csv`'de bozuk. Delta için p0 iptal olsa bile:
`p_mask_random − p_mask_method` = (yanlış id bağlamında maske_random_düşüşü) −
(yanlış id bağlamında maske_yöntem_düşüşü). İki terim aynı bozuk uzayda
olduğu için **göreli** sıralama bazen korunabilir, bazen bozulabilir —
test edilmeden kabul edilemez.

## Dal ve Sınırlar
- Dal: **`feat/lime-attention`** (üstüne). Yerel commit. **Push yok, silme yok, --force yok.**
- Sahiplik: Codex — `src/`, `scripts/`, `tests/`, `Makefile`. Claude — `docs/`, `configs/`, `tasks/`.
- numpy 1.26.4 sabit. `pip install` yok.
- Mevcut `outputs/` dosyaları **asla yazılmaz** (okunabilir).

## Hedef
Model'in gerçek `tokenizer(text).input_ids` dizisi üzerinde **pozisyon
bazlı** maskeleme yapan yeni değerlendirici. SHAP/LIME/attention skorları
model subword pozisyonlarına hizalanır. String→id yeniden dönüşümü yok.

---

## 1) Dokunulacak Dosyalar

- `src/mask_eval.py` (yeni — yeni değerlendirici)
- `src/token_alignment.py` (gerekiyorsa küçük ekleme — mevcut fonksiyonları koru)
- `scripts/faithfulness_v2.py` (yeni — tüm yöntemler için yeniden değerlendirme)
- `scripts/faithfulness_suff_delta_v2.py` (yeni — v2 CSV'den sufficiency delta)
- `scripts/faithfulness_compare_v1_v2.py` (yeni — eski/yeni yan yana rapor)
- `tests/test_mask_eval.py` (yeni)
- `tests/test_faithfulness_v2.py` (yeni)
- `Makefile` (güncelle — `faithfulness-v2`, `faithfulness-suff-v2`,
  `faithfulness-compare-v1-v2` hedefleri; mevcutlara dokunma)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `scripts/faithfulness.py`, `scripts/faithfulness_methods.py`,
  `scripts/faithfulness_suff_delta.py` (mevcut kod + çıktılar korunur).
- `src/faithfulness.py` (saf hesap modülü — aynen kullanılır; import edilir).
- `src/explain.py`, `src/lime_explain.py`, `src/attention_explain.py`
  (açıklama üretim kodu; **yeniden hesaplama yapmıyoruz**, sadece
  değerlendirme).
- `outputs/` altındaki mevcut dosyalar.
- `configs/demo.yaml`, `AGENTS.md`, `CLAUDE.md`, `app/*`.

---

## 2) src/mask_eval.py — Yeni Değerlendirici

### Sözleşme
```python
def evaluate_example(
    text: str,
    shap_tokens: list[str],
    scores: list[float],
    pred_label: int,
    tokenizer,
    predict,                  # Callable[[dict], float]  (dict with input_ids etc.)
    ks: list[int],
    repeats: int = 10,
    seed: int = 42,
    modes: tuple[str, ...] = ("signed", "abs"),
) -> tuple[list[dict], dict]:
    """Return per-k/mode rows + skip counters, using model-subword positions."""
```

### Akış (içeride)
1. `model_pieces = tokenizer.tokenize(text)` — model'in gerçek subword'leri.
2. Beklenen: `model_ids = tokenizer(text, add_special_tokens=True).input_ids`
   = `[CLS] + convert_tokens_to_ids(model_pieces) + [SEP]`.
3. `shap_to_model = shap_to_model_index(shap_tokens)` (zaten
   `src/token_alignment.py`'da). Her SHAP pozisyonu için ya `None`
   (boş SHAP token) ya da model subword indeksi (0-tabanlı).
4. **Doğrulama:** `sum(1 for m in shap_to_model if m is not None) ==
   len(model_pieces)`. Değilse **`ValueError` ve örneği skip** — sessiz
   geçme, `n_skipped_alignment` sayacı art.
5. Model-space skorları:
   `scores_model = [0.0] * len(model_pieces)`.
   Her non-None `shap_to_model[i]` için `scores_model[m] = scores[i]`.
6. Eligible pozisyonları = `list(range(len(model_pieces)))` (hepsi; CLS/SEP
   zaten dahil değil). Özel token model_pieces içinde çıkmamalı; çıkarsa
   (ör. UNK) **havuzdan çıkar**:
   `special = set(tokenizer.all_special_tokens)`,
   `eligible = [i for i,p in enumerate(model_pieces) if p not in special]`.
7. `eligible_scores = [scores_model[i] for i in eligible]`.
8. Her `k`, her `mode` için:
   - `k > len(eligible)` → skip sayacı art.
   - `mode="signed"` + `count_positive(eligible_scores) < k` → skip
     (`n_skipped_insufficient_positive`).
   - Yoksa: `top_rel = mask_top_k_indices(eligible_scores, k, mode)`;
     `top_abs = [eligible[i] for i in top_rel]`.
   - Random baseline: `random_baseline_masks(len(eligible), k, repeats,
     seed=seed)` → her mask için `[eligible[i] for i in mask]` ile
     model-space pozisyonlara maple.
   - Her maske için `mask_at_positions(model_ids, positions, tokenizer,
     keep_only=False)` → comprehensiveness; `keep_only=True` →
     sufficiency.
   - `p0 = predict(encoded_from_input_ids(model_ids))` (örnek başına bir
     kez).

### mask_at_positions yardımcısı (mask_eval.py içinde)
```python
def mask_at_positions(
    model_ids: list[int], subword_positions: list[int], tokenizer,
    *, keep_only: bool,
) -> dict:
    """Return encoded dict ready for the model, with subword slots masked.

    model_ids includes CLS/SEP; subword_positions are 0-based over the
    non-special subwords (so offset by 1 when writing into model_ids).
    """
```

- `mask_id = tokenizer.mask_token_id` (None ise `RuntimeError`).
- CLS/SEP id'leri **asla** değiştirilmez.
- `keep_only=True`: subword slot pozisyonları hariç her non-special
  pozisyon `mask_id` olur.
- `keep_only=False`: subword slot pozisyonları `mask_id` olur.
- Dönüş: `{"input_ids": [...], "attention_mask": [...],
  "token_type_ids": [...]}` — predict fonksiyonunun bekledği şekil.
  `attention_mask` tüm pozisyonlar için 1 (CLS/SEP dahil); pad yok çünkü
  trunc yok, tek örnek.

### evaluate_records fonksiyonu
Aynı sözleşme `scripts/faithfulness.py:evaluate_records`'daki gibi; ancak
`load_local_predictor`'ı yeniden kullanır (yeni dosyadan import).

## 3) scripts/faithfulness_v2.py

CLI: `--config`, `--methods shap,lime,attn_cls_last,attn_rollout`
(varsayılan dört), `--sources synthetic,validation`, `--models berturk,electra`,
`--ks 1,2,3`, `--repeats 10`, `--max-examples INT` (smoke için).

Her yöntem için açıklama JSON'larını okur:
- `shap` → `outputs/explanations/<model>/*.json` ve
  `outputs/explanations_val/<model>/*.json`.
- `lime` → `outputs/explanations_lime/<model>/*.json`.
- `attn_cls_last` → `outputs/explanations_attn/<model>/cls_last/*.json`.
- `attn_rollout` → `outputs/explanations_attn/<model>/rollout/*.json`.

Her örnek için `evaluate_example` çağırır.

### Çıktı
- `outputs/faithfulness_v2.csv`: kolonlar
  `source,method,model,id,k,mode,comprehensiveness_score,sufficiency_score,
   comprehensiveness_random_mean,sufficiency_random_mean,p0`.
- `outputs/faithfulness_v2.json`:
  `summary → source → method → model → k → mode →
   {n_examples, n_skipped_insufficient_tokens, n_skipped_insufficient_positive,
    n_skipped_alignment,
    comprehensiveness_score_mean, comprehensiveness_score_ci95,
    sufficiency_score_mean, sufficiency_score_ci95,
    comprehensiveness_random_mean, comprehensiveness_delta_mean,
    comprehensiveness_delta_ci95, sufficiency_delta_mean,
    sufficiency_delta_ci95,
    p0_mean}`.

Attention için yalnızca `mode="abs"` kaydedilir.

### Smoke
`--max-examples N` → çıktılar `outputs/faithfulness_v2_smoke.{csv,json}`.
Codex smoke'u koşturabilir.

## 4) scripts/faithfulness_suff_delta_v2.py

`scripts/faithfulness_suff_delta.py`'nin **birebir aynısı**, tek fark girdi:
- `--input` default `outputs/faithfulness_v2.csv`.
- Çıktılar `outputs/faithfulness_suff_delta_v2.{csv,json}`.

Mümkünse eski scripti **import ederek** reuse et; kopyalama yapma.

## 5) scripts/faithfulness_compare_v1_v2.py

Eski (`outputs/faithfulness.json`) ve yeni (`outputs/faithfulness_v2.json`)
özetleri yan yana koyar. Yalnızca **shap** yöntemi için
(eski dosyada sadece shap var).

Çıktı: `outputs/faithfulness_v1_vs_v2.{csv,json}`.
Kolonlar (CSV): `source,model,k,mode,metric,
v1_mean,v1_ci_lo,v1_ci_hi,v2_mean,v2_ci_lo,v2_ci_hi,
sign_changed,ci_covers_zero_v1,ci_covers_zero_v2`.

`metric` ∈ `{comprehensiveness_delta, sufficiency_delta}`.
`sign_changed` = `sign(v1_mean) != sign(v2_mean)`.
`ci_covers_zero_*` = `lo <= 0 <= hi`.

## 6) Makefile
```make
faithfulness-v2:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/faithfulness_v2.py --config $(CONFIG)

faithfulness-suff-v2:
	$(PY) scripts/faithfulness_suff_delta_v2.py

faithfulness-compare-v1-v2:
	$(PY) scripts/faithfulness_compare_v1_v2.py
```
`help` ve `.PHONY` güncelle. **Mevcut hedefleri değiştirme**.

---

## 7) Testler — Kabul Kriterleri

### tests/test_mask_eval.py

(a) **Maskesiz input_ids == tokenizer(text).input_ids** (tol eşitlik):
```python
def test_unmasked_matches_tokenizer():
    text = "Bu film gerçekten çok güzeldi."
    tk = ...  # local BERTurk cache
    expected = tk(text, add_special_tokens=True)["input_ids"]
    # evaluate_example p0 computation reconstructs model_ids;
    # assert that reconstructed sequence equals expected.
```
BERTurk ve ELECTRA önbellekte yoksa `pytest.skip`.

(b) **p0 == gerçek olasılık** (tol 1e-6):
Küçük bir cümle için `evaluate_example`'ın kaydettiği `p0`, modelin
`tokenizer(text) → model(...)` ile hesapladığı olasılığa eşit.

(c) **k=0 → comprehensiveness 0, sufficiency(keep_only=True) → aslında
tüm pozisyonlar maskelendiği için `p0 − p_all_masked`**. Testte:
`ks=[0]` desteği eklenmeli veya ayrı yardımcı ile `mask_at_positions(
model_ids, [], ..., keep_only=False)` → `p_mask == p0`. Doğrudan k=0 CLI'da
yok; testte yardımcı fonksiyon düzeyinde.

(d) **Özel tokenlar asla maskelenmiyor**:
Sahte tokenizer (CLS/SEP id'leri bilinen); `mask_at_positions` çağrısı
sonrası CLS ve SEP pozisyonları değişmemiş.

(e) **Rastgele baseline aynı pos havuzu**:
`evaluate_example` çağrısında random mask pozisyonları her zaman
`eligible` içinde; CLS/SEP değil; aynı seed deterministic.

(f) **SHAP/LIME/attention aynı fonksiyonu kullanıyor**:
`scripts/faithfulness_v2.py` tek bir `evaluate_example` import eder;
yönteme göre dallanma yok. Testte: her yöntem için monkeypatch sayacı
→ aynı callable.

### tests/test_faithfulness_v2.py
- Alignment başarısızlığında (SHAP non-empty sayısı ≠ model_pieces
  sayısı) → `n_skipped_alignment` artar, hata atmaz.
- Minimal sahte veriyle (tmp_path altında JSON'lar) `main([...])`
  çağrısı → `outputs/faithfulness_v2_smoke.{csv,json}` üretilir
  (yardımcı: tmp için base_dir parametresi).
- Smoke dışı yol: Real outputs dokunulmaz (test env'de skip).

### Baseline testi
- Mevcut 191 passed / 1 skipped **düşmemeli**. Yeni testler eklenecek.

---

## 8) Codex Smoke (önbellek + ağırlıklar hazırsa)
```bash
# Tek örnek, tek yöntem, hızlı:
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/faithfulness_v2.py \
  --config configs/demo.yaml --methods shap --sources synthetic \
  --models berturk --max-examples 1
# Çıktı: outputs/faithfulness_v2_smoke.{csv,json}
```
Tam koşular Codex'in görevi değil.

## 9) Kabul Kriterleri
- `feat/lime-attention` dalında yerel commit(ler).
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q`
  ≥ **191 passed / 1 skipped**.
- `make -n faithfulness-v2 faithfulness-suff-v2 faithfulness-compare-v1-v2`
  kuru koşu hatasız.
- Mevcut `outputs/` dosyalarının SHA-256'sı değişmez (Codex doğrular).
- Mevcut Makefile hedefleri bozulmaz.
- numpy 1.26.4 korunur.
- Mevcut `scripts/faithfulness.py`, `scripts/faithfulness_methods.py`,
  `scripts/faithfulness_suff_delta.py`, `src/faithfulness.py`,
  `src/token_alignment.py` **sözleşmeleri** değişmez (küçük ekleme olabilir
  ama mevcut fonksiyonlar aynı girdiyle aynı çıktıyı üretir).
- Attention için yalnızca `abs` mode kaydedilir; signed var ise açıkça
  reddet.
- Smoke `outputs/faithfulness_v2_smoke.*` yoluna; ana yola yazım
  Codex'in görevi değil.
- HANDOFF'a T012 girdisi: hatanın ölçümü (yukarıdaki tablo), düzeltme
  stratejisi, smoke sonuçları, mevcut dosyaların korunduğu özetlendi.

## 10) Yasak
- Push, --force, dosya silme.
- Mevcut `outputs/` dosyalarına yazma (okuma izinli).
- `make faithfulness`, `make faithfulness-methods`,
  `make faithfulness-suff`, `make train`, `make explain-*`,
  `make stability`, `make method-compare`, `make demo` çalıştırma.
- `pip install`, numpy yükseltme.
- `configs/demo.yaml`'a dokunma.
- Mevcut saf hesap modüllerinin (`src/faithfulness.py`) sözleşmelerini
  değiştirme.

## 11) Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in [
  'src/mask_eval.py',
  'scripts/faithfulness_v2.py',
  'scripts/faithfulness_suff_delta_v2.py',
  'scripts/faithfulness_compare_v1_v2.py',
  'tests/test_mask_eval.py',
  'tests/test_faithfulness_v2.py',
]]; print('syntax ok')"
make -n faithfulness-v2 faithfulness-suff-v2 faithfulness-compare-v1-v2
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
# Smoke (önbellek + ağırlıklar hazırsa):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/faithfulness_v2.py \
  --config configs/demo.yaml --methods shap --sources synthetic \
  --models berturk --max-examples 1
```
