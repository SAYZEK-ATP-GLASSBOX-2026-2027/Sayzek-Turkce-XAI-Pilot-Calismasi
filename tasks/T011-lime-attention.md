# T011 — LIME + Attention Açıklamaları, SHAP ile Aynı Protokol

## Amaç
İki ek "önem skoru" yöntemini (LIME, attention) mevcut SHAP boru hattına
**aynı veri, aynı ince ayarlı ağırlıklar, aynı tokenlar, aynı maskeleme
fonksiyonu, aynı random baseline havuzu** ile eklemek. Dört yöntemi
(SHAP, LIME, attn-cls-last, attn-rollout) tek protokolde karşılaştırmak.

## Dal ve Sahiplik
- Dal: **`feat/lime-attention`** (zaten açık). Yalnızca yerel commit.
  **Push yok, --force yok, silme yok.**
- Sahiplik: Codex yazar — `src/`, `scripts/`, `tests/`, `Makefile`,
  `requirements.txt`. Claude: `docs/`, `configs/demo.yaml`, bu görev kartı.

## Yeniden Eğitim Yok
- Mevcut `outputs/berturk/` ve `outputs/electra/` ince ayarlı ağırlıkları
  kullanılır. `make train`, `make fetch`, `make explain-val` çalıştırılmaz.
- Tam LIME / attention koşularını **insan** `caffeinate -i` ile başlatır.
  Codex yalnızca `--limit` ile smoke test koşturur (aşağıya bak).

## Kritik: Token Hizalaması

SHAP JSON'daki `tokens` listesi `tokenizer.tokenize()` çıktısı **DEĞİL**.
Örnek `outputs/explanations_val/berturk/v001.json`:
- SHAP tokens (len=51): `['', 'ürün ', 'elime ', 'kırık ', ..., 'ede', '##medim', ...]`
- Model `tokenizer.tokenize(text)` (len=49): `['ürün', 'elime', 'kırık', ..., 'ede', '##medim', ...]`

SHAP maskeri baş/sona boşluk/boundary marker (`''`) ekliyor; `##` öneklerini
bazen atıyor ve kelime sonu parçalarına boşluk ekliyor. Boş SHAP token
sayısı = 2; non-empty count = 49 = model token count. **Hizalama kuralı:**
non-empty SHAP indeksleri sırasıyla model subword indekslerine birebir
karşılık gelir.

Dolayısıyla LIME ve attention çıktı dizileri:
- `len(values) == len(shap_tokens)` olmak zorunda.
- SHAP'in boş tokenlarına karşılık gelen değerler `0.0`.
- `valid_token_indices(tokens, tokenizer)` (bkz. `scripts/faithfulness.py:59`)
  zaten `token.strip() and token.strip() not in special` filtresi uyguluyor →
  boş + özel tokenlar maskeleme/faithfulness havuzundan düşüyor. Yeni
  yöntemlerin çıktısı da bu havuza uyumlu olmalı.

## Faithfulness Delta İşaret Kuralları (mevcut koddan teyit)

`scripts/faithfulness.py:178`:
```python
deltas = [row["comprehensiveness_shap"] - row["comprehensiveness_random_mean"] for row in rows]
```
→ **comprehensiveness delta = yöntem_düşüşü − rastgele_düşüşü**. Pozitif =
yöntemin top-k'sı rastgeleden daha fazla düşüş (daha etkili).

`scripts/faithfulness_suff_delta.py:44`:
```python
delta = random - shap
```
→ **sufficiency delta = rastgele_düşüşü − yöntem_düşüşü**. Pozitif =
yöntem top-k'sı tek başına rastgeleden daha az bilgi kaybediyor (daha
yeterli).

Her iki konvansiyon da "pozitif = daha iyi". LIME/attention için aynı
işaret kuralını koru.

## Hedef Sınıf Kuralı
`src/explain.py:43`: `target_index = pred_label if target == "predicted" else target`.
LIME ve attention de `target="predicted"` modunda çalışmalı — modelin
tahmin ettiği sınıfa göre skor üretsin.

---

## Dokunulacak Dosyalar

- `src/lime_explain.py` (yeni)
- `src/attention_explain.py` (yeni)
- `src/token_alignment.py` (yeni — SHAP ↔ model token hizası)
- `scripts/explain_lime.py` (yeni)
- `scripts/explain_attention.py` (yeni)
- `scripts/explain_lime_stability.py` (yeni — iki seed)
- `scripts/faithfulness_methods.py` (yeni — SHAP sonucunu okur; LIME +
  attn için yeniden hesaplar)
- `scripts/method_comparison.py` (yeni)
- `requirements.txt` (güncelle — `lime==0.2.0.1` ve `tifffile<2025` notu)
- `Makefile` (güncelle — yeni hedefler)
- `configs/demo.yaml` (**Claude** günceller; Codex dokunmaz)
- `tests/test_token_alignment.py` (yeni)
- `tests/test_lime_explain.py` (yeni)
- `tests/test_attention_explain.py` (yeni)
- `tests/test_method_comparison.py` (yeni)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `outputs/explanations/`, `outputs/explanations_val/`,
  `outputs/explanation_agreement.*`, `outputs/faithfulness.*`,
  `outputs/stability.*`, `outputs/berturk/`, `outputs/electra/`,
  `outputs/tokenizer_report.json`, `outputs/faithfulness_suff_delta.*`,
  `outputs/explanations_stability/`.
- `src/explain.py`, `src/data.py`, `src/models.py`, `src/finetune.py`,
  `src/validation_sampling.py`, `src/stability_metrics.py`,
  `src/faithfulness.py`, mevcut `scripts/*.py` (yeni hariç),
  `app/*`, `AGENTS.md`, `CLAUDE.md`, diğer `docs/*`, diğer `tasks/*`.

---

## 1) src/token_alignment.py

```python
def shap_to_model_index(shap_tokens: list[str]) -> list[int | None]:
    """Return for each SHAP token position the corresponding model subword index.

    Boundary/empty SHAP tokens map to None. Non-empty SHAP tokens map to
    0..len(non_empty)-1 in order.  Caller is responsible for adding CLS
    offset when indexing model attention tensors.
    """

def align_scores_to_shap(
    shap_tokens: list[str],
    model_subword_scores: list[float],
) -> list[float]:
    """Return a list the same length as shap_tokens.

    Empty SHAP positions get 0.0. Non-empty SHAP positions get the next
    model subword score in order. Raises ValueError if counts mismatch.
    """
```

## 2) src/lime_explain.py

**Kütüphane:** `lime.lime_base.LimeBase`. **Kelime düzeyi LimeTextExplainer
kullanma** — SHAP token alignment için özel pertürbasyon gerekiyor.

Sözleşme:
```python
def explain_lime(
    text: str,
    shap_tokens: list[str],
    model_source: str,
    predict_batch,       # Callable[[list[str_ids]], np.ndarray[N, 2]]
    pred_label: int,
    num_samples: int = 1000,
    random_state: int = 42,
) -> dict:
    """Return a SHAP-schema-compatible dict with method='lime'."""
```

### Akış
1. `eligible = valid_token_indices(shap_tokens, tokenizer)` ile maskelenebilir
   SHAP indekslerini bul.
2. `d = len(eligible)` özellik. **Pertürbasyon örneği** = `d`-uzunluklu
   `{0,1}` vektör; 1 = token tutulur, 0 = **mask_token ile değiştirilir**.
   Rastgele sayı üretici `random_state=42` ile; her örnekte 1-olan sayısı
   `Bernoulli(p=0.5)` değil — LIME'ın standart stratejisi: toplam değiştirilen
   özellik sayısı `random_state.randint(1, d+1)` arasından uniform, sonra o
   sayıda özellik `np.random.choice` ile seçilir. Aynı mantığı
   `lime.lime_base.LimeBase`'in `data_labels_distances` yapısı için uygula.
3. İlk örnek daima "tüm özellikler açık" (orijinal). Son N-1 örnek pertürbasyon.
4. Her pertürbasyon için `mask_and_predict` ile aynı maskeleme yap
   (**scripts/faithfulness.py:65 mask_and_predict'i modül düzeyine taşımak
   yasak** — kopyalama değil, **import** edilmeli; eğer import temiz değilse
   onu `src/`'a taşı — `src/mask_utils.py` yardımcısı eklemene izin var,
   `scripts/faithfulness.py` bunu import etsin, mevcut arayüz korunsun).
5. Mesafe: cosine (LIME varsayılanı). Çekirdek: `exp(-d^2 / kernel_width^2)`,
   `kernel_width = sqrt(d) * 0.75`.
6. `LimeBase(kernel_fn, verbose=False, random_state=random_state).explain_instance_with_data(...)` ile
   ridge regresyon fit → `d` boyutlu coef.
7. Katsayıları `eligible` indekslerine geri haritala, `shap_tokens` hizasına
   `align_scores_to_shap` ile taşı (boş SHAP → 0.0).
8. Prob. hesabı: orijinal örneğin `predict` olasılığı; `prob = p0`,
   `pred_label_name = tokenizer/model.config.id2label[pred_label]`.

### Çıktı
SHAP JSON şeması + `method="lime"` + `num_samples`, `random_state` alanları.

### Batching
`predict_batch(encoded_batch)` CPU/MPS uyumlu olmalı. Batch = 32 örnek
(konfig'ten). Scriptte tek model yüklenir, 1000 pertürbasyon = 32 batch.

### Checkpoint/Resume
Çıktı dosyası varsa atla.

## 3) src/attention_explain.py

İki varyant:

```python
def explain_attention_cls_last(
    text: str,
    shap_tokens: list[str],
    model,          # HF model with output_attentions=True support
    tokenizer,
    pred_label: int,
) -> dict:
    """Last layer, [CLS] row, head average. Special tokens excluded."""

def explain_attention_rollout(
    text: str,
    shap_tokens: list[str],
    model,
    tokenizer,
    pred_label: int,
) -> dict:
    """Abnar & Zuidema rollout: per-layer head mean + 0.5I + 0.5A,
    row-normalize, multiply layers, take [CLS] row."""
```

### Model yükleme
`AutoModelForSequenceClassification.from_pretrained(path,
output_attentions=True, attn_implementation="eager", local_files_only=True)`.
`output_attentions=True` config'te varsa korunur; `attn_implementation="eager"`
**zorunlu** (sdpa/flash attention tensörleri döndürmez).

### Hesap (cls_last)
1. Forward pass; `attentions[-1]` shape `(1, heads, seq, seq)`.
2. Head ortalaması → `(seq, seq)`.
3. `cls_row = avg[0, 1:-1]` ([CLS] satırı, SEP ve [CLS] hariç — gerçekten
   `special_tokens_mask` kullan; sabit hariç tutma).
4. Model subword skorları → `align_scores_to_shap` ile `shap_tokens` hizasına.

### Hesap (rollout)
```
for each layer: A = head_mean(attentions[l])       # (seq, seq)
                A = 0.5 * A + 0.5 * I
                A = A / A.sum(dim=-1, keepdim=True)
rollout = A_L @ A_{L-1} @ ... @ A_1
cls_row = rollout[0, 1:-1]  # after excluding special tokens
```

### Çıktı
SHAP şeması + `method="attn_cls_last"` veya `"attn_rollout"`. Attention
skorları **negatif olmaz** (assert et); faithfulness **yalnızca `abs` mode**.

### Deterministik
Seed gerekmez. `torch.inference_mode()` altında.

## 4) scripts/explain_lime.py

CLI: `--config`, `--models berturk,electra`, `--source {synthetic,validation,both}`
(varsayılan `both`), `--num-samples INT` (yoksa config'ten), `--limit INT`,
`--smoke` (bayrak).

Girdi örnekleri:
- `synthetic`: `data/synthetic/sentiment_tr.csv` + mevcut SHAP tokens
  `outputs/explanations/<model>/<id>.json` → `tokens` alanından al.
  (SHAP tokens'ı yeniden kullanmak hizalamayı garanti eder.)
- `validation`: `outputs/explanations_val/<model>/<id>.json` → `tokens`.

Çıktı: `outputs/explanations_lime/<model>/<id>.json`
(smoke: `outputs/explanations_lime_smoke/<model>/<id>.json`).

Devam edilebilir: hedef dosya varsa atla.

## 5) scripts/explain_attention.py

CLI: `--config`, `--models`, `--source`, `--variants cls_last,rollout`
(varsayılan ikisi), `--limit`, `--smoke`.

Çıktı:
- `outputs/explanations_attn/<model>/<variant>/<id>.json`
- Smoke: `outputs/explanations_attn_smoke/...`

## 6) scripts/explain_lime_stability.py

CLI: `--config`, `--models`, `--seeds 42,43`, `--limit`, `--smoke`.

Girdi: `outputs/explanations_val/<model>/v001..v020.json` → SHAP tokens.
Çıktı: `outputs/explanations_lime_stability/<model>/<seed>/<id>.json`.

İki seed × 20 örnek × 2 model = 80 koşu (num_samples=1000 başına).
Smoke için seed ve id sayısı sınırlanabilir.

## 7) scripts/faithfulness_methods.py

Dört yöntem için faithfulness hesaplar:
- **shap**: `outputs/faithfulness.csv`'den oku, **yeniden hesaplama**.
- **lime**, **attn_cls_last**, **attn_rollout**: ilgili JSON klasöründen
  oku, `mask_and_predict` ile top-k maskeleme + aynı random baseline
  (seed=42, 10 tekrar) hesapla.

- Mode kuralı:
  - lime: hem `signed` hem `abs` (SHAP ile aynı).
  - attn_cls_last ve attn_rollout: yalnızca `abs` (negatif değer yok).
- k ∈ {1,2,3}.
- Bootstrap %95 CI, 1000 tekrar, seed=42.
- SHAP için CSV'deki k/mode satırlarını yeni formata (yöntem kolonu
  eklenmiş) **yeniden şekillendirerek** birleştir; model forward
  çağrısı tekrarı YOK.

Çıktı:
- `outputs/faithfulness_methods.csv`: `source,method,model,id,k,mode,
  comprehensiveness_score,sufficiency_score,
  comprehensiveness_random_mean,sufficiency_random_mean`
- `outputs/faithfulness_methods.json`: hiyerarşik özet
  (`source → method → model → k → mode → {delta_mean, delta_ci95,
   suff_delta_mean, suff_delta_ci95, n_examples, n_skipped_*}`).

SHAP için `comprehensiveness_score` = `comprehensiveness_shap`,
`sufficiency_score` = `sufficiency_shap` (CSV'den direkt).

## 8) scripts/method_comparison.py

CLI: `--config`, `--models`, `--limit`.

Girdiler:
- `outputs/faithfulness_methods.json`
- `outputs/explanations/<model>/<id>.json` (SHAP)
- `outputs/explanations_val/<model>/<id>.json` (SHAP)
- `outputs/explanations_lime/<model>/<id>.json`
- `outputs/explanations_attn/<model>/<variant>/<id>.json`

Hesap:
1. **Model-başına yöntem × k faithfulness** (delta + CI, k=1,2,3): sadece
   `faithfulness_methods.json` özetinden yeniden derle.
2. **Model-başına yöntemler-arası ikili uyum** (validation 100):
   - Her yöntem çifti (shap-lime, shap-attn_cls_last, shap-attn_rollout,
     lime-attn_cls_last, lime-attn_rollout, attn_cls_last-attn_rollout)
     için `src.stability_metrics` → `spearman_abs`, `jaccard_top_k(k=3)`,
     `top1_same` (örnek başına; ortalama rapor).
3. **Yöntem başına BERTurk-ELECTRA uyumu** (validation 100):
   - Her yöntem için iki model arası aynı üç metrik.

Çıktı:
- `outputs/method_comparison.csv`: uzun format
  (`view,model,method_a,method_b,metric,mean,n`).
- `outputs/method_comparison.json`: üç view (`faithfulness`,
  `methods_within_model`, `models_within_method`).

## 9) Makefile
```make
explain-lime:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/explain_lime.py --config $(CONFIG)

explain-attn:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/explain_attention.py --config $(CONFIG)

explain-lime-stability:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/explain_lime_stability.py --config $(CONFIG)

faithfulness-methods:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/faithfulness_methods.py --config $(CONFIG)

method-compare:
	$(PY) scripts/method_comparison.py --config $(CONFIG)
```
`help` ve `.PHONY` güncelle; **mevcut hedefleri değiştirme**.

## 10) configs/demo.yaml (Claude günceller)
```yaml
lime:
  num_samples: 1000
  random_state: 42
  stability_seeds: [42, 43]
  batch_size: 32

attention:
  implementation: eager
  variants: [cls_last, rollout]
```

## 11) requirements.txt
Mevcut dosyaya ekle (başka satır değişmesin):
```
lime==0.2.0.1
tifffile<2025  # Avoid tifffile >=2025 which drops numpy 1.x; needed for lime's scikit-image transitive dep.
```

## 12) Testler

### tests/test_token_alignment.py
- Boş SHAP token'lar None'a maplanır; sırayla non-empty 0..N-1.
- `align_scores_to_shap`:
  - `shap=['','a ','b'], subword_scores=[1.0, 2.0]` → `[0.0, 1.0, 2.0]`.
  - Length mismatch → `ValueError`.

### tests/test_lime_explain.py
- Sahte `predict_batch` (lineer: "iyi" içerir → 0.9, "kötü" → 0.1, mask → 0.5)
  ile `explain_lime` → döngü içinde:
  - `len(values) == len(shap_tokens)`.
  - Boş SHAP token pozisyonlarında `value == 0.0`.
  - Özel/geçersiz SHAP tokenlarında `value == 0.0` (eligible dışı).
  - Aynı `random_state` iki çağrı aynı `values` döndürür.
- `mask_and_predict`'in çağrıldığını monkeypatch sayacıyla doğrula.

### tests/test_attention_explain.py
- Sahte tokenizer + sahte model (PyTorch module) `output_attentions=True`
  ile `attentions` döndürüyor; cls_last ve rollout:
  - Hizalanmış `values` listesi doğru uzunlukta.
  - Hiçbir değer negatif değil.
  - Rollout için her katman satır toplamı 1.0 ± 1e-6.
- Özel tokenlar değerde 0.0.

### tests/test_method_comparison.py
- Küçük sahte JSON kümesi tmp_path altında → `method_comparison` çıktısı
  beklenen anahtarları içerir; metrik hesapları `src.stability_metrics` ile
  tutarlı.

### Koruma testi
`tests/test_method_comparison.py` içinde (veya ayrı):
- `method_comparison.compute(...)` çağrısı çıktıyı
  `outputs/explanations`, `outputs/explanations_val`,
  `outputs/berturk`, `outputs/electra`, `outputs/stability.json`,
  `outputs/faithfulness_suff_delta.*` yollarına yazmaya çalışırsa
  `ValueError("protected explanation artifacts")` fırlatır.
  `scripts/compare_stability.py`'nin koruma listesini genişlet veya
  ortak bir koruma yardımcı fonksiyonu `src/output_guards.py` aç
  (yeni dosya izinli).

## 13) Smoke Koşusu (Codex yapabilir)

Önbellek + ince ayarlı ağırlıklar hazırsa:
```bash
# LIME — tek model, tek örnek, 50 sample (hızlı)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/explain_lime.py \
  --config configs/demo.yaml --models berturk --source validation \
  --limit 1 --num-samples 50 --smoke

# Attention — tek model, tek örnek (çok hızlı)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/explain_attention.py \
  --config configs/demo.yaml --models berturk --limit 1 --smoke
```
Çıktılar `*_smoke/` altına. Gerçek klasörlere dokunulmaz.

Tam koşular Codex'in görevi değil.

## Kabul Kriterleri
- `feat/lime-attention` dalında yerel commit(ler).
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q`
  → **en az 133 passed, 1 skipped** (baseline); yeni testler eklenir, toplam
  artabilir ama **düşmemeli**. Hiçbir skip baseline'daki XLM-R dışına taşmaz.
- `make -n explain-lime explain-attn faithfulness-methods method-compare
  explain-lime-stability` kuru koşu hatasız.
- Codex yalnızca smoke koşturur; gerçek `make train/explain-val/...`
  çalıştırmaz.
- `requirements.txt` yalnızca `lime==0.2.0.1` ve `tifffile<2025` eklenir
  (başka değişiklik yok).
- `configs/demo.yaml` yeni `lime:` ve `attention:` blokları Claude
  tarafından eklendi (Codex dokunmaz).
- Korunan `outputs/` dosyalarının SHA-256'sı değişmez; Codex bunu
  smoke öncesi/sonrası doğrulasın.
- HANDOFF'a T011 girdisi: smoke sonuçları, LIME num_samples gerekçesi,
  attention variant notları, varsa mask fonksiyonundan sapma.

## Yasak
- Push, `--force`, dosya silme.
- `make train`, `make fetch`, `make explain`, `make explain-val`,
  `make compare-expl`, `make faithfulness`, `make stability`,
  `make demo`, `make explain-lime`, `make explain-attn`,
  `make faithfulness-methods`, `make method-compare`,
  `make explain-lime-stability` çalıştırma (smoke hariç).
- `pip install`; ortama hiçbir şey kurma. `lime==0.2.0.1` zaten kurulu.
- numpy sürümünü değiştirmek.
- Korunan `outputs/` dosyalarının üzerine yazmak.

## Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in [
  'src/token_alignment.py',
  'src/lime_explain.py',
  'src/attention_explain.py',
  'scripts/explain_lime.py',
  'scripts/explain_attention.py',
  'scripts/explain_lime_stability.py',
  'scripts/faithfulness_methods.py',
  'scripts/method_comparison.py',
]]; print('syntax ok')"
make -n explain-lime explain-attn explain-lime-stability faithfulness-methods method-compare
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
# İsteğe bağlı smoke (önbellek + ağırlıklar hazırsa):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/explain_lime.py \
  --config configs/demo.yaml --models berturk --source validation --limit 1 --num-samples 50 --smoke
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/explain_attention.py \
  --config configs/demo.yaml --models berturk --limit 1 --smoke
```
