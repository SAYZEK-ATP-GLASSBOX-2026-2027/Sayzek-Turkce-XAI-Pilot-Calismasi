# T003 — SHAP Açıklama Modülü

## Amaç
İnce ayarlı (veya ham) bir Türkçe duygu modelinin, verilen bir cümle üzerindeki
kararını **token bazlı SHAP katkıları** ile açıklamak. Aynı fonksiyon BERTurk
ve ELECTRA ile hiçbir koşul dallanması olmadan çalışmalı. Yöntem sabit:
**`shap.maskers.Text`** + **Hugging Face `pipeline("text-classification")`**.

## Kısıt — ŞU AN
İnsan ayrı bir terminalde **`make train`** çalıştırıyor olabilir. Bu nedenle:
- Codex **ağır** test koşturmaz.
- Testler **çevrimdışı** (`HF_HUB_OFFLINE=1`), tek cümle, `max_evals=20`.
- Testler önbellekte taban model yoksa `pytest.skip`.
- Codex `make explain`, `make train`, `make fetch` çalıştırmaz.

## Dokunulacak Dosyalar (yalnızca bunlar)
- `src/explain.py` (yeni)
- `scripts/explain_synthetic.py` (yeni)
- `tests/test_explain.py` (yeni)
- `Makefile` (güncelle — `explain` hedefi)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `configs/demo.yaml` (Claude güncelledi, `explain` bloğu hazır).
- `src/models.py`, `src/data.py`, `src/finetune.py`, `scripts/train.py`,
  `scripts/fetch_*.py`, `app/`, `data/`, `AGENTS.md`, `CLAUDE.md`, diğer
  `docs/*`, diğer `tests/*`, `tasks/T00[0-2]*`.

## Yapılacak İş

### 1) src/explain.py
Temel sözleşme:

```python
def explain_sentence(
    text: str,
    model_source: str,
    max_evals: int = 300,
    target: str | int = "predicted",
    device: str | None = None,
) -> dict:
    """Return token-level SHAP attributions for a sentiment classifier."""
```

- `model_source`:
  - **Yerel ince ayarlı klasör** (örn. `outputs/berturk`) VEYA
  - **Önbellekteki taban model adı** (örn. `dbmdz/bert-base-turkish-cased`).
  - Yol bir dizinse `local_files_only=True` ile yüklenir; aksi hâlde isim
    olarak değerlendirilir ve `HF_HUB_OFFLINE` değerine saygı gösterilir.
- `AutoTokenizer` + `AutoModelForSequenceClassification` ile yükle, sonra
  `transformers.pipeline("text-classification", model=..., tokenizer=...,
  top_k=None, function_to_apply="softmax")` kur.
- SHAP: `shap.Explainer(pipeline, masker=shap.maskers.Text(tokenizer))`.
  `max_evals` parametresi kullanıcıdan alınır.
- `target`:
  - `"predicted"` → modelin tahmin ettiği sınıfın değerleri.
  - `0` veya `1` → sabit sınıf endeksi.
- Tahmin: pipeline çıktısından argmax etiketi ve ilgili olasılık.
- **Dönen sözlük (JSON serileşebilir):**
  ```json
  {
    "model_source": "outputs/berturk",
    "text": "...",
    "tokens": ["Bu", " film", "i", ...],
    "values": [0.12, -0.05, 0.03, ...],
    "pred_label": 1,
    "pred_label_name": "Positive",
    "prob": 0.92,
    "target": "predicted",
    "max_evals": 300
  }
  ```
- **Değişmez (invariant):** `len(tokens) == len(values)`. Eğer SHAP bir
  başlangıç/bitiş marker'ı üretirse ya ikisi de tutulur ya da ikisi de
  elenir — sayı eşitliği korunur.

### 2) scripts/explain_synthetic.py
- CLI: `--config configs/demo.yaml`, `--models berturk,electra` (varsayılan),
  `--max-evals INT` (yoksa config'ten oku).
- Giriş: `data/synthetic/sentiment_tr.csv`.
- Her model için `configs/demo.yaml` → `models.<key>.output_dir` yoluna bak;
  klasör varsa onu `model_source` olarak kullan, yoksa `models.<key>.hf_name`
  ile taban modelini kullan (bunu stdout'a bildir).
- Çıktı: `outputs/explanations/<model_key>/<id>.json` (sentetik CSV'deki `id`
  kolonu dosya adını belirler).
- Her JSON §1'deki şema ile tam uyumlu olmalı.
- Çıktı dizini yoksa oluşturulur.
- Betik idempotent değil: her koşuda üzerine yazar.

### 3) Makefile
Mevcut hedeflere **ekle** (sırayı koru, diğer hedefleri değiştirme):
```make
explain:
	$(PY) scripts/explain_synthetic.py --config $(CONFIG)
```
`help` satırını da güncelle: `setup | data | fetch | smoke | train | test | explain | demo | clean`.

### 4) tests/test_explain.py
- `tests/conftest.py`'teki `hf_cache_has` yardımcısını yeniden kullan
  (dahili yoldan import edebilirsin: `from conftest import hf_cache_has`).
- `test_explain_contract`:
  - Önbellekte `dbmdz/bert-base-turkish-cased` yoksa **skip**.
  - Tek kısa Türkçe cümle (örn. "Bu film harikaydı.") ile
    `explain_sentence(..., max_evals=20, target="predicted")` çağır.
  - Beklenenler:
    - Dönen `dict` tam olarak §1'deki anahtarları içerir.
    - `len(tokens) == len(values)` ve ikisi de boş değil.
    - `pred_label in {0, 1}`, `0.0 <= prob <= 1.0`.
    - `values` liste ve her eleman `float`.
- Test **tek model** ve **tek cümle** üzerinde çalışmalı; CPU'da ~10-30
  saniyeden uzun sürmemeli (max_evals=20 bunu garantiler).
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` ortamında çalışır. `conftest.py`
  zaten bu env değişkenlerini erken ayarlıyor.

## Kabul Kriterleri
- Yukarıdaki dört dosya oluştu + Makefile güncellendi.
- Söz dizimi: `python3 -c "import ast; [ast.parse(open(p).read()) for p in
  ['src/explain.py','scripts/explain_synthetic.py','tests/test_explain.py']]"`
  başarılı.
- `make -n explain` kuru koşu hatasız.
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -q`:
  - Önbellek yoksa `test_explain_contract` skip; diğer testler eski
    sonuçlarını korur.
  - Hiçbir test başarısız olmaz.
- Yeni dosyalar ağa çıkmaz; `load_dataset`, `huggingface_hub.snapshot_download`
  gibi çağrılar yok.
- `docs/HANDOFF.md` başına T003 girdisi eklendi.

## Yasak
- `make explain`, `make train`, `make fetch`, `make smoke`, `pip install`
  çalıştırma.
- `configs/demo.yaml`'a dokunma.
- Diğer modüllere (`src/models.py` vs.) dokunma; gerekliyse HANDOFF'a
  `NEEDS_REVIEW` yaz, dokunma.
- Dosya silme veya `git push`.

## Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in ['src/explain.py','scripts/explain_synthetic.py','tests/test_explain.py']]; print('syntax ok')"
make -n explain
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -q
```
