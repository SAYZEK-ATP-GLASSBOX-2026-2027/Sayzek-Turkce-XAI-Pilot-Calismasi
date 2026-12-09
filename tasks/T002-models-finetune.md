# T002 — Model Yükleyici + İnce Ayar Kodu + Duman Testi

## Amaç
İki Türkçe ön-eğitimli modelin (**BERTurk** ve **ELECTRA**) **aynı veri, aynı
hiperparametre, aynı seed** ile ince ayarlanmasını sağlayan kodu yaz. Üçüncü
model `xlm-roberta-base` yalnızca tokenizer karşılaştırması için indirilir
(eğitimi T004 kararına bağlı).

**Önemli:** Bu görevde ağ erişimi gerektiren hiçbir komutu Codex ÇALIŞTIRMAZ.
Codex yalnızca kodu yazar ve `HF_HUB_OFFLINE=1` ile çevrimdışı birim testlerini
koşturur. `make fetch`, `make train` ve `pip install` **insan** tarafından
ayrı bir terminalde yürütülecek (bkz. `AGENTS.md` §4.1).

## Dokunulacak Dosyalar (yalnızca bunlar)
- `scripts/fetch_finetune_data.py` (yeni)
- `scripts/fetch_models.py` (yeni)
- `scripts/train.py` (yeni veya güncelle — T001'de yoksa yeni)
- `src/data.py` (yeni)
- `src/models.py` (yeni)
- `src/finetune.py` (yeni)
- `src/__init__.py` (yeni, boş olabilir)
- `tests/test_models.py` (yeni)
- `tests/test_finetune_smoke.py` (yeni)
- `tests/conftest.py` (yeni — önbellek kontrol yardımcısı)
- `Makefile` (güncelle — `fetch`, `smoke`, `train` hedeflerini ekle/sabitle)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `configs/demo.yaml` (yeterli; değişiklik gerekirse HANDOFF'a NEEDS_REVIEW
  yaz, dokunma).
- `docs/DEMO_SPEC.md`, `docs/PLAN.md`, `AGENTS.md`, `CLAUDE.md`, `README.md`,
  `meetings/`, `app/`, `data/synthetic/`, `.gitignore`.
- Mevcut `data/raw/.gitkeep`, `tasks/*`.

## Yapılacak İş

### 1) scripts/fetch_finetune_data.py (indirici — insan çalıştırır)
- Hedef veri seti: **`winvoker/turkish-sentiment-analysis-dataset`**, lisans
  **CC-BY-SA-4.0**. Üç sınıftan (Positive/Negative/Notr) yalnızca Positive→1
  ve Negative→0 kullanılır (Notr düşürülür).
- `configs/demo.yaml` okunur; `finetune_data.samples_per_class` oranına göre
  **dengeli** bir alt küme (train ve validation için) üretilir, seed=42.
- Çıktı: `data/raw/winvoker_tr_sentiment/{train,validation}.parquet` (veya
  JSONL — seçimini scriptin başında yorum olarak açıkla).
- CLI: `--config configs/demo.yaml`.
- Betik, HF datasets'ten `load_dataset(...)` ile iner; ağ gerekir, bu yüzden
  **Codex çalıştırmaz**. Betik idempotent olmalı: çıktı varsa yeniden
  indirmez, yalnızca sınıflandırır.

### 2) scripts/fetch_models.py (indirici — insan çalıştırır)
- `configs/demo.yaml` içindeki üç model adını okur ve her biri için **hem
  tokenizer hem model** ağırlıklarını Hugging Face önbelleğine indirir:
  - `dbmdz/bert-base-turkish-cased`
  - `dbmdz/electra-base-turkish-cased-discriminator`
  - `xlm-roberta-base` (yalnızca tokenizer indirilmesi yeterli; parametre
    ile `--tokenizer-only` desteği ekle).
- `AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)`
  ve `AutoTokenizer.from_pretrained(name)` çağrılarıyla önbellek doldurulur.

### 3) src/models.py
- Fonksiyon: `load_classifier(name: str) -> (model, tokenizer, device)`.
- `num_labels=2`, `AutoModelForSequenceClassification` ile yükler.
- Cihaz seçimi: `mps` varsa `mps`, yoksa `cpu` (CUDA'yı da tercih et, varsa).
- `HF_HUB_OFFLINE=1` ortamında da çalışmalı (`local_files_only=True` yolu).

### 4) src/data.py
- `load_finetune_splits(config) -> (train_ds, val_ds)`:
  `data/raw/winvoker_tr_sentiment/*` içinden okur.
- `tokenize(dataset, tokenizer, max_length) -> tokenized_dataset`:
  `padding="max_length"` değil, dinamik; `truncation=True`, `max_length=64`.

### 5) src/finetune.py
- Fonksiyon: `finetune(model_key: str, config: dict, max_steps: int | None,
  smoke: bool) -> dict` (metrikler).
- `transformers.Trainer` kullan; `TrainingArguments` içinde `seed=42`,
  config'teki lr/batch/epoch/warmup değerleri.
- `smoke=True` iken: `max_steps=20`, `save_strategy="no"`,
  `eval_strategy="no"`, `logging_steps=5`, çıktı
  `outputs/<model_key>/smoke/` (gitignore).
- Normal modda: `outputs/<model_key>/` altına checkpoint ve metrikler
  (accuracy, macro-F1).
- `set_seed(42)` her koşunun başında.

### 6) scripts/train.py
- CLI: `--config`, `--model {berturk,electra,xlmr}`, `--max-steps INT`,
  `--smoke` (bayrak).
- `src.finetune.finetune(...)` çağırır ve sonucu stdout'a JSON olarak yazar.

### 7) Makefile hedefleri
Mevcut `train` hedefini sabitle ve yenilerini ekle:

```make
fetch:
	$(PY) scripts/fetch_finetune_data.py --config $(CONFIG)
	$(PY) scripts/fetch_models.py --config $(CONFIG)

smoke:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/train.py --config $(CONFIG) --model berturk --max-steps 20 --smoke
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  $(PY) scripts/train.py --config $(CONFIG) --model electra --max-steps 20 --smoke

train:
	$(PY) scripts/train.py --config $(CONFIG) --model berturk
	$(PY) scripts/train.py --config $(CONFIG) --model electra
```

`test` hedefini güncelle: pytest + `make smoke` çağırmasın, yalnızca pytest.

### 8) tests/
- `tests/conftest.py`: `hf_cache_has(model_name)` yardımcısı — modelin HF
  cache'inde olup olmadığını kontrol eder (yoksa testler `pytest.skip`).
- `tests/test_models.py`:
  - `load_classifier("dbmdz/bert-base-turkish-cased")` döndüğü modelde
    `config.num_labels == 2`.
  - Önbellek yoksa **skip**.
- `tests/test_finetune_smoke.py`:
  - Çok küçük sahte verinin (örn. 8 örnek) üzerinde 1-2 adımlık bir Trainer
    koşusunu tamamlar; döndürülen metrikler sözlük olmalı.
  - Önbellek yoksa **skip**.
  - `HF_HUB_OFFLINE=1` altında çalışmalı.
- Testler **hiçbir ağ çağrısı yapmaz**.

## Kabul Kriterleri
- Yukarıdaki tüm yeni dosyalar oluştu; Python modülleri **import edilebilir**
  (söz dizimi ve import grafiği geçerli). Codex bunu `python -c "import ..."`
  ile doğrular.
- `make fetch`, `make smoke`, `make train` hedefleri Makefile'de tanımlı ve
  sözdizimsel olarak doğru (`make -n` kuru çalışma hatasız).
- `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_models.py
  tests/test_finetune_smoke.py -q` koşusu:
  - Önbellek yoksa tüm testler **skip** olarak işaretlenir (başarısız
    değil).
  - Önbellek varsa testler **geçer**.
- Codex `make fetch`, `make smoke`, `make train`, `pip install` veya herhangi
  bir ağ çağrısı YAPMAZ. Önbellek eksikliği durumunda HANDOFF'a `NEEDS_HUMAN`
  yazar.
- `docs/HANDOFF.md` **başına** T002 girdisi eklenir:
  - Tarih · ajan · durum (`DONE` / `NEEDS_REVIEW` / `NEEDS_HUMAN`).
  - Yapılan özet, açık kalanlar, insanın koşturması gereken komutlar.

## Çalıştırılacak Hedef / Doğrulama (Codex yapar)
```bash
# Söz dizimi ve import grafiği
.venv/bin/python -c "import src.models, src.data, src.finetune"  \
  || python3 -c "import src.models, src.data, src.finetune"
make -n fetch smoke train
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python -m pytest tests/test_models.py tests/test_finetune_smoke.py -q \
  || HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest \
       tests/test_models.py tests/test_finetune_smoke.py -q
```
`.venv` yoksa sistem python'u ile dene; iki koşu da başarısız olursa
HANDOFF'a `NEEDS_HUMAN` ile sebep yaz.

## Yasak
- `pip install`, `make setup`, `make fetch`, `make train` çalıştırma.
- `data/raw/` altına gerçek veri indirmek için ağa gitme.
- Herhangi bir dosya silme veya `git push`.
