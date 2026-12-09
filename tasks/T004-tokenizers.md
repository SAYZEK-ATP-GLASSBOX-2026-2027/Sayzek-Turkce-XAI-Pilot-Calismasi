# T004 — Tokenizer Karşılaştırma Modülü

## Amaç
Demo'nun "tokenizer görünümü" panelinin veri temelini üret. İki `dbmdz` Türkçe
modelinin WordPiece sözlükleri büyük ihtimalle **özdeştir**; bu varsayımı kod
ile doğrula. Eğer özdeşse üçüncü model (`xlm-roberta-base`,
SentencePiece/BPE) **farklı bir aile** olduğu için karşılaştırmaya eklenir.

## Dokunulacak Dosyalar (yalnızca bunlar)
- `src/tokenizers_compare.py` (yeni)
- `scripts/compare_tokenizers.py` (yeni)
- `tests/test_tokenizers.py` (yeni)
- `Makefile` (güncelle — `tokenizers` hedefi)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `configs/demo.yaml` (gerekirse HANDOFF'a `NEEDS_REVIEW` yaz, dokunma).
- `src/explain.py`, `src/models.py`, `src/data.py`, `src/finetune.py`,
  `scripts/*` (yeni script hariç), `app/`, `data/`, `AGENTS.md`, `CLAUDE.md`,
  diğer `docs/*`, diğer `tests/*`, diğer `tasks/*`.

## Yapılacak İş

### 1) src/tokenizers_compare.py

Üç fonksiyon, hepsi çevrimdışı yüklenebilir (`local_files_only=True` yolu):

```python
def load_vocab(name: str) -> dict[str, int]:
    """Return tokenizer.get_vocab() for a cached model name or local directory."""

def vocab_equal(name_a: str, name_b: str) -> bool:
    """True iff both tokenizers map the exact same string set to the same ids."""

def tokenize_sentence(name: str, text: str) -> list[str]:
    """Return the readable token pieces for `text` under the given tokenizer."""
```

Ayrıntılar:
- `load_vocab`: `AutoTokenizer.from_pretrained(name, local_files_only=True)`
  çağrısı sonrası `tokenizer.get_vocab()` döner. Girdi yerel dizin olsa da
  önbellekteki HF adı olsa da çalışır.
- `vocab_equal`: iki sözlüğün **eleman eleman** karşılaştırması
  (string → id eşlemesi tamamen aynı mı). Sözlük boyutları farklıysa veya
  tek bir anahtar bile farklı id'ye haritalanıyorsa `False`.
- `tokenize_sentence`: `tokenizer.tokenize(text)` kullan. Bu, BERT WordPiece
  için `##` öneki, SentencePiece için `▁` öneki verir — ham çıktıyı aynen
  döndür, güzelleştirme yapma (Streamlit katmanı yapar).

### 2) scripts/compare_tokenizers.py
- CLI: `--config configs/demo.yaml`.
- Konfig'ten üç model adını oku: `berturk`, `electra`, `xlmr`.
- `berturk` ve `electra` için **vocab_equal** sonucunu hesapla.
- Sonuç JSON dosyası `outputs/tokenizer_report.json`:
  ```json
  {
    "berturk_vs_electra": {
      "vocab_equal": true,
      "sizes": {"berturk": 32000, "electra": 32000}
    },
    "third_model_enabled": true,
    "third_model": "xlmr",
    "samples": [
      {
        "id": "s001",
        "text": "...",
        "berturk": ["Bu", "film", "##i", ...],
        "electra": [...],
        "xlmr": [...]
      }
    ]
  }
  ```
- `third_model_enabled`: `configs/demo.yaml` → `models.xlmr.enabled_if_vocab_identical`
  değeri `True` **ve** `berturk == electra` ise `True`.
- Örnekler: `data/synthetic/sentiment_tr.csv` ilk **5 satır** (başlık hariç)
  üzerinden her modelin `tokenize_sentence` çıktısı.
- Çıktı klasörünü (`outputs/`) gerekirse oluştur.
- Stdout'a özet yazdır: "berturk == electra vocab: True/False · vocab size:
  N · third model: xlmr enabled/skipped".

### 3) Makefile
```make
tokenizers:
	$(PY) scripts/compare_tokenizers.py --config $(CONFIG)
```
`help` ve `.PHONY` satırlarını da güncelle. Diğer hedeflere dokunma.

### 4) tests/test_tokenizers.py
- `tests/conftest.py`'tan `hf_cache_has` import et.
- `test_vocab_equal_dbmdz`:
  - BERTurk ve ELECTRA önbellekte yoksa **skip**.
  - `vocab_equal("dbmdz/bert-base-turkish-cased",
    "dbmdz/electra-base-turkish-cased-discriminator") is True`.
  - Bu varsayım yanlışsa test başarısız olur ve DEMO_SPEC §2 revize edilmelidir
    (Codex bunu başarısızlık durumunda HANDOFF'a `NEEDS_REVIEW` yazsın).
- `test_vocab_not_equal_xlmr`:
  - BERTurk ve XLM-R önbellekte yoksa **skip**.
  - `vocab_equal("dbmdz/bert-base-turkish-cased", "xlm-roberta-base") is False`.
- `test_tokenize_sentence_returns_list`:
  - BERTurk önbellekte yoksa **skip**.
  - `tokenize_sentence("dbmdz/bert-base-turkish-cased", "Bu film harikaydı.")`
    boş olmayan `list[str]` döner.

## Kabul Kriterleri
- Yeni dosyalar oluştu, Makefile güncellendi.
- Söz dizimi AST başarılı.
- `make -n tokenizers` kuru koşu hatasız.
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -q`:
  - Önbellek dolu olduğundan tüm testler geçer (BERTurk + ELECTRA + XLM-R
    tokenizer önbellekte).
- `make tokenizers` çalıştırıldığında `outputs/tokenizer_report.json`
  yukarıdaki şema ile üretilir — Codex bu komutu da **koşabilir**, çünkü
  ağ gerektirmez, hızlıdır (<30 sn), ve `make train` işini bozmaz.
  Koşamazsa HANDOFF'a NEEDS_HUMAN yaz.
- HANDOFF'a T004 girdisi eklendi.

## Yasak
- `make fetch`, `make train`, `make smoke`, `make explain`, `pip install`
  çalıştırma.
- `configs/demo.yaml`'a dokunma.
- Dosya silme veya `git push`.

## Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in ['src/tokenizers_compare.py','scripts/compare_tokenizers.py','tests/test_tokenizers.py']]; print('syntax ok')"
make -n tokenizers
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/compare_tokenizers.py --config configs/demo.yaml
cat outputs/tokenizer_report.json | head
```
