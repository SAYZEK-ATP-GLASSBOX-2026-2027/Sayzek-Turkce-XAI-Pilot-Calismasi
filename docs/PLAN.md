# PLAN — Codex için Sıralı Görev Listesi

Her görev kendi `tasks/T00X-*.md` kartıyla açılır. Aşağıdaki özet, sıra ve
"bitti" ölçütleri içindir. Tam detay görev kartında olur.

## T001 — Ortam kurulumu + sentetik veri
- `requirements.txt` oluştur (transformers, datasets, torch, shap,
  streamlit, scikit-learn, pyyaml, pandas, numpy, pytest).
- `make setup` ile `.venv` kurulup bağımlılıklar yüklenebiliyor olmalı.
- `scripts/make_synthetic.py`: `configs/demo.yaml` okuyup
  `data/synthetic/sentiment_tr.csv` üretir (30–50 satır, ≥15 minimal çift,
  seed=42, kolonlar `id,text,label,pair_id,tag`).
- **Bitti ölçütü:** `make setup` sorunsuz; `make data` → CSV satır sayısı
  30–50 aralığında; `pytest tests/test_synthetic.py -q` yeşil.

## T002 — Model yükleyici + ince ayar + duman testi
- `src/data.py`: winvoker setini indir, Notr'u filtrele, dengeli alt küme al,
  tokenize et.
- `src/modeling.py`: `load_classifier(name) -> (model, tokenizer)`.
- `scripts/train.py`: yaml konfigine göre tek model ince ayarı; `--max-steps`
  ve `--smoke` bayrakları ile 20 adımlık koşu destekli.
- **Bitti ölçütü:** `make test` içindeki 20 adımlık smoke koşusu hatasız
  bitiyor, `outputs/berturk/` altında geçici checkpoint yazılıyor. **Tam
  eğitim Codex tarafından çalıştırılmaz.**

## T003 — SHAP açıklama modülü
- `src/explain.py`: `explain(text, model, tokenizer) -> shap.Explanation`.
- `scripts/explain_demo.py`: örnek cümle için iki modelin ısı haritasını PNG
  olarak `outputs/figures/`'a yazar.
- **Bitti ölçütü:** `pytest tests/test_explain.py -q` yeşil; PNG'ler üretiliyor.

## T004 — Tokenizer karşılaştırma modülü
- `src/tokenizers_compare.py`: `vocab_equal(name_a, name_b) -> bool` ve
  `tokenize_sentence(name, text) -> list[str]`.
- `configs/demo.yaml` içindeki `xlmr.enabled_if_vocab_identical` kuralına
  göre üçüncü modelin açılıp açılmayacağına karar ver.
- **Bitti ölçütü:** `pytest tests/test_tokenizers.py -q` yeşil; sözlük eşitliği
  raporu `outputs/tokenizer_report.json`'a yazılıyor.

## T005 — Streamlit arayüzü
- `app/streamlit_app.py`: cümle girişi → iki (veya üç) modelin tahmini + güven
  skoru + SHAP ısı haritası + tokenizasyon tablosu.
- **Bitti ölçütü:** `make demo` yerelde açılıyor; manuel bir cümle için üç
  panel de dolu geliyor.
