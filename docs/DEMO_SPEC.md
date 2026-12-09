# DEMO_SPEC — Konu 31 Demo Spesifikasyonu

## 1. Görev
Türkçe metinlerde **ikili duygu analizi** (olumlu / olumsuz) ve bu kararların
**açıklanabilirliği** (SHAP ısı haritası). Demo tarihi: **Cuma, 11 Aralık 2026**.

## 2. Modeller
Her ikisi de **ham, önceden eğitilmemiş sınıflandırıcı** modellerdir.
`AutoModelForSequenceClassification` ile `num_labels=2` olarak yüklenip
**aynı veri, aynı hiperparametre, aynı seed** ile sıfırdan ince ayarlanacak
(adil karşılaştırma).

| Takma ad | Hugging Face adı | Mimari |
|----------|------------------|--------|
| `berturk` | `dbmdz/bert-base-turkish-cased` | BERT base cased |
| `electra` | `dbmdz/electra-base-turkish-cased-discriminator` | ELECTRA base |

### Tokenizer görünümü
Her iki model `dbmdz` sözlüğünü paylaştığı için muhtemelen **aynı WordPiece
sözlüğüne** sahiptir. T004'te `tokenizer.get_vocab()` ile doğrulanır. Sözlükler
**aynıysa** üçüncü model olarak farklı bir ailenin temsilcisi eklenir:

| Takma ad | Hugging Face adı | Not |
|----------|------------------|-----|
| `xlmr` | `xlm-roberta-base` | SentencePiece BPE — vocab farklı olmalı |

Sözlükler farklı çıkarsa üçüncü modele gerek yoktur; yalnızca iki model
karşılaştırılır.

## 3. Veri

### 3.1 İnce ayar verisi (gerçek, Türkçe)
- **Kaynak:** `winvoker/turkish-sentiment-analysis-dataset` (Hugging Face).
- **Lisans:** **CC-BY-SA-4.0** (atıf + aynı lisansla paylaşım).
- **Orijinal sınıflar:** Positive / Negative / **Notr**. Biz **Notr sınıfını
  filtreliyoruz**; yalnızca Positive→1 ve Negative→0 kullanılır.
- **Örneklem:** dengeli alt küme, sınıf başına **≈2000 train + ≈500 val**
  (toplam ≈5000). Mac dizüstüde 2 epoch ve `max_len=64` ile makul sürede biter.
- **Seed:** 42 (örnekleme, split, eğitici).
- **Kesin kullanılacak adın ve lisansın `docs/HANDOFF.md`'ye yazılması Codex
  görevidir** (T001).

> **Not:** Sentetik veriyle **eğitim yapılmaz**. Sentetik veri yalnızca
> davranış testindedir (3.2).

### 3.2 Test verisi (sentetik, davranış probları)
Dosya: `data/synthetic/sentiment_tr.csv`
Kolonlar: `id,text,label,pair_id,tag`

- 30–50 cümle.
- **En az 15 minimal çift:** aynı `pair_id` altında bir olumlu + bir olumsuz
  (örn. "Bu film harikaydı, beğendim." ↔ "Bu film berbattı, beğenmedim.").
- Türkçeye özgü olgular için `tag` etiketleri:
  - `negation` — olumsuzluk eki (`-me/-ma`, `değil`).
  - `irony` — ironi / tersine anlam.
  - `agglutination` — uzun eklemeli kelime (örn. "yapabileceklerimizden").
- `label`: `1`=olumlu, `0`=olumsuz.
- Üretim seed'i **42**, elle gözden geçirilir.

## 4. Eğitim Hiperparametreleri (iki model için aynı)
- Optimizer: AdamW, lr=`2e-5`, weight_decay=`0.01`.
- Batch size: 16 (train), 32 (eval).
- Epoch: 2.
- `max_length`: 64.
- Warmup ratio: 0.1.
- Seed: 42 (NumPy, PyTorch, `transformers.set_seed`).
- Değerlendirme: validation seti üzerinde accuracy + macro-F1.
- Eğitim çıktıları: `outputs/<takma_ad>/` (gitignore).

## 5. Açıklama (SHAP)
- `shap.Explainer` + `shap.maskers.Text` (tokenizer tabanlı).
- Her iki model için aynı giriş cümlesi üzerinde çalıştırılır.
- Streamlit'te **yan yana ısı haritası** olarak gösterilir (olumlu sınıfa
  katkı).

## 6. Arayüz (Streamlit)
Tek sayfa, üç panel:
1. **Giriş:** kullanıcı Türkçe cümle girer.
2. **Tahminler:** her modelin etiket + güven skoru.
3. **Açıklama:** her modelin SHAP ısı haritası, yan yana.
4. **Tokenizer:** cümlenin her modeldeki token parçalanışı.

## 7. Kabul Kriterleri (Makefile)
Aşağıdaki hedefler **hatasız** tamamlanır:
- `make setup` — venv, bağımlılıklar.
- `make data` — sentetik CSV üretilir; gerçek veri HF'den indirilip
  `data/raw/` altına alt küme olarak kaydedilir.
- `make train` — iki model (ve gerekirse üçüncü) için ince ayar; **insan tarafından
  ayrı terminalde** çalıştırılır (bkz. §8).
- `make test` — unit testler + 20 adımlık eğitim duman testi.
- `make demo` — Streamlit arayüzünü başlatır.

## 8. Yürütme Kuralı — Önemli
**Tam `make train` koşusu Codex `exec` üzerinden ÇALIŞTIRILMAZ.**
- Codex yalnızca kodu yazar ve **20 adımlık duman testi** ile doğrular.
- Tam eğitim, insan geliştiricinin ayrı bir terminalinde çalıştırılır.
- Bu kural `AGENTS.md` §4'e de işlenmiştir.
