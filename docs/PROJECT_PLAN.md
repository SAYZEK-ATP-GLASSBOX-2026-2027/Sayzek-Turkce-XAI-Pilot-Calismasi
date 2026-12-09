# PROJECT_PLAN — Konu 31: Türkçe LLM Açıklanabilirliği

> Yaşayan belge. Bilinmeyen alanlar **doğrulanacak** olarak işaretlenmiştir.
> Son güncelleme: 2026-12-09.

## 1. Amaç

Türkçe ikili duygu analizinde (olumlu/olumsuz) iki farklı ön-eğitimli
sınıflandırıcının (BERTurk, Türkçe ELECTRA) aynı veriyle ince ayar sonrası
**kararlarını açıklamak** ve açıklama kalitesini ölçmek. Pilot demo:
**Cuma, 11 Aralık 2026**.

## 2. Kapsam Eşlemesi

| Alan | Pilotta var | Pilot sonrası (doğrulanacak) |
|------|-------------|-------------------------------|
| **SHAP** (post-hoc, token-bazlı) | ✅ `src/explain.py` — Text masker + classification pipeline | Kernel/Partition karşılaştırma, max_evals duyarlılığı |
| **LIME** | ❌ | Token bazlı LIME, SHAP ile aynı 100 örnekte karşılaştırma |
| **Attention** | ❌ | Son katman dikkat ağırlıkları (BERT & ELECTRA); SHAP ile Spearman |
| **Sadakat (faithfulness)** | 🟡 T007 ile eklenecek | Comprehensiveness + sufficiency, rastgele taban |
| **İkinci görev** (doğrulanacak) | ❌ | Haber sınıflandırma veya nefret söylemi; aynı iki modelle karşılaştırma |

### 2.1 Pilot Sınırları
- Yalnızca 2 model (üçüncüsü yalnızca tokenizer paneli için).
- 5000 örnekli alt küme; n=500 doğrulama. İstatistiksel güç düşük.
- Tek açıklama yöntemi (SHAP). LIME ve attention sonraya.
- Sadakat ölçütü pilota T007 ile ekleniyor; sonuçlar **yorumlanmayacak**,
  yalnızca raporlanacak (T007 kartında bunu da belirteceğiz).

## 3. İş Kırılım Yapısı (WBS)

| ID | İş paketi | Durum |
|----|-----------|-------|
| T000 | Ajan protokolü & handshake | ✅ |
| T001 | Ortam + sentetik veri | ✅ |
| T002 | Veri + model yükleyici + ince ayar | ✅ |
| T002-r1 | Veri indirici sağlamlaştırma + pyarrow pin | ✅ |
| T003 | SHAP açıklama modülü | ✅ |
| T004 | Tokenizer karşılaştırma | ✅ |
| T005 | Streamlit arayüzü | ✅ |
| T005-r1 | Wilson 95% CI + nötr dil | ✅ |
| T006 | Gerçek doğrulama verisinde açıklama + karşılaştırma | 🟡 planlandı |
| T007 | Sadakat (comprehensiveness / sufficiency) | 🟡 planlandı |
| T008 | Bu belge (PROJECT_PLAN.md) | ✅ |
| T009 | Demo günü provası (doğrulanacak) | ⏳ |
| **Pilot sonrası (doğrulanacak):** | | |
| T010 | LIME eklentisi | ⏳ |
| T011 | Attention tabanlı açıklama | ⏳ |
| T012 | İkinci görev (haber sınıflandırma / nefret söylemi) | ⏳ |

## 4. Risk Kaydı

| ID | Risk | Olasılık | Etki | Azaltma |
|----|------|---------|------|---------|
| R1 | 500 örnekli doğrulama ile model karşılaştırması anlamsız | Yüksek | Orta | Wilson CI + "fark anlamlı değil" uyarısı eklendi (T005-r1). Pilot ötesi: n artırma. |
| R2 | SHAP sonuçları `max_evals`'a duyarlı, gürültülü olabilir | Yüksek | Orta | Pilotta `max_evals=300`; T007 sadakat testi gürültü miktarını açığa çıkaracak. |
| R3 | Sentetik 30 cümle ile yapılan iddiaların genellenmesi | Yüksek | Yüksek | Streamlit alt uyarısı, T006 ile 100 gerçek doğrulama örneği eklenecek. |
| R4 | Mac dizüstü üzerinde eğitim/çıkarım zamanı demoda sorun olur | Orta | Düşük | Ön-hesaplanmış `outputs/explanations/*.json`; canlı SHAP sadece serbest metin için. `make train` önceden koşuldu. |
| R5 | HuggingFace indirmesi demo anında başarısız olursa | Düşük | Yüksek | `HF_HUB_OFFLINE=1` tüm demo akışında; önbellek dolu. |
| R6 | winvoker veri setinde etiket gürültüsü (doğrulanacak) | Doğrulanacak | Orta | T006 çıktılarında hatalı tahminlerin manuel incelemesi; pilot sonrası daha iyi veri. |
| R7 | SHAP API sürüm değişikliği (shap 0.46 → 0.47) | Düşük | Düşük | `requirements.txt` üst sınırı `<0.47`. |
| R8 | Tek değerlendirme metriği (accuracy/F1) açıklama kalitesini ölçmez | Kesin | Orta | T007 sadakat metrikleri bu boşluğu kapatıyor (pilot sonu). |

## 5. Kilometre Taşları

| Tarih | Kilometre taşı | Çıktı |
|-------|---------------|-------|
| 2026-12-09 | Protokol + iskelet + ince ayar + SHAP + Streamlit | T000–T005 tamam, pilot demo çalışır |
| 2026-12-10 | Gerçek veride açıklama + sadakat | T006 + T007 çıktıları; alt tabloda görünür hâle getirme kararı mentor sonrası |
| **2026-12-11** | **Demo günü** | Sunum + Streamlit canlı + fallback ekran görüntüleri |
| 2026-12-18 (doğrulanacak) | Pilot sonrası retrospektif | LIME/attention/ikinci görev yol haritası |

## 6. Veri, Lisans ve Etik

### Veri
- İnce ayar: `winvoker/turkish-sentiment-analysis-dataset`
  (Hugging Face), dengeli 5000'lik alt küme, 10% doğrulama.
- Sentetik test: `data/synthetic/sentiment_tr.csv` — minimal çiftler,
  olumsuzluk/ironi/eklemeli kelime etiketleri. Yalnızca davranış probu.

### Lisans
- Kaynak veri seti: **CC-BY-SA-4.0** → türetilen alt küme ve demo
  çıktıları atıf + aynı lisansla paylaşılmalıdır. Repo'ya ham veri
  commit'lenmiyor (`.gitignore` ile `data/raw/`).
- Kod: lisans **doğrulanacak** (varsayılan MIT veya Apache-2.0 öneririm;
  mentor onayı gerekli).
- Modeller:
  - `dbmdz/bert-base-turkish-cased` — MIT.
  - `dbmdz/electra-base-turkish-cased-discriminator` — MIT.
  - `xlm-roberta-base` — MIT.

### Etik ve Sınırlar
- Model çıktıları duygu tahminidir; ticari karar/otomatik moderasyon için
  bu pilotun kalibrasyonu YETERLİ DEĞİL.
- Veri setinde e-ticaret yorumları ve tweet'ler var → sosyal grup ve
  dil varyasyon önyargıları bulunabilir (**doğrulanacak**).
- Demo'da hiçbir kullanıcı metni saklanmaz; Streamlit yerel çalışır,
  çevrimdışıdır (`HF_HUB_OFFLINE=1`).
- SHAP açıklamaları **modelin ne düşündüğünü** gösterir, **gerçeği**
  değil. Yanlış tahminlerde açıklama da yanlış yönü işaret edebilir.

## 7. Demo Günü Kontrol Listesi (2026-12-11)

**Bir gün öncesi (10 Aralık):**
- [ ] Repo son hâliyle `main` üzerinde; `git status` temiz.
- [ ] `make setup` taze bir ortamda koşturulabiliyor mu test et.
- [ ] `make fetch` + `make train` önbelleği güncel mi (veya skip hâli test).
- [ ] `make test` yeşil (hedef: tüm testler passed, sadece xlmr skip).
- [ ] `outputs/explanations/` 60 JSON mevcut.
- [ ] `outputs/explanations_val/` (T006) 200 JSON mevcut (doğrulanacak).
- [ ] `outputs/faithfulness.json` mevcut (T007).
- [ ] Streamlit uygulamasını lokal'de 2 kez açıp kapat; ilk açılış süresini ölç.
- [ ] Ekran paylaşımı için **yedek ekran görüntüleri** klasörü hazır.

**Demo günü:**
- [ ] İnternet bağlantısı var mı — yoksa bile çalışmalı (ofline mod).
- [ ] Laptop şarjda + `caffeinate -di` (uyku engel).
- [ ] Tarayıcı zoom %125 — arkadakiler okuyabilsin.
- [ ] Terminal fontu büyük, tema kontrastlı.
- [ ] `make demo` terminalde başlatıldıktan sonra tarayıcı `localhost:8501`.
- [ ] **Senaryo akışı:**
  1. s015 ↔ s016 minimal çifti seç (olumsuzluk eki) → iki modelin SHAP farkını göster.
  2. İronili örnek (`tag=irony`) seç → iki model de yanlış tahmin yapıyor mu kontrol et.
  3. Uzun eklemeli örnek (`tag=agglutination`) → tokenizer panelinde ##'li kesimleri göster.
  4. Serbest metin: "Bu film gerçekten çok güzeldi." → canlı SHAP.
  5. Serbest metin: "Beklediğim kadar iyi değildi." → olumsuzluk eki ile canlı SHAP.
  6. Alt metrik tablosunu göster → Wilson CI'ları örtüşüyor, "fark anlamlı değil" vurgusu.
  7. Sadakat (T007) sonucunu göster → **yorum yok, rakamları paylaş**.
- [ ] Sorulara açık yanıt: "Pilot, küçük örneklem, genelleme dışı."
- [ ] Soru-cevapta hazır cevaplar:
  - "Neden iki model aynı sözlüğü paylaşıyor?" → `dbmdz` ailesinden ikisi.
  - "Neden Notr sınıfını attınız?" → ikili sınıflandırma odaklı pilot.
  - "LIME ile karşılaştırdınız mı?" → Hayır, pilot sonrası (R8).
  - "Attention açıklamayı neden eklemediniz?" → Pilot sonrası (R8).

## 8. Açık Sorular (Mentor + Sonraki Sprint)

- [ ] İkinci görev için veri seti seçimi: TR haber (TTC-4900 benzeri?) veya
      Türkçe nefret söylemi veri seti? (doğrulanacak)
- [ ] LIME ile SHAP karşılaştırmasında aynı 100 örnek kullanılmalı mı yoksa
      ayrı mı? (doğrulanacak)
- [ ] Attention head seçimi: son katman ortalama vs. tek head? (doğrulanacak)
- [ ] n'yi artırmak için winvoker'dan daha büyük alt küme vs. farklı Türkçe
      duygu veri seti birleştirme? (doğrulanacak)
- [ ] Repo için nihai açık kaynak lisansı. (doğrulanacak)
