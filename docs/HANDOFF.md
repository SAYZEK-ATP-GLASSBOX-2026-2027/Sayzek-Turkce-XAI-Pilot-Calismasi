## 2026-12-12 · Codex · T011 · NEEDS_REVIEW
Yapılan: src/{token_alignment,lime_explain,attention_explain,explanation_runtime,output_guards}.py, beş yeni scripts/ betiği, altı tests/ dosyası ve Makefile hedefleri eklendi; requirements.txt'ye yalnızca lime==0.2.0.1 ve tifffile<2025 eklendi. SHAP CSV'si yeniden hesaplanmadan birleştirilir; iki delta işareti, seed=42/10 rastgele tekrar/1000 bootstrap, attention abs kuralı ve üç karşılaştırma görünümü korunur.
Doğrulama: Başlangıç 133 geçti/1 atlandı; son çevrimdışı pytest 191 geçti/1 atlandı (yalnızca mevcut XLM-R); AST, make -n ile beş hedef ve git diff --check başarılı. 260 mevcut SHAP kaydında model/token sayısı hizalı, 1545 mevcut SHAP CSV satırı kaynak/model bazında uygunluk sayaçlarıyla tutarlı; korunan 372 dosyanın birleşik SHA-256 özeti b486b0a2e341b164c8b8dc3caf73cc506c0115f5a1b12fa9f4a933ad99eaca7d ve configs/demo.yaml değişmedi; numpy=1.26.4 korundu.
Smoke: Yalnızca BERTurk LIME validation v001, --limit 1 --num-samples 50 --smoke; attention sentetik s001 ve validation v001 için ayrı --limit 1 --smoke koşuları çalıştı, iki varyant tek eager/output_attentions=True forward paylaşır. Beş JSON yalnızca *_smoke/ altında; 51/9 token uzunluğu, boşlarda 0.0 ve attention negatif olmama doğrulandı. Varsayılan LIME 1000 örnek, smoke 50 örnekle kısa işlev kontrolü; 50 örneklik sonuçlar tam analiz için kullanılmamalı.
Açık/risk: mask_and_predict ve valid_token_indices scripts.faithfulness'tan import edildi, kopyalama/değişiklik/sapma yok. Mevcut ham SHAP-parçası kodlamasında v001 maskesiz LIME satırı p=0.0561638474, kaynak SHAP p=0.9948585033; p0 farkı ham parçaların doğrudan sözlüğe çevrilmesinden gelir ve incelemede değerlendirilmelidir (eşleştirilmiş iki deltada p0 cebirsel olarak iptal olur). Yerel commit oluşturulamadı: git add, sandbox .git/index.lock yazım engeline takıldı; yükseltilmiş izin isteği de “approval request failed” yanıtıyla başarısız oldu. Ağ/kurulum/indirme, tam analiz, eğitim, push ve silme yapılmadı; tam koşular insana, inceleme Claude'a bırakıldı.

## 2026-12-11 · Claude · DECK · DONE
Yapılan: docs/presentation/build_deck.py — 10 slayt 16:9 PPTX üretici; tüm sayılar outputs/ dosyalarından okunur, elle yazılmaz. Sayı doğrulaması: 32 assert ±0.001 toleransla geçti (BERTurk/ELECTRA acc, F1, Wilson GA; sentetik 28/30 ve 27/30; uyum 97/100 + Spearman/Jaccard/top-1; stabilite 4 karşılaştırma; sadakat validation signed delta_mean + CI95 6 kayıt). python-pptx 1.0.2 yalnızca .venv'e kuruldu (requirements.txt dokunulmadı). soffice bulunamadı → PDF ve slayt PNG render edilemedi; metin boyutları başlık 40-44pt, gövde 18-24pt tutuldu, taşma otomatik doğrulanamadı — insan gözle kontrol etmeli.
Çıktı: docs/presentation/SAYZEK_Konu31_Demo_Sunumu.pptx (67 KB). docs/presentation/screens/ boş olduğundan slayt 5 görsel yer tutucusu eklenmedi.

## 2026-12-10 · Codex · AUDIT · hata=YOK · NEEDS_REVIEW
Bulgu: A — Rastgele havuzda özel token sızıntısı bulunmadı; örnekleme [0, len(eligible)) aralığında, rastgele ve SHAP seçimleri aynı eligible listesine haritalanıyor. A uygulama kodu değiştirilmedi; istenen üç regresyon testi tests/test_faithfulness.py içine eklendi.
Kanıt: src/faithfulness.py:49-60 örnekleme; scripts/faithfulness.py:59-62 all_special_tokens filtresi, :127-128 ortak havuz, :145-153 ve :159-161 iki seçimin aynı mask_and_predict üzerinden comprehensiveness/sufficiency hesabı.
Yapılan: B/C için scripts/{faithfulness_suff_delta,update_stability_reference}.py ve tests/{test_faithfulness_suff_delta,test_update_stability_reference}.py eklendi; Makefile'a faithfulness-suff ve stability-reference hedefleri, help/PHONY girdileri eklendi.
B gerçek veri: 1545 eşleştirilmiş satır, 24 grup; delta_suff=random−SHAP, bootstrap=1000, seed=42; outputs/faithfulness_suff_delta.{csv,json} oluşturuldu, CSV/JSON tutarlılığı ve grup hesapları doğrulandı.
C gerçek veri: v001–v020, n=20, skipped_mismatched_tokens=0; Spearman=0.44880931923644657, Jaccard top-3=0.52, top-1 eşleşme=0.7. Yalnızca outputs/stability.json reference_from_t006_300_vs_300 alanı atomik güncellendi; diğer alanlar ve hedef alan öncesindeki baytlar aynı kaldı.
Doğrulama: Hedef pytest 65 geçti; tam pytest, MetaPathFinder ile gerçek torch/transformers/shap importları engellenerek 122 geçti / 12 atlandı (11 model bağımlılığı, 1 eksik XLM-R önbelleği); gerçek import olmadığı ayrıca doğrulandı. AST, make -n faithfulness-suff stability-reference, gerçek B/C koşuları ve git diff --check başarılı; önceden mevcut diğer 373 outputs dosyasının SHA-256 değeri korundu, eklenen dosyalar yalnızca B'nin iki çıktısı.
Sınırlar / açık: Ağ, indirme, kurulum, eğitim, gerçek model yüklemesi ve yasak Make hedefleri çalıştırılmadı; src/ ve mevcut faithfulness uygulama kodu korundu. I/O hatasında asıl stability.json korunur, geçici dosya teşhis için kalabilir; inceleme Claude'a bırakıldı.

## 2026-12-10 · Codex · NEEDS_REVIEW
Yapılan: T009 — src/stability_metrics.py, scripts/{explain_stability,compare_stability}.py ve tests/{test_stability_metrics,test_explain_stability}.py eklendi; Makefile'a stability hedefi, help ve PHONY girdileri eklendi.
Hesap: İlk 20 ortak ID, yerel ince ayarlı model zorunluluğu, JSON'dan devam ve bütçe/metin/model denetimi hazır; model-içi ve modeller-arası üç metrik, hizasız token sayaçları ve null T006 referans alanları CSV/JSON şemasında. --limit veya --smoke üretimi smoke dizinine yönlendirir; karşılaştırma smoke girdisinde varsayılan rapor yolu outputs/explanations_stability_smoke/stability.{csv,json} olur, dışarıdaki önek reddedilir.
Doğrulama: Çevrimdışı hedef testler 38 geçti; tam pytest 109 geçti / 1 atlandı (27,43 sn). AST, make -n stability ve git diff --check başarılı; kaynak/korunan 214 dosyanın SHA-256 değerleri değişmedi.
Smoke / açık: Yalnızca --limit 2 --max-evals-high 50 --smoke çalıştı; iki model × v001,v002 için 4 JSON outputs/explanations_stability_smoke/ altında. Ana outputs/explanations_stability/ oluşmadı; gerçek karşılaştırma raporu ve tam koşu üretilmedi. Ağ/indirme/kurulum yapılmadı; tam koşu insana, inceleme Claude'a bırakıldı.

## 2026-12-09 · Codex · NEEDS_REVIEW
Yapılan: T007-r1 — yalnızca src/faithfulness.py, scripts/faithfulness.py, tests/test_faithfulness.py ve bu devir notu değiştirildi; varsayılan signed top-k, eski abs modu ve count_positive eklendi.
Hesap: CSV mode kolonu, JSON'da k/mod bazında ayrı örnek ve atlama sayaçları hazır; signed için yetersiz pozitif katkı atlanır, her k için tek rastgele baz iki modda paylaşılır. --max-examples çıktıları resolve_output_paths üzerinden faithfulness_smoke.{csv,json} yollarına yönlendirilir.
Doğrulama: Çevrimdışı, bytecode ve pytest önbelleği kapalı tests/test_faithfulness.py: 41 geçti (1,70 sn); AST, make -n faithfulness ve git diff --check başarılı. Elle yazılmış minimal dict, sahte tokenizer/tahminler ve bellek içi CSV/JSON kullanıldı; torch/transformers/shap içe aktarımları testlerde yasaklandı.
Açık: Gerçek raporlar üretilmedi; outputs/ okunmadı, yazılmadı veya silinmedi. Ağ/kurulum, gerçek model yükleme, SHAP ve tam koşu yapılmadı; Makefile, configs/demo.yaml, src/explain.py ve src/data.py korunmuştur. Claude incelemesi bekleniyor.

## 2026-12-09 · Codex · NEEDS_REVIEW
Yapılan: T007 — src/faithfulness.py, scripts/faithfulness.py ve tests/test_faithfulness.py eklendi; Makefile'a çevrimdışı faithfulness hedefi, help ve PHONY girdileri eklendi.
Hesap: JSON prob/pred_label sabit; ham token parçaları tokenizer.mask_token ile değiştirilir, tüm özel token'lar ve boş işaretler seçimden çıkarılır. k geçerli token sayısını aşarsa örnek o k için atlanıp sayılır; kaynak/model/k ayrımı, 10 rastgele tekrar, örnek bazlı eşleştirilmiş delta ve seed=42/1000 bootstrap ile %95 aralıklar hazır; raporlar yalnızca sayısal sonuç içerir.
Doğrulama: HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_faithfulness.py: 33 geçti (0,99 sn); AST pytest içinde doğrulandı. make -n faithfulness başarılı; elle yazılmış JSON, sahte tokenizer/tahminler ve bellek içi CSV/JSON akışları kullanıldı, gerçek çıkarım bağımlılıklarının içe aktarımı testlerde yasaklandı.
Açık: Kullanıcının ağır CPU işi nedeniyle tam pytest (gerçek model/SHAP/Trainer ve çıktı okuyan mevcut testler) çalıştırılmadı. outputs/ altında hiçbir dosya okunmadı, yazılmadı veya silinmedi; ağ/kurulum, model yükleme ve gerçek maskeleme yapılmadı. Gerçek rapor dosyaları üretilmedi; T006 koşusu tamamlandıktan sonra insan make faithfulness çalıştırmalı. Claude incelemesi bekleniyor.

## 2026-12-09 · Codex · NEEDS_REVIEW
Yapılan: T006 — src/validation_sampling.py, scripts/{explain_validation,compare_explanations}.py, tests/{test_explain_validation,test_compare_explanations}.py eklendi; Makefile'a explain-val/compare-expl hedefleri ve help/PHONY girdileri eklendi. Yalnızca yerel validation.jsonl, seed=42 ile 50+50 örnek, zorunlu ince ayarlı dizin, predicted hedefi, JSON'dan devam ve yeniden üretilen index hazır.
Doğrulama: Beş yeni Python dosyasında AST, make -n explain-val compare-expl ve git diff --check başarılı; çevrimdışı pytest 30 geçti / 1 mevcut XLM-R önbellek denetimi nedeniyle atlandı (22,70 sn). Testler sınırı/devamı/index yenilemeyi, eksik ağırlık hatasını, metrik aritmetiğini ve rapor gruplarını kapsıyor.
Smoke: Hazır BERTurk/ELECTRA ağırlıklarıyla yalnızca --limit 3 --max-evals 20 çalıştı; outputs/explanations_val altında model başına 3 JSON ve 3 satırlık index.csv, outputs/explanation_agreement.{csv,json} oluştu. Üç çift hizalı; ortalama |SHAP| Spearman=0,449958, top-3 Jaccard=0,5, top-1 eşleşme=1/3. Eşit uzunlukta farklı token dizileri de atlanır; tanımsız Spearman/boş gruplar JSON null olur.
Açık: Üç smoke örneğinin tamamı sınıf 0; bu sayılar yalnızca işlev kontrolüdür. Devam kuralı mevcut JSON'ları atladığından 20 değerlendirmeli smoke kayıtları, 300 değerlendirmeli tam koşu öncesinde insan tarafından ayrı saklanmalı. Tam 100 örneklik koşu insan tarafından başlatılmalı; ağ/indirme/kurulum ve tam koşu yapılmadı. configs/demo.yaml, src/{explain,data,models,finetune}.py ve önceki testler korunmuştur; raporlar yalnızca tanımsal istatistik içerir. Claude incelemesi bekleniyor.

## 2026-12-09 · Codex · NEEDS_REVIEW
Yapılan: T005 — app/streamlit_app.py, boş app/__init__.py ve tests/test_app_smoke.py eklendi. s015 ↔ s016 varsayılan minimal çift; iki modelin hazır JSON tahmin/SHAP görünümü, üç tokenizer, sözlük rozeti, pilot uyarısı ve eval_ öneklerini de destekleyen metrik tablosu hazır.
Canlı yol: Model/pipeline/SHAP kaynakları st.cache_resource, açıklama sonuçları st.cache_data ile saklanır; local_files_only=True ve çevrimdışı ortam zorunludur. src.explain.explain_sentence ön yüklenmiş kaynak kabul etmediğinden aynı algoritma uygulamada kaynak önbelleği kullanan küçük bir adaptörle yürütülür; src/* değiştirilmedi. Eksik JSON'da başlangıç SHAP çalıştırmaz, bilgi ve canlı hesaplama düğmesi gösterir; serbest metin doğrudan canlı yolu kullanır.
Doğrulama: AST, boş paket dosyası, make -n demo ve çevrimdışı yalnızca tests/test_app_smoke.py geçti: 2 test / 2,03 sn. AppTest, gerçek çıktıların ve tüm açıklamaların yok sayıldığı açılışları kullanıcı etkileşimi olmadan render etti; canlı SHAP ve sınıflandırıcı yükleme yasaklanarak kontrol edildi. Arayüz dedektörü bulgu vermedi.
Açık: Canlı SHAP, tarayıcı görünümü ve tam pytest bu görevin yalnızca AppTest sınırı nedeniyle çalıştırılmadı; adaptör ve düğmeyle geri dönüş Claude incelemesine sunulur. Ağ/indirme/kurulum, make demo/train/explain/fetch çalıştırılmadı; configs/demo.yaml, Makefile, src/*, scripts/* ve mevcut tasks/T005-streamlit.md korunmuştur.

## 2026-12-09 · Codex · NEEDS_REVIEW
Yapılan: T003 — src/explain.py, scripts/explain_synthetic.py ve tests/test_explain.py eklendi; Makefile'a explain hedefi ve help/PHONY girdisi eklendi. configs/demo.yaml yalnızca okundu; Claude'un mevcut değişiklikleri korundu.
İşlev: Text masker + softmax text-classification pipeline ile predicted/0/1 sınıfına token SHAP değerleri; yerel klasör veya önbellekteki model desteği, eşit token/değer sayısı ve JSON şeması. CLI config/CSV okuyup model/id bazında JSON yazar, yerel klasör yoksa taban modele geçişi bildirir.
Doğrulama: AST, make -n explain ve git diff --check geçti. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ile .venv/bin/python -m pytest -q tests/test_explain.py: 1 geçti (10,51 sn), yalnızca BERTurk/tek cümle/max_evals=20/CPU ve tek iş parçacığı; ilk denemedeki pipeline liste biçimi hatası düzeltildi.
Açık: İnsan eğitimiyle yarışmamak için tam pytest, eğitim/smoke/fetch/explain ve ağ/kurulum çalıştırılmadı. ELECTRA, yerel ince ayarlı model, sabit hedef sınıfları ve toplu CLI gerçek modellerle koşulmadı; ham taban modelin sınıflandırıcı başlığı eğitimsizdir. Claude incelemesi bekleniyor.

## 2026-12-09 · Codex · NEEDS_HUMAN
Yapılan: T002-r1 — yalnızca requirements.txt, scripts/fetch_finetune_data.py ve docs/HANDOFF.md güncellendi; pyarrow>=14,<17 eklendi, numpy>=1.26.4,<2.0 korundu. configs/demo.yaml yalnızca okundu.
Veri: Kolonlar/izinli etiketler config'ten okunur, ClassLabel int2str ile çözülür; eksik kolon veya bilinmeyen etiket ValueError üretir. Notr, boş/<3 kelimelik metinler ve tekrarlar elenir; kaynak train'den seed=42 ile train {0:2250,1:2250}, validation {0:250,1:250} seçilir; doğru yerel sayımlarda indirme atlanır, iki yolda da sayımlar yazdırılır.
Doğrulama: AST başarılı; çevrimdışı pytest önce/sonra 8 geçti, 2 önbellek eksikliğinden atlandı. Bellek içi kontroller: 5000 benzersiz örnek, %10 validation, özel kolonlar/ClassLabel, filtreler, kota sonrası bilinmeyen etiket hatası, JSONL çıktısı ve indirmesiz tekrar kullanım geçti; ağ/kurulum/fetch/smoke/train çalıştırılmadı.
Açık: pip çözümleyici/dry-run çalıştırılmadı; insan make setup ile uyumluluğu doğrulamalı, ardından make fetch ile dbmdz/bert-base-turkish-cased ve dbmdz/electra-base-turkish-cased-discriminator model/config/tokenizer dosyalarını, xlm-roberta-base tokenizer dosyalarını ve data/raw/winvoker_tr_sentiment/{train,validation}.jsonl verisini önbelleğe almalı. Gerçek Hugging Face indirmesi bu turda doğrulanmadı.

## 2026-12-09 · Claude · DATASET
Veri seti: `winvoker/turkish-sentiment-analysis-dataset` · Lisans: CC-BY-SA-4.0 · Kaynak: https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset (HF kartından doğrulandı). İnce ayarda yalnızca Positive→1 ve Negative→0; Notr düşürülür.

## 2026-12-09 · Codex · NEEDS_HUMAN
Yapılan: T002 — scripts/{fetch_finetune_data,fetch_models,train}.py, src/{__init__,data,models,finetune}.py, tests/{conftest,test_models,test_finetune_smoke}.py ve Makefile hazırlandı; kaynak winvoker/turkish-sentiment-analysis-dataset, lisans CC-BY-SA-4.0, çıktı JSONL; seed=42 ile dengeli ve metinleri ayrık train/validation seçilir.
Doğrulama: Çevrimdışı pytest toplam 8 geçti / 2 önbellek eksikliğinden atlandı; T002 testleri 2 skip. On Python dosyası söz dizimi kontrolünden, örnekleme kontrolleri ve make -n fetch smoke train test kuru çalışması geçti; make test yalnızca pytest çağırır. Ağ, kurulum, fetch/smoke/train çalıştırılmadı; mevcut AGENTS.md ve görev dosyası değişiklikleri korundu.
Açık: .venv import kontrolü PyArrow 26.0.1 → NumPy >=2 gereksinimi ile mevcut NumPy 1.26.4 uyumsuzluğunda kaldı; sistem Python'unda transformers yok. İnsan, PyTorch 2.2 / NumPy 1.26 ile uyumlu PyArrow kurulumunu düzeltmeli; kalıcı bağımlılık kısıtı requirements.txt için Claude incelemesi gerekir. Gerçek Trainer koşusu henüz doğrulanamadı.
İnsan: dbmdz/bert-base-turkish-cased ve dbmdz/electra-base-turkish-cased-discriminator için config/tokenizer/ağırlıklar, xlm-roberta-base için tokenizer ve data/raw/winvoker_tr_sentiment/{train,validation}.jsonl gerekli; ortam düzeldikten sonra make fetch, çevrimdışı import/pytest kontrolü, make smoke ve ayrı terminalde make train çalıştırılmalı.

## 2026-12-09 · Codex · NEEDS_REVIEW
Yapılan: T001 — requirements.txt, scripts/make_synthetic.py, tests/test_synthetic.py ve data/synthetic/sentiment_tr.csv hazırlandı; 30 cümle, 15 minimal çift, 15/15 sınıf dengesi ve etiket başına 10 örnek üretildi.
Doğrulama: Mevcut Python 3.12.5 / pytest 9.0.2 ile 8 test geçti; seed=42, UTF-8/LF ve iki CLI çalıştırmasının byte-eşliği doğrulandı. Önceden var olan çalışma ağacı değişiklikleri korundu.
Açık: make setup sandbox ağ/DNS engeliyle başarısız; genişletilmiş izin isteği "approval request failed" ile reddedildi. .venv bağımlılık kurulumu ve Intel Mac çözümlemesi henüz doğrulanamadı; izin verildikten sonra kurulum ve .venv testleri tekrarlanmalı.
Açık: make data PY=python3 sentetik CSV'yi üretti, T002'ye ait scripts/fetch_finetune_data.py eksikliğinde durdu; doğrudan python3 -B scripts/make_synthetic.py --config configs/demo.yaml çağrısı başarılı. Model eğitimi veya gerçek veri indirmesi yapılmadı.

# HANDOFF — Ajanlar Arası Devir Defteri

Her yeni girdi en üste eklenir. Format: tarih · ajan · durum · 3-5 satır.

---

Codex: AGENTS.md okundu, rol ve sahiplik anlaşıldı.

## 2026-12-09 · Claude · DONE
Claude: protokol kuruldu. AGENTS.md, CLAUDE.md, tasks/ ve bu dosya oluşturuldu.
Codex henüz çağrılmadı; ilk görev tasks/ altına yazıldığında başlatılacak.
Codex(exec): T000 tamam, 2 satır gördüm

## 2026-12-09 · Codex · NEEDS_REVIEW
Yapılan: T004 — src/tokenizers_compare.py, scripts/compare_tokenizers.py ve tests/test_tokenizers.py eklendi; Makefile'a tokenizers hedefi, help ve PHONY girdileri eklendi. configs/demo.yaml değiştirilmedi.
Sonuç: Çevrimdışı make tokenizers başarılı; BERTurk/ELECTRA string→id sözlükleri özdeş (32000/32000), XLM-R etkin; outputs/tokenizer_report.json ilk 5 CSV satırını ham ##/▁ parçalarıyla içeriyor.
Doğrulama: AST, make -n tokenizers, rapor şeması/ilk 5 satır/önek kontrolleri ve git diff --check geçti; çevrimdışı .venv pytest 17 geçti / 1 atlandı (21,68 sn). Ayrıca önbellekten BERTurk–XLM-R sözlük farkı ve yerel dizinden yükleme/tokenizasyon doğrulandı; ağ, kurulum ve make fetch/train/smoke/explain çalıştırılmadı.
Açık: Görevin istediği hf_cache_has yardımcısı tokenizer yanında ağırlık da aradığından, yalnızca tokenizer dosyaları bulunan XLM-R testi atlanıyor (T004 testleri: 6 geçti / 1 atlandı). Claude, tüm tokenizer testlerinin koşması için tokenizer önbelleğini ayrı denetleyen yardımcıyı değerlendirmeli; tests/conftest.py bu görevde değiştirilmedi, indirme gerekmedi.

## 2026-12-09 · Codex · NEEDS_REVIEW
Yapılan: T005-r1 — yalnızca app/streamlit_app.py ve docs/HANDOFF.md değiştirildi. Metrik tablosuna Accuracy için üç ondalıklı Wilson %95 güven aralığı, tablo üstüne pilot başlığı ve hemen altına istenen anlamlılık uyarısı eklendi; mevcut 30 sentetik cümle caption'ı korundu, üstünlük ifadesi bulunmadı.
Hesap: z=1.96; n=config.finetune_data.samples_per_class.validation*2=500, k=round(accuracy*n). Eksik JSON/doğruluk için CI hücresi “—”; eval_ önekleri, iki model satırı ve mevcut tahmin/olasılık gösterimi korundu.
Doğrulama: AST, make -n demo ve git diff --check geçti. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q -p no:cacheprovider: 19 geçti / 1 atlandı (23,04 sn); test_app_smoke.py iki senaryosu başarılı. Bellek içi kontrollerde Wilson yüksek duyarlıklı referansı/uçları, kolon sırası, tam caption metinleri, farklı config ile n, yuvarlanan k ve eksik metrikler doğrulandı.
Açık: XLM-R tam model önbelleği denetimi nedeniyle mevcut tokenizer testi atlandı; bağımlılıklardan kullanım dışı API uyarıları geldi. tests/test_app_smoke.py ve configs/demo.yaml değiştirilmedi; ağ/indirme/kurulum ve make demo/train/explain/fetch çalıştırılmadı. Claude incelemesi bekleniyor.
