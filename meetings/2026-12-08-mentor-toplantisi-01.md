# Mentör Toplantısı #1: 8 Aralık 2026

**Proje:** SAYZEK-ATP 2026–2027 · Konu 31: Türkçe Metinlerde Büyük Dil Modeli Kararlarının Açıklanabilirlik Teknikleriyle İncelenmesi
**Mentör:** Ahmet Ömer Arslan
**Ekip:** Bertuğ Taş (takım kaptanı), Halil Umut Koç
**Akademik danışman:** Doç.Dr. Muhammet Damar (katıldı)

> Bu doküman iki bölümden oluşur.
> **Bölüm 1** yalnızca toplantıda gerçekten konuşulanları ve verilen kararları içerir.
> **Bölüm 2** ekibin toplantı sonrasında hazırladığı kapsam ve araştırma sorularıdır.

---

## Bölüm 1: Toplantı Kaydı

### 1.1 Konuşulanlar

- **Veri:** Veri setleri ekip tarafından açık kaynaklardan araştırılıp derlenecek. Demo aşamasında sentetik / üretilmiş veri kullanılabilir. Sunucu tahsisi, kurumsal veri ve 1. rapor beklentileri için SAYZEK ekibine e-posta gönderildi.
- **Donanım:** Mentör ekibin bilgisayar donanımlarını sordu; Mac ve Windows makinelerin özellikleri paylaşıldı.
- **Model seçenekleri:** Mentör, yerelde çalışabilecek düşük parametreli bir **Qwen** modeli önerdi. Ekip, Türkçe odaklı **BERTurk** ve **Türkçe ELECTRA** modellerini önerdi. Tek bir göreve uzmanlaşmış küçük bir dil modeli (SLM) geliştirme fikri de gündeme geldi.
- **Literatür:** Akademik danışman, benzer çalışmalarda izlenen yöntemlere ve literatürde yapılanlara odaklanılmasını istedi.
- **Açıklanabilirlik yöntemleri:** SHAP ve LIME temel yöntemler olarak kullanılacak. Attention haritaları karşılaştırmaya eklenecek. Kaynak yeterli olursa Integrated Gradients de denenebilir.
- **Türkçe odağı:** Türkçenin eklemeli yapısı çalışmanın ayırt edici yanı olacak. Özellikle yapım ve olumsuzluk eklerinin model kararına etkisi ile çok dilli modellerin kelimeleri anlamsız parçalara bölmesinin (over-segmentation) açıklamalara etkisi incelenecek.
- **Çalışma düzeni:** Çalışmalar bir GitHub reposu üzerinden yürütülecek. Toplantı kayıtları da bu repoda tutulacak: ne konuştuk, ne anlattık, ne karar verdik. Herkesin aynı sayfada olması hedefleniyor.

### 1.2 Kararlar

| # | Karar | Sorumlu |
|---|---|---|
| K1 | GitHub reposu kısa sürede açılacak ve toplantı kayıtları burada tutulacak. | Ekip |
| K2 | Metodolojik temel olarak "SAYZEK Konu 31 Bütünleşik Proje Taslağı (v01)" kullanılacak. | Ekip |
| K3 | 11 Aralık 2026 Cuma günü bir sonraki toplantı yapılacak; bu toplantıya kadar küçük bir demo hazırlanacak. | Ekip |
| K4 | Literatür taraması yapılacak: benzer çalışmalarda izlenen yollar ve yöntemler. | Ekip |

### 1.3 Açık Kalan Konular

Aşağıdaki konular toplantıda **netleşmedi**:

- Kesin model seçimi (Qwen, BERTurk, ELECTRA, özel SLM)
- Pilot görev ve veri seti seçimi
- Çalışma takvimi ve ara teslimler
- Toplantı sıklığı ve iletişim kanalı

İş bölümü ve takvim ekip içinde belirlenecek.

---

## Bölüm 2: Ekibin Önerdiği Kapsam

### 2.1 Kapsam: Pilot Önce

İlk aşamada **tek görev, tek veri seti ve iki model** ile uçtan uca bir hat kurulacak. Kapsam, pilot sonuçlarına ve hesaplama maliyetine göre genişletilecek.

| Bileşen | Pilot önerisi | Sonraki aşama |
|---|---|---|
| Görev | Duygu analizi **veya** saldırgan dil tespiti (OffensEval-TR) | İkinci görev, ör. haber sınıflandırma (TTC-3600 / TTC-4900) |
| Modeller | BERTurk / Türkçe ELECTRA (ince ayarlı sınıflandırıcı) ve küçük bir Qwen modeli (yerel, sıfır-atış) | XLM-RoBERTa, göreve özel küçük model (SLM) |
| XAI | SHAP, LIME, ham attention | Attention Rollout, Integrated Gradients |
| Türkçe analiz | Kelime başına token sayısı (fertility), Zeyrek ile kök/ek ayrıştırma | 100–200 cümlelik Türkçe tanısal stres testi |
| Metrikler | Macro-F1; Comprehensiveness / Sufficiency; seed'ler arası Spearman ve Top-k örtüşme | Deletion/Insertion eğrileri, insan gerekçesi örtüşmesi |
| Arayüz | Yok | Streamlit karşılaştırma arayüzü |

### 2.2 Temel Araştırma Soruları

- **S1:** Model kararını kelimenin köküne mi, yoksa yapım ve olumsuzluk eklerine mi dayandırıyor?
- **S2:** Çok dilli tokenizer'ların aşırı parçalaması, açıklamaların sadakatini ve kararlılığını düşürüyor mu?
- **S3:** SHAP, LIME ve attention aynı örnek için ne ölçüde tutarlı açıklamalar üretiyor?

*(Hipotezler (H1–H4) pilot sonuçlarından sonra mentörle birlikte netleştirilecek.)*

---|---|---|
| Repo ve altyapı | Repo, klasör yapısı, ortam, deney yapılandırması | Repo düzenine uyum, dokümantasyon |
| Veri | Veri yükleme scriptleri | Veri araştırma, seçim, temizleme, veri denetimi (sınıf dağılımı, uzunluk) |
| Model ve XAI | Model yükleme, SHAP/LIME/attention çalıştırıcıları | Sonuçların derlenmesi |
| Türkçe analiz | Token–ek hizalama kodu | Tanısal stres testi cümlelerinin hazırlanması |
| Değerlendirme | Sadakat metriklerinin kodu | Görev metrikleri, tablolar, grafikler |
| Raporlama | Teknik bölümler, son kontrol | Rapor iskeleti, veri ve bulgu bölümleri |
| Mentör iletişimi | Toplantı planlama ve gündem | Toplantı kayıtları |

---|---|---|---|
| 9 Aralık | Repo iskeleti, README, .gitignore, bu kayıt | Bertuğ | Paylaşıma hazır repo |
| 9–10 Aralık | Açık kaynak veri taraması, pilot veri seti önerisi | Halil | Aday veri tablosu |
| 10–11 Aralık | Tokenizer karşılaştırması (10–15 örnek) | Bertuğ | Kısa morfoloji notu |
| 11 Aralık | **Toplantı ve demo sunumu** | Ekip | Çalışan demo |
| 12–17 Aralık | Mentör geri bildirimi, pilot hattın ilk çalıştırması | Ekip | İlk sonuçlar |
| 18 Aralık | **SAYZEK 1. Dönem Raporu teslimi** | Ekip | Resmi rapor |

---

*Kaydı hazırlayan: Bertuğ Taş, Halil Umut Koç · Son güncelleme: 8 Aralık 2026*
