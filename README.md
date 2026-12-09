# Türkçe Metinlerde Büyük Dil Modeli Kararlarının Açıklanabilirliği

**SAYZEK Akademik Tez Programı (SAYZEK-ATP) 2026–2027 · Konu 31**

Bu depo, *Türkçe Metinlerde Büyük Dil Modeli Kararlarının Açıklanabilirlik Teknikleriyle İncelenmesi* projesinin kod, deney ve toplantı kayıtlarını bir arada tutar. Amaç, ekip, mentör ve akademik danışmanın aynı kaynak üzerinden çalışmasıdır.

## Proje Özeti

Çalışma, dil modellerinin Türkçe metinlerde (duygu analizi, metin sınıflandırma, saldırgan dil tespiti) verdiği kararların nedenlerini SHAP, LIME ve attention tabanlı açıklanabilirlik yöntemleriyle incelemeyi; bu açıklamaların sadakatini (faithfulness) ve kararlılığını ölçmeyi hedefler. Türkçenin eklemeli yapısı ve alt sözcük bölütlemesinin (tokenization) açıklamalara etkisi, çalışmanın ayırt edici odağıdır.

## Ekip

| Rol | Ad |
|---|---|
| Takım kaptanı | Bertuğ Taş |
| Ekip üyesi | Halil Umut Koç |
| Sektör mentörü | Ahmet Ömer Arslan |
| Akademik danışman | Doç.Dr. Muhammet Damar |

## Depo Yapısı

```
.
├── README.md
├── meetings/          # Toplantı kayıtları: ne konuştuk, ne karar verdik
│   ├── README.md      # Toplantı dizini ve kayıt şablonu
│   └── YYYY-MM-DD-*.md
└── .gitignore
```

Kod, veri ve deney klasörleri (`src/`, `configs/`, `data/`, `notebooks/`, `app/`, `reports/`) çalışma ilerledikçe eklenecektir.

## Toplantılar

| # | Tarih | Katılımcılar | Kayıt |
|---|---|---|---|
| 1 | 8 Aralık 2026 | Mentör, akademik danışman, ekip | [Mentör Toplantısı #1](meetings/2026-12-08-mentor-toplantisi-01.md) |

## Program Takvimi

| Kilometre taşı | Tarih |
|---|---|
| 1. Rapor | 18 Aralık 2026 |
| 2. Rapor | 26 Şubat 2027 |
| 3. Rapor | 7 Mayıs 2027 |
| Nihai teslim ve tez paylaşımı | 11 Haziran 2027 |
| Final buluşması ve poster günü | Temmuz 2027 |

*Tarihler SAYZEK-ATP duyurusuna göredir ve güncellenebilir.*

## Gizlilik

Bu depo özeldir (private). İçerik yalnızca ekip, mentör ve akademik danışmanla paylaşılır. Ham veri setleri ve model ağırlıkları depoya eklenmez.
