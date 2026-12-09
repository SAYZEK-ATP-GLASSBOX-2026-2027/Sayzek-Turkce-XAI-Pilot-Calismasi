# T001 — Ortam Kurulumu + Sentetik Veri

## Amaç
Demo için Python ortamını tekrar üretilebilir şekilde kur ve davranış
testlerinde kullanılacak **sentetik Türkçe duygu analizi CSV**'sini üret.
Bu görevde **gerçek veri indirmesi** veya **model eğitimi** YAPILMAZ.
(Gerçek veri indirmesi T002'de ele alınır.)

## Dokunulacak Dosyalar (yalnızca bunlar)
- `requirements.txt` (yeni)
- `scripts/make_synthetic.py` (yeni)
- `tests/test_synthetic.py` (yeni)
- `data/synthetic/sentiment_tr.csv` (üretilir)
- `docs/HANDOFF.md` (sona rapor eklenir)

## Yapılacak İş

### 1) requirements.txt
Aşağıdaki paketleri sürüm pinleri **aralığı** ile ekle (`~=` veya alt-üst sınır).
Mac (hem Apple Silicon hem Intel) üzerinde `pip install -r requirements.txt`
sorunsuz çözülmeli:
- transformers, datasets, tokenizers, torch, accelerate
- shap, scikit-learn, numpy, pandas, pyyaml
- streamlit, matplotlib
- pytest

### 2) scripts/make_synthetic.py
- `--config` ile `configs/demo.yaml` yolu alır.
- `configs/demo.yaml` içindeki `synthetic_data` bölümünü okur.
- `data/synthetic/sentiment_tr.csv` dosyasını üretir:
  - Kolonlar: `id,text,label,pair_id,tag`
  - 30–50 satır (config sınırları içinde).
  - **En az 15 minimal çift:** aynı `pair_id` altında bir olumlu + bir olumsuz
    cümle. Sadece tek bir kelime veya ek değişmeli.
  - `tag` değerleri: `negation`, `irony`, `agglutination` (karışık dağılım;
    her etiketten en az 3 örnek).
  - `label`: `1`=olumlu, `0`=olumsuz. Dengeli olmalı (±2 fark).
  - Seed=42. Komut iki kez çalıştırıldığında aynı CSV çıkmalı (byte-eş).
- Çıktı dosyası UTF-8, Unix satır sonu.

### 3) tests/test_synthetic.py
Pytest testleri — hepsi yeşil olmalı:
- Dosya var ve satır sayısı 30–50 arası.
- Kolonlar tam olarak `id,text,label,pair_id,tag`.
- `label` yalnızca `{0,1}` değerleri içeriyor ve sınıf farkı ≤ 2.
- En az 15 ayrı `pair_id` var ve her birinin altında tam olarak bir olumlu ve
  bir olumsuz satır bulunuyor.
- `tag` içinde `negation`, `irony`, `agglutination` etiketlerinin her birinden
  en az 3 örnek var.
- `id` değerleri benzersiz.

### 4) HANDOFF.md raporu
`docs/HANDOFF.md` **başına** (üstüne) 3-5 satırlık girdi ekle:
- Tarih: 2026-12-09.
- Yapılan: T001 — ortam dosyası ve sentetik CSV.
- Açık: (varsa) örn. torch sürüm uyumsuzluğu notu.
- Durum: `DONE` veya `NEEDS_REVIEW`.
- Not: veri setinin adını/lisansını buraya **yazma**; T002'nin işi.

## Dokunulmayacak
- `src/`, `app/` (bu görevde kod yok).
- `configs/demo.yaml`, `Makefile`, `AGENTS.md`, `CLAUDE.md`, `docs/DEMO_SPEC.md`,
  `docs/PLAN.md`, `README.md`, `meetings/`, diğer `tasks/*.md`.
- `data/raw/` (gerçek veri — T002).
- `.gitignore`.

## Yasak
- Sentetik veriyle model eğitmeye yeltenme.
- `make train` çalıştırma; uzun paket kurulumu dışında ağ işlemi yapma.
- Herhangi bir silme veya `git push`.

## Çalıştırılacak Hedef / Doğrulama
```bash
make setup       # sanal ortam ve bağımlılıklar
make data        # şu an sadece scripts/make_synthetic.py'yi çağıracak kadarı yeterli;
                 # scripts/fetch_finetune_data.py T002'de yazılacağı için make hedefini
                 # bozmadan, eksik script çağrısını yumuşakça atlamak için
                 # scripts/fetch_finetune_data.py'nin YOKSA adımın başarısız olmaması
                 # beklenmez — bu durumu HANDOFF'a NEEDS_REVIEW yazarak bildir.
.venv/bin/python -m pytest tests/test_synthetic.py -q
```
Eğer `make data` T002 eksikliği nedeniyle başarısız olursa, doğrudan
`.venv/bin/python scripts/make_synthetic.py --config configs/demo.yaml`
çağrısıyla CSV'yi üret ve HANDOFF'a bunu not düş.

## Kabul Kriterleri
- `requirements.txt` var; `make setup` hatasız.
- `data/synthetic/sentiment_tr.csv` var ve `tests/test_synthetic.py` yeşil.
- `git status` çıktısı yalnızca bu görevin izin verdiği dosyaları gösteriyor.
- `docs/HANDOFF.md` en üstünde T001 girdisi var.
