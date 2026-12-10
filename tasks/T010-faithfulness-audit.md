# T010 — Faithfulness Doğrulama Denetimi + Sufficiency Delta + Stability Referansı

Üç bağımsız alt görev. Her biri **yalnızca mevcut `outputs/` dosyalarını
okur** veya ilgili tek dosyayı günceller. Gerçek model yüklemesi YOK.

## Ortak Kurallar
- Sahiplik: yalnızca `src/`, `scripts/`, `tests/`, `Makefile`, `docs/HANDOFF.md`.
- `configs/demo.yaml`, `src/explain.py`, `src/data.py`, `src/models.py`,
  `src/finetune.py`, `src/validation_sampling.py`, `app/*`, diğer scriptler
  dokunulmaz.
- `outputs/` altında: yalnızca **yeni dosyalar yazılabilir** (B) ve
  **`outputs/stability.json` içindeki tek alan** güncellenebilir (C).
  Diğer çıktılara dokunulmaz.
- Gerçek `transformers`/`torch` yüklemesi yok. Testler sahte veri ve
  monkeypatch'li sahte tokenizer/predict ile.
- Üstünlük/iyi-kötü ifadesi yasak; yalnızca sayılar ve aralıklar.

---

## Görev A — Rastgele Baz Çizgisi Denetimi

### Soru
T007 çıktısında (BERTurk, validation, k=1) rastgele tek token maskeleme
ortalaması 0.29, SHAP top-1 ortalaması 0.33 — çok yakın. Bu yakınlık bir
hata (örneğin `[CLS]`/`[SEP]`'in rastgele havuza sızması) belirtisi mi?

### Denetim Adımları
1. `random_baseline_masks` (src/faithfulness.py:49) hangi indeks aralığından
   çekiyor?
2. `scripts/faithfulness.py` içindeki çağrı yeri (satır ~153) random ve
   SHAP top-k indekslerini aynı eligible kümesinden mi haritalıyor?
3. `mask_and_predict` (scripts/faithfulness.py:69) her iki durumda da
   kullanılıyor mu? (Aynı maskeleme fonksiyonu)
4. `valid_token_indices` (scripts/faithfulness.py:59) `tokenizer.all_special_tokens`'ı
   dışlıyor mu?

### Raporlama (zorunlu)
`docs/HANDOFF.md` başına 5-8 satır ekle:
```
2026-12-10 · Codex · AUDIT · hata=VAR/YOK
Bulgu: ...
Kanıt: src/faithfulness.py:49, scripts/faithfulness.py:127-153 ...
```

### Eylem
- **Hata YOKSA:** mevcut kodu DEĞİŞTİRME. Yalnızca birim testi(leri) ekle
  (`tests/test_faithfulness.py` içine ek fonksiyonlar):
  - `test_random_pool_matches_shap_pool`: Monkeypatch'li sahte tokenizer
    (örn. `[CLS] Bu film ##i beğendim . [SEP]` benzeri) ve sahte değerler
    ile `evaluate_example`'ı çağır; random maskelerin indekslerini `tee`
    ederek topla, tamamının `valid_token_indices` çıktısı içinde olduğunu
    ve hiçbir özel token içermediğini kanıtla.
  - `test_shap_and_random_use_same_mask_and_predict`: Monkeypatch'li
    `mask_and_predict` çağrı sayacı ile; her k için SHAP + random
    çağrılarının aynı fonksiyonu kullandığını doğrula.
  - `test_random_baseline_excludes_special_tokens_explicitly`: Elle yazılmış
    bir token listesinde `[CLS]`, `[SEP]`, `[PAD]` varsa dönen random
    indekslerin bunlara denk gelen pozisyonları **asla** içermediğini doğrula.
- **Hata VARSA:** düzeltmeyi minimal yap (örn. doğru pool'a geçir).
  Değişikliği birim test ile sabitle. Tam koşuyu YENİDEN YAPMA — insan
  koşar.

### Kabul (A)
- HANDOFF'ta net hata=VAR/YOK satırı.
- İlgili testler yeşil (`pytest -q tests/test_faithfulness.py`).
- Mevcut `outputs/faithfulness.*` dosyaları dokunulmadı.

---

## Görev B — Sufficiency Delta (model yüklemeden)

### Girdi
`outputs/faithfulness.csv` (zaten var). Kolonlar:
`source, model, id, k, mode, comprehensiveness_shap, sufficiency_shap,
comprehensiveness_random_mean, sufficiency_random_mean`.

### Hesap
Her `(source, model, k, mode)` demeti için:
- Örnek-bazlı eşleştirilmiş fark:
  `delta_suff = sufficiency_random_mean - sufficiency_shap`
  - Pozitif → SHAP'ın top-k'sı tek başına daha fazla "yeterli" (orijinal
    olasılığa yakın).
  - Negatif → Random seçim daha yeterli.
- `delta_suff_mean` = ortalama.
- `delta_suff_ci95` = bootstrap %95 güven aralığı (1000 tekrar, seed=42).
  (`src/faithfulness.py:bootstrap_ci`'yi yeniden kullan; import yeterli.)
- `n_examples` = demete düşen örnek sayısı (NaN/boş satır varsa düş).

### Script: scripts/faithfulness_suff_delta.py
CLI:
- `--input` (varsayılan `outputs/faithfulness.csv`).
- `--json-out` (varsayılan `outputs/faithfulness_suff_delta.json`).
- `--csv-out` (varsayılan `outputs/faithfulness_suff_delta.csv`).
- `--seed` (varsayılan 42), `--bootstrap-repeats` (varsayılan 1000).

### Çıktılar
`outputs/faithfulness_suff_delta.csv`:
```
source,model,k,mode,n_examples,delta_suff_mean,delta_suff_ci_lo,delta_suff_ci_hi
```

`outputs/faithfulness_suff_delta.json`:
```json
{
  "config": {"bootstrap_repeats": 1000, "seed": 42},
  "groups": {
    "synthetic|berturk|k=1|signed": {
      "n_examples": 30,
      "delta_suff_mean": 0.0123,
      "delta_suff_ci95": [-0.01, 0.04]
    },
    "...": {...}
  }
}
```

### Makefile hedefi
```make
faithfulness-suff:
	$(PY) scripts/faithfulness_suff_delta.py
```

### Testler
`tests/test_faithfulness_suff_delta.py` — saf:
- `test_delta_parsing_and_math`: Minimal CSV string'i (3 satır) → beklenen
  `delta_suff` listesi.
- `test_group_keys_and_bootstrap_shape`: Sahte CSV → `groups` sözlüğü
  anahtarları `source|model|k=K|mode` biçiminde; her birinde `ci95` listesi
  iki elemanlı.
- `test_cli_writes_both_outputs(tmp_path)`: `tmp_path` altına minimal
  `faithfulness.csv` yaz, `main(...)` çağır, iki çıktının var olduğunu
  ve JSON parse edildiğini doğrula.
- `test_bootstrap_seed_is_stable`: Aynı seed iki çağrıda aynı CI.

### Kabul (B)
- Yalnızca `outputs/faithfulness_suff_delta.{csv,json}` yazılıyor.
- `outputs/faithfulness.{csv,json}` dokunulmadı.
- Testler yeşil.
- Üstünlük dili yok.

---

## Görev C — Stability Referansı: 300 vs 300 (modeller arası)

### Girdi
`outputs/explanations_val/berturk/{v001..v020}.json` ve
`outputs/explanations_val/electra/{v001..v020}.json`. Bunlar T006 koşusundan
kalma `max_evals=300` açıklamalar.

### Hesap
Aynı 20 örnek üzerinde **modeller arası (berturk ↔ electra, 300 vs 300)**:
- `spearman_abs_mean`
- `jaccard_top3_mean`
- `top1_same_rate`
- `n` ve `subset` (ID listesi)
- Token uzunluk uyuşmazlıkları `skipped_mismatched_tokens`.

Metrikler `src/stability_metrics.py`'tan kullanılır (yeniden implemente etme).

### Çıktı — Tek alan güncellemesi
`outputs/stability.json` dosyasının **mevcut diğer alanları değişmez**.
Yalnızca `reference_from_t006_300_vs_300` bloğu yerine şu yazılır:

```json
"reference_from_t006_300_vs_300": {
  "source": "outputs/explanations_val (max_evals=300)",
  "subset": ["v001", "v002", ..., "v020"],
  "n": 20,
  "skipped_mismatched_tokens": 0,
  "spearman_abs_mean": ...,
  "jaccard_top3_mean": ...,
  "top1_same_rate": ...
}
```

Dosya atomik yazılmalı (önce tmp'ye, sonra rename). JSON formatı korunmalı
(2-boşluk girinti, Unicode non-ascii karakterler korunmalı,
`ensure_ascii=False`).

### Script: scripts/update_stability_reference.py
CLI:
- `--stability-json` (varsayılan `outputs/stability.json`).
- `--low-dir` (varsayılan `outputs/explanations_val`).
- `--ids` (varsayılan `v001..v020`; özel değer `from-stability-subset` ile
  `comparisons.berturk_vs_electra_1000` için kullanılan ID kümesini de
  destekleyebilir — opsiyonel, zor değilse ekle).

### Makefile hedefi
```make
stability-reference:
	$(PY) scripts/update_stability_reference.py
```

### Testler
`tests/test_update_stability_reference.py`:
- `test_computes_metrics_from_fake_json(tmp_path)`: tmp_path altına iki
  model için minimal v001-v003 JSON'ları yaz (tokens + values); fonksiyon
  üç metriği hesaplayıp beklenen değerleri döndürmeli.
- `test_only_target_field_is_mutated(tmp_path)`: Sahte stability.json
  (3 alan) + sahte explanations_val → script sonrası yalnızca
  `reference_from_t006_300_vs_300` değişir, diğer alanlar byte-eş kalır
  (JSON yeniden yüklenip karşılaştırılarak).
- `test_atomic_write(tmp_path, monkeypatch)`: Yazma sırasında hata
  fırlatılırsa orijinal dosya bozulmaz (simüle edilmiş exception).

### Kabul (C)
- `outputs/stability.json` sadece `reference_from_t006_300_vs_300` alanında
  değişti (byte-eş diğer alanlar).
- `outputs/explanations_val/` ve `outputs/explanations_stability/`
  dokunulmadı.
- Testler yeşil.
- `outputs/stability.csv` dokunulmadı (bu dosya referans alanını içermiyor).

---

## Doğrulama (Codex yapar)
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in [
  'scripts/faithfulness_suff_delta.py',
  'scripts/update_stability_reference.py',
  'tests/test_faithfulness.py',
  'tests/test_faithfulness_suff_delta.py',
  'tests/test_update_stability_reference.py',
]]; print('syntax ok')"
make -n faithfulness-suff stability-reference
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
# Görev B ve C scriptlerini GERÇEK verilerle koş (ağ gerekmez, model yüklenmez):
.venv/bin/python scripts/faithfulness_suff_delta.py
.venv/bin/python scripts/update_stability_reference.py
```

## Yasak
- `make faithfulness`, `make explain-val`, `make compare-expl`,
  `make stability`, `make train`, `make demo` çalıştırma.
- Gerçek `transformers`/`torch` import ederek model yüklemek.
- `outputs/explanations_val/`, `outputs/explanations_stability/`,
  `outputs/explanations/`, `outputs/explanation_agreement.*`,
  `outputs/faithfulness.*`, `outputs/stability.csv`, `outputs/tokenizer_report.json`
  dosyalarına yazma. (`outputs/stability.json` **yalnızca** Görev C'deki
  tek alan için yazılabilir.)
- Dosya silme, `git push`.
