# T005 — Streamlit Arayüzü

## Amaç
Cuma 11 Aralık demosunun sunum arayüzü. Türkçe cümle girişi → iki modelin
tahmini + SHAP ısı haritası + tokenizer karşılaştırması. Sentetik 30
cümlede **anında** önceden hesaplanmış açıklamalar; serbest metinde küçük
`max_evals` ile **canlı** SHAP.

## Dokunulacak Dosyalar (yalnızca bunlar)
- `app/streamlit_app.py` (yeni)
- `app/__init__.py` (yeni, boş)
- `tests/test_app_smoke.py` (yeni)
- `docs/HANDOFF.md` (sona rapor)

## Dokunulmayacak
- `src/*`, `scripts/*`, `configs/demo.yaml`, `Makefile` (zaten `demo` hedefi
  var — gerekliyse HANDOFF'a NEEDS_REVIEW yaz, dokunma), `AGENTS.md`,
  `CLAUDE.md`, diğer `docs/*`, diğer `tests/*`, diğer `tasks/*`.

## Yapılacak İş

### 1) app/streamlit_app.py

Üst düzey yapı:

```python
import streamlit as st
# argparse yerine streamlit'ten uyumlu CLI: python -m streamlit run ... -- --config ...
```

Argümanlar: `--config` (varsayılan `configs/demo.yaml`). `sys.argv[1:]`
içinden ayıkla, bulunamazsa varsayılan kullan.

#### Konfig ve kaynaklar
- `configs/demo.yaml` okunur: model adları, `output_dir`'ler, `explain.*`,
  `synthetic_data.path`, `app.title`, `app.port`.
- İki ana model: `berturk`, `electra`. Üçüncü (`xlmr`) yalnızca **tokenizer
  panelinde**; tahmin/SHAP'a girmez.
- Model yükleme `st.cache_resource` ile sarılır; yüklenen her şey
  `HF_HUB_OFFLINE=1` ile tutarlı (`local_files_only=True` zaten
  `src/explain.py` tarafından uygulanıyor).

#### Sol kenar çubuğu
- `st.title(config["app"]["title"])` (üst ortada).
- `st.sidebar`:
  - **Örnek seçici:** `selectbox`.
    - Seçenek listesi sentetik CSV'den okunur.
    - Minimal çiftler **yan yana** gösterilir: `pair_id` ile gruplanır,
      çift başına tek satır olarak "s001 ↔ s002 · [tag]" biçiminde sunulur
      (seçildiğinde çiftin her iki cümlesi karşılaştırmalı panele girer).
    - Eşlenmemiş cümleler çift dışı olarak altta listelenir.
    - **`s016` çifti ilk sıraya alınır (öne çıkarılır)** — `pair_id` eşleşir
      olduğu çifti bul; tipik olarak `p008` civarı. `s016`'yı içeren
      çift seçeneklerin başına taşınır.
  - **Veya serbest metin:** `text_area` ile cümle gir.
  - **`max_evals` kaydırıcı:** `st.slider(min=20, max=1000, value=200, step=20)`,
    canlı SHAP için.
  - Serbest metin doluysa serbest metin kullanılır, aksi hâlde seçili örnek.

#### Ana alan — iki sütun
`col_a, col_b = st.columns(2)` (başlıklar: BERTurk · ELECTRA).

Her sütunda:
1. **Tahmin:** "Pozitif" / "Negatif" rozet.
2. **Olasılık:** `st.progress(prob)` ve yüzde.
3. **SHAP ısı haritası:** token bazlı. Pozitif katkı kırmızı, negatif katkı
   mavi, saydamlık `|value|/max_abs`. Render yolu:
   - Yardımcı: `render_heatmap(tokens, values, base_value=None) -> str`
     HTML üretir. Renk: `rgba(220,38,38,alpha)` (kırmızı, tahmini destek),
     `rgba(37,99,235,alpha)` (mavi, karşı).
   - `st.markdown(html, unsafe_allow_html=True)` ile göster.
   - BERT WordPiece sürekli ekler (`##` ile başlayanlar) önceki parçayla
     boşluksuz bitişik yazılır; XLM-R `▁` önekli parçalar boşlukla başlar
     (ama XLM-R ısı haritası yok — sadece token paneli). Saf BERT/ELECTRA
     için `##` ekleri bitişik yazılmalı.
4. **`base_value`:** eğer varsa (ön-hesaplanmış JSON'da yoksa göster "—").
   `explanation.base_values` değeri `src/explain.py` çıktısına şu an dahil
   değil; bu yüzden **isteğe bağlı bir alan** olarak tut. Eğer dict içinde
   `base_value` anahtarı varsa `st.caption(f"base: {bv:.3f}")` yaz, yoksa
   göster: `st.caption("base: —")`.

**Veri yolu:**
- Giriş sentetik örnekten geliyorsa (yani `id` biliniyor):
  `outputs/explanations/<model>/<id>.json` dosyasını oku → `tokens`, `values`,
  `pred_label`, `prob`. **Canlı SHAP koşturma.** Dosya yoksa geri düş:
  `explain_sentence(..., max_evals=slider_val)` çağır ve uyar
  (`st.info("pre-computed yok, canlı hesaplanıyor")`).
- Serbest metin: her zaman canlı SHAP.
  - Model `output_dir`'i varsa onu kullan, yoksa `hf_name` ile taban model
    (uyarı göster).
  - `explain_sentence(text, model_source, max_evals=slider_val,
    target="predicted", device=None)`.

#### Tokenizer paneli (ana alan altı)
`st.expander("Tokenizer görünümü")` içine aç:
- Üç sütun: BERTurk | ELECTRA | XLM-R.
- Her sütunda `src.tokenizers_compare.tokenize_sentence(name, text)` çıktısı
  tek tek `st.code(token)` olarak değil, inline kutucuklar (küçük HTML)
  olarak gösterilir.
- Üstte **rozet:** "BERTurk ≡ ELECTRA sözlük" — `vocab_equal` sonucu `True`
  ise yeşil, `False` ise sarı uyarı. Sonuç `outputs/tokenizer_report.json`
  varsa oradan okunur; yoksa anlık hesaplanır.

#### Alt bilgi
- **Pilot uyarısı:** `st.caption(...)` ile
  > "Pilot: 30 sentetik cümle. Sonuçlar istatistiksel olarak ayırt edici
  > değildir; sayı artırımı için ileri çalışma gerekir."
- **İnce ayar metrikleri:**
  - `outputs/berturk/all_results.json` ve `outputs/electra/all_results.json`
    dosyalarından (Trainer'ın `save_metrics("all", ...)` çıktısı) `accuracy`
    ve `f1_macro` oku.
  - Dosya yoksa göster "metrik yok — ince ayar henüz çalıştırılmadı".
  - İki satırlık mini tablo: `Model | Accuracy | F1 (macro)`.

### 2) app/__init__.py
Boş dosya (paket olarak işaretlemek için).

### 3) tests/test_app_smoke.py
Streamlit'in `streamlit.testing.v1.AppTest` ile **hafif açılış testi**.

- Önbellekte `dbmdz/bert-base-turkish-cased` yoksa `pytest.skip`.
- `AppTest.from_file("app/streamlit_app.py", default_timeout=120).run()`.
- Beklentiler:
  - `app.exception` boş (render edilirken hata atmadı).
  - `app.title[0].value` config'teki başlıkla eşleşir.
  - `app.sidebar.selectbox` **vardır** (örnek seçici).
  - `app.sidebar.slider` **vardır** (max_evals).
- Serbest metin boş, varsayılan örnek seçili; ön-hesaplanmış JSON varsa
  canlı SHAP koşturulmamalıdır. Ön-hesaplanmış `outputs/explanations/*`
  yoksa test başarısızlığa düşmek yerine bunu `st.info` olarak gösterip
  render tamamlanmalı.
- Test ~15-30 saniye içinde bitmeli (canlı SHAP yok).
- Not: `AppTest.run()` sırasında streamlit event loop bazen Trainer
  içindeki warm-up'larla çakışabilir; bu yüzden testte sadece ana sayfayı
  render et, user input simüle etme (`click`, `set_value` çağrısı yok).

## Kabul Kriterleri
- `app/streamlit_app.py`, `app/__init__.py`, `tests/test_app_smoke.py` oluştu.
- Söz dizimi AST başarılı.
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q`
  içinde yeni test ya **geçer** ya da önbellek yoksa **skip** olur; önceki
  testler bozulmaz.
- `make -n demo` kuru koşu hâlâ geçerli (Codex değişmez).
- HANDOFF'a T005 girdisi eklendi.
- Codex `make demo` çalıştırmaz (uzun sürer, insan tarayıcıda deneyecek).
  Yalnızca AppTest smoke testi koşturur.
- Kod `HF_HUB_OFFLINE=1` ortamında çalışır; hiçbir yerden ağa çıkmaz.

## Yasak
- `make demo`, `make train`, `make explain`, `make fetch` çalıştırma.
- `configs/demo.yaml`, `Makefile`, `src/*`, `scripts/*` dosyalarına dokunma.
- Dosya silme, `git push`.

## Çalıştırılacak Doğrulama
```bash
python3 -c "import ast; [ast.parse(open(p).read()) for p in ['app/streamlit_app.py','tests/test_app_smoke.py']]; print('syntax ok')"
make -n demo
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
```
