# T000 — Handshake

## Amaç
Claude ↔ Codex dosya tabanlı iletişim protokolünü ilk kez uçtan uca
doğrulamak. Hiçbir kod üretilmeyecek; sadece bir sayım ve bir satır ekleme.

## Yapılacak İş (yalnızca bu adımlar)
1. `docs/HANDOFF.md` dosyasını oku.
2. `Claude:` ile başlayan satırların sayısı (`C`) ile `Codex:` ile başlayan
   satırların sayısı (`X`) toplamını hesapla: `N = C + X`.
   - Satır başında herhangi bir boşluk olabilir; tam eşleşme bu iki
     önekle başlayan satırlardır.
3. `docs/HANDOFF.md` dosyasının **sonuna**, yeni bir satır olarak tam olarak
   şunu ekle (tırnaklar olmadan, N yerine hesaplanan sayı):

   ```
   Codex(exec): T000 tamam, N satır gördüm
   ```

## Dokunulacak Dosyalar
- `docs/HANDOFF.md` (sadece sona bir satır ekleme).

## Dokunulmayacak
- Başka hiçbir dosya değişmeyecek. Yeni dosya oluşturulmayacak.
- `tasks/`, `AGENTS.md`, `CLAUDE.md`, `README.md`, `meetings/`, `src/`, `tests/`
  klasörlerine dokunulmayacak.

## Kabul Kriterleri
- `docs/HANDOFF.md` dosyasının son satırı tam olarak
  `Codex(exec): T000 tamam, N satır gördüm` biçimindedir ve `N` doğru hesaplanmıştır.
- `git status` çıktısında sadece `docs/HANDOFF.md` değişmiş görünür.

## Çalıştırılacak Hedef
Bu görev için derleme/test yok. Doğrulama olarak:
```bash
git status --porcelain
tail -n 3 docs/HANDOFF.md
```
