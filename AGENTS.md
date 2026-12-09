# AGENTS.md — Ortak Çalışma Kuralları

Bu dosya, bu depoda çalışan iki yapay zekâ ajanının (Claude ve Codex) ortak
kurallarıdır. Her ikisi de bir oturumun başında bu dosyayı okur ve uyar.

## 1. Proje

- **Konu:** Konu 31 — Türkçe metinlerde büyük dil modeli (LLM) kararlarının
  **açıklanabilirliği** (explainability).
- **Demo:** Cuma, **11 Aralık 2026** tarihinde sunulacak.
- **Dil kuralı:** Kaynak kod ve kod içi yorumlar **İngilizce**; dokümanlar,
  görev notları ve commit mesajları **Türkçe**.

## 2. Roller ve Sahiplik

| Ajan | Rol | Sahip olduğu klasörler / dosyalar |
|------|-----|-----------------------------------|
| **Claude** | Mimar + gözden geçiren | `docs/`, `configs/`, `tasks/`, `AGENTS.md`, `CLAUDE.md` |
| **Codex** | Uygulayıcı + doğrulayıcı | `src/`, `tests/`, `scripts/`, `app/` |

**Sahiplik kuralı:** Hiçbir ajan başka bir ajanın klasörüne doğrudan yazmaz.
Bir sınırı aşmak gerekiyorsa, değişiklik önerisi `docs/HANDOFF.md` içine not
olarak bırakılır ve sahibi uygulamaya davet edilir.

Ortak dosyalar (`README.md`, `.gitignore`, `meetings/`) yalnızca insan
yönlendirmesiyle değiştirilir.

## 3. İletişim Protokolü

İletişim, dosya tabanlıdır. Sohbet geçmişine değil, repoya güvenilir.

1. **Görev açma (Claude):** Claude, her iş için `tasks/T###-kisa-ad.md`
   oluşturur. Şablon:
   - **Amaç:** iş neden yapılıyor.
   - **Dokunulacak dosyalar:** beklenen yol listesi.
   - **Kabul kriterleri:** ölçülebilir madde listesi.
   - **Çalıştırılacak hedef:** örn. `make test` veya `make lint`.
2. **Uygulama (Codex):** Codex görevi okur, sadece kendi sahip olduğu
   klasörlerde değişiklik yapar, testleri çalıştırır ve sonucu
   `docs/HANDOFF.md` içine ekler.
3. **HANDOFF girdisi (Codex):** 3-5 satır, en üste eklenir:
   - Tarih (YYYY-MM-DD).
   - Yapılan (hangi görev, hangi dosyalar).
   - Açık kalan / riskler.
   - Durum etiketi: `DONE`, `NEEDS_REVIEW` veya `BLOCKED`.
4. **Gözden geçirme (Claude):** Claude diff'i inceler. Düzeltme gerekiyorsa
   aynı görevin bir sonraki turu için `tasks/T###-r1.md`, `-r2.md` yazar.
5. **Tur limiti:** Bir görev için **en fazla 3 revizyon turu**. Üçüncü tur
   kapandığı hâlde kabul kriterleri karşılanmıyorsa, konu insana taşınır
   (HANDOFF'a `ESCALATE` etiketi düşülür).

## 4. Yönlendirme (Tek Yönlü)

- **Claude → Codex:** Claude, Codex'i gerektiğinde şu komutla çağırabilir:

  ```bash
  codex exec -s workspace-write -C "$(pwd)" "tasks/T###-ad.md dosyasındaki görevi uygula"
  ```

  - `-s workspace-write`: Codex çalışma kopyasına yazabilir, ama sandbox
    dışına çıkamaz.
  - `-C`: çalışma kökü bu depo olarak sabitlenir.
  - **Yasak bayraklar:** `--dangerously-bypass-approvals-and-sandbox`,
    `--dangerously-bypass-hook-trust`, `-s danger-full-access`. Bunlar hiçbir
    koşulda kullanılmaz.
- **Codex → Claude:** Codex, Claude'u çağırmaz. İnceleme gerekiyorsa
  `docs/HANDOFF.md` içine `NEEDS_REVIEW` etiketiyle not düşer; Claude bir
  sonraki turda bunu görür.
- **Uzun koşular yasak:** `make train` ve benzeri tam eğitim koşuları
  `codex exec` üzerinden **çalıştırılmaz**. Codex yalnızca kodu yazar ve
  `--max-steps 20 --smoke` ile kısa bir duman testi koşturur. Tam eğitimi
  insan ayrı bir terminalde başlatır.

### 4.1 Ağ ve Uzun Koşu Kuralı
Codex sandbox'ı (`-s workspace-write`) **ağa çıkamaz**. Bu nedenle:

- `pip install` / `make setup`, Hugging Face'ten model veya veri indirme
  (`make fetch`), ve tam eğitim (`make train`) **insan geliştirici tarafından
  ayrı bir terminalde** çalıştırılır. Bu komutlar `codex exec` üzerinden
  denenmez.
- Codex yalnızca kodu yazar ve **önbellekteki (cache'li) dosyalarla çevrimdışı
  çalışan kısa testler** koşturur. Çevrimdışı mod için:
  ```bash
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q
  ```
- Codex bir indirme veya ağ erişimi gerektiren adımla karşılaşırsa **durur** ve
  `docs/HANDOFF.md` içine `NEEDS_HUMAN` etiketiyle not düşer; hangi dosyanın /
  modelin önbelleğe alınması gerektiğini açıkça yazar.
- Testler, gerekli önbellek yoksa **başarısız olmaz, atlanır** (pytest skip).

## 5. Güvenlik Sınırları

Aşağıdaki işlemler **her iki ajan için de** insan onayı gerektirir; otomatik
yapılmaz:

- Dosya veya klasör silme (`rm`, `git rm`).
- `git push`, `git reset --hard`, `git force-push`, dal silme.
- Depo dışına yazma, sistem paketi kurma, ağ üzerinden bilinmeyen kaynaklara
  erişim.
- `.git/`, kimlik bilgileri, `.env` benzeri dosyalara dokunma.

Onay bypass bayrakları (yukarıdaki yasak liste) kullanılmaz. Pre-commit veya
benzeri hook'lar `--no-verify` ile atlanmaz.

## 6. Commit ve Dal

- Her ajan kendi değişikliğini küçük, odaklı commit'lerle verir.
- Commit mesajı Türkçe, konu satırı 72 karakteri aşmaz.
- Ana dalda doğrudan çalışılır; `git push` insana aittir.
