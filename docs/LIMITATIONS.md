# Pilot değerlendirmesinin sınırlamaları

## Maskeleme token'ı [MASK] ve dağılım dışılık

Faithfulness değerlendirmesinde seçilen model alt sözcükleri, tokenizer'ın
`mask_token_id` değeriyle (`[MASK]`) yerinde değiştirilir. LIME pertürbasyonları
da aynı işlemi kullanır. BERTurk masked language modeling (MLM) hedefiyle
ön eğitildiği için bu token ön eğitimde karşılaşılan bir girdidir; bu durum
maskelenmiş sınıflandırma girdilerinin tümüyle doğal olduğu anlamına gelmez.

ELECTRA discriminator için `[MASK]` token'ı ön eğitim dağılımı dışındadır.
Discriminator, replaced token detection ile eğitilir: generator'ın
tamamladığı dizileri görür; generator'a verilen `[MASK]` girdilerini görmez.
Bu nedenle ELECTRA'nın maskelenmiş örneklere verdiği olasılıklar,
BERTurk'ünkine kıyasla sistematik biçimde farklı davranabilir.

Modeller arası faithfulness farkları yorumlanırken bu dağılım dışılık farkı
akılda tutulmalıdır. Bu pilot verisinden “ELECTRA daha az sadık” sonucu
çıkarılamaz. Raporlardaki `n_skipped_alignment`, kayıtlı açıklamalarla model
alt sözcükleri hizalanamadığı için değerlendirilmeyen örnekleri gösterir;
bu sayı model × yöntem × kaynak başına bir kez sayılır, k/mod boyunca toplanmaz.

## Pilot sonrası alternatifler

- `<pad>` ile maskeleme; attention mask davranışı ayrıca tanımlanmalıdır.
- Token silme ve kalan metni yeniden tokenize etme.
- Seçilen token embedding'lerini ortalama embedding ile değiştirme.

Bu seçenekler pilot sonrasında aynı örneklerde karşılaştırılabilir; burada
ölçülmüş alternatif sonuçlar olarak sunulmazlar.

## Eski çıktıların kullanımı

T012 öncesindeki string→ID maskelemesiyle üretilen faithfulness ve LIME
çıktıları analizlerde kullanılmamalıdır. Yeni LIME kayıtları
`perturbation_space="model_subword"` alanıyla işaretlenir. Eski dosyalar
otomatik silinmez veya üzerine yazılmaz; düzeltilmiş tam koşuları insan
geliştirici başlatmalıdır. Eski betikler yalnızca açık `--force-legacy`
veya `FORCE_LEGACY=1` seçimiyle çalışır ve uyarı vermeye devam eder.
