# Kapanışta kanıt ve 20 seanslık likidite karşılaştırması

Yalnız araştırma dalı kullanılır. Üretimin kaydettiği veriler okunur. Ek fiyat sorgusu, geçmiş gün için SHADOW tahmini, emir, model terfisi veya yeni bir çalışma saati yoktur.

## İleri kayıt

- `decision_sources` alanı, aynı günün BIRLESIK-1 karar dosyasını, saatini ve özetini doğrular. Kaynakların ortak ve birleşik tedbir listelerinin büyüklüğünü, tek kaynağa düşüşü ve farklı kaydedilen seçilmiş hisseleri gösterir. Karar filtresindeki birleşim aynen korunur.
- `exit_check` alanı yalnız kapanan seansı ele alır. Önceki SHADOW kararı yoksa, o güne ait geçerli BIRLESIK-1 fişi üzerinden veri kalitesi ve hesaplanabilen fiyat sonuçları izlenir. Önceki ATR, ileri skor veya işlem başarısı üretilmez. Günün fiyat dosyası henüz yoksa durum `MISSING_TAPE` olur. Eski seri `OUTSIDE_FORWARD` olarak ayrılır.
- Özetin `conditions` alanı mevcut yöntem, tedbir ve açılış/kapanış kontrollerini sayar. `standard_volume` satış dakikalarının ayrı kontrolüdür. Belgelenmemiş hacim geçer sayılmaz. `price_means` yalnız dört yöntemin de aynı anda ölçülebildiği ortak pozisyonlardaki fiyat ortalamalarıdır. Emir gerçekleşmesini göstermez.
- Hedef seansın tam dakika dizisi mevcutsa hem SHA-256 hem eski fiyat kanıtı doğrulanır. Üretim kuralı ilk çubuğu ve yeni zirve veya dip oluşturan çubukları saklar. Diğer dakikalar, o ana kadarki fiyat aralığının içinde kalır. Sabit seviyelerin ilk geçişleri bu yüzden korunur. Hareketli stop ve ilk 15 dakika deneyi için her boşlukta henüz kullanılmayan seviyelerin bu aralıktan erişilebilirliği kontrol edilir. Erişim mümkünse sonuç boş kalır. Eksik dakikalar doldurulmaz. Tam dizi mevcutken hesaplanabilir denilen her durumda bütün satış olayları ve net getiri tam diziyle karşılaştırılır.
- Bir dakikaya denk gelen tüm kademeler birlikte ele alınır. Bütçe açılış fiyatına bölünür ve tam lota aşağı yuvarlanır. Satış miktarı üçte birlere ayrılır. Dakikalık hacim alt tam lot sınırından azsa `SHORT`, yalnız yuvarlama sonucu değişiyorsa `ROUNDING`, veri yoksa `UNKNOWN`, gün içi kademe yoksa `NO_SALE` yazılır. `COVERED` yalnız toplam hacmin miktarı karşılayabildiğini gösterir. Fiyat kademesindeki sıra ve karşı taraf bilinmez.

## Aralık karşılaştırması

Önceki özel denetim paketindeki üç sıkıştırılmış girdiyi açmadan aynı dizinde tutun. Sürümdeki Aralık arşiviyle depo kökünde çalıştırın.

```sh
python -m unittest shadow_execution.test_coverage -q
python -m shadow_follow.sensitivity /paket > kontrol.json
```

Her işlemden önceki son 20 seans kullanılır. Son seans karar tarihidir. Sonradan indirilen tarihli bültenler yalnız geçmiş duyarlılık hesabında kullanılabilir. `archive_days` karar anında gerçekten arşivlenmiş gün sayısını verir. 11 seans içinde tam 20 günlük karar anı kanıtı yalnız 30 Aralık sinyalinde vardır. Diğer günler ileri performansa veya eğitime katılmaz.

Her iki kol aynı sıralara ve tutarlara sahiptir. Sadece 18/20 testi birinde 10.000 TL, diğerinde 36/28/20/11/5 bin TL kullanır. Elenen tutar nakitte kalır. Çift yönlü binde bir kayma satışta kalan miktara da uygulanır. Sabit 100.000 TL günlük katkılar ile bileşik dönem sonuçları ayrı tutulur. Üç teyitsiz dakika dizisi yalnız kanıtın yeterli olduğu fiyat deneylerine dahil edilir. İlk 40 ortak pozisyon ana karşılaştırma olarak korunur.

- 16 Aralık HKTM, saat 10.49. 382 lotun ilk üçte biri 127–128 lot gerektirirken dakikalık hacim 81. Bu kayıt 22 belirsiz pozisyondan biri. Yeni uyarı daha önceki 11 engelin tanımını değiştirmez.
- 21 Aralık KLSYN için 18 Aralık sinyal günündeki [KAP tedbiri](https://www.kap.org.tr/tr/Bildirim/1700399) o günün kapanışında bitti. Sinyal ve işlem günü ayrı tutulur. İlgili tedbirin sonlanması başka tedbirlerin bulunmadığını göstermez.
- 25 satırlık koşullu grupta dört uyarısız ve 21 tedbir durumu eksik işlem vardır. Son gün çıkarıldığında hem likidite kararı hakkındaki getiri farkı hem de farklı alt kümelerdeki ATR farkı yön değiştirebilir. Eksik kanıtı olan işlemler işlem yapılabilir sınıfına alınmaz. Bu sonuçlar kural değişikliği için yeterli değildir.
