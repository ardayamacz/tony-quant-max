# SHADOW doğrulaması · 31 Aralık 2026 kapanışı

**Karar** Mevcut stoplar korunuyor. Aralık revizyonu fiyat sinyalleri için araştırma örneği. Koşulları doğrulanabilen dört pozisyon da 31 Aralık’a ait. İleri ML listesi henüz yok. 4 Ocak 2027 ve sonrası ayrı izlenir.

## İşlem ve veri kapsamı

| Denetim | Bulgu | Sonuç |
|---|---|---|
| O tarihteki kanıt | 50 pozisyonda 4 uyarısız, 11 engelli, 35 belirsiz | 4/50 yalnız simülasyon için uygun. Gerçek emir teyidi yok. |
| Engeller | 4 açılış ve 2 kapanış kapasitesi, 5 brüt takas | Aynı satırın diğer uyarıları toplama tekrar eklenmedi. |
| Yöntem ve tedbir | 43 işlem yöntemi, 45 zamanında VBTS kanıtı eksik. 35 belirsizde ikisi de eksik. | Aynı tarih, adres, SHA-256 ve eski alanlarla eşleşen bültenler 50/50 sürekli işlemi gösterdi. |
| Sonradan ulaşılan tedbirler | 35 belirsizin 13’ünde geçerli KAP tedbiri, 22’sinde durum hâlâ belirsiz | Geçmiş karar anında olmadığı için yeni uygun örnek yazılmadı. |
| Dakika serileri | 42/50 → 47/50. 17 Aralık BAHKM ve OZYSR ile 25 Aralık RTALB uyuşmuyor. | Uyuşmayan üç seri stop sonrası ölçüme alınmadı. |

[KAP kayıtları ve pozisyon bazında eşleşmeler](december_review.json) içinde 6 BAHKM, 2 DMRGD, 2 EFOR, 1 USHOL, 1 OZYSR ve 1 RTALB var. [BAHKM](https://www.kap.org.tr/tr/Bildirim/1705626) ve [DMRGD](https://www.kap.org.tr/tr/Bildirim/1709517) örneklerinde kredi ve açığa satış yasağı araştırma filtresini tetikler. Nakit işlem olanağı ayrıca incelenir. DMRGD’de [brüt takas](https://www.kap.org.tr/tr/Bildirim/1714552) 22 Aralık’ta başladı. Diğer kaynaklar [EFOR](https://www.kap.org.tr/tr/Bildirim/1712689), [USHOL](https://www.kap.org.tr/tr/Bildirim/1713362), [OZYSR](https://www.kap.org.tr/tr/Bildirim/1715340) ve [RTALB](https://www.kap.org.tr/tr/Bildirim/1716155).

**Sonraki kapanışlarda** önce karar ve hedef seansı, teknik liste sırası, kayıt zamanı ve özetler eşleştirilir. Ardından karar anındaki tedbir listesi, resmî yöntem, brüt takas ve miktar kontrol edilir. Tüm sıralar ML adaylığından bağımsız izlenir. Eksik kanıt ayrı sayılır. İlk günü geriye dönük doldurma yok.

## Stop sonrası toparlanma

İlk 42 seride stop sonrasında işlem görülen 24 örneğin 16’sı alışa döndü. Alışa ilk dokunuş için stoptan sonraki işlem hacmi pozitif dakikanın en yüksek fiyatı kullanıldı. Kâr için kapanışa kadar tutulmuş tüm miktardan iki yönde 10’ar baz puan kayma düşüldü. Komisyon sıfır. Bu varsayımla alışın %0,2002 üzerinde dahi yaklaşık başa baş kalınır.

| İlk 16 gözlem | Net kârlı 8 | Net sıfır veya zararlı 8 |
|---|---:|---:|
| Stoptan ilk dönüşe kadar medyan süre | 17,5 dk | 9,5 dk |
| İlk dönüş öncesi en düşük fiyatın alıştan medyan farkı | −%2,06 | −%2,63 |
| Dönüşten önce ikinci stop (−%2) | 5/8 | 5/8 |
| Dönüş dakikasının kapanışında net kâr | 2/8 | 3/8 |
| Tam 15 dakika sonraki kapanışta net kâr | 4/7 | 4/8 |
| Aynı gün kapanışında medyan net | +%5,76 | −%0,82 |

Kârlı sekiz örneğin altısı DMRGD ve MHRGY’de toplandı. İlk 16’da tüm işlem koşulları doğrulanmış örnek yok. Hızlı dönüş kazananları ayırmadı. İkinci stop iki grupta eşit sıklıkta görüldü. Daha sığ ilk düşüş bir araştırma sorusu olarak kalıyor. Yeni günlerde aynı kıyas korunacak.

Geniş örnekte 26 stop sonrası izlenebilir pozisyondan 18’i alışa döndü. INDES +%1,58 ve CRFSA −%0,41 eklenince dağılım 9’a 9 oldu. Medyan süreler 18 ve 14 dakika. Tüm 50 fiyat senaryosunda kademeli ortalama +%0,30 ve en kötü −%3,35, tutma ortalaması +%1,20 ve en kötü −%11,05. Bu pozisyon ortalamalarıyla satış kuralı seçilmedi.

## On tahmin hedefi ve sekiz değişken

669 fiyat etiketinin 517’si pozitif. Bunların 371’i XU100’ü geçti. Kalan 146’nın 140’ı tek bir sonuç gününde, 31 Aralık’ta. İki karar günü, ayrıştırma gücünü sınamaya yetmiyor. 102 gün yalnız asgari öğrenme eşiği.

- On hedefte yalnızca sonuç öncesi kaydedilmiş tahminler kullanılır. Net kârlılarda endeksi geçen ve geçemeyen çiftlerin doğru sıralanma oranı (AUC) aynı gün içinde ölçülür. Beraberlik yarım puan, düşük risk tercih edilir. İki sınıfın da bulunduğu günler eşit ağırlıklıdır. Eksik koşullu hedefler dışarıda kalır. Henüz ölçülebilen hedef yok.
- Sektör farkı, beş günlük uzama, açılış boşluğu, düşüşten dönüş, fiyat ve hacim ayrışması, piyasa genişliği ve diğer adaylarla korelasyon için son karar kapsamı 198/198. Ardışık seçimde 195/198. Önceki üç seri bilinmiyor. Bu kapsam performans ölçmez.
- Her değişken aynı örneklerde ortak girdilere tek başına eklenir. En az 60 eğitim, 1 ara, 20 doğrulama, 1 ara ve 20 son test günü gerekir. Her deneyde önceki sonuçlar kullanılır. Doğrulamada azalıp testte artan veya değişmeyen mutlak hata aşırı uyum uyarısı verir. İleri testte tamamlanmış haftaların eşleştirilmiş hata farklarına işaret testi ve sekiz deneme için Holm düzeltmesi uygulanır. Sonuçlar keşifseldir. Henüz sekizi de veri topluyor. Kabul, eleme ve terfi yapılmadı.
- Mevcut kapanış isteğiyle üretilen özette `lab.execution`, `lab.scorecard.positive_separation` ve `lab.features` izlenir. Yalnız uç değer bulunan seride stop sonrası dakika yolu bilinmiyor olarak kalır. Aynı SHADOW gözlemi tekrar sayılmaz. Özetle tam kayıt ve kaynak makbuzu birlikte kontrol edilir.

## Yerel arayüz ve tekrar denetimi

Kısmi yerel kopyada sürümdeki 45.690.880 baytlık `data/market.sqlite` eksikti. `terminal_home.index_frame` endeks serisini okuyamıyordu. Dokuz arayüz testi uyarıya rağmen geçiyordu. Aşağıdaki ilk komut yerel Git nesnesinden yalnız eksik dosyayı geri getirir. Mevcut veya uyumsuz dosyanın üzerine yazmaz. SHA-256, SQLite bütünlüğü, 380 XU100 barı, seans ve kapanış getirisini kontrol edip arayüz testinde aynı uyarı çıkarsa başarısız olur. SQLite bağlantısının engellendiği denemede SHADOW kapanış içeriği aynı özeti verdi.

```sh
python -m shadow_execution.ui_fixture
python -m unittest discover -s shadow_execution -t . -q
python -m adaptive_ml verify
python -m shadow_execution audit --full --paths /veri/paths.json.gz
python -m shadow_ml_lab.reconcile /veri/paths.json.gz /veri/recon.json.gz > /tmp/xtony-review.json
cmp /tmp/xtony-review.json shadow_ml_lab/december_review.json
```

Son iki kontrol [ilk dakika arşivi](https://github.com/ardayamacz/tony-quant-max/actions/runs/53219357492) ve [ikinci kaynak denetimi](https://github.com/ardayamacz/tony-quant-max/actions/runs/53277049217) girdilerinin yerel kopyalarını gerektirir. Ham veriler depoya eklenmedi. Araştırma arşivinin SHA-256 mührü `a0aa210556fbb213f11a0184b1bbbb96292e1f8621a29a9b636c3a153e16d70c`. [Aralık incelemesinin](december_review.json) data alanı için özet `cc31a0dfed12b7e03c2fa7bd998849f939bb6aec2a9e2ca7ba6eaee47d6a0ae9`.
