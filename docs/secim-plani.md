# XTONY · Hisse seçimi için deney planı

20 Aralık 2026 · Araştırma sürümü selection-v1 · Karar sahibi mevcut radar

**Karar**  
Mevcut sıralamayı koruyoruz. Öncelik, ertesi seansta ağır kayıp yaşayan hisse oranını düşürmek. Aylık model ve kayıp riski modeli kapanıştan sonra ayrı dosyalara kaydedilecek. Hiçbiri emir gönderemez, sanal hesapları değiştiremez veya kendini ana model ilan edemez.

## Son üç ölçüm

İlk üç hisse, ilk yayımlanan kapanış listesindeki sıraya göre eşit ağırlıklı. Ölçüm ertesi seans açılıştan kapanışa. Alış ve satışta ayrı ayrı binde bir varsayıldı. Başarı için net getirinin hem sıfırı hem de aynı aralıktaki XU100 getirisini aşması gerekiyor. Tüm fiyatlar ikincil kaynaklara dayanıyor.

| Seçim → ölçüm | İlk üç net | XU100 | Başarılı hisse | İlk üç dışında başarılı |
|---|---:|---:|---:|---|
| 15 → 16 Aralık | −%1,38 | −%1,93 | 1/3 | AHGAZ +%0,55 |
| 16 → 17 Aralık | −%0,44 | +%1,07 | 0/3 | BAHKM +%1,95 |
| 17 → 18 Aralık | +%4,44 | +%0,90 | 2/3 | Yok |

İlk üçteki 9 seçimden 3'ü, tüm listedeki 17 seçimden 5'i başarılıydı. İlk gün sepet endeksi geçti ama para kaybetti. Son gün ENTRA pozitif kaldı fakat endeksin gerisindeydi. 16 ve 17 Aralık ölçümlerinde ilk üçte en zayıf kalan HRKET ve HKTM'nin sıralamasına en yüksek katkı 20 günlük göreli güçten ve geçmiş düşüşlerde pozitif kalma oranından geldi. 17 Aralık'ta kaçırılan BAHKM'nin öne çıkan ölçüleri günlük endeks farkı ve göreli hacimdi. Bu üç gün ağırlık değiştirmek için yetersiz.

18 Aralık kapanışı için 103 hesaptan 95'i dolu liste verdi. Hisse sırası göz ardı edildiğinde 20 benzersiz sepet kaldı. HRKET 74 ham ve 7 tekil oy, HKTM 34 ham ve 9 tekil oy aldı. Tekil sepetler de benzer göstergeleri paylaşabilir. [Kayıt örneği](../output/xtony/selection_preview.json) 20 Aralık'ta hesaplandı. İleri dönem sayacına girmez. 18 Aralık seçiminin hedefi 21 Aralık. Sonucu henüz yok.

## Geçmiş çalışma

575 sembollük güncel evren, 2023 ısınma verisi, 2024'ten eğitim, 2025 başından 17 Aralık 2026 kapanışına kadar değerlendirme kullanıldı. 18 Aralık tam evren arşivi bu tarihsel veri tabanında bulunmadığı için son gün dışarıda. Daha önce incelenmiş bir dönem, bugünkü üyelikler ve sonradan düzeltilmiş fiyatlar kullanıldı. Bütün sonuçlar REUSED_HISTORICAL_BENCHMARK.

- 15.065 aday satırının 134'ünde bir sonraki seans sonucu yok. Seçimden önce bu satırlar elenmedi. Test döneminde ilk 15 sınırından sonra 490 sinyal günü ve 6.595 tahmin kaldı. 68 hisse sonucunu ölçemedik. Bir üyenin bile sonucu eksikse o sepet ölçülmedi. Sıradaki hisse onun yerini alamaz.
- Aylık lojistik model önceki en fazla 180 aday gününü kullanır. En az 90 ölçülebilir gün gerekir. Son eğitim sonucu yeni aya taşamaz. 14 takvim gününden eski eğitim sonu, yetersiz sınıf veya bozuk model özeti varsa çalışmaz. İki ayrı hedef ortak başarı ve en az %3 net kayıptır.
- Girdiler düşüş dayanıklılığı, göreli güç, trend, risk, likidite, hacim, mevcut puan, seçim günü endeks hareketi, düşüşte risk ve yükselişte trend etkileşimleridir. Ortalama ve standart sapmalar eğitim örneğinden gelir. Sabit L2 katsayısı 20, kesme terimi cezasız. Hedef gün getirisi ve gerçekleşme maskesi tahmin API'sinde kabul edilmez.
- Referans yalnızca mevcut sıralamanın ilk üçü. En çok üç hisseye eşit ağırlık. İşlemsiz gün getiri hesabında sıfır, başarı hesabında isabetsiz. Sonucu eksik gün ayrı. Satırlardaki referans oranı sadece ilgili yöntemle ortak aktif seanslara aittir.

| Yöntem | Ortak seans | Aktif | Referans başarı | Deney başarı | Ortak gün başına net fark | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Piyasa yönüne göre sabit ağırlık | 459 | 459 | %48,58 | %49,46 | −0,171 puan | 0,6791 |
| Aylık başarı modeli | 454 | 454 | %48,24 | %53,96 | +0,174 puan | 0,0690 |
| Risk ayarlı sıralama | 456 | 456 | %48,25 | %53,29 | +0,164 puan | 0,1760 |
| Seçici eşik | 458 | 275 | %50,91 | %56,36 | +0,087 puan | 0,0010 |

Holm testi, dört karşılaştırmada **tüm ortak günlerdeki** sepet başarısını kullanır. Seçici eşiğin anlamlı farkı olumsuz yöndedir. 490 günün 192'sinde liste boş kaldı. Ortak günlerin bütününde başarı %33,84'e düştü ve fark −14,85 puan oldu. Bu kuralı tek başına uygulamıyoruz.

Ortalama net farklar portföyün birikimli getirisi değildir. Beş gözlemli hareketli bloklardan 4.000 tekrar, sıfır merkezli iki yönlü test ve sonlu örnek düzeltmesi kullanıldı. Aylık modelin net farkı için %95 aralık −0,054 ile +0,387 puan, risk ayarlı sıralama için −0,105 ile +0,426 puan. Önceki sürümlerdeki tüm aramalar bu dört testin düzeltmesine dahil değil. Yön, yıl ve maliyet sonuçları keşif amaçlı.

### Neyi önceliklendiriyoruz?

1. **Kayıp riskini düşürmek.** Ortak başarı tahmininden %3 kayıp olasılığının yarısı çıkarıldı. 456 ortak seansta en az %3 düşenlerin günlük ortalama payı %21,05'ten %13,38'e indi. Fark için düzeltmesiz blok aralığı −9,80 ile −5,68 puan. 2025'te %21,89 → %14,74, 2026'da %20,27 → %12,01. Günlük ortalama net fark 2025'te −0,013, 2026'da +0,365 puan. Kayıp azalışı ikinci bir araştırma ölçüsüdür. Getiri üstünlüğü henüz belirsiz.
2. **Yanlış zamanda alımı sınamak.** Risk ayarlı modelin günlük ortalama net farkı sinyal gününde piyasa düşmüşse +0,421, yükselmişse −0,082 ve yataysa +0,121 puan. Sınır ±%0,25. Bu alt gruplara göre kuralı sonradan değiştirmiyoruz. Ertesi seansın endeks yönü yalnızca sonuç ölçümünde kullanılıyor.
3. **Güven ve maliyeti ayrı izlemek.** Eğitim döneminin taban oranına göre başarı için Brier beceri puanı +0,0082, ağır kayıp için +0,0342. Tahminler kesinlik ifade etmez. Risk ayarlı sıralamanın ortak gün ortalama net getirisi toplam 20, 50 ve 100 baz puan maliyette sırasıyla +%0,516, +%0,215 ve −%0,284. Gerçek kayma, sıra, kapasite ve para aktarımı simüle edilmedi.
4. **Eksik veri etkisini ölçmek.** [Üç endeks açılış ve kapanışı](../radar_index_references.csv) olmadan iki mart ayındaki beşer aday gününde eğitim fazlasıyla eski kaldı. Aylık yöntem 326 eşleşmiş günde +4,60 puan başarı farkına ve 0,3562 Holm p değerine geriledi. Ana deneyde eksik sonuçlar en kötü veya en iyi yönde varsayılırsa aylık yöntemin başarı farkı 0 ile +10,61 puan arasında. Bu sınırlar, eksik verinin olası etkisini gösterir.

## Kapanıştan sonra yapılacaklar

| Sıklık | İş ve kabul ölçüsü | Sorun olduğunda |
|---|---|---|
| Her tam tarama | Gün, kapanış saati, ilk yayın, son fiyatlar, semboller, puanlar, model özeti ve en az %90 kapsam tutarlı olmalı. Aynı gün tek karar. | Geç kaydı ileri sayma. Kaynağı ve hatayı kaydet. |
| Sonraki seans | Önceki seçimi yalnızca hedef tarih ile ve tüm üyeler ölçülmüşse kapat. Ortak başarı, en az %3 kayıp, endeks düşüşünde pozitif kalma, net fark ve kaçırılanları kontrol et. | Sonraki günün fiyatını ikame etme. İlk tahmini ve ölçülmüş sonucu değiştirme. |
| Her hafta | İlk üç ile tekil oyu eşleştir. Yeni seçim üreten günleri say. Aynı göstergelere dayanan hesapların bağımlılığını ve likiditeyi incele. Yönlere göre maliyet ve kalibrasyon kaymasını raporla. | Yeni kanıt yoksa son rakamı yeni gözlem gibi tekrarlama. |
| Ay değişimi | Yalnızca önceki aya kadar sonuçlanmış veriden aynı modeli yeniden eğit. Önceki dosyaları ve önceki seçimleri koru. | Veri yetersizse seçim deneyini durdur, mevcut radarı koru. |
| İlk resmi inceleme | Yöntem başına en az 60 ortak aktif seans, 20 aktif düşüş seansı ve 20 farklı sepet. İki ayrı zaman diliminde net getiriyi, kayıp oranını ve maliyeti yeniden incele. | Eşik geçilmesi otomatik geçiş yetkisi vermez. |

Aynı günlük listeleri farklı sırayla veren hesapların oyu birleştirilir. Sektör karşılaştırması için tüm adaylarda o seansa ait zamanında alınmış sektör bilgisi gerekir. [18 Aralık'taki yedi hissenin sektörleri](../reference/selection_sectors.csv) ve [kapanış kontrolleri](../reference/closes.csv) sonradan toplandı. Orijinal sağlık raporunun kısmi durumu değişmedi. Yahoo endekslerinin grup yüklemesi eksik kaldığında aynı kaynağa bir tekil istek yapılıyor. Kota hatası tekrarları durdurur.

## Tekrar üretme ve denetim

Tam tarihsel veri tabanı gerekir. Uzak depodaki daha dar BIST 100 dosyası bu çalışmanın yerine kullanılamaz. Veriler yalnızca okunur. Komutları proje kökünde çalıştır.

~~~bash
python selection_lab.py --db data/market.sqlite --through 2026-12-17 > selection-replay.json
python -m unittest discover -s tests -p 'test_selection_watch.py' -v
python -m unittest discover -s tests -v
python ops_xtony.py verify
~~~

[Deney çıktısı](../output/xtony/selection_study.json) aylık katsayıları ve eşleştirilmiş deneyleri içerir. Her kapanışın kayıtları output/xtony/shadow_v1 altında saklanır. shadow_monitor.json son durumu gösterir. shadow_error.json geçerli bir hata varsa yazılır. Test verileri geçici dizin dışına çıkmaz.

**Kaynaklar**  
[Borsa İstanbul 2024](https://www.borsaistanbul.com/files/pay-piyasasi-2024-yili-tatil-tablosu.pdf) · [2025](https://borsaistanbul.com/files/pay-piyasasi-2025-yili-tatil-tablosu.pdf) · [2026](https://borsaistanbul.com/files/pay-piyasasi-2026-yili-tatil-tablosu.pdf) · [Olasılık kalibrasyonu](https://scikit-learn.org/stable/modules/calibration.html). 2027 takvimi geçici kabul edilmeye devam ediyor.
