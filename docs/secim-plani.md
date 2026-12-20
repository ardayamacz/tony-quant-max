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

## 20 Aralık 2026 · Dönemler arası kontrol

**Ana sıralama ve ağırlıklar korunuyor.** Mevcut risk cezası, altı yılın her birinde ağır kayıp yaşayan hisse payını azalttı. Sepet başarısını ise yalnızca 2026'da artırdı. Bu sonuç riskin takibi için yararlı. Daha iyi getiri sağlandığını göstermiyor.

Her iki yöntemin fiyatları tam olan seanslar eşleştirildi. İlk sayı mevcut ilk üçü, ikinci sayı aynı adaylardan risk ayarlı seçimi gösterir. Başarı için sepet ertesi seansın açılışından kapanışına kadar maliyetten sonra hem kazandırmalı hem de endeksi geçmeli. Ağır kayıp oranı, önceki kapanışta seçilen hisselerden en az %3 net kaybedenlerin günlük paylarının ortalamasıdır.

| Dönem | Eşleşen seans | Sepet başarısı | Endeks düşerken pozitif sepet | Ağır kayıp oranı |
|---|---:|---:|---:|---:|
| 2021 | 232 | %46,12 → %44,40 | %48,67 → %47,79 | %21,05 → %17,60 |
| 2022 | 236 | %48,31 → %43,22 | %50,50 → %45,54 | %19,87 → %17,44 |
| 2023 | 212 | %45,28 → %41,51 | %46,09 → %44,35 | %25,08 → %20,20 |
| 2024 | 225 | %50,22 → %43,11 | %56,25 → %42,19 | %22,52 → %18,52 |
| 2025 | 233 | %48,07 → %47,21 | %51,15 → %53,44 | %21,89 → %14,74 |
| 2026, 17 Aralık'a kadar | 222 | %48,20 → %59,91 | %46,79 → %62,39 | %20,27 → %12,01 |
| 2021–2024 | 908 | %47,47 → %43,06 | %50,55 → %44,64 | %22,08 → %18,37 |
| 2025–2026 | 456 | %48,25 → %53,29 | %49,17 → %57,50 | %21,05 → %13,38 |

Yıllık satırlarda seçim ve sonuç aynı yıla aittir. Toplamlarda dönem içinde yıl atlayan seanslar da sayılır. Eski dönem 2020'deki verilerle başlatıldı. Her ayın eğitiminde yalnızca ay başından önce gerçekleşmiş sonuçlar kullanıldı. 2024 öncesi işlem takvimi arşivde fiyatı bulunan seanslardan oluşturuldu. Güncel hisse evreni ve düzeltilmiş fiyat geçmişi kullanıldığı için listeden çıkan hisseler eksik kalabilir. Bulguların tamamı geçmiş dönem araştırmasıdır.

- **Getiri ve kayıp ayrı değerlendirildi.** Risk ayarlı sepetin ortalama günlük net farkı eski dönemde −0,048 puan, son dönemde +0,164 puan. %95 blok aralıkları sırasıyla [−0,192, +0,110] ve [−0,105, +0,426] puan. İkisi de sıfırı içeriyor.
- **Eksik fiyatlara duyarlılık kontrol edildi.** Sinyali olan 991 ve 490 günün tamamında, bilinmeyen kayıp olaylarını iki yöntem arasındaki farka en olumsuz ve en olumlu yönde atadık. İki yöntemde de aynı gün seçilen bir hisseye aynı sonuç verildi. Ağır kayıp payındaki fark 2021–2024 için [−4,64, −3,03], 2025–2026 için [−9,12, −7,07] puanda kaldı. Bunlar eksik sonuç sınırlarıdır. Örnekleme belirsizliği ayrıca ölçülür.
- **Mevcut beş gösterge sınandı.** Eşit ağırlık, her göstergenin tek tek yarıya indirilmesi ve çıkarılmasıyla toplam 11 alternatif denendi. Her değişimde ağırlıklar yeniden %100'e ölçeklendi. 2025'te 11 değişiklik de ortak sepet başarısını yükseltti. 2024'te hiçbiri, 2026'da yalnızca dördü bunu başardı. Kayıp cezasında 0, 0,25, 0,50, 0,75 ve 1 de denendi. İki dönemde birden üstün gelen katsayı olmadı. Bunlar duyarlılık kontrolleridir. Kazanan ayar seçilmedi.
- **Ölçüm hatası düzeltildi.** Geçmişe eski canlı takip koşulu uygulandığında ilk 15 içinden herhangi bir eksik fiyat, ilk üç tam olsa da seansı eliyordu. Yeni koşulda yalnızca ilgili kuralın seçtiği hisselerin tamamı aranıyor. 2025–2026 tekrarında ilk üçü ölçülebilen seanslar 434'ten 460'a, risk ayarlı karşılaştırmalar 434'ten 456'ya çıktı. Bu 26 gün, canlı gözlem sayısına eklenmedi. Tüm listenin eksik durumu korunur. Gelmeyen fiyat başka bir hisseyle veya başka seansla tamamlanamaz. Yeni fiyat eski bir sonuca ters düşerse güncelleme durur.
- **Hesap süresi ölçüldü.** 15 Kasım 2025–17 Aralık 2026 verisiyle aynı ortamda 575 hissenin puan paneli 20,05 saniyeden 10,75 saniyeye indi. 3.015 satır tüm sütunlarıyla aynı kaldı. Üç ayrı 64 hisselik grupta da 2,04–2,12 saniyeden 1,08–1,18 saniyeye indi. Süreler sadece puan paneli içindir. Veri indirme ve bütün uygulamanın açılış süresi dahil değildir.
- **Takvim ve kayıt güvenliği düzeltildi.** Ardışık boş seanslar tek güne sıkıştırılmaz. Regresyon modelinin testi belirtilen son tarihten sonraki satır ve sonuçları kullanamaz. İlk üç, alternatif sepetler ve son sonuçlar aynı doğrulanmış fiyatlardan hesaplanır. Geç gelen fiyatın ölçüm tarihi saklanır. Önceki sonuçlar ve arşivdeki seçimler yerinde kalır.

Dört eksik endeks günü için yalnızca bellekte açılış ve kapanış kontrolü yapıldı. [25 Aralık 2020 açılışı](https://www.aa.com.tr/tr/ekonomi/borsa-gune-rekorla-basladi/2088199) ve [kapanışı](https://www.borsaningundemi.com/haber/borsa-istanbulda-burun-farkiyla-rekor-1538948), [2 Nisan 2021 açılışı](https://f.aa.com.tr/tr/ekonomi/borsa-gune-yukselisle-basladi/2195933) ve [kapanışı](https://mobile.aa.com.tr/tr/ekonomi/borsa-gunu-yukselisle-tamamladi/2196457) ile [25 Aralık 2023 ve 2024 referansları](../radar_index_references.csv) kullanıldı. Hisse fiyatı eklenmedi. [Kronolojik doğrulama](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) ve [çok sayıda strateji denemenin seçim yanlılığı](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2739335) araştırmada temel alınan yöntemsel riskleri açıklar.

### Endeks düşerken sonuç neden değişti?

Ertesi seans açılıştan kapanışa BIST 100'ün düştüğü günlerde, ana ilk üç ve kayıp riski ayarlı ilk üç eşleştirildi. Düşüş bilgisi sadece ölçüm aşamasında kullanıldı. Her hisse getirisi gidiş dönüş 20 baz puan maliyet varsayımını içerir.

| Ölçü | 2021–2024 | 2025–17 Aralık 2026 |
|---|---:|---:|
| Eşleşen düşüş seansı | 457 | 240 |
| Pozitif sonuçlanan sepet, ana → risk ayarlı | %50,55 → %44,64 | %49,17 → %57,50 |
| Risk ayarıyla pozitif olan / pozitifken sıfıra ya da eksiye düşen | 46 / 73 | 45 / 25 |
| Pozitiflik farkının %95 blok aralığı, puan | −10,23 ile −1,38 | +1,65 ile +15,57 |
| En az %3 kaybedenlerin günlük payı | %25,13 → %21,85 | %21,88 → %14,37 |
| En az %3 kazananların günlük payı | %22,68 → %18,16 | %24,10 → %18,13 |
| Sepetin günlük ortalama net getirisi | −%0,204 → −%0,284 | +%0,095 → +%0,295 |

Ortalama net farkı üç parçaya ayırdık. Her gün önce aynı sepetin tüm üyeleri paydada tutuldu. Sadece ilgili gruba girenlerin getirisini topladık. Ardından günleri eşit ağırlıklandırdık. Aşağıdaki farklar risk ayarlı sepetten ana sepetin çıkarılmasıyla hesaplanan yüzde puanlardır.

| Hisse getirisi | 2021–2024 katkısı | 2025–2026 katkısı |
|---|---:|---:|
| −%3 ve altı | +0,300 | +0,662 |
| −%3 ile +%3 arası | −0,048 | +0,069 |
| +%3 ve üzeri | −0,332 | −0,530 |
| Toplam, yuvarlama öncesi | −0,080 | +0,200 |

**Ana bulgu.** Son dönemde kayıplardan kaçınmak daha çok katkı sağladı. İki dönemde de büyük kazançlardan gelen katkı düştü. Aylık başarı modeli ile risk cezasını ayrıca ayırdık. Üç yöntemin de ölçülebildiği son 238 düşüş seansında ana sepet %49,16 oranında pozitifti. Aylık model ve risk ayarlı model aynı %57,14 oranına ulaştı. Aylık modele risk cezası eklenince ağır kayıp payı %18,28'den %14,36'ya, ortalama net getiri +%0,356'dan +%0,280'e düştü. Dolayısıyla tüm isabet farkını risk cezasına yazamayız. 457 eski düşüş seansında aynı sıralamayla oranlar %50,55, %46,39 ve %44,64 oldu.

Aralıklar 4.000 tekrar ve beş seanslık hareketli bloklarla hesaplandı. Gerçekleşen piyasa yönü sonradan bilinir. Yön bazlı analizler için çoklu karşılaştırma düzeltmesi yapılmadı. Ana seçim yöntemi aynen kaldı.

### İlk üç ve sanal hesapların tutarlılığı

- Önceki deney kodu eşit puanda alfabetik sırayı kullanıyordu. Radar önce günlük endeks farkına bakıyordu. İki sıralama aynı 15 aday sınırında geriye dönük karşılaştırıldı. 991 eski günde 26 sıralama, 7 ilk üç üyeliği değişti. 490 yakın tarihli günde 16 sıralama, 9 üyelik değişti. Bu sayılar geçmişe dönük benzetimdir. 15–18 Aralık'ta arşivlenmiş dört ana listenin ilk üçü her iki kayıt defterinde de eşleşti.
- Deneyler ve 103 sanal hesap bundan sonra yayımlanmış sırayı kullanıyor. Ana sepete dördüncü sıradan ikame yapılmıyor. Seçilen hissenin kapanış verisi eksikse ilgili sonuç eksik kalıyor. Gerekli risk veya hacim verisi yoksa sanal işlem açılmıyor. Yayımdan önce arşivdeki ilk üç ile iki defterin sırası karşılaştırılıyor.
- Aynı hisse için 78 göstergeyi tekrar hesaplama kaldırıldı. 18 Aralık oturumuna ait yedi hisselik aynı girdiyle, ilk çalıştırmadan sonraki üç ölçümün medyanı 0,339 saniyeden 0,175 saniyeye indi. Eski ve yeni kod aynı girdiyle aynı 103 listeyi ve ara verileri üretti. Cumartesi yenilenen veri ile cuma günü dondurulan kopya arasında KLSYN gün içi yüksek fiyatında 0,01 TL fark vardı. İlk kopyayı değiştirmedik. Karşılaştırma her iki kod sürümüne de aynı yenilenmiş girdi verilerek yapıldı.

## Kapanıştan sonra yapılacaklar

| Sıklık | İş ve kabul ölçüsü | Sorun olduğunda |
|---|---|---|
| Her tam tarama | Gün, kapanış saati, ilk yayın, son fiyatlar, semboller, puanlar, model özeti ve en az %90 kapsam tutarlı olmalı. Aynı gün tek karar. | Geç kaydı ileri sayma. Kaynağı ve hatayı kaydet. |
| Sonraki seans | Her kuralı yalnızca hedef tarihte kendi seçtiği tüm hisselerin sonucu varsa değerlendir. Ortak başarı, en az %3 kayıp, endeks düşüşünde pozitif kalma, net fark ve kaçırılanları kontrol et. | Sonraki günün fiyatını ikame etme. İlk tahmini ve ölçülmüş sonucu değiştirme. |
| Her hafta | İlk üç ile tekil oyu eşleştir. Yeni seçim üreten günleri say. Aynı göstergelere dayanan hesapların bağımlılığını ve likiditeyi incele. Yönlere göre maliyet ve kalibrasyon kaymasını raporla. | Yeni kanıt yoksa son rakamı yeni gözlem gibi tekrarlama. |
| Ay değişimi | Yalnızca önceki aya kadar sonuçlanmış veriden aynı modeli yeniden eğit. Önceki dosyaları ve önceki seçimleri koru. | Veri yetersizse seçim deneyini durdur, mevcut radarı koru. |
| İlk resmi inceleme | Yöntem başına en az 60 ortak aktif seans, 20 aktif düşüş seansı ve 20 farklı sepet. İki ayrı zaman diliminde net getiriyi, kayıp oranını ve maliyeti yeniden incele. | Eşik geçilmesi otomatik geçiş yetkisi vermez. |

Aynı günlük listeleri farklı sırayla veren hesapların oyu birleştirilir. Sektör karşılaştırması için tüm adaylarda o seansa ait zamanında alınmış sektör bilgisi gerekir. [18 Aralık'taki yedi hissenin sektörleri](../reference/selection_sectors.csv) ve [kapanış kontrolleri](../reference/closes.csv) sonradan toplandı. Orijinal sağlık raporunun kısmi durumu değişmedi. Yahoo endekslerinin grup yüklemesi eksik kaldığında aynı kaynağa bir tekil istek yapılıyor. Kota hatası tekrarları durdurur.

## Tekrar üretme ve denetim

Tam tarihsel veri tabanı gerekir. Uzak depodaki daha dar BIST 100 dosyası bu çalışmanın yerine kullanılamaz. Veriler yalnızca okunur. Komutları proje kökünde çalıştır.

~~~bash
PYTHONPATH=. python tests/audit_selection_stability.py > stability-replay.json
python selection_lab.py --db data/market.sqlite --through 2026-12-17 > selection-replay.json
python -m unittest discover -s tests -p 'test_selection_watch.py' -v
python -m unittest discover -s tests -v
python ops_xtony.py verify
~~~

[Deney çıktısı](../output/xtony/selection_study.json) aylık katsayıları ve eşleştirilmiş deneyleri içerir. Her kapanışın kayıtları output/xtony/shadow_v1 altında saklanır. shadow_monitor.json son durumu gösterir. shadow_error.json geçerli bir hata varsa yazılır. Test verileri geçici dizin dışına çıkmaz.

**Kaynaklar**  
[Borsa İstanbul 2024](https://www.borsaistanbul.com/files/pay-piyasasi-2024-yili-tatil-tablosu.pdf) · [2025](https://borsaistanbul.com/files/pay-piyasasi-2025-yili-tatil-tablosu.pdf) · [2026](https://borsaistanbul.com/files/pay-piyasasi-2026-yili-tatil-tablosu.pdf) · [Olasılık kalibrasyonu](https://scikit-learn.org/stable/modules/calibration.html). 2027 takvimi geçici kabul edilmeye devam ediyor.
