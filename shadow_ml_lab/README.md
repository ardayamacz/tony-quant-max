# XTONY · ML araştırması

[İşlem kanıtı, genişletilmiş 47 seri, yerel arayüz ve ileri doğrulama](validation.md)

Bu çalışma yalnızca `research/xtony-execution-shadow-v1` dalındaki mevcut SHADOW kapanışında çalışır. Üretim modellerine, kullanıcı arayüzüne, 19.17 akışına ve kapanmış kayıtlara yazmaz. Kendi zamanlayıcısı yoktur. Yeni kayıt, mevcut araştırma dalında aynı gün için geçerli bir kapanış isteği olduğunda oluşur. Arşiv çalıştırmak tahmin üretmez.

## 31 Aralık 2026 itibarıyla kanıt

İki karar gününde 669 adet bir seanslık PROXY etiketi var. Bir etiket bir hisse ve karar günü gözlemidir. Seçilen ve elenen uygun hisseler dahildir. İleri ML listesi henüz yok.

| Karar → sonuç | Uygun | XU100 açılış–kapanış | Net pozitif | Net pozitif ve XU100 üstü | Net ≤ −%2 | Net ≤ −%3 |
|---|---:|---:|---:|---:|---:|---:|
| 29 → 30 Aralık | 331 | +%0,112 | 266 | 260 | 17 | 9 |
| 30 → 31 Aralık | 338 | +%1,978 | 251 | 111 | 25 | 10 |
| Toplam | 669 | — | 517 | 371 | 42 | 19 |

Sadece 31 Aralık’ta 140 pozitif gözlem endeksi geçemedi. Bu nedenle isabet olasılığı, beklenen net getiri ve kayıp riski ayrı ölçülüyor. Net kayıp sütunları iç içedir. En az %1 gerileyen 251 gözlemin 140’ı açılış seviyesinde veya üstünde kapandı. Günlük bar stop emri gerçekleştiğini kanıtlamaz.

## 09.55 çıkış karşılaştırması

16–31 Aralık revizyonundaki 11 seans ve 50 pozisyon. 29 Aralık geç üretildiği için dışarıda. Aşağıdaki fiyat senaryolarında iki yöntemde de kalan miktar kapanışta satılmış varsayılır. Komisyon sıfır. Alış ve satışa aynı kayma uygulanır. Orijinal portföyün değerleme yöntemi korunur.

| Yön başına kayma | Kademeli ortalama | Kapanışa kadar tutma ortalaması | Kademeli eksi tutma |
|---|---:|---:|---:|
| Ham | +%0,498 | +%1,399 | −0,901 puan |
| 5 bp | +%0,397 | +%1,298 | −0,900 puan |
| 10 bp | +%0,297 | +%1,197 | −0,899 puan |
| 15 bp | +%0,197 | +%1,095 | −0,899 puan |

- 10 bp ile kademeli satış 17 pozisyonda daha iyi, 23’ünde daha kötü, 10’unda eşit. Kapanışa kadar tutmakla zarar eden 14 pozisyonda kaybı azalttı. Tutmakla artıda kalabilecek 6 pozisyonu eksiye çevirdi.
- En kötü iki tekil getiri sırasıyla −%3,35 ve −%11,05. 25 Aralık BAHKM ve 28 Aralık USHOL için tüm miktarın kapanışta satılabildiği doğrulanamadı. Fiyat ve kapasite uyarısı olmayan 37 örnekte en kötü getiriler −%3,35 ve −%6,47.
- İşlem yöntemi, brüt takas, VBTS ve kapasite birlikte ele alındığında 11 engel, 35 belirsiz ve yalnız bir seansta 4 uyarısız örnek var. Uyarısız fiyat bile emir gerçekleşmesini kanıtlamaz.
- İlk incelemede dakika özetiyle eşleşen seri 42/50. İlk stop sonrasında işlem görülen 24 serinin 16’sında daha sonraki bir dakikada alış fiyatı yeniden görüldü. Bu 16 örneğin yalnız 8’i tutma senaryosunda maliyet sonrası kârla kapandı. On altısında da en az bir işlem engeli veya belirsizlik var. Sekiz eksik seri için toparlanma varsayılmadı.

Bu ortalamalar pozisyon başınadır. Sermaye getirisi, ileri ML performansı ve üretimde stop değişikliği için kanıt oluşturmaz. 4 Ocak 2027’den itibaren sadece zamanında dondurulmuş kararla eşleşen yeni seri kullanılabilir.

## Deney tasarımı

- İlk model için en az 102 ayrı karar günü gerekir. Zaman sırasıyla en az 60 eğitim, bir boşluk, 20 doğrulama, bir boşluk ve 20 son test günü kullanılır. Her bölümde o tarihte bilinen sonuç sürümü okunur. Ölçekleme eğitim bölümünde yapılır. Test sonuçlarından özellik veya parametre seçilmez. Daha sonra yalnız sonraki karar için yeniden uyum yapılabilir.
- Dokuz ortak girdiyle sabit L2 cezası 20 olan lojistik ve doğrusal modeller kullanılır. İkili hedefler her sınıfta en az 10 örnek gerektirir. Ölçüler Brier, ortalama mutlak hata, sabit tahmin hatası ve günlük Spearman sıra korelasyonudur. En büyük üç katkı doğrusaldır. Olasılık modellerinde katkı logit ölçeğindedir.
- On ayrı hedef izlenir. Bunlar isabet, net getiri, kaybın büyüklüğü (kazançta sıfır), en az %3 kayıp, en yüksek olumsuz ve olumlu hareket, açılış boşluğu, günlük %1 düşüşten ve doğrulanmış simülasyon stopundan sonra alış seviyesinde veya üstünde kapanış ve tutmanın kademeli satışa göre net farkıdır. Son iki hedef yalnız yeni, mühürlü, belirsizliği olmayan teknik işlem örneklerinde öğrenilebilir. Diğer adaylara genelleme ayrıca sınanmalıdır.
- Sekiz değişken her defasında tek başına, aynı hisse-günlerde ortak modele karşı sınanır. Bunlar hisse hariç sektör farkı, beş günlük getiri ile zirveden uzaklık çarpımı, 20 günlük ortalama mutlak açılış boşluğu, düşüşten toparlanma sıklığı, hacim ve fiyat ayrışması, uygun evrenin yükseliş oranıyla getiri etkileşimi, önceki kesintisiz teknik seçim sayısı ve diğer adayların getirileriyle korelasyondur. Son kapanışta 198 adayın üçünde seçim serisinin başlangıcı bilinmiyor. Eksik bilgi sıfır sayılmaz.
- Her deneme ve yetersiz veri durumu saklanır. Son testte eşleştirilmiş günlük mutlak hata farkları haftalık ortalamaya çevrilir. Sıfır olmayan haftalarda iki yönlü işaret testi ve sekiz karşılaştırma için Holm düzeltmesi uygulanır. 20 günlük pencere ve zaman bağımlılığı nedeniyle bu istatistikler keşifseldir. Tekrarlanan pencereler bağımsız sayılmaz. Otomatik kabul veya terfi yoktur.
- Dört sıralama varsayımı isabet, beklenen net, beklenen net eksi beklenen kayıp ve sonuncunun yalnız pozitif olanlarıdır. Aynı bütçelerle ilk üç BASE-3, ilk beş BIRLESIK-1 ile karşılaştırılır. Çeşitlendirme etkisi ayrıca ölçülür. Önceden elenen sıranın bütçesi nakitte kalır. Başka hisseyle doldurulmaz.
- 10 bin TL gözlem kapasitesi ile 36/28/20/11/5 bin TL sıra bütçeleri ayrı tutulur. Son 20 seansın en az 18’inde açılış ve kapanış eşleşmesi aranır. 31 Aralık’ta 198 adaydan yalnız 122’si ilk sıranın bütçesini karşılıyor. Mevcut sınırlı portföyde sektör başına iki hisse ve %50 sınırı ile +0,70 korelasyon eşiği geçerlidir.
- `lab.scorecard` dondurulmuş tahminlerin hata ve kapsamını izler. `lab.paired` aynı karar ve vadede eşleşen fiyat sonuçlarını piyasa rejimine göre ayırır. Her iki tarafın işlem yaptığı günler ve nakit dahil tam günler ayrı raporlanır. Eksikler iki hesaba da katılmaz. 1 seanslık net farklar ortalamadır. Haftalık %25 kıstası kullanılmaz.

## Yeniden doğrulama

Depo kökünde mevcut araştırma bağımlılıklarıyla çalıştırılır.

```sh
python -m unittest discover -s shadow_execution -t . -q
python -m unittest discover -s tests -p 'test_adaptive_ml.py' -q
python -m adaptive_ml verify
python -m shadow_execution audit
python -m shadow_execution audit --full --paths /data/paths.json.gz
```

Son komut için [arşiv çalışmasından](https://github.com/ardayamacz/tony-quant-max/actions/runs/53219357492) elde edilen isteğe bağlı dakika dosyası gerekir. Dosyasız kontrolde dakika kapsamı sıfırdır. Kod yeniden fiyat çekmez. Her seri, ilk SHA-256 özeti ve uç değerleriyle doğrulanır. Kaynak [9a7ff3b](https://github.com/ardayamacz/tony-quant-max/commit/9a7ff3bdca7f8bf1ca32acfc2f77b786e3c54b9a) ve araştırma başlangıcı [89145e0](https://github.com/ardayamacz/tony-quant-max/commit/89145e0563e80ef3438dbd961e4731213d1b0e19) üzerinden denetlendi.

| SHA-256 doğrulaması | Özet |
|---|---|
| Araştırma arşiv zinciri | `a0aa210556fbb213f11a0184b1bbbb96292e1f8621a29a9b636c3a153e16d70c` |
| Deney kuralları | `e109228df4e826662d4c4cebdb34fe9f2cce224dec27851101c7be5b16166944` |
| Kullanılan sıkıştırılmış dakika dosyası | `2e62155f9daed464eef56e1efb6884c92cc34d3bfc53ef5c0e20f56505edf5b5` |
