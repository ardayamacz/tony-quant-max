# XTONY 9.8.5 · Karar denetimi

26 Aralık 2026 · [Terminal](https://xtonyy.streamlit.app) · Araştırma → Karar denetimi

## 19–26 Aralık bulguları

Beş kapanışta 575'er pay istendi. İlk yayımlanan [kapanışlar](../output/xtony/archive.json) ile [ana seçimleri](../output/xtony/shadow_v1) eşleştirdik. 19 Aralık çalışması 18 Aralık verisini yeniden değerlendirdi. 20 Aralık yazılım kontrollerindeki 9 ve 14 senaryo sayısı uyuşmazlığı izleyen sürümde giderildi. Hafta sonları yeni seans sayılmadı.

| Karar | Güncel | Eksik | Aday | Kapanış yönü | İlk üç | Sonraki seans |
|---|---:|---:|---:|---|---|---|
| [21 Aralık](https://github.com/ardayamacz/tony-quant-max/commit/3eb348e) | 566 | 9 | 6 | Yukarı | ENERY, HRKET, AHGAZ | 22 Aralık |
| [22 Aralık](https://github.com/ardayamacz/tony-quant-max/commit/5ff5be5) | 569 | 6 | 7 | Aşağı | OZYSR, ENERY, AHGAZ | 23 Aralık |
| [23 Aralık](https://github.com/ardayamacz/tony-quant-max/commit/1fd1911) | 566 | 9 | 6 | Yukarı | MHRGY, ENERY, DMRGD | 24 Aralık |
| [24 Aralık](https://github.com/ardayamacz/tony-quant-max/commit/88e7257) | 567 | 8 | 9 | Yukarı | DMRGD, RTALB, MHRGY | 25 Aralık |
| [25 Aralık](https://github.com/ardayamacz/tony-quant-max/commit/7e8708b) | 570 | 5 | 6 | Aşağı | RTALB, MHRGY, EFOR | 28 Aralık |

15 ana seçimden 9'unda ertesi seans için açılış ve kapanış ölçülebildi. 7'si pozitif ve endeks üstünde kaldı. Net ortalama %1,31 oldu. Sıralanan diğer 19 hisseden 12'si ölçülebildi. Bunların ortalaması %0,95 oldu. İki oran farklı paydalar içerir. Bu gözlemlerden üstünlük çıkarılamaz. Gün içi bildirimler, tekrar taramaları ve gölge modeller ayrı tutulur.

**Önemli fark.** [KAP duyurusu](https://www.kap.org.tr/tr/Bildirim/1714552) ve [günlük bültenler](https://www.borsaistanbul.com/veriler/pay-piyasasi-verileri/bulten-verileri) DMRGD için 22 Aralık'tan itibaren brüt takası gösteriyor. Eski hesapta 24 ve 25 Aralık'taki iki gün içi işlem toplam 458,84 TL kazanç yazdı. 25 Aralık'ta RTALB tek fiyattı. BAHKM'nin birincil veri eksiği 11 hesabı durdurdu. Resmî kapanış fiyatı bulunsa da bekleyen alıcı olmaması çıkış belirsizliğini gidermez.

[Haftalık mutabakat](../output/xtony/audit_dec2026.json) 18 Aralık kararının 21 Aralık'taki işlemlerini kapsar. Eski hesap 100.246,57 TL'den 101.341,85 TL'ye çıktı. Yeniden hesaplamada başlangıç 100.000 TL, bitiş 100.632,80 TL ve toplam masraf 143,59 TL. Gün başı bakiyenin %10 pozisyon, %0,5 risk ve önceki medyan hacmin %1 sınırı ile tam lot kullanıldı. Çıkış iki ATR veya kapanış. Günlük fiyatlar stopta ve açık artırmada emir gerçekleşmesini kanıtlamaz. Orijinal defterler korundu.

## Günlük süreç ve veri sınırları

- `tony.py live --universe all` mevcut tam piyasa işinde çalışır. Mevcut yayın adımı `output/xtony` dizinini birlikte kaydeder. Ek hizmet, emir bağlantısı, ücretli API veya yeni zamanlayıcı kullanılmaz. Her seans için BIST THB dosyası bir kez alınır. Eksik günler sınırlı sayıda tekrar denenir.
- [Kayıtlar](../output/xtony/feedback_v1) sıkıştırılmış JSON'dur. Her dosya kendi içerik özetini taşır. İlk kayıt atomik oluşturulur. Dosya sistemi düzeyinde silinemez depolama garantisi yoktur. Git geçmişi ve içerik özetleri değişiklik denetimine yarar.
- `prediction` dosyası model, ağırlıklar, zamanlar, kaynak kimliği, faktörler, filtreler, sıra, gölge tahminler ve seçilenlerde risk bilgisi içerir. Kesim zamanı raporun üretim zamanıdır. Borsanın son işlem damgası değildir. Kimlik tüm satırlarla ilişkilidir. Aynı kapanışın yeni hesapları `rescan` kayıtlarına gider. Eğitim ve ileri başarı sayacına katılmaz.
- Haftanın aktarımı 26 Aralık'ta yapıldı. 2.875 satır evren üyeliğini gösterir. Eksik tarihsel filtreler UNKNOWN kalır. 154 tek filtreli eleme ve 37 güncel veri eksiği belgelidir. Yeni tam taramalarda tüm başarısız kontroller yazılır. `ARCHIVED_DECISION` geçmiş kararın kanıtıdır. İleri gölge performansı yalnız zamanında kaydedilen yeni denemelerden gelir.
- `market` kaydı günlük bülten özeti, kaynak, ilk görülme ve XU100 referansını taşır. `outcome` dosyaları 1, 2, 3, 5, 10, 20 seans dolduğunda oluşur. OHLC yolu, brüt takas, tek fiyat, açılış/kapanış, olağan dışı fiyat değişimi ve veri eksiği denetlenir. İşlem fiyatı bazında net oran kapanış × 0,999 / (açılış × 1,001) − 1. Günlük kapanış gerilemesi ilk açılıştan başlar. MAE ve MFE gün içi uç fiyatları kullanır. İki seanslık ölçüm, ilk gün satış gerektirmez. Ham fiyatlar temettü getirisi değildir.
- Düzeltme için doğru kaynakla yeni bir sonuç partisi oluşturulup `correction-YYYY-MM-DD-HH-001.json.gz` olarak `freeze` ile eklenir. HH iki basamaklı ufuktur. `supersedes` önceki parti özetini, `reason` nedenini, `seen` erişim anını taşır. Zincir, ufuk ve hisse kimlikleri doğrulanır. Önceki bilgi kesitleri orijinal sonucu görür.
- 28 Aralık ve sonrasında sanal hesaplarda brüt takas veya tek fiyat varsa slot boş kalır. Gerekli bülten, fiyat, çıkış veya açık artırma kapasitesi doğrulanamazsa ilgili hesap bloke olur. Diğer hesaplar kendi koşullarına göre devam eder. Önceki tarihin kayıtları geriye doğru düzeltilmez. Eski araştırma panelleri fiyat çalışmalarını içerir.
- Rank IC ölçülebilen sıralı paylarda Spearman katsayısıdır. Başarı net pozitif ve XU100 üstü getiridir. Precision ve ikili NDCG için eksik hissenin yerine başkası gelmez. Filtre fırsat maliyeti yalnız tek başına elenen gözlemleri kullanır. Kaçan kazançlar ve önlenen kayıplar birim pozisyon toplamıdır. PRE ve POST aynı günlük endeks farkıyla sıralanır. PULLBACK basit 20 seans göreli güç eksi günlük getiri deneyidir. RANDOM seçiminde tarih sabittir. Likit havuz eski günlerde keşif listesinin kapsamıyla sınırlıdır. Nakit getirisi sıfır varsayılır.

## Kontrollü öğrenme

[Güncel izleme](../output/xtony/feedback.json) ile [tarihsel çalışma](../output/xtony/feedback_replay_dec2026.json) bağımsızdır. Model doğrusal olmayan piyasa etkileşimleri içeren sabit L2 lojistik regresyondur. Düzenlileştirme 20. Tahmin hedefi net pozitif ve aynı saatlerde endeks üstü sonuçtur. Sadece karar anında bulunan girdiler kullanılır. İlk dört ölçüm gününde 135 uygun etiket var. Aktarım öncesi bir tarihe geri taşınamazlar.

İlk sınama için en az 60 eğitim, 20 doğrulama, 20 örneklem dışı gün ve iki ayrım günü gerekir. Her iki testte en az 15 eşleşme, 5 farklı sepet, pozitif net fark, artmayan ağır kayıp, taban orandan daha düşük Brier hatası ve bir standart sapma altı ortalama kayma aranır. Yeterli olursa gölge tahminler ayrıca kaydedilir. İleri incelemede en az 60 aktif eşleşme, 20 düşüş, 20 farklı seçim ve iki yarıda da pozitif net fark aranır. Terfi otomatik değildir.

170 seanslık ayrı tarihsel deney, 15 Aralık evrenini geçmişe taşır. Ham fiyat kullanır. Kurumsal işlem veya eksik geçmiş içeren yollar dışarıda kalır. 61 ısınma, 66 eğitim, iki ayrım, 20 doğrulama, 20 örneklem dışı karar ve son gün fiyatı kullanıldı. 26.326 eğitim örneği var. Eşleşen dokuz doğrulama gününde net fark −0,084 puan, 16 örneklem dışı günde −0,649 puan. Değerlendirme amaçlıdır. Daha önce incelenmiş dönem olduğu için bağımsız bir gelecek dönemi sayılmaz.

### Yeniden üretim

Proje kökünde bağımlılıkları kurduktan sonra aşağıdaki kontroller çalıştırılır. Son komut 22 Nisan–25 Aralık 2026 işlem günlerine ait 170 THB dosyasının YYYYMMDD1.zip adıyla belirtilen yerel dizinde bulunmasını bekler. [Kaynak adresi ve doğrulama](../bist_daily.py) koddadır.

```bash
python -m unittest discover -s tests -v
python ops_xtony.py verify
python audit_replay.py /path/to/THB
```

Takvimler [2026](https://borsaistanbul.com/files/pay-piyasasi-2026-yili-tatil-tablosu.pdf) ve [2027](https://www.borsaistanbul.com/files/equity-market-2027-holiday-schedule.pdf) duyurularına dayanır.

## 9.8.4 · Hafta denetiminden çıkan değişiklikler

26 Aralık 2026 · Özet → Sınır adayları ve işlem kontrolleri

### Hesap ve veri

Ana kart son beş **işlem** seansında arşivlenmiş sanal emirleri 100.000 TL üzerinden tekrar boyutlandırır. Her gün açılış nakdi, iki ATR stop, %0,5 risk, %10 ağırlık, geçmiş hacmin %1’i, tam lot ve iki yönde binde bir uygulanır. Risk duraklamaları ve ilk emrin bulunmadığı boş yerler korunur. Geriye dönük yeni emir oluşturulmaz. Çıkış kanıtı, lot kapasitesi, beş tarihten biri ya da fiyat uyumu eksikse kart sayısal getiri vermez. Eski defterler ile fiyat performansı ekranları araştırma geçmişidir. Bu hesap her pencerede yeniden başlar.

Tam piyasa işinde yeni kapanıştan önce resmî THB verisi alınır. Eski veya eksik sağlayıcı verisinde gün içi kayıtları öne alınır. En çok 10 paya birer kez yeniden istek gönderilir. 40 saniyeden sonra yeni deneme başlatılmaz. Yeni veri için önceki kapanış, fiyat düzeltmesi, tarih, en az 62 bar, hacim ve dört ham fiyat kontrol edilir. Önceki veri revizyonları, kurumsal işlemler ve durdurmalar kısıtlanır. Ham bülten fiyatından düzeltilmiş kapanış üretilmez. İlk ve ikinci deneme izleri ayrı saklanır. Bültenle çelişen kapanış sıralamayı geçmez. Bekleyen 25 Aralık emirleri de yeniden değerlendirilirse işlem kanıtı gerekir.

### İleri deneyler

Ana sıralama %45 eşiği ve ilk üç kuralını korur. Yeni tahmin kaydındaki `boundary` alanına aşağıdaki iki deney fiyat sonuçlarından önce yazılır.

- Düşüşte pozitiflik oranı en az %40 ve %45’in altında olup yalnız bu filtreden kalanları ekle. Beş faktörü genişletilmiş havuzda aynı ağırlıklarla yeniden sırala. Deney sırasını, puanını ve en zayıf göreli yüzdeliği sakla.
- Yayınlanan sıra 4–6 ile aynı günün ilk üçünü karşılaştır. Eksik üyeyi daha alt sıradan tamamlama.

Her sepette üç tam isim gerekir. 100.000 TL sermayede hisse başına 10.000 TL, iki yönde binde bir, sıfır nakit getirisi ve tam lot uygulanır. Araştırmanın hedefi açılıştan kapanışa seçim etkisidir. Stop uygulanmaz. Girişte brüt takas veya tek fiyat olan pay nakitte kalır. Tek tarafı pasif ya da eksik günü eşleşmiş sayma. Aynı sektör dağılımı için her iki listenin karar gününe ait geniş sektörleri eksiksiz olmalı. [BIST üye dosyası](https://www.borsaistanbul.com/datum/hisse_endeks_ds.csv) ileri tarihli ise yalnız o tarihin kararında kullanılabilir. Veri yoksa boş bırakılır.

İlk seans brüt takasta ikinci seans kapanışı, tek fiyat sonrasında ise izleyen en çok üç seanstaki ilk serbest açılış izlenir. İlk olumsuz veya çıkışı belirsiz seans atlanmaz. Bunlar birbirinden bağımsız fiyat deneyleridir. Emir defteri derinliği ve gerçekleşme garantisi yoktur. Bu sonuçlar kasa bakiyesine geçmez.

### 19 Aralık öncesi kontrol

170 bültenden üretilen ayrı çalışmada 21–25 Aralık sonuçları deneye alınmadı. Son fiyat 18 Aralık. İlk dönem 61, doğrulama 20, son test 20 karar günü. İki ayırma günü var. Eşikler bu veriye göre optimize edilmedi. 15 Aralık tarihli pay evreninin geçmişe taşınması ve daha önce incelenen tarihler bağımsızlık sınırlarıdır.

| Deney | Doğrulamada ortak gün | Ortalama fark (puan) | Son testte ortak gün | Ortalama fark (puan) |
|---|---:|---:|---:|---:|
| %40 | 8 | −0,088 | 14 | +0,038 |
| Sıra 4–6 | 2 | +0,068 | 5 | −0,226 |

21 ve 22 Aralık’ta MHRGY %43,75 oranıyla alt gruba girdi. %40 denemesinde her iki gün de altıncı kaldı. Eşiği değiştirmek tek başına bu kaçırılan fırsatı çözmedi. Gözlem sayıları küçük ve farklar kararsız. Otomatik terfi kapalı.

[İzleme çıktısı](../output/xtony/decision_watch.json) aynı `day`, `seen` ve `run` ile [karar özetine](../output/xtony/feedback.json) bağlanır. İleri hesap son 180 tahmin gününü tarar, yalnız zamanında sabitlenmiş yeni deneyleri kapsar. [Geçmiş karşılaştırması](../output/xtony/boundary_history.json) ayrı tutulur.

```bash
python boundary_study.py /path/to/THB
python decision_watch.py
python -m unittest discover -s tests -v
python ops_xtony.py verify
```

## 9.8.5 · Özgün kayıt ile kontrol hesabını birlikte okuma

26 Aralık 2026 · Özet → Kayıtlar ve mutabakat

Streamlit ana dosyası yenilendiğinde önceki ekran modülleri bellekte kalabiliyordu. Bu durum 9.8.4 etiketiyle eski sepet kartının birlikte görünmesine yol açtı. Başlangıç kontrolü üç ekran modülünü uygulama sürümüyle karşılaştırır. Yalnız uyumsuz ekran kodunu yeniden yükler. Eşleşme sağlanamazsa sürüm bilgisiyle tutarsız bir sonuç yayımlamadan kullanıcıyı bilgilendirir. Bu düzeltme finansal veri, hesap formülü, sıralama ve işlem kurallarını değiştirmez.

| Gösterim | Hangi dönemi ve hesabı kapsıyor? | Kayıt |
|---|---|---|
| Arşivdeki tek seanslık sepet | 23 Aralık’taki altı adayın 24 Aralık açılışından kapanışına eşit ağırlıklı net fiyat değişimi +%4,88. Aynı gün ilk defterin sanal getirisi +%0,87. | [Sepetler](../output/xtony/history.json) |
| İlk sanal hesap | 21–25 Aralık’ta 100.246,57 TL’den 101.341,85 TL’ye, +%1,09. | [Emirler ve bakiyeler](../output/xtony/league.json) |
| Beş seanslık kontrol hesabı | 21–25 Aralık’ta 100.000 TL’den 100.632,80 TL’ye, +%0,63. Toplam gider 143,59 TL. | [Kontrol hesabı](../output/xtony/decision_watch.json) |

İlk defterdeki 24 Aralık DMRGD işlemi +499,32 TL, 25 Aralık işlemi −40,48 TL olarak duruyor. Brüt takas kuralı nedeniyle ikisi de önceden yayımlanan kontrol hesabının dışında. Başlangıç tutarları ve lotlar da farklı olduğu için iki kapanış bakiyesini çıkarmak tek başına kısıtın etkisini vermez. [Gün ve işlem bazında iki kayıt](../output/xtony/audit_dec2026.json) aynı tabloda bulunur. Fiyat ve stop varsayımlarının sınırları yukarıda açıklanmıştır.

Mutabakattaki altı JSON dosyası diskteki baytlarıyla indirilir. Tabloda görünen biçimlendirme, sıralama ya da seçimler bu dosyalara yansımaz. Bunlar proje kayıtlarıdır. Borsadan gelen özgün dosyalar için [bülten kaynağı](../bist_daily.py), karar ve sonuç izleri için [tarihli arşiv](../output/xtony/feedback_v1) kullanılabilir. Sınır adayları tablosu tüm kayıtları, deneyin geçmiş sonuçları tüm dönemleri ve ölçülemeyen günlerin gerekçelerini gösterir.

### Değişiklik ve raporlama ilkesi

Finansal veriye, işlem sonuçlarına veya zaman serisine dönüşüm, filtre ya da kısıt uygulamadan önce kapsamını ve etkisini açıkla ve kullanıcı onayı al. İlk kaydı koru. Onaylı hesapları kaynakları, varsayımları ve farklarıyla ayrı izlenebilir tut. Olumlu ve olumsuz sonuçları birlikte raporla. Paydaları, ölçülememiş kayıtları ve veri eksiklerini göster. Mevcut yayımlanmış hesapları okurken hiçbir kaydı geriye dönük değiştirme.
