# Faz C · Portföy ve işlem deneyi

**SHADOW / ARAŞTIRMA** · C-01 · 27 Aralık 2026 · 100.000 TL · sabit evren · gerçek emir yok

Aynı 170 tarihli THB bülteni ve BIST 100 fiyatlarıyla çalışır. 20 doğrulama ve 20 test günü A-01 ile aynıdır. 21–25 Aralık test dışı. Aralık ortası evreninin geriye taşınması ve dönemlerin başka araştırmalarda görülmüş olması sonuçların bağımsızlığını sınırlar. Başka dönemde ileri doğrulama gerekir. Parametreler veya üretim modeli test sonuçlarına göre değiştirilmedi.

## Rejim ve gölge defteri

- Fiyatlar ham. Eksik seans, işlem durdurma, sıfır hacim, kurumsal aksiyon ve fiyat kopukluğunda geçersiz hücre taşınmaz. EMA için tam pencere aranır. THB tarihsel aktarımında 200 seans yok. EMA ve açılış kısıtları farklı kanıtlar gerektirir.
- XU100 son 20 günlük oynaklığının en fazla 60 gün içindeki yüzdeliği en az 0,80 ise yüksek oynaklık. Diğer günlerde EMA20 üstü en az %55 ve EMA50 üstü en az %50 ise sakin trend. Kalanı dalgalı piyasa. Geçiş için iki seans ve iki doğrulama gerekir. Uyum oranı koşulların sağlanma payıdır. Güvenin olasılık kalibrasyonu yok. Olay istisnası yalnız önceden bilinen kayıtla çalışır. Bu örneklemde olay ve tarihli sektör rotasyonu yok. ADX için yönsel hareketler ve DX üzerinde 14 günlük basit ortalama, ATR için 14 günlük gerçek aralık ortalaması, BBW için dört standart sapmanın 20 günlük ortalamaya oranı kullanıldı. Piyasa değerleri hisselerin medyanıdır.
- K-Means her gün önceki en az 40 kesitle, sabit üç başlangıç merkezinden, 12 iterasyonla çalışır. Sınıf adları başlangıç merkezlerine bağlı. Geriye yumuşatma yapılmaz. 25 Aralık teşhisi REPLAY. Sonraki tam taramada 260 seanslık yerel Yahoo verisi, düzeltilmiş/ham fiyat katsayısı kopukluğu ve bülten kontrolüyle yeni SHADOW defteri açılır. İki kaynak özdeş seri sayılmaz.
- Giriş puanı trend için 35, önceki 20 seanslık tepenin en fazla 2 ATR altında kalmak için 25, EMA20’ye 1 ATR yakınlık için 25 ve zayıflayan hacim için 15 puanla başlar. EMA50 altı geri çekilme puanını sıfırlar. Pozitif RS +10, aşırı uzaklaşma ve başarısız kırılım ayrı ayrı −25, aşırı ivme ve hacim −30. 0–100 aralığı. 5/10/20/50/150/200 EMA açıklığı mevcut dönem sayısıyla gösterilir. Kullanıcı talebiyle ayrı deneydir. Martin Luk’a atfedilmez.
- Gölge kararında giriş en az 50, en fazla üç pay, %0,30 planlanan zarar bütçesi ve 1,5 ATR mesafesi uygulanır. Önceki zirveye kalan mesafenin riske oranı 1,5 altındaysa bloke edilir. Yeni zirveler bu yüzden otomatik elenebilir. Bu ciddi sınırlamanın fırsat maliyeti ayrıca izlenmeli. Stop mesafesi pozisyon hesabına girer, günlük gölge çıkışı kapanıştır. Gün içi stop garantisi bulunmaz. Gölge kayıtları SHA-256 ile plan ve gerçekleşme olarak ayrı eklenir. SHADOW hiçbir zaman TRUE_FORWARD işlemine dönüştürülmez.
- Sistem hatası, kısmi veri, yetersiz likidite, yüksek ATR, zarar, yoğunlaşma ve devir limitleri için ayrı nedenler tutulur. Anlık sektör, korelasyon, R/R dışındaki portföy girdilerinin tamamı her taramada bulunmaz. Sektör ve korelasyon eşikleri yalnız girdi sağlandığında çalışır. Bozuk dosya ve eksik bülten yeni kararın kaydını durdurur. Mevcut taramayı etkilemez. İlk aşamada yeni defterde sadece tek politika izlenir. Haftalık PSI kıyası son iki 20 günlük gerçek ileri etiket penceresini gerektirir. Herhangi bir faktörde PSI >0,25 ve en az onar yeterli günde hem IC hem beklenti negatifse gölge kararı durur. Kalibrasyon için güvenilir olasılık kaydı yok.

## Hesaplama ve sınırlar

[Deney kaydı](../../output/xtony/research_v1/offline/C-01.json) · [Tam sonuçlar](../../output/xtony/research_v1/offline/strategy.json) · [Günlük hesaplar](../../output/xtony/research_v1/offline/strategy-trace.json.gz)

Sinyalden sonraki açılıştan kapanışa. Her alternatif için BASE ile ortak günler ayrı. Net fark yüzde puandır. Tam sayı lot, en çok %10 pay başı, her yönde binde bir maliyet. Brüt takas ve tek fiyat kısıtında boş dilim nakitte kalır. Eksik fiyat, belirsiz kapasite veya üçten az aday bulunan günler kısmi, gerekçeleri sonuç dosyasında. Eksik günü sıfır getiriyle tamamlama yok. Portföy nakit getirisi sıfır. TLREFORANI_D.zip içinde NOTLAR/NOTES öncesindeki tarih satırlarından karar gününün yıllık oranı /36500 ile bir günlük gösterge alınır. Bu, gün içi hesapla farklı vade taşıyan yaklaşık bir kıstastır. BIST 100 günlük açılış ve kapanışına göre fark ayrıca var. Risk paritesinin diyagonal yaklaşımı ters oynaklık, SHRINK bunun eşit ağırlıkla yarı yarıya bileşimidir. Yüzde 10 sınırından arta kalan nakitte kalır. Aynı anda güncel alternatif hesaplar açılmaz.

İkinci gün sonu için her dönem son sinyal günü dışarıda kalır. Giriş getirileri aynı hisse başına iki seansa kadar maliyetli fiyat vekili. Açılış limit koşulları sinyal günü belirlenir ve yalnız açılışla kontrol edilir. Kırılım ve VCB ilk gün kapanışında teyit edilir ve ikinci açılışta değerlendirilir. Kapanış vekili de önceden belirlenir. Açılış/kapanış hacmi finanse edilebilirlik için yaklaşık bir üst sınırdır. Sıra, kayma ve gün içi fiyat yolu bilinmez. Çıkış ve altı risk senaryosu tek payın portföye katkısını ölçer. İki günlük çakışan gözlemler birleştirilerek NAV üretilmez. Aynı mumda iki sınır varsa açılış boşluğu öncelikli, sıra belirsizse stop önce. Trailing önceki günün tepesini kullanır. Taban veya kilitli fiyat gerçekleşme sayılmaz. İki günlük işlem örneklemi ilk gün kapanış teyidini de şart koşar. Günler arası getiri ve düşüş korelasyonu ile hisse örtüşmesi raporlanır. Gruplama en az 10 ortak gün, korelasyon >0,8 ve en az üçte iki örtüşme gerektirir.

|Strateji|Doğrulama n|Net %|Fark|Test n|Net %|Fark|Test en düşük %|Test en yüksek %|
|---|---|---|---|---|---|---|---|---|
|BASE|8|+0,427|+0,000|14|+0,083|+0,000|-0,832|+1,329|
|CASH|8|+0,000|-0,427|14|+0,000|-0,083|+0,000|+0,000|
|RS|7|+0,434|-0,054|14|+0,036|-0,047|-0,762|+1,329|
|STRENGTH|8|+0,498|+0,071|13|+0,108|-0,005|-0,911|+1,329|
|DEFENSE|8|+0,514|+0,088|14|+0,029|-0,054|-0,741|+1,329|
|VOLUME|8|+0,481|+0,054|13|-0,054|-0,168|-0,837|+1,329|
|LIQUID|8|+0,431|+0,005|13|-0,122|-0,236|-0,914|+1,329|
|MOM|7|+0,434|-0,054|14|+0,036|-0,047|-0,762|+1,329|
|TREND|7|+0,398|-0,090|14|+0,069|-0,015|-0,600|+1,329|
|BREAKOUT|7|+0,637|+0,149|14|+0,060|-0,023|-0,787|+1,329|
|PULLBACK|7|+0,483|-0,005|14|+0,085|+0,002|-0,587|+1,329|
|REVERSION|8|+0,432|+0,005|13|+0,005|-0,109|-1,143|+1,329|
|LOW_VOL|8|+0,282|-0,145|14|+0,113|+0,030|-0,587|+1,329|
|ENTRY|7|+0,483|-0,005|14|+0,035|-0,048|-0,587|+1,329|
|ROTATE|7|+0,483|-0,005|14|+0,085|+0,002|-0,587|+1,329|
|KMEANS|8|+0,282|-0,145|14|+0,044|-0,039|-0,587|+1,329|
|RANDOM_0|5|-0,938|-1,344|7|-0,457|-0,393|-0,840|-0,131|
|RANDOM_1|5|-0,416|-0,689|7|-0,439|-0,878|-1,116|-0,104|
|RANDOM_2|3|-0,185|-0,815|10|-0,418|-0,411|-1,336|+0,513|
|MOM_LIQ|3|-0,039|-0,723|11|+0,503|+0,338|-0,970|+1,719|
|RS_LIQ|3|-0,039|-0,723|11|+0,503|+0,338|-0,970|+1,719|
|EQUAL_LIQ|0|ÖLÇÜLMEDİ|ÖLÇÜLMEDİ|0|ÖLÇÜLMEDİ|ÖLÇÜLMEDİ|ÖLÇÜLMEDİ|ÖLÇÜLMEDİ|
|STATIC|8|+0,427|-0,000|14|+0,083|-0,000|-0,832|+1,329|
|REGIME|8|+0,280|-0,147|14|+0,083|-0,000|-0,832|+1,329|
|INVERSE_VOL|8|+0,367|-0,060|14|+0,043|-0,040|-0,623|+0,675|
|SHRINK|8|+0,397|-0,030|14|+0,063|-0,020|-0,698|+0,996|
|VOL_TARGET|8|+0,165|-0,262|14|+0,029|-0,055|-0,571|+0,558|
|ENTRY50|8|+0,098|-0,329|14|+0,003|-0,080|-0,584|+0,748|

### Giriş · payın net getirisi

|Yöntem|Doğrulama işlem/n|Nakit dahil %|Test işlem/n|Nakit dahil %|Test sadece işlemler %|Test min %|Test maks %|
|---|---|---|---|---|---|---|---|
|BREAKOUT|7/38|+0,015|15/48|-0,160|-0,513|-8,103|+5,831|
|CLOSE|38/38|+0,229|48/48|-0,831|-0,831|-9,360|+8,940|
|LIMIT_ATR|0/38|+0,000|0/48|+0,000|ÖLÇÜLMEDİ|+0,000|+0,000|
|OPEN|38/38|+1,008|48/48|-0,936|-0,936|-13,668|+14,986|
|RETEST|13/38|-0,059|5/48|-0,139|-1,330|-4,413|+3,347|
|VCB|5/38|+0,194|11/48|-0,372|-1,624|-8,103|+1,189|

### İlk gün çıkışı · sermayeye katkı

|Yöntem|Doğrulama işlem/n|Nakit dahil %|Test işlem/n|Nakit dahil %|Test sadece işlemler %|Test min %|Test maks %|
|---|---|---|---|---|---|---|---|
|ATR|40/40|+0,018|49/49|-0,042|-0,042|-0,875|+0,832|
|ATR_TARGET|40/40|+0,018|49/49|-0,042|-0,042|-0,875|+0,832|
|FIXED|40/40|+0,018|49/49|-0,019|-0,019|-0,319|+0,832|
|HALF|40/40|+0,040|49/49|-0,019|-0,019|-0,692|+0,832|
|TIME|40/40|+0,040|49/49|-0,019|-0,019|-0,692|+0,832|

### İkinci gün çıkışı · sermayeye katkı

|Yöntem|Doğrulama işlem/n|Nakit dahil %|Test işlem/n|Nakit dahil %|Test sadece işlemler %|Test min %|Test maks %|
|---|---|---|---|---|---|---|---|
|MA|37/37|+0,097|46/46|-0,075|-0,075|-1,361|+1,497|
|PARABOLIC|37/37|+0,115|46/46|-0,097|-0,097|-1,361|+0,964|
|RS|37/37|+0,115|46/46|+0,014|+0,014|-0,692|+1,497|
|TIME|38/38|+0,100|48/48|-0,093|-0,093|-1,361|+1,497|
|TRAIL|38/38|+0,079|48/48|-0,078|-0,078|-1,209|+1,497|

### Risk bütçesi · sermayeye katkı

|Yöntem|Doğrulama işlem/n|Nakit dahil %|Test işlem/n|Nakit dahil %|Test sadece işlemler %|Test min %|Test maks %|
|---|---|---|---|---|---|---|---|
|0.001|40/40|+0,002|49/49|-0,001|-0,001|-0,087|+0,080|
|0.002|40/40|+0,003|49/49|-0,002|-0,002|-0,174|+0,176|
|0.003|40/40|+0,005|49/49|-0,003|-0,003|-0,261|+0,272|
|0.005|40/40|+0,009|49/49|-0,008|-0,008|-0,434|+0,448|
|0.0075|40/40|+0,015|49/49|-0,013|-0,013|-0,645|+0,688|
|0.01|40/40|+0,017|49/49|-0,016|-0,016|-0,692|+0,832|
