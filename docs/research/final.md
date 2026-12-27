# XTONY QUANT MAX 9.9.0 · 27 Aralık 2026

**Ana sıralama BASE-3 korundu.** Gerçek ileri model eşleşmesi 0. Tarihsel karşılaştırmada 14 yöntemden hiçbiri önceden belirlenen geçiş koşullarını karşılamadı. Uygulamada Özet → Rejim, giriş ve model sonuçları bağlantısı ile seçim, giriş, strateji ve öğrenme kayıtları birlikte incelenebilir.

[Canlı terminal](https://xtonyy.streamlit.app) · [Kontrol noktaları](../research_checkpoint.md) · [Başlangıç](baseline-985.json) · [Deney arşivi](../../output/xtony/research_v1/offline)

## 1 · Devralınan kayıtlar ve finansal kontrol

**UYGULANDI & DOĞRULANDI.** 19–26 Aralık incelemesindeki 21–25 Aralık seansları tekrar üretilmedi. Depoda 5 karar paketi, 5 bülten ve 9 kapanmış sonuç paketi var. 575 paylık sabit evrende 25 Aralık itibarıyla 570 güncel fiyat, 5 eksik pay, 11 bloke araştırma portföyü, kısmi sektör eşlemesi, kapanışta eksik bir gün içi aday ve tarihli bağımsız eşleşme eksiği var. Sistem sağlığı PARTIAL. Geçmişte boş bırakılan alanlar KAYIT YOK olarak korundu.

100.000 TL sanal kontrol hesabı aynı arşivle yeniden karşılaştırıldı. 116 kaynak ve çıktı dosyasının SHA-256 özeti ve başlangıç belgesindeki 25 dosya eşleşti. Kontrol hesabında daha önce kayda geçirilmiş iki DMRGD brüt takas ayrımı aynen korunuyor. [İlk hesap ve kontrol bakiyeleri](../../output/xtony/audit_dec2026.json) ile [kısıtlar ve pozisyonlar](../../output/xtony/decision_watch.json) ayrı görülebilir. Yeni sürümün ileri dönem etkisi ÖLÇÜLMEDİ.

|21–25 Aralık · aynı kayıtlar|9.8.5|9.9.0|
|---|---:|---:|
|Brüt kazanç|776,39 TL|776,39 TL|
|Gider · 12 işlem|143,59 TL|143,59 TL|
|Net kazanç / getiri|632,80 TL / %0,633|632,80 TL / %0,633|
|Son bakiye|100.632,80 TL|100.632,80 TL|
|En büyük düşüş|−%0,274|−%0,274|
|Günlük Sharpe / Sortino · nakit 0|0,516 / 1,034|0,516 / 1,034|
|Beklenti / işlem|52,73 TL|52,73 TL|
|İlk seansta pozitif ana seçim|7 / 9|7 / 9|
|Ortalama Rank IC / ICIR · 4 gün|0,343 / 0,760|0,343 / 0,760|
|Calmar, doğrusal IC, hesap devir oranı|ÖLÇÜLMEDİ|ÖLÇÜLMEDİ|
|Beş seanslık BIST 100 / TLREF farkı|ÖLÇÜLMEDİ|+1,579 / +0,455 yüzde puan|
|Yeni modelin ileri getirisi|ÖLÇÜLMEDİ|ÖLÇÜLMEDİ|

[Yeni kıstas kaydı](../../output/xtony/research_v1/offline/reference-2026-12-25.json) beş ayrı açılış-kapanış penceresini bileşik hesaplar. BIST 100 −%0,946. TLREF yaklaşık +%0,178. TLREF için her seans öncesindeki son işlem gününün yıllık oranı × seans saati / 24 / 365 kullanıldı. Bu göstergeye gecelik ve hafta sonu faizi eklenmedi. Karşılaştırma endeksin tam hafta boyunca elde tutma getirisiyle karıştırılmamalı. Yeni dönem için tarihli TLREF gelmezse kıstas eksik kalır. Faz C'nin günlük araştırma tablosu ayrıca 24 saatlik alternatif maliyeti ölçer. Aynı ölçü değildir.

## 2 · Öğrenme ve sıralama

[Prediction ve Outcome](../../output/xtony/feedback_v1) → [tarihli eğitim parçaları](../../output/xtony/research_v1/dataset) → [haftalık kayıt](../../output/xtony/research_v1/weeks) → [A-01](../../output/xtony/research_v1/offline/A-01.json).

2.875 aday kararı ve altı gözlem ufkundan 5.175 tamamlanmış karar-ufuk satırı var. 12.075 satır beklemede veya eksik. Uygun tek seanslık fiyat etiketi 135. Bunların 9'u seçildi, 126'sı seçilmedi. 10.000 TL örnek büyüklüğünde kapasite yeterli 122 kayıt 7 doğru pozitif, 2 yanlış pozitif, 63 doğru negatif ve 50 olası yanlış negatif içeriyor. Yetersiz kapasiteli 13 fiyat etiketi model hatası sayılmadı. Modelin hedeflediği fiyat değişimi ile gerçekleşebilir portföy getirisi ayrıdır. Dört günle aylık öğrenme başlamadı. Eğitim kararı en az 102 olgun tarih ve zaman sınırları doğrulanınca verilir. Geç etiket ve revizyonlar geçmiş eğitim kesimine taşınmaz.

**SHADOW / ARAŞTIRMA.** Tarihsel tekrarın 24.431 eğitim örneği, bu 135 kayıttan bağımsızdır. 61 eğitim günü, bir seans ara, 20 doğrulama günü, bir seans ara ve 20 son test günü. Veri kesimi 18 Aralık. Eğitim ve doğrulama tarihleri, hiperparametreler, model durumu ve tüm dışlama nedenleri [model kayıtlarında](../../output/xtony/research_v1/offline/race.json). Günlere göre eşlenmiş, üç günlük bloklarla 2.000 tekrar, 13 karşılaştırma için düzeltilmiş p değeri. Aynı 15 Aralık evreni ile geriye bakılması ve önceden incelenmiş tarihler üstünlük iddiasını sınırlar.

|Yöntem|Doğrulama n|Fark yp|Test n|Test net %|Fark yp|En düşük %|En yüksek %|Düşüş %|%95 fark aralığı yp|Düz. p|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
|BASE|8|0,000|14|0,083|0,000|-0,832|1,329|-0,961|0,000 … 0,000|1,000|
|EQUAL|7|0,095|14|0,042|-0,041|-0,832|1,329|-1,249|-0,114 … 0,000|1,000|
|RS|7|-0,054|14|0,036|-0,047|-0,762|1,329|-1,549|-0,152 … 0,048|1,000|
|EXCESS|8|0,071|13|0,108|-0,005|-0,911|1,329|-1,660|-0,187 … 0,148|1,000|
|PULLBACK|7|-0,136|14|0,042|-0,041|-0,762|1,329|-1,466|-0,140 … 0,049|1,000|
|REGIME|8|0,146|13|0,080|-0,034|-0,741|1,329|-1,075|-0,197 … 0,123|1,000|
|ADAPT|7|0,000|14|0,016|-0,067|-0,741|1,329|-1,654|-0,241 … 0,038|1,000|
|RIDGE|7|-0,145|14|0,069|-0,014|-0,741|1,329|-0,915|-0,209 … 0,181|1,000|
|LOGIT|7|-0,086|14|-0,088|-0,172|-0,741|1,329|-2,546|-0,363 … 0,012|1,000|
|TREES|8|-0,039|14|0,106|0,023|-0,741|1,329|-0,904|-0,110 … 0,135|1,000|
|HIST|8|0,208|14|0,129|0,046|-0,741|1,329|-0,905|-0,041 … 0,159|1,000|
|LTR|7|-0,145|14|0,093|0,010|-0,741|1,329|-0,741|-0,184 … 0,200|1,000|
|ENSEMBLE|7|-0,058|14|0,113|0,030|-0,741|1,329|-0,769|-0,074 … 0,124|1,000|
|CASH|8|-0,427|14|0,000|-0,083|0,000|0,000|0,000|-0,290 … 0,126|1,000|

yp yüzde puandır. Her satırın farkı o satırla ortak BASE günlerine göre hesaplanır. BASE doğrulamada 8, testte 14 ölçülebilir gün içerir. Son testte dört gün üç pay tamamlanmadı, bir çıkış doğrulanamadı ve bir gün kapasite yetersizdi. Bunlar sıfır yazılmadı. Yatırımsız nakit karşılaştırması sıfır getiridir.

HistGradientBoosting test farkı +0,046 yüzde puan. Yukarı günlerde +0,106, düşüş günlerinde −0,015. İlk üç başarı oranı BASE ile aynı, %40,48. LTR doğrulamada −0,145, testte +0,010 yüzde puan. Uyarlamalı ağırlıklar testte −0,067 yüzde puan. Hiçbirinde her iki dönemde en az 15 eşleşme, beş seçim değişimi, pozitif güven alt sınırı ve düzeltilmiş p ≤ 0,05 birlikte sağlanmadı. Bu nedenle beş faktörlü ana ağırlıklar korundu. Tek bir dönemdeki yükselişle terfi verilmez.

## 3 · Rejim, giriş ve risk

**SHADOW / ARAŞTIRMA.** [28 yöntem, 6 risk bütçesi ve tam sonuçlar](regime.md). 25 Aralık tekrarı dalgalı piyasaya işaret etti. 276 artan, 256 azalan pay. EMA20 üstü %26,49 (555 pay), EMA50 üstü %12,55 (534), EMA150 üstü %5,83 (412). EMA200 için KAYIT YOK. 20 test gününün tamamı aynı kural rejimine düştü. Rotasyonun eşleşen 14 gündeki günlük farkı +0,002 yüzde puan. Tüm likit payların eşit ağırlıklı sepetinde tek bir tam gün bile doğrulanamadı.

- Altı adayın tamamı önceki zirveye kalan mesafe kuralına takıldı. RTALB ayrıca tek fiyattı. Bu kural yeni tepe yapan payları da engelliyor. Ayrı bir kırılım kuralıyla kıyaslanmadan ana taramaya eklenmedi.
- Sonraki açılıştan ikinci kapanışa pay başına ortalama doğrulamada +%1,008 ve testte −%0,936. İlk kapanıştan aynı ikinci kapanışa testte −%0,831. Teyitli kırılımda 48 test gözleminin 15’i eşleşti, nakit dahil ortalama −%0,160. Teyit gününün kapanışını görüp aynı açılışa işlem verilmez. Gün içi sıra üretilmedi.
- İlk gün kapanışında tek pozisyonun ortalama sermaye katkısı testte −%0,019. ATR stopunda −%0,042. İkinci gün göreli güç bozulması senaryosu +%0,014, süre çıkışı −%0,093. İki günlük örnekler çakışır. Bunlar tek pay deneyleri, bağımsız portföy büyümesi sayılmaz.
- Üç kademeli risk denetimi gölge kararlarını yönetir. Olay riski ve yoğunlaşma kuralları gereken girdileri bulamazsa bunların çalıştığı varsayılmaz. Güncel sektör rotasyonu, eksiksiz sektör ve korelasyon limitleri, gerçek kayma ve sıra bilgisi ÖLÇÜLMEDİ.

## 4 · Açık kaynak ve teknik ölçüm

[12 projenin uyum, lisans, güvenlik ve karar tablosu](sources.md) ile [72 grafik ölçümü](B-01.json). OpenBB eklentisinde 2.270 yerel THYAO satırı eşleşti. İki endeks sorgusunun kodu boş döndü. Aynı kaynağın ikinci kez okunması doğrulama olarak sayılmadı. Plotly korunuyor. Haricî servis, ücretli paket, emir bağlantısı veya yeni üretim bağımlılığı eklenmedi.

**UYGULANDI & DOĞRULANDI.** Yedi yeni Python süreci, her süreçte ilk açılış ve üç tekrar, ardından aynı ilk adayın teknik grafiği ve üç tekrar. p95 yukarı yuvarlanan sıra. CPU ve bellek bir sürecin yukarıdaki işlemlerinin tamamını kapsar. Kullanıcı cihazı, ağ, canlı sunucu soğuk uyanması ve paket kurulumu bu ölçüme dahil değildir.

|Ölçüm|9.8.5 medyan / p95|9.9.0 medyan / p95|Medyan değişimi|
|---|---:|---:|---:|
|İlk açılış, ms|680,23 / 768,13|439,11 / 504,92|-35,4%|
|Yeniden açılış, ms|83,73 / 98,37|59,75 / 65,83|-28,6%|
|İlk grafik, ms|379,88 / 419,02|953,50 / 1097,17|151,0%|
|Yeniden çizim, ms|91,25 / 110,57|40,55 / 55,04|-55,6%|
|CPU, sn|1,63 / 1,71|1,75 / 1,88|7,4%|
|En yüksek bellek, MiB|178,51 / 178,64|175,60 / 175,75|-1,6%|

[D-01 ham ölçümler](D-01.json) ilk baz, çalışma ortamı yeniden açıldıktan sonraki kontrol, ara deneme ve son sürümü içerir. Eski arşivler ve veri kütüphaneleri ihtiyaç anına ertelendi. Ana ekran ve grafik tekrarında hız hedefleri geçildi. İlk grafik ve işlemci süresinde gerileme var. İlk grafik testinde doğrudan grafik bileşenine gidildiğinden ertelenen kütüphanelerin bedeli burada görünür. Üretim için uçtan uca hız garantisi verilemez.

## 5 · Kod ve işletim

|Aşama|Kod SHA|Başlıca değişiklik|
|---|---|---|
|Başlangıç|a63db8a → 7922160|9.8.5 ölçümü ve değişmez başlangıç kaydı|
|A|55c9128|decision_dataset.py, learning_cycle.py, research_race.py, tony.py, weekly_study.py ve veri seti testleri|
|B|60db796|scripts/probe_openbb.py ve scripts/bench_candles.py|
|C|b8d66fb|regime_desk.py, strategy_lab.py, öğrenme ve gölge entegrasyonu, tests/test_regime_desk.py|
|D|bd1965f|app.py, terminal_home.py ve CSS, learning_view.py, chart_xtony.py, release_archive.py, radar_review.py, feedback_view.py, decision_watch_view.py, ui_release.py, session_reference.py, tony.py, scripts/mobile_smoke.py, tests/test_learning_view.py ve README|

[Değişikliklerin tamamı](https://github.com/ardayamacz/tony-quant-max/compare/a63db8a8a392b0a16a3042f3948c412860e576a9...bd1965f65a6b5e180d05b5a6483374140da8ab80) · [Tam commit kimlikleri](../research_checkpoint.md) · [İş akışı](../../.github/workflows/research.yml)

Mevcut GitHub Actions işi hafta içi 19.17 ve cumartesi 19.37 İstanbul saatiyle tetiklenir. Takvim ve çalışma koşulları geçerse tam tarama output/xtony altında sonuç üretir. Git yayın aşaması bu dizini açıkça dahil eder. Önceki sürümler Git geçmişi ve eklemeli, özet kontrollü dosyalarla korunur. Depoda bulunan arşiv Streamlit diskine bağlı değildir. Gelecek seansın otomatik yayını, sunucu yeniden başlatması ve çok aylık zincir SONRAKİ TUR. Saatlik mevcut kullanıcı otomasyonu değiştirilmedi. Yeni büyük eğitim yalnız çevrimdışı. En az 102 günle aylık sınırlı eğitim ve haftalık denetim mevcut iş akışına bağlandı. Model terfi yolu ayrı ve kilitli.

Tekrarlama için aynı commit üzerinde aşağıdaki komutlar kullanılabilir. AppTest yerel gömülü verilere dayanır. Eski canlı seçimin görünmesi takvim tarihine bağlıdır. Python 3.12 yerel ve GitHub doğrulamasında 3.11 kullanıldı.

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
python ops_xtony.py verify
python terminal_v23.py
python scripts/benchmark_app.py
git ls-files output/xtony/feedback_v1 output/xtony/research_v1
git log -1 --format=%H -- app.py
gh run view 52071866115 --repo ardayamacz/tony-quant-max
```

Geri alma için arayüz sorunu halinde yalnız D ekranlarını 0b25cbe sürümünden birlikte geri yükleyip yeni commit oluştur. Sinyal veya veri sorunu halinde gölge çağrısını durdur. Karar, sonuç ve model geçmişini koru. Model geri dönüşünün gerçek terfi sonrası tatbikatı henüz yapılmadı.

## 6 · Kanıtla sınırlı puanlama ve açık işler

Bu oranlar ilgili kontrolün payını ifade eder. Toplam model kalitesi veya getirinin gelecekteki olasılığı olarak kullanılamaz.

|Kontrol|Kanıt|100 üzerinden|
|---|---|---:|
|Kaynak ve çıktı bütünlüğü|116 / 116|100|
|Yerel otomatik test|234 / 234|100|
|Tarayıcıdaki yerel görünümler|9 / 9|100|
|Güncel fiyat kapsamı|570 / 575|99,13|
|BASE test günlerinin ölçülebilirliği|14 / 20|70|
|İleri model üstünlüğü|0 eşleşme|ÖLÇÜLMEDİ|

- **P0** · İlk yeni kapanışta karar, bülten, sonuç, dosya özeti, gölge niyeti ve sonraki gün gerçekleşmesini Git geçmişinde eşleştir. Beş eksik pay, 11 bloke hesap ve tarihli ikinci kaynak üzerinde çalış. 60 ortak ileri gün, 20 düşüş günü ve en az 20 değişen seçim ile rejim çeşitliliği ve güven aralığı şartları sağlanmadan terfi yok.
- **P1** · Girişte önceki zirve kuralının kırılım yapan paylarda kaçırdığı fırsatları ve önlediği kayıpları ayrı ölç. İlk grafik yükünü ve CPU artışını düzelt. Sürekli tarihli TLREF, sektör ve olay kaynağı sağla.
- **P2** · Farklı rejimlerde bağımsız döneme yayılan ileri test, çoklu yürüyen eğitim pencereleri, eşleştirilmiş risk, kayma hassasiyeti, sektör sınırı ve paralel gölge hesapları. Daha uzun geçmiş oluştuğunda DSR, PBO ve kalibrasyonu değerlendir.
- **P3** · Tam işlevli eşdeğer grafik deneyini ve bağımsız veri sağlayıcısını ölçülebilir fayda varsa yeniden aç.

### Durum listesi

- [x] Başlangıç ölçümü, kaynak eşleştirmesi ve ayrı deney kayıtları
- [x] Bekleyen etiket engeli, seçilmeyen adaylar, haftalık hata ve hipotez takibi
- [x] Üç tekrarlı sıralama, giriş, risk ve rejim deneyi
- [x] Gölge defteri kodu, yerel mutabakat ve karantina testleri
- [x] 12 proje kararı ve üç çizim paketinin ölçümü
- [x] 360 / 390 / 1.280 pikselde özet, öğrenme ve teknik grafik kontrolü
- [x] Üretim dalına geri alınabilir gönderim
- [ ] Bağımsız TRUE_FORWARD ve yeni model terfisi
- [ ] Tam sektör, makro, girdi yayımlanma tarihi ve tarihsel evren kanıtı
- [ ] Tüm işlem yöntemlerinde gerçek kayma, seans içi sıra ve kısıt doğrulaması
- [ ] Çoklu gölge defteri, tam ablation dizisi, HRP, DSR ve PBO
- [ ] Yeniden başlatma ve ilk yeni seansın otomatik Git yayını

- [x] [GitHub Actions doğrulaması](https://github.com/ardayamacz/tony-quant-max/actions/runs/52071866115) başarılı
- [x] Canlı 9.9.0, altı pay, giriş ve seçim puanları, teknik grafik, rejim, öğrenme günlüğü ve model karşılaştırması
- [ ] Canlı sunucuda hata enjeksiyonu ve fiziksel telefon testi

## 7 · Canlı kontrol

**UYGULANDI & DOĞRULANDI.** 27 Aralık'ta tek tarayıcı oturumunda başlık ve alt bilgide 9.9.0 görüldü. Kısmi doğrulama uyarısı, 25 Aralık tarihli 570/575 kapsamı, 100.632,80 TL, 12 işlem, 143,59 TL gider, BIST 100 ve TLREF farkları arşivle eşleşti. Radarın altı satırı RTALB, MHRGY, EFOR, ENERY, USHOL ve AHGAZ idi. RTALB seçim 75,0 ve giriş 35 ile tek fiyat uyarısı taşıyordu. Teknik görünüm 25 Aralık son barı, 277 günlük bar, 90 seans aralığı ve RSI/MACD panelleriyle açıldı.

Öğrenme günlüğünde 2.875 karar, 5.175 tamamlanan karar-ufuk, 12.075 bekleyen veya eksik, 50 olası kaçırma ve 4/102 olgun gün doğrulandı. Model yarışında BASE-3 CHAMPION ve HistGradientBoosting OOS_EVALUATED görüldü. Streamlit Cloud yönetim logları ve elle yeniden başlatma ERİŞİLEMEDİ. Canlı sunucunun hata senaryoları ve fiziksel cihazlar ÖLÇÜLMEDİ. Mobil kontrol yerel Chromium emülasyonudur.
