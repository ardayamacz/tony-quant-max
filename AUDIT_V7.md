# XTONY araştırma sürümü 7.0.2

**15 Aralık 2026 · Araştırma amaçlı özel sistem**

İlk veri tabanı ve ileri gözlemler korunur. Üretim sırası beş değişkenin yüzdelik sırasından oluşur. Altı bileşenli BALANCED ayrı bir rakiptir. Puanların hiçbiri başarı olasılığı ifade etmez. Kod emir iletmez. Telegram iş akışı isteğe bağlıdır ve bu çalışmada tetiklenmedi.

## Kapanıştan sonra

1. `research.yml` hafta içi 19.17 TSİ için zamanlanır. Çalışma başlangıcı GitHub kuyruğuna bağlıdır. Tam seansta 19.15, yarım seansta 13.45 öncesinde önceki tamamlanmış seans esas alınır. 2026 için [Borsa İstanbul takvimi](https://borsaistanbul.com/files/pay-piyasasi-2026-yili-tatil-tablosu.pdf) kullanılır. 2027 geçici takvimdir. Sonraki yıllar için sabit tatiller dışında ayrıca güncelleme gerekir.
2. Önce BIST 100 ve XU100 serileri kontrol edilir. Geniş evren aynı görevde başarılı ve güncel olarak kayda geçen ortak serileri yeniden kullanır. Kaynak, tarih veya görev başlangıcı tutmazsa yeni indirme denenir. Fiyat sağlayıcısı yfinance üzerinden Yahoo Finance. Birden fazla sitedeki aynı kapanış, veri sağlayıcılarının bağımsızlığını ispatlamaz.
3. Beklenen seans, en az %90 güncel veri ve güvenilir endeks olmadan yeni kapanış paketi yayımlanmaz. Eksik ikincil kaynak veya opsiyonel deneyler sağlık kaydında uyarı üretir. Tarihli harici fiyatlar `reference/closes.csv` içindedir. Ham kapanış farkı %0,20'yi aşarsa ilgili hisse elenir. Endeks uyuşmazlığı yayını durdurur. Kaynak hataları otomatik başka bir sağlayıcıyla örtülmez.
4. Radar, arşiv, laboratuvar, 103 hesap, ayrı referans hesap, kombinasyon havuzu ve puan deneyi aynı rapor grubundadır. Başarılı yayın tek normal Git gönderimiyle yapılır. Yalnız açıklama belgeleri değiştiyse gönderim bir kez yinelenir. Eşzamanlı veri veya kod değişikliğinde zorla yazılmaz. Tekrar çalıştırmada ilk sinyal ve kapanmış sanal işlemler korunur. Aynı tarih için radar ve ham fiyatların son sorgusu değişebilir. İlk dondurulan ileri seçimler önceliklidir.
5. Seans içi takvim hafta içi 10.35–17.35 TSİ arasında saatliktir. Yalnız önceki geçerli kapanışın ön filtresi ve vadesi dolmuş 15 dakikalık barlar kullanılır. Ek 5 dakika beklenir. 45 dakikadan eski sonuç yeni sinyal sayılmaz. Yarım seansta sürekli işlem sonrasındaki sorgular atlanır. Aynı sembolün seans içindeki ilk gözlemi kaydedilir.
6. Cumartesi 19.37 TSİ çalışması, son geçerli BIST 100 defterini kontrol eder, geniş evrenin kısa tekrarını ve uzun tarihli araştırmayı üretir. Gecikme veya eksik dosyada son geçerli tarih korunur. Sürüm ve veri tarihi aynıysa haftalık dosya yeniden yazılmaz. Saatlik ChatGPT görevi ayrı çalışır. GitHub çıktısını okuyamayınca yeni sonuç varsayamaz.

## Tekrar üretme

Python 3.11 ve bağımlılıkları kurduktan sonra depo kökünde çalıştırın. Aşağıdaki komutlar piyasa verisi indirmeden testleri, mevcut arşivi ve kayıtlı defteri kontrol eder. Uzun araştırma için özel depodaki SQLite dosyası gereklidir.

```bash
python -m pip install -r requirements.txt
python -m compileall -q .
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
python ops_xtony.py verify
OPENBLAS_NUM_THREADS=1 python weekly_study.py --db data/market.sqlite --out /tmp/xtony-v7-check --csv /tmp/xtony-v7-screen.csv
python -m streamlit run app.py
```

Yeni çalışma için boş bir çıktı klasörü seçin. İsteğe bağlı `python intraday_study.py` son 15 seansı yeniden indirir ve tarihsel örneği ayrı tutar. Erişim ve kullanım koşullarını göz önünde bulundurun. Komut satırı `live` modu sadece veri toplar ve araştırma kaydını günceller. Aracı kurum bağlantısı yoktur. `demo` sentetik veri kullanır. Yeni bir canlı sürüm denemesini izole kopyada yapın. İnceleme için `python ops_xtony.py market`, `python ops_xtony.py`, `python ops_xtony.py weekly` ve `python ops_xtony.py intraday` sırasıyla farklı rapor türlerinin tarihini ve bütünlüğünü sınar. Son ikisini yalnız ilgili çalışma gününde kullanın.

## Deney protokolü

- Güncel BIST 100 listesi üzerinde geriye dönük veri kullanılır. Endeks seansları 2 Ocak 2018–15 Aralık 2026 arasındadır. Tarihsel üyelik, kot dışına çıkan şirketler, kod değişiklikleri ve veri revizyonları tam kontrol edilemedi. Bu, seçilim yanlılığı kaynağıdır. 575 hisseye ait kısa tarama yaklaşık 400 takvim günüyle sınırlıdır.
- Fiyat göstergeleri düzeltilmiş OHLC, hacim ve TL işlem tutarı ham alanlardan hesaplanır. Sonraki açılış ve ham çıkış fiyatlarına ayrı ayrı 10 baz puan maliyet uygulanır. Uzun deneyde zaman çıkışları için 20 baz puanlık stres testi de bulunur. Eksik bar, kilitli fiyat, sıfır hacim veya %0,1'den büyük düzeltme katsayısı kopması varsa gözlem ölçülemez. Endekste tek başına sıfır hacim fiyatı geçersiz kılmaz. Açılış kuyruğu ve gerçekleşme derinliği bilinmez.
- En fazla üç adet %10 pozisyon, yıllıklandırmada 252 seans ve sıfır risksiz getiri varsayılır. Sinyal sepetleri örtüşebilir. Ayrı kesintisiz hesaplar pay adedi, nakit, önceki hacmin %1'i, işlem başına %0,5 risk, 2 ATR stop, haftalık %3 kayıp ve %10 zirve kaybı kontrollerini kullanır. Nakit, yayımlanmamış seans ve ölçülemeyen işlem ayrılır. Düzeltme kopması işlemi durdurur, sonradan kâr yazılmaz.
- İlk 200 seans ısınma dönemidir. Yaklaşık %55 eğitim, %20 doğrulama, %25 dış dönem ayrılır. Taşıma süresi kadar etiket aralığı ve bir ek seans çıkarılır. Pozisyon sonrası ilk seansın kapanıştan kapanışa endeks yönü gruplama içindir. Daha uzun sürenin tamamının endeks yönünü göstermez. 63 seanslık ileri kayan testler ve tek seans için 1.999 tekrarlı 10 günlük blok örneklemesi raporlanır. Çoklu arama için muhafazakâr Bonferroni sınırı kullanılır. Örnekleme çözünürlüğü küçük düzeltilmiş anlamlılık düzeylerini belirlemek için yetersizdir.
- 78 özgün oydan 83.253 kayıtlı kural korunur. Uygun yeni örneklemde altı eşdeğer oy dışarıda tutulur. Eski kurallar ve yaşayan hesaplar yeniden adlandırılmaz. 8.192 ek AND, 3.003 OR, 76.076 üçte iki, 4.096 ağırlıklı kural ve bu çalışmada 255 eğitim türevi eklenmiştir. Ağırlıklı kuralda ilk oyun ağırlığı iki, diğerlerinin bir ve eşik üçtür. Kural sayısı bağımsız sinyal sayısını göstermez.
- 257 puan seçeneği, 205 periyot ve eşik, 78 gösterge oyu sekiz vadede taranır. Buna beş seanslık 26 çıkış kuralı eklenir. On kombinasyon finalisti yalnız eğitim ve doğrulama sırasıyla seçilir. Eşit pozisyon sayılı karşılaştırma ve diğer vadeler tanısaldır. Hisse başına tek gösterge yalnız eğitimde seçilir. İleri sonuçları açmadan skorlar dondurulur. Eski kayıtlar yeni sürümle geriye dönük doldurulmaz.
- Kısa günlük deneyde DOWNSIDE, CAPPED, BREADTH, RVOL10_2 ve STOCH_RSI ayrı ileri sıralamalardır. İlk uygun yeni seansla kayda girer. 103 sanal hesap değişmez. İki ayrı yeterli 60 seanslık zayıf pencere olmadan lig stratejisi beklemeye alınmaz. İstatistiksel güvence veya otomatik terfi yoktur. VIX makro kararı yalnız yayımlanırken dondurulan veriyle değerlendirilir.

## Denetim ve geri dönüş

`health.json` seans, kapsama, hata ve muhasebe özetidir. İlk denetim eski 15 Aralık yayınına aittir. Ayrı kalite tekrarının sonuçları `recheck` altındadır. `usage.json` işlerin duvar süresini ve modül kaynaklarını ölçer. Toplam HTTP sayısı, tüm hesap kotası ve ödeme durumu bu dosyadan belirlenemez. Yazma yetkisi mevcut veri işlerinde, kod testleri yalnız okuma izninde kalır. Sırlar kaynak koduna, rapora ve günlük ölçüme eklenmez.

İlk sürümün kodu `136534fbfbe4f774805a8ee553de701685e592db` kaydındadır. Geri dönüş gerektiğinde önce yeni bir dalda yalnız ilgili modülleri ve iş akışlarını geri alın, testleri çalıştırın ve ileri hesaplarla uyumu karşılaştırın. Devam eden çalışmalarda geçmiş fiyat defterini, arşivleri, hesap dosyalarını veya yeni haftalık kayıtları eski kopyayla değiştirmeyin. İlk değişikliklerle gelen doğrulama amaçlı geçici çalışma adımları canlı zamanlamada bulunmaz.
