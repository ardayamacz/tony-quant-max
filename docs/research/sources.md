# Faz B · 27 Aralık 2026

## Erişim ve atıf

Her dış yayın için tek sorgu yapıldı. How to Turn Claude Opus 5.6 Into a 24/7 Autonomous Trader başlıklı metnin tümüne ERİŞİLEMEDİ. [Dizin özeti](https://xread.codeapps.app/) rejim, gölge yarış, gece değerlendirmesi ve deterministik Python yürütmesini aktarıyor. Dört rejim adı, bağımsız strateji kolları, sermaye tahsisi ve üç risk kademesi kullanıcı gereksinimidir. Kurallar ve eşikler bu depoya özgü araştırma varsayımlarıdır.

[İlk video](https://youtu.be/-XRflzsd2H0), [X](https://x.com/richardmoglen/status/2134853637767880874) ve [ikinci video](https://www.youtube.com/watch?v=btDs_3qvU_c) ERİŞİLEMEDİ. [Deepvue](https://deepvue.com/martin/) tanıtım, [Trading Playbooks](https://tradingplaybooks.com/traders/martin-luk/sources) geri çekilmelerle ilgili kaynak dizini. [Hayranlarca düzenlenmiş soru derlemesi](https://martinluk.com/qa/) 9 ve 21 EMA ile ters trendde güçlenince kâr alma yaklaşımından söz ediyor. Birebir kural veya BIST getirisi doğrulanmadı. EMA dizisi, sıkışma, aşırı uzaklaşma ve giriş puanı burada test edilen ayrı hipotezler.

## Uyum ve maliyet

Lisanslar GitHub depo üst verisi ve deneyde kullanılan paket bildirimleridir. Güvenlik sütunu entegrasyon riskini ifade eder. Kapsamlı güvenlik ve lisans denetimi yapılmadı. Yalnız ilk dört satırda kaynak veya dağıtım paketi incelendi.

|Kademe ve proje|İnceleme, uyum|Lisans|Güvenlik / maliyet|Karar|
|---|---|---|---|---|
|1 · openbq-org/OpenBB|Yerel Python sözleşmesi, aynı Yahoo kaynağı, endeks eşleme boş|Depo Other, 5.0.0 ile core 2.0.1 Apache-2.0, yfinance eklentisi 2.1.0 AGPL-3.0-only|Ek bağımlılık ve veri hakları|Red|
|1 · tradingview/lightweight-charts|5.0.9, setData ve görünür aralık hızlı, özel bileşen gerekir|Apache-2.0|Atıf ile çerçeve iletişimi incelenmeli|Gelecekte|
|1 · plotly/plotly.js|3.7.0, newPlot/react, mevcut Streamlit desteği|MIT|Büyük paket, yerel dağıtım|Tam, mevcut|
|1 · klinecharts/KLineChart|9.8.12, applyNewData, mum görünümü hızlı|Apache-2.0|Ek bileşen ve bakım|Gelecekte|
|2 · ccxt/ccxt|Veri sağlayıcı hatalarını sınıflama, bekleme ve kesici fikri|MIT|Anahtar veya borsa bağlantısı yok|Mimari Uyarlama|
|2 · binance/binance-public-data|Tarihli gzip bölümleri, kaynak özeti ve artımlı kayıt|KAYIT YOK|Dosya devralınmadı, bütünlük kontrolü yerel|Mimari Uyarlama|
|2 · apache/echarts|İkinci çizim altyapısı gerektirir|Apache-2.0|JS yükü, bakım|Gelecekte|
|2 · leeoniya/uPlot|Yoğun çizgi serileri, mevcut mumlar için gerekçe sınırlı|MIT|Ek JS entegrasyonu|Gelecekte|
|3 · d3/d3|Özel SVG'ye ihtiyaç saptanmadı|ISC|Özel DOM ve bakım|Red|
|3 · vasturiano/3d-force-graph|Ağ grafiği tarama kararını desteklemiyor|MIT|Mobil GPU yükü|Red|
|3 · mrdoob/three.js|3B gereksinimi yok|MIT|WebGL ve paket boyutu|Red|
|3 · motiondivision/motion|Animasyon gereksinimi yok|MIT|Erişilebilirlik ve paket yükü|Red|

## Ölçüm · UYGULANDI & DOĞRULANDI

OpenBB equity_historical, index_historical modelleri ile yf_download yolu incelendi. Eklenti sorgusu THYAO.IS için 2.270 yerel ham satırı üç tekrarda gün ve beş sütunda aynen korudu. XU100.IS ile XUSIN.IS eşleme uyarısı ve boş kod verdi. Canlı veri indirme, bağımsız karşılaştırma, kota, bilanço yayımlanma anı, temettü, sektör ve makro BIST kapsamı ÖLÇÜLMEDİ. balance_sheet, historical_dividends ve economic_calendar dosyalarının varlığı kapsam kanıtı sağlamaz. Ek sağlayıcı devreye alınmadı.

Grafik deneyi salt okunur veritabanından gün ve simge sırasıyla ilk 10.001 OHLCV satırını kullanır. Farklı hisseler sırayla çizilir. Yatay anahtar sıra numarasıdır, yatırım zaman serisi değildir. Son yaklaşık 100 mum görünür, yüklenen dizi her seferinde bir kayar. Yerel Chromium, kapalı ağ, her ölçüm yeni sayfa, üç tekrar, iki çizim karesi dahil. JS ilk değerlendirme dahildir. Mobil genişlik emülasyonudur. Streamlit, indirme ve tam gösterge eşdeğerliği dahil değildir. İki mum paketi paralel kullanılmaz. İzole hız farkı tam ürün geçişi için yeterli görülmedi. 72 çizimde yatay sayfa taşması yok.

|Paket|Ham / gzip bayt|Genişlik|Mum|İlk ms medyan / p95|Yenileme ms medyan / p95|
|---|---|---|---|---|---|
|Plotly|4851164 / 1463970|1200|250|564.4 / 583.6|27.8 / 35.5|
|Plotly|4851164 / 1463970|1200|1000|498.1 / 518.5|34.4 / 37.0|
|Plotly|4851164 / 1463970|1200|5000|620.2 / 620.3|101.8 / 117.3|
|Plotly|4851164 / 1463970|1200|10000|683.6 / 782.9|183.0 / 203.0|
|Plotly|4851164 / 1463970|390|250|506.4 / 532.8|28.6 / 34.4|
|Plotly|4851164 / 1463970|390|1000|474.6 / 499.3|37.9 / 42.8|
|Plotly|4851164 / 1463970|390|5000|564.4 / 583.4|106.3 / 111.9|
|Plotly|4851164 / 1463970|390|10000|637.7 / 644.0|172.6 / 175.7|
|Lightweight|182311 / 56499|1200|250|46.6 / 60.0|18.8 / 19.6|
|Lightweight|182311 / 56499|1200|1000|53.5 / 59.6|27.8 / 30.8|
|Lightweight|182311 / 56499|1200|5000|64.7 / 79.1|26.5 / 31.4|
|Lightweight|182311 / 56499|1200|10000|85.5 / 91.4|30.6 / 30.9|
|Lightweight|182311 / 56499|390|250|62.7 / 70.3|22.0 / 30.9|
|Lightweight|182311 / 56499|390|1000|55.0 / 64.5|18.5 / 18.6|
|Lightweight|182311 / 56499|390|5000|78.4 / 99.6|24.0 / 28.8|
|Lightweight|182311 / 56499|390|10000|76.2 / 79.7|30.2 / 31.2|
|KLineChart|205462 / 51866|1200|250|47.6 / 49.8|20.6 / 22.5|
|KLineChart|205462 / 51866|1200|1000|43.9 / 55.7|24.0 / 28.3|
|KLineChart|205462 / 51866|1200|5000|46.4 / 65.5|24.0 / 32.4|
|KLineChart|205462 / 51866|1200|10000|44.3 / 54.8|30.4 / 32.2|
|KLineChart|205462 / 51866|390|250|39.2 / 39.4|30.5 / 31.3|
|KLineChart|205462 / 51866|390|1000|36.1 / 36.8|27.7 / 28.6|
|KLineChart|205462 / 51866|390|5000|42.5 / 53.6|22.5 / 25.4|
|KLineChart|205462 / 51866|390|10000|48.5 / 50.6|23.5 / 26.5|

[Ham ölçümler](B-01.json). Yeniden üretim için izole ortamda python scripts/probe_openbb.py ve CHROMIUM=/yerel/chromium python scripts/bench_candles.py /yerel/node_modules sonuc.json kullanılır. Plotly 6.9.0 ve Playwright Python ile çalıştırıldı.
