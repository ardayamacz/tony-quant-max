# XTONY PRO · TONY QUANT MAX

**28 Aralık 2026 · XTONY 9.11.0**

[Öğrenme ve rejim](docs/research_checkpoint.md) · [Motor yarışı](output/xtony/research_v1/offline/race.json) · [Giriş ve risk](docs/research/regime.md) · [Veri kaynakları ve grafik ölçümleri](docs/research/sources.md)

[Karar denetimi, işlem kısıtları ve öğrenme sonuçları](docs/karar-denetimi.md) · [Canlı terminal](https://xtonyy.streamlit.app)

[Makine öğrenmesi ve ileri karşılaştırma](docs/adaptive-ml.md) · [Son ML raporu](output/xtony/adaptive_ml_v1/status.json)

## Öneri dönemleri

Özet ve Radar aynı dönem seçimini hatırlar. Günlük BASE-3 hattı kilitlidir. Haftalık ve aylık modeller ayrı **SHADOW / ARAŞTIRMA** deneyleridir. Her ikisi de kapanışta kaydedilen tam aday evreninden başlar. Günlük ilk üçe veya günlük pozitif getiri şartına bağlı kalmaz.

| Görünüm | Yenileme | Puan |
|---|---|---|
| Günlük | Her geçerli kapanış | Mevcut BASE-3 kuralları ve ağırlıkları |
| Haftalık | Haftanın ilk BIST seansı | 5 seanslık BIST 100 farkı, EMA5/EMA20 farkı, göreli hacim, geri çekilme kalitesi |
| Aylık | Ayın ilk BIST seansı | 20 seanslık BIST 100 farkı, EMA20/EMA50 farkı, düşüşte pozitif gün oranı, düşük 20 seans oynaklığı |

Gölge puanda dört bileşenin her biri %25 ağırlıklıdır. Mevcut yüzdelik sıralama yöntemi eşit değerlerde ortalama sıra verir. Hesap, karar gününde yeterli verisi olan adayları kullanır. Eksikler puan almaz ve eleme günlüğünde kalır. Fiyat, likidite, oynaklık, önceki zirveye mesafe, rejim, sistem ve portföy kontrolleri ile en az 50 giriş puanı aranır. Uygun ilk üç seçilir. Eşit puanda hisse kodu belirleyicidir. İki listede aynı hisse yer alabilir. Boş liste geçerli bir karardır. Ağırlıklar araştırma varsayımıdır.

İlk seanstan önceki son kapanışta girdiler ve sıralama sabitlenir. Liste ilk BIST işlem gününde görünür. Hafta ve ay farklı günlerde bitse de ilk günleri çakışabilir. Sonraki kapanışlar seçimi değiştirmez. İlk tam dönem 4 Ocak 2027'de başlayabilir. 28 Aralık tarihli eski günlük kopyası yalnızca arşivde kalır.

### Kayıt ve hesap

- Günlük arşivler `output/xtony/feedback_v1/` ve `output/xtony/research_v1/` altında kalır. Hafta içi 19.17 kapanış işi önce bu dosyaları yayımlar.
- Sonraki [gölge işi](horizon_shadow.py), salt okunur tam evren veritabanını kullanır. `output/xtony/horizon_shadow_v1/{week,month}/YYYY-MM-DD/` içindeki tarih ilk seanstır. `decision.json.gz` ilk kararı ve eleme kodlarını, `track-YYYY-MM-DD.json.gz` ara sonuçları, `learning.json.gz` son seanstaki seçilen ve elenen tüm adayları kaydeder. Her kayıtta SHA-256 bulunur. Gözlemler karara ve önceki kayda bağlanır. `python ops_xtony.py verify` iki hattı ayrı denetler.
- Performans ilk açılıştan ilgili kapanışa kadar hesaplanır. Ara sonuçlar `PENDING` kalır. Düşüş, ilk açılış ve günlük kapanışlarda görülmüş en yüksek değere göredir. BIST 100 farkı aynı aralığın net getiri farkıdır. TLREF hesabında her seans için önceki seansın tarihli yıllık kotasyonu kullanılır. İlk gün açılıştan, sonraki günlerde önceki kapanıştan itibaren geçen dakika üzerinden 365 gün esasıyla bileşik hesap yapılır. Kayıp kotasyon veya fiyat sıfırla doldurulmaz.
- İşlem yapılabilirlik için 100.000 TL referansın %10'u ile tam lot ve açılış/kapanış eşleşme kapasitesi kontrol edilir. Maliyet yön başına 10 baz puandır. Ek 5 baz puan kayma ayrı bir duyarlılık senaryosudur. Gerçek kayma ölçülmedi. Elenenlerin getirileri varsayımsaldır. Bir engel varsa ölçülebilen ham hareket saklanır, işlem getirisi gösterilmez.
- Canlı emir, otomatik terfi ve günlük ileri gün sayacıyla birleşim yoktur. Yetersiz kanıt **KAYIT YOK** olarak görünür.

## Çalışma ve denetim

Güncel çalıştırma adımları, seans saatleri, risk kuralları ve veri sınırları [V7 denetim notlarında](AUDIT_V7.md) açıklanır. [Haftalık deney sonuçları](output/xtony/studies) ve [veri kontrolü](output/xtony/health.json) ayrı dosyalardadır.

Kapanış radarı üretimdeki göreli sıralamayı kullanır. Yeni puanlar deneysel olarak izlenir. Portföyler sanaldır. Sinyallerin ileri performansı, sonradan yapılan tarihsel simülasyonlardan ayrı tutulur.

<details>
<summary>Eski V2 ve ara sürüm notları · Geçmiş yapılandırma</summary>

Bu arşiv önceki iş akışını açıklar. Evren, saatler, denetimler ve ekranlar için yukarıdaki güncel belge geçerlidir.

# TONY QUANT MAX V2.0 — araştırma motoru (MVP)

Kişisel, ücretsiz kaynaklara dayanan BIST araştırma motoru. Gerçek para veya otomatik emir yok. Mevcut ChatGPT TONY V1.2 otomasyonuna ek altyapı olarak tasarlandı; ikisi arasında otomatik veri aktarımı henüz kurulmadı.

## 1. Başlat

Python 3.11+ gerekir. Terminalde:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python tony.py demo
streamlit run app.py
```

Demo, sabit rastgele tohumla oluşturulmuş sentetik veridir. Gerçek hisse fiyatı, yatırım getirisi veya piyasa testi değildir. Dashboard'da `demo` seçin.

Gerçek veri indirme denemesi:

```bash
python tony.py live
```

`market.sqlite` ve `demo.sqlite` ayrı tutulur. Yahoo Finance/yfinance resmî olmayan kişisel kullanım kaynağıdır; koşulları doğrulayın. API erişimi, lisans, fiyat kalitesi ve veri kapsamı garanti edilmez. Bugünün barı özellikle hariç tutulur, bu nedenle kapanıştan sonra bile en son önceki gün verisi görülebilir. Takvim/işlem tatili kontrolü ve resmî fiyat doğrulaması henüz yoktur; tarama yalnızca araştırma amaçlı geçmiş veri görünümüdür. İndirme başarısızlıkları kaydedilir; tüm indirmeler başarısızsa komut hata koduyla biter. Eski kayıtlar yeni veri değildir.

## 2. GitHub üzerinde ücretsiz kota içinde çalıştırma

1. https://github.com/new adresinde `tony-quant-max` adlı **private** depo oluşturun, README ile başlatın. Ücretli plan veya ödeme bilgisi eklemeyin. ChatGPT GitHub bağlantısına bu deponun erişimini verin.
2. Paket kaynak dosyalarını (gizli `.github` klasörü dahil) depoya yükleyin; örnek çıktı ve demo veritabanını yüklemek zorunlu değildir. Alternatif olarak GitHub Desktop veya git kullanın.
3. Actions sayfasında `TONY research` → `Run workflow` seçin. Depo ayarlarında Actions erişimi ve yalnızca bu deponun `contents: write` yetkisi gerekir. İş akışı `market.sqlite` ile raporları aynı özel depoya commit eder. Kişisel bilgileri, gerçek portföyleri veya anahtarları depoya koymayın.
4. Her hafta içi 19.17 TSİ için cron yapılandırıldı. GitHub zamanlaması gecikebilir veya atlanabilir; kesin saatli canlı izleme değildir. İş akışı 12 dakika ile sınırlıdır. Hesabınızın ücretsiz dakika/depolama kotasını ve harcama ayarlarını kontrol edin; aşımda ücretlendirmeye izin vermeyin. Saatlik haber izleme mevcut ChatGPT otomasyonunda kalır.
5. İlk Actions çalışması, fiyat erişimi ve kalıcı kayıt doğrulanmadan canlı altyapı kurulmuş sayılmaz. Başarısız çalışma durumunda Actions loglarından hata incelenir; başarısız çalışmanın eski raporu güncel sayılmaz.

## 3. Gerçekten uygulanmış işlevler

- 20 hisselik sabit araştırma listesi + XU100.IS karşılaştırma sembolü; BIST 100 veya tüm BIST kapsaması değildir.
- OHLCV ve düzeltilmiş kapanış doğrulama, SQLite kayıtları ve veri kaynağı günlüğü.
- 20 günlük momentum, relatif momentum, hacim oranı, RSI, volatilite, 100 günlük ortalama kontrolü.
- Tek önceden belirlenmiş breakout hipotezi (20 günlük önceki zirve ve 100 günlük hareketli ortalama üzerinde kapanış; koşul ortadan kalkınca çıkış). Bir sonraki açılışla pozisyon güncellemesi, 10 baz puan tek yön varsayımsal maliyet, iki kat maliyet senaryosu. Düzeltilmiş açılış fiyatları proxy'dir; fiilen gerçekleşebilecek emir fiyatı değildir.
- 2024-01-01 öncesi araştırma verisinin son %30'u kronolojik validasyon; 2024 sonrası veri `research()` fonksiyonuna yüklenmez. Tarayıcı daha güncel verileri okuyabildiği için fiziksel mühürleme yoktur. Kesim noktası V1.2'nin dinamik %30 hedefinin yerine sabit MVP tarihidir.
- Net getiri, CAGR, maksimum düşüş, sıfır risksiz faiz varsayımıyla Sharpe/Sortino, günlük getiri tabanlı profit factor proxy, HAC t-istatistiği, 1000 adet tek-seri dairesel blok bootstrap, muhafazakar deneme eşiği. Bootstrap tam seçim sürecinin max-stat testi değildir. Efektif örneklem yaklaşık değer, kapanmış işlem sayısı proxy'dir.
- SQLite strateji deneme kaydı; veri/strateji/maliyet hash'iyle tekrarlı kayıt önleme. Gerçek değişmez (WORM) kayıt değildir. Veri güncellemeleri eski barları değiştirebilir; point-in-time veri arşivi yoktur.
- Araştırma kabulü kapalıdır. Tüm seçim testleri, gerçekçi işlem limitleri, emir gerçekleşme simülasyonu ve mühürlü holdout tamamlanmadığından hiçbir strateji onaylanmaz. Paper trading durum kaydı 100.000 TL başlangıç parametresi gösterir, portföy işlemleri başlatılmamıştır.

## 4. Henüz yapılmayanlar

BIST point-in-time üyelik, kurumsal aksiyon ve borsa takvimi, resmî temettü dahil benchmark, KAP/TCMB/TEFAS/AKD veri toplayıcıları, tam walk-forward, çoklu test max-stat, ML/Optuna, gerçek paper trading işlem defteri ve yazılımsal risk kilidi, otomatik yapay zekâ aktarımı. Bunlar için erişilebilir, uygun lisanslı veri gereklidir. Mevcut TONY V1.2 haber ve analiz otomasyonunu değiştirmeyin. Yeni bir API aboneliği gerekmez; ücretli OpenAI API kullanılmamaktadır.

## Kaynak dokümantasyonu
- https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html
- https://docs.github.com/en/actions/concepts/billing-and-usage
- https://docs.github.com/en/actions/how-tos/troubleshoot-workflows

</details>
