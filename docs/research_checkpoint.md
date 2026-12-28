# XTONY · Araştırma kontrol noktası

26 Aralık 2026 · Ana dal · 100.000 TL sanal · 0 TL ek hizmet · Gerçek emir yok

## Başlangıç · UYGULANDI & DOĞRULANDI

- Kaynak `a63db8a8a392b0a16a3042f3948c412860e576a9` (9.8.5). 345 dosya Git nesne kimlikleriyle eşleşti. [Değişiklik öncesi ölçümler](research/baseline-985.json) SHA-256 `879bd35ff0e5e76472bc8fca8870b40ba8b87f5e33c7ba537791ed7282c3c8a7`. Farklı bir sürüm için yeni dosya açılır. Git, silinemez depolama garantisi vermez.
- 5 karar, 2.875 satır, 9 olgunlaşmış sonuç paketi. Bazı kararlar aktarım günü kaydedildi. İleri izleme eşleşmesi 0. 5 eksik pay, 11 bloke hesap, eksik sektör ve tarihli ikinci kaynak sorunu açık. KAYIT YOK alanları korunur.
- Finansal baz son beş seansın daha önce yayımlanan kontrol hesabıdır. Sharpe ve Sortino günlük, nakit sıfır, yıllıklaştırma yok. Rank IC günlük sıralama korelasyonu, ICIR bu değerlerin ortalamasının örnek standart sapmasına oranı. Diğer ölçülemeyen alanlar JSON null. Teknik baz yedi yeni Python süreci, her birinde bir soğuk ve üç sıcak AppTest çalışması, ardından arşivdeki ilk adayla grafik. Tarayıcı ve ağ hariç. Yüzde 95 değeri yukarı yuvarlanan sıra.
- Mevcut ve yeterli modüller: feedback_store (özet, eklemeli kayıt ve revizyon), market_rules (takvim), bist_daily (fiyat), scripts/publish-reports.sh (çakışma kontrolü). feedback_research, decision_watch, selection_watch ve weekly_study kısmen yeterli. Birleşik öğrenme veri seti, gölge kayıtları ve kalıcılık denetimi geliştirilecek. app ve chart_xtony ölçülecek. Önceki v9 araştırmaları benzer hipotezler içeriyor, arşivde kalacak. Üretimde ikinci bir grafik paketi gereksiz.
- Sırada Faz A, ardından B, C, D. Önceden belirlenen tek yönlü gider binde bir, eşit başlangıç sermayesi, en çok üç pay ve pay başına %10. Üretim sıralaması kilitli. Test verisiyle ayar seçilmez. 21–25 Aralık önceki tanı haftasıdır, ileri gözlem sayılamaz. Önceden incelenmiş tekrarlar bağımsız kanıt sağlamaz.

## Faz A · UYGULANDI & DOĞRULANDI / SHADOW / ARAŞTIRMA

Başlangıç kaydı `79221601c8af226333da0bd06926c408307c3d77`. Uygulama `55c9128d7802677474061a18ff5aecba4017b8de`. 222 yerel test geçti. Sayım düzeltmesiyle 5 tahmin, 5 piyasa ve **9** sonuç paketi var. Başlangıç dosyası 19 kaydın tamamını zaten içeriyordu.

- [Dizin](../output/xtony/research_v1/index.json) ile her olgunlaşmış gün ve ufuk için JSONL.gz oluştu. Her satırın numarası ve başlıktaki tahmin özeti, değişmez girdi dosyasındaki aynı satıra bağlanır. Tekrar çalıştırma aynı paketi yazmaz. Revizyonda yeni özetle ek paket oluşur. Erişim anından önceki sorgu eski sürümü okur. Gerçek karar zamanı cutoff, arşive giriş recorded, tamamlanma ve erişim available. Eğitimde cutoff < available < eğitim kesimi ve recorded ≤ available. Hiçbir bekleyen ufuk etiket sayılmaz.
- 2.875 karar × 6 ufuk. 5.175 olgunlaşmış karar-ufuk satırı, kalanlar beklemede veya eksik. Bir seansta önceki uygunluk kurallarıyla 135 fiyat etiketi, 9 seçilen ve 126 seçilmeyen. 10.000 TL'lik dilim için 122 yeterli kapasite, 13 yetersiz. 7 doğru pozitif, 2 yanlış pozitif, 63 doğru negatif, 50 olası kaçırma. Bunlar nedensel model hatası hükmü vermez. 4 gün, 0 gerçek ileri eşleşme. Kârlı fakat kısıtlı fiyat yolu kaçmış işlem kabul edilmez.
- [Yarış](../output/xtony/research_v1/offline/race.json) arşivden ayrı bir tarihsel tekrar. 170 THB, 15 Aralık evreni, ham fiyat, uygunluk ve kurumsal işlem kontrolleri audit_replay ile aynı. 21–25 Aralık dışarıda. 61 eğitim günü, 24.431 örnek, birer ara seans, 20 doğrulama, 20 son test. 14 yöntem. Beş faktörde göreli sıralama, LTR'de gün içi merkezlenmiş ikili fark kaybı. Korelasyon ve IC eğitimde, önem ve çıkarma deneyleri doğrulamada. Ağırlıklar en çok 3 puan oynar. Geçmişte incelenen dönem ve üyelik yanlılığı bağımsızlık sınırı. İlk üç tamamlanmazsa PARTIAL, kısıtlı pay nakitte, belirsiz fiyat ve kapasite farkları dosyada. Her günün eşleştirmesi BASE ile ayrı. Nakit getirisi sıfır. Uzun dönem Sharpe veya işlem garantisi çıkarılamaz.
- [Haftalık öğrenme](../learning_cycle.py) en az 102 tarih sonrasında ayda en çok bir genişleyen Ridge eğitimi yapar. Küçük örneklemde yalnız izler. Ek kütüphane üretime eklenmedi. scikit-learn yalnız çevrimdışı yarış için kullanıldı. Yeni iş akışı eklenmedi. Mevcut tam piyasa işi output/xtony dizinini Git ile kaydeder. Yeni seansın otomatik yayını henüz gözlenmedi. Python 3.12 ile `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research_race.py THB_DIZINI 55c9128d7802677474061a18ff5aecba4017b8de BOS_SONUC_DIZINI` çalıştırılır. Kaynak dosyalar YYYYMMDD1.zip, 22 Nisan–25 Aralık 2026.
- Açık kalanlar gerçek ileri veri, kapsamlı sektör ve zaman bilgili makro olay kaydı, 102 olgunlaşmış gün, bağımsız gözlem dönemi. Sırada Faz B kaynak ve grafik deneyleri.

## Faz B · 27 Aralık 2026 · UYGULANDI & DOĞRULANDI

Faz A arşivi `479a08777960cf613f989172a456e79c182dbac1`, GitHub testi 51993618899 başarılı. B deney kodu `60db796a9d67eec6075b26e6c66a48fdccd15eb3`. [12 proje ve erişim kaydı](research/sources.md), [B-01](research/B-01.json). Üç kütüphane, iki ekran, dört dizi boyu, üç tekrar. OpenBB eklentisinde iki endeks çözülemedi. Uygulamanın bağımlılıkları değişmedi. Dış yayınların üç bağlantısına ve makalenin tam metnine ERİŞİLEMEDİ. Ürün seviyesinde grafik geçişi SONRAKİ TUR. Sırada rejim, giriş ve risk senaryoları.

## Faz C · 27 Aralık 2026 · SHADOW / ARAŞTIRMA

B arşivi `8eba11874fd43cfedffd5b2f609c7b26c7f42850`. Kod `b8d66fb7bc424053cb33f932968b25da689819ce`. [Deneyler ve yöntem](research/regime.md). 230 yerel test geçti. İlk çalışmada test içe aktarımı ve sabit dağılımda PSI sınırı hatası bulundu, ikisi de düzeltildi. Üç tekrarda sonuç özeti aynı. `python strategy_lab.py THB_DIZINI b8d66fb7bc424053cb33f932968b25da689819ce BOS_DIZIN` için A-01 bültenlerine ek olarak TLREFORANI_D.zip gerekir. 25 Aralık sürümündeki latest.json ve market.sqlite gerekir.

20 test gününde tek kural rejimi, 14 BASE eşleşmesi. Portföy rotasyonunun net farkı +0,002 yüzde puan. Kırılımda önceki kapanış teyidinden sonra açılış koşulu kullanıldı. Tarihsel rapor ayrı tutuldu. Eşit ağırlıklı tüm likit evren için tam gerçekleşme günü yok. Ek makro veri, sektör, alternatif gölge hesaplar, çok dönemli istatistik ve kayma ölçümü açık. Sırada Faz D arayüz ve yayın.

## Faz D · 27 Aralık 2026 · UYGULANDI & DOĞRULANDI

C arşivi `0b25cbe103984177416e1d145f25b1875e37c61f`. Arayüz ve testler `bd1965f65a6b5e180d05b5a6483374140da8ab80` ile main dalında. [D-01 ölçüm kaydı](research/D-01.json). Başlangıçla aynı 116 dosya, 25 baz özeti ve kontrol hesabı eşleşti. 234 yerel test geçti. Derleme, arşiv doğrulaması ve terminal üretimi başarılı. Sağlık PARTIAL. Python bağımlılık listesi değişmedi. 360, 390 ve 1.280 piksel genişlikte ana sayfa, öğrenme ekranı ve teknik grafikte dokuz yerel kontrol geçti.

- Son yedi süreçte medyan ilk açılış 439 ms, yeniden açılış 60 ms, ilk teknik grafik 954 ms, tekrar çizim 41 ms. İlk grafik ve işlemci süresi arttı. Büyük arşiv ekranlarının yüklenmesi ertelendi. Yeni denemeler üretim seçimini değiştirmez.
- [Beş seansın kıstası](../output/xtony/research_v1/offline/reference-2026-12-25.json) önceki seansta yayımlanan TLREF yıllık oranının seans saatlerine bölünmesi ile hesaplanan yaklaşık değer ve aynı beş günün BIST 100 açılış-kapanış bileşiğidir. Gelecek tarihte yeni TLREF kaydı gelmeden oran taşınmaz. Eksik değerde çizgi görünür.
- Sırada GitHub CI, tek canlı ekran kontrolü ve kanıtların [sonuç raporuna](research/final.md) eklenmesi var. Açık işler gerçek ileri eşleşmeler, ilk grafik maliyeti ve eksik veri izleme.

### Yayın doğrulaması · UYGULANDI & DOĞRULANDI

27 Aralık 2026 tarihinde [52071866115](https://github.com/ardayamacz/tony-quant-max/actions/runs/52071866115) başarıyla tamamlandı. Canlı uygulama 9.9.0 gösterdi. Tek oturumda altı aday, 25 Aralık tek fiyat uyarısı, 277 günlük teknik grafik, öğrenme günlüğü ve 14 model karşılaştırması doğrulandı. Günlükte 2.875 karar, 5.175 tamamlanan karar-ufuk ve 4/102 olgun gün vardı. [Sonuç, sınırlamalar ve sonraki adımlar](research/final.md). P0 olarak sonraki seansın tam iş akışı ve sonraki sonuç paketi bekleniyor. Sunucu logu, ilk yeni seans ve zorunlu yeniden başlatma testi doğrulanmadı.

## 28 Aralık 2026 · Günlük, haftalık ve aylık öneriler

[9.10.0 kodu](https://github.com/ardayamacz/tony-quant-max/commit/93fe6dab0d410cecba110a938a4b440f6dc693bf) · Başlangıç `66bdbdac2e4d0e1cceeac74b8a584e0dcf5e96d8`

**UYGULANDI & DOĞRULANDI** · Özet ve Radar aynı dönem seçimini kullanır. Günlük radarın bütün adayları korunur. Haftalık ve aylık görünüm, ilk BIST seansından önceki son kapanışın BASE-3 seçimini, o tarihteki sırası, puanı, grafiği ve uyarılarıyla sabitler. Yeni model eğitilmez ve ek emir üretilmez. Dönemler aynı gün başladığında tek kayıt paylaşılır.

- İlk [haftalık kayıt](../output/xtony/research_v1/periods/2026-12-28.json.gz) 28–31 Aralık için 25 Aralık kapanışındaki RTALB, MHRGY ve EFOR seçimini gösterir. Kaynak `ARCHIVED_DECISION`. RTALB tek fiyat uyarısı 25 Aralık bültenine aittir. Bu görünüm ileri karşılaştırma sayacına gün eklemez.
- Aralık ayı için 30 Kasım tarihli karar **KAYIT YOK**. Güncel listeyle geçmiş başlangıç oluşturulmadı. Kriterleri geçen hisse olmayan bir kapanış, kayıt kaybından ayrı raporlanır.
- [Kapanış işi](../tony.py) kararı dondurduktan sonra [dönem kontrolünü](../recommendation_periods.py) çalıştırır. Dosyalar `research_v1/periods` altında ilk seans tarihiyle oluşturulur. Yayın sırasında [SHA-256 zincirine](../output/xtony/research_v1/snapshots) eklenir. İlk dönem kaydını içeren üçüncü mühür yalnızca bu dosyayı ekledi. Yeniden tarama, geç kayıt veya gelecek bar geçmiş seçimi değiştiremez.
- Yerel derleme, 259 test, `python terminal_v23.py` ve 116 eski dosyanın özet kontrolü geçti. `python ops_xtony.py verify` ile mühür doğrulandı. 25 Aralık veri durumu **PARTIAL**. Beş pay, 11 bloke portföy, sektör eşlemesi, tarihli TLREF ve bağımsız kontrol eksikleri sürüyor. BASE-3 kilitli, eşleşmiş gerçek ileri gün sayısı 0.
- 360, 390 ve 1.280 pikselde toplam 27 tarayıcı kontrolü geçti. İlk denemede ana düğme 360 ve 1.280 pikselde ekran alt sınırını aştı. Boşluklar daraltıldı ve bütün kontroller yeniden çalıştırıldı. Üretim bağımlılığı değişmedi.

### Yerel performans

`python scripts/benchmark_app.py` her sürüm için yedi bağımsız süreçte çalıştırıldı. Sıcak ölçümler 21 örnek içerir. Değerler medyan / p95 biçimindedir. Canlı sunucu ve ağ süresi ölçülmedi.

| Ölçüm | 9.9.1 | 9.10.0 |
|---|---:|---:|
| Açılış (ms) | 291,17 / 357,03 | 300,93 / 315,29 |
| Yeniden çizim (ms) | 37,98 / 41,72 | 38,32 / 42,44 |
| İlk grafik (ms) | 276,02 / 288,53 | 283,49 / 315,30 |
| Sonraki grafik (ms) | 11,91 / 13,72 | 11,48 / 13,22 |
| CPU (sn) | 0,722 / 0,784 | 0,734 / 0,781 |
| En yüksek bellek (MiB) | 84,75 / 85,17 | 84,88 / 85,11 |

**SONRAKİ TUR** · İlk yeni kapanışta haftalık kaydın özetinin korunduğunu kontrol et. 31 Aralık kapanışında geçerli karar oluşursa 4 Ocak 2027 için tek dosyada hem `week` hem `month` beklenir. Yeni dönem başında iki görünümün de bu kayda geçtiğini ilk gerçek koşuda doğrula. Dönem getirileri **ÖLÇÜLMEDİ**.

### GitHub ve canlı durum

[GitHub Actions 52232089137](https://github.com/ardayamacz/tony-quant-max/actions/runs/52232089137) kod kontrollerini, testleri ve arşiv incelemesini başarıyla tamamladı. Daha sonra `788b50d` sürümünde seans içi iki dosya güncellenirken dönem kaydı korundu. 28 Aralık haftasının dosya SHA-256 değeri `7bd3170b07f57678e705e52e249c4daba9a493b5f335e284c5c30ca2eb0c2a8d`.

**ERİŞİLEMEDİ** · Canlı tarayıcı kontrolü tamamlanamadı. [Streamlit](https://xtonyy.streamlit.app) üzerinde 9.10.0 sürümü, Özet ve Radar’daki üç dönem ile haftalık sıra henüz bağımsız olarak doğrulanmadı.

## 28 Aralık 2026 · Bağımsız vade sıralamaları 9.11.0

[Uygulama ve kapanış işi](https://github.com/ardayamacz/tony-quant-max/commit/ad889f36c5b30180ac22eb45f9d559a9598f2db3) · [Şema ve yöntem](../README.md#öneri-dönemleri) · [Gölge motor](../horizon_shadow.py) · [Regresyon testleri](../tests/test_horizon_shadow.py)

**UYGULANDI & DOĞRULANDI** · Günlük BASE-3 ve 19.17 / 19.37 İstanbul saatleri korundu. Günlük kapanışın GitHub yayını gölge işinden önce tamamlanır. Gölge kayıtları `output/xtony/horizon_shadow_v1/week` ve `output/xtony/horizon_shadow_v1/month` altında ilk seans tarihiyle ayrılır. İlk seans öncesi son karar ve gölge planı zorunludur. Tam evrenin her üyesi için sıra, seçim puanı, giriş puanı, durum, gerekçeler ve varsa eleme kodları saklanır. Aradaki günler fiyat ve işlem yapılabilirliği günceller. Son seansta `learning.json.gz` her sembolün sonucunu ilk kararla eşleştirir. Yetkisiz eski kaydın üzerine yazma, silme ve ad değiştirme yayın öncesinde reddedilir.

**SHADOW / ARAŞTIRMA** · Önceki 9.10.0 sürümünün 28 Aralık tarihli BASE-3 kopyası arşivde kaldı. Yeni iki deneyde kullanılmaz. Herhangi bir döneme geriye dönük gerçek öneri yazılmadı. Seçim, giriş ve işlem yapılabilirlik ayrı alanlardır. Gölge çalışmaların günlük eğitime ve terfiye bağlantısı yoktur. Aynı hisse iki listede de yer alabilir. Eşit faktör ağırlıkları henüz araştırma varsayımıdır.

### Veri bütünlüğü

- İlk başvuru `66bdbda`, 9.10.0 kodu `93fe6da`, 9.11.0 öncesindeki son yayın `61dfc11`. İki sürüm arasında günlük zincire daha önce eklenen haftalık kopya ve üçüncü mühür korundu. 9.11.0 değişiklikleri 115 izlenen veri dosyasının hiçbirine dokunmadı. Üretilen `output/terminal.html` ile beraber yerel 116/116 SHA-256 kontrolü geçti. `66bdbda` ile güncel sürüm arasında `intraday.json` ve `intraday_events.json` seans içi otomasyonla zaten yenilenmişti. Bunlar geri alınmadı.
- `feedback_v1` içinde 19, `research_v1` içinde 27 dosya bayt düzeyinde aynı. Son günlük mühür `f07b7bb45d16b2dfaf6aaae600b1c5e3bc428dd826ade8e4020e8352b16772f4`. 21–25 Aralık hesabı 100.632,80 TL. BASE-3 kilitli. Eşleşen TRUE_FORWARD günü 0. 25 Aralık veri durumu PARTIAL. Beş pay, 11 bloke portföy, sektör, bağımsız kaynak ve sürekli tarihli TLREF eksikleri sürüyor.
- Yerel derleme, 269 test, `ops_xtony.py verify` ve `terminal_v23.py` geçti. 360, 390 ve 1.280 pikselde 27 standart tarayıcı kontrolü ve geçici test verisiyle 12 dolu liste kontrolü geçti. Yerel geçici Git deposunda iki gölge kararını, iki ara gözlemi ve aynı gün tekrar çalıştırmayı denedik. Son çalıştırma yeni dosya üretmedi. Günlük dosya özetleri değişmedi.

### Performans

Aynı ortamda sürüm başına yedi bağımsız süreç. Yeniden çizimlerde 21 ölçüm. Medyan / p95 değerleri yerel uygulama testine aittir.

| Ölçüm | 66bdbda | 9.10.0 | 9.11.0 |
|---|---:|---:|---:|
| Açılış (ms) | 286,73 / 315,71 | 270,08 / 348,65 | 283,67 / 290,64 |
| Yeniden çizim (ms) | 37,40 / 40,30 | 36,94 / 39,24 | 37,41 / 39,92 |
| İlk grafik (ms) | 269,03 / 284,11 | 263,27 / 349,19 | 254,77 / 287,71 |
| Grafik yenileme (ms) | 11,25 / 14,02 | 11,07 / 12,22 | 11,36 / 13,11 |
| CPU (sn) | 0,701 / 0,741 | 0,682 / 0,756 | 0,686 / 0,723 |
| En yüksek bellek (MiB) | 84,82 / 85,10 | 85,01 / 85,23 | 85,08 / 85,21 |

**SONRAKİ TUR** · 31 Aralık kapanışında tam ve zamanında alınan girdiler varsa 4 Ocak 2027 için iki bağımsız karar beklenir. Sonraki kapanışta karar özetlerini, elenenleri ve ara kaydı kontrol et. İç takvime göre ilk haftalık kapanış 8 Ocak, aylık kapanış 29 Ocak. Gerçek dönem sonuçları, kayma ve canlı sayfa hızı **ÖLÇÜLMEDİ**.

[GitHub Actions 52276812528](https://github.com/ardayamacz/tony-quant-max/actions/runs/52276812528) derleme, birim testleri ve arşiv kontrollerini başarıyla tamamladı. **ERİŞİLEMEDİ** · Canlı Streamlit sürümü ve ilk gerçek dönem değişimi bu kontrollerin kapsamında doğrulanmadı.
