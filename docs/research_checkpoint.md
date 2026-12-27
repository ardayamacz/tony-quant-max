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
