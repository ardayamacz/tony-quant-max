# SHADOW işlem miktarı ve hacim denetimi

Bu ek denetim aracı emir üretmez. Kilitli stratejileri, üretim ML kodunu, günlük görevleri ve TRUE_FORWARD kayıtlarını değiştirmez. Sonuçları model eğitimi veya otomatik geçiş kararı için kullanmayın.

## Kapsam

- Sıra bütçeleri 36.000, 28.000, 20.000, 11.000 ve 5.000 TL. Alışta fiyatın 1,001 katı bütçeye sığacak şekilde tam lota aşağı yuvarlanır. Satış tutarına 0,999 çarpanı uygulanır. Her kademede o ana kadar satılması gereken toplam üçte birlik pay aşağı yuvarlanır. Kalan lotlar sonraki kademelere veya kapanışa kalır. Bu bir araştırma varsayımıdır.
- Açılış, gün içi ve kapanış hacimleri ayrıdır. Aynı dakikada birden fazla satış gerektiren kademeler toplanır. Eksik hacim sonraki dakikalara aktarılmaz. Açılış ve kapanış eşleşmeleri yalnız ilgili bölümde test edilir. Gün içi hacmin tamamı teorik üst sınırdır. Yüzde 10, 5 ve 1 katılım senaryoları sadece gün içi satışa uygulanır. Fiyat düzeyindeki derinlik, sıra ve gerçekleşme bilinmiyor.
- INSUFFICIENT nesnel miktar yetersizliğidir. UNKNOWN durumunda gerekli kanıt eksiktir veya aynı dakika içinde sıra belirsizdir. Bu iki durumda net ve pnl boş kalır. model_pnl fiyat karşılaştırmasına aittir. VOLUME_SCREENED miktar testini geçen bir simülasyonu gösterir. Tedbir ve yöntem ayrıca sınanır.
- İleri kontrolde yalnız mühürlü girdiler kullanılır. Özet dakika serisi, satış dakikasının hacmini kanıtlamaz. Önceki günün SHADOW kararı yoksa o güne kâr veya ATR etkisi atfedilmez. Yeni veri indirilmez. Aynı gün tekrar yazılmaz.
- execution_review.price_reference arşivdeki fiyat karşılaştırmasını taşır. integer_price_only aynı fiyatları tam lotla uygular. volume_screened işlem şartlarını ve miktarı birlikte kontrol eder. Ölçülemeyen sonuç boş bırakılır. Portföyün fonlanan tek satırı bile doğrulanamıyorsa ilgili plan getirisi boş kalır.
- plans içindeki cash toplam ayrılmamış tutarı göstermeye devam eder. tracking.cash_allocation bu tutarı nakit ve girdisi eksik bütçe (unknown_budget) olarak ayırır. Eksik girdi olan günler model ağırlığı hesabına girmez. Dört hedefin fiyat karşılaştırmaları ayrı tutulur.
- tracking.budget_risk altında weighted, calibrated ve birlesik5 için önceden kaydedilmiş tahminler, her pozisyona ayrılan gerçek tutar üzerinden kapanış fiyatlarıyla kontrol edilir. Zarar ve stop teması ayrı tutulur. Eş zamanlı, geç, kimliği tutmayan ya da ölçülemeyen etiketlerden performans üretilmez. Tek sınıfta AUC yoktur. Günlere eşit ağırlık veren Brier ortalaması ayrıca verilir. Bu ölçüm kademeli satış gerçekleşmesi değildir.

## Çevrimdışı doğrulama

Sabit araştırma sürümünü ve aynı sürümdeki veri klasörünü kullanın. Testler depo kökünden çalışır. Özel denetim paketinde paths.json.gz, windows.json.gz ve recon.json.gz dosyaları bulunur. Üç girdinin SHA-256 değerleri denetlenir.

```sh
python -m unittest shadow_execution.test_orders -q
python -m shadow_follow.lot_review /paket > sonuc.json
```

## Geçmiş karşılaştırmaların yorumu

Sıralama, karar tarihleri ve stop seviyeleri sabittir. 18/20 kararının maliyet duyarlılığı aynı 20 seans üzerinden ayrı hesaplanır. Kaydedilmiş seçimler bu hesaba göre yeniden düzenlenmez. 20 günlük resmî bülten penceresi sonradan tamamlanan karşılaştırmalar geçmişe dönük tanı amaçlıdır. İleri kayıtlara veya model girdilerine aktarılmaz.

- matched_stops bütün yöntemleri aynı pozisyonlarda karşılaştırır. stop_effect kâr satışları sabitken yalnız stopun etkisini her yöntem için geçerli ikililerde ölçer. Bu iki payda farklı olabilir.
- volume_only tedbirli satırları da içerebilir. conditional tedbir durumu çözülemeyenleri de içeren duyarlılık hesabıdır. clear yalnız arşivde uyarı görülmeyen satırlarla sınırlıdır.
- limits.decision karar anı, limits.preopen açılışa kadar elde bulunan verilerle yapılan ayrı hesaplamalardır. Yoğunlaşma kontrolü asıl sıralamada uygulanır. Sonradan görülen engeller seçim için kullanılmaz.
- Geçmiş nakit ve kısıt tablolarında dışarıda kalan payın katkısı sıfırdır. Bunlar sabit bütçeli alt kümelerin bileşik katkılarıdır. Geçmişte eksik bir kaydı modelin nakit kararı saymayın. Günlük net katkı sabit 100.000 TL üzerinden hesaplanır. Gerileme ilk sermaye dahil günlük bileşik eğrinin zirvesine göredir.
