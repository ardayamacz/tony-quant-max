# SADE-2 · SHADOW karşılaştırması

SADE-2, kapanış verisini salt okunur biçimde kullanır. Emir oluşturmaz. BASE-3, BIRLESIK-1, SADE-1 ve Adaptive ML kararlarına yazma yolu yoktur. Sinyal gününü izleyen ilk açılış giriş kabul edilir. Açılış fiyatı, 09.55 emrinin gerçekleştiğine dair kanıt sağlamaz.

## Çalıştırma

Araştırma dalında Python 3.11 veya 3.12 kullanılır.

```sh
python -m pip install -r requirements-ml.txt
python -m py_compile sade_v2_core_shadow.py sade_v2/*.py
python -m unittest sade_v2.test_shadow -v
python sade_v2_core_shadow.py smoke --out /tmp/sade2-test
python sade_v2_core_shadow.py study --out /tmp/sade2-test
python sade_v2_core_shadow.py verify --journal /path/to/journal-checkout
```

Her yeni denemede boş bir çıktı dizini kullanın. Smoke ve tarihsel karşılaştırma ileri gün sayacına sıfır katkı yapar. `--source` yolunda mühürlü kapanış arşivi ve `data/market.sqlite` bulunur. İsteğe bağlı `--db` aynı şemada daha geniş bir kaynak kabul eder. Veri tabanı yoksa işlem durur. Piyasa verisi yeniden indirilmez.

## Kapanış ve saklama

- `research/xtony-execution-shadow-v1` dalındaki mevcut `shadow_execution/requests/YYYY-MM-DD.json` isteği aynı günün bağımsız SADE-2 işini de tetikler. Kapanış bilgisi, karar günü, BIST bültenleri, önceki karar kaydı, kısıt tarihleri ve Adaptive ML durumuyla eşleştirilir. Güncel ana dal yalnız girdi olarak okunur.
- Yeni dosyalar yalnız `research/sade-v2-ledger` dalında tutulur. Kod denemeleri `sade_v2_shadow/validation/<kod SHA>/` altında özet, ayrıntı ve tarihsel karşılaştırma üretir. İleri kayıtlar `sade_v2_shadow/observations/YYYY-MM-DD.json.gz` olarak eklenir. Her kaydın kendi SHA-256 özeti ve önceki kayda bağlantısı vardır. Dosya değiştirme ve geçmişe sinyal ekleme kapalıdır.
- Alış ve satış arasındaki seanslar H=5 ve H=10 olarak sayılır. Fiilî açılışla hesaplanan eşikler `opening_levels` alanına, vadesi gelmiş sonuçlar yeni günün `matured` alanına yazılır. Önceki sinyalin içeriği değişmez. 60 günlük inceleme ve 102 günlük araştırma sayaçları H=10 için dört modelin de kontrol edilebilen HOLD sepetlerinden farklı sinyal günlerini sayar. ML sayacı mevcut durum kaydından ayrı alınır. Hiçbir sayaç canlı kullanıma geçiremez.

## Sinyaller

Tarama alanlarındaki RSI ≤ 0,1, 20 seanslık getiri ≤ −%75, tanımsız değerler ve sıfır hacim ayrı raporlanır. Eksik geçmiş ve kaynak uyuşmazlığı da görünür. Düzeltilmiş kapanış serisinin tarihleri ve özeti aynı günün arşiviyle eşleşmelidir. Boşluk doldurulmaz. OHLC, düzeltilmiş kapanışın ham kapanışa oranıyla ölçeklenir. Wilder ortalaması ilk 14 geçerli gözlemin aritmetik ortalamasıyla başlar. Sonraki katsayı 1/14'tür.

Faktörler kesit içinde eşit ağırlıklı yüzdelik sıralarla birleştirilir. Eşit puanda sembol sırası belirleyicidir. Tekrar sayılan momentum ve göreli momentum ile Amihud puanlamaya girmez. En likit %60, son 20 seansın medyan TL işlem hacmine göre izlenir. Güncel VBTS, brüt takas, kilitli veya yöntemi belirsiz kayıtlar ileri seçim dışında tutulur. 18/20 kapasite işareti fiyat karşılaştırmasını silmez.

| İz | Puanlama |
| --- | --- |
| CORE | ADX14 ve negatif getirilerin 20 seanslık kareli ortalamasının negatif karekökü |
| CORE-V2 | CORE ve ters 14 seanslık Choppiness |
| NOGAP | CORE-V2 sıralamasından, son 20 gecenin bileşik açılış farkı en yüksek %20 çıkarılır |
| CHOP | ADX14, 20 seanslık zirveye göre kapanış, ters Bollinger bant genişliği ve DOWN rejiminde ters RSI14 |

DOWN için arşivdeki negatif XU100 günü kullanılır. CHOP'un her rejimde dört faktör kullanan özgün sıralaması ayrıca `audit.raw_chop` alanındadır. Bu karşılaştırmanın dört puan girdisi, sıra tutarı, kapasite ve stopları `audit.original_chop_slots` alanındadır. İlk beş sıra korunur. Yeterli aday yoksa açıkta kalan ağırlık nakitte kalır.

## Çıkış, kanıt ve performans

| Çıkış | Paylar | Eşik |
| --- | --- | --- |
| HOLD ve HOLD_XTONY | Eşit ve sıra ağırlıklı kontroller | Vade kapanışı |
| DISASTER_STOP_8PCT | %36, %28, %20, %11, %5 | Açılıştan −%8 |
| DISASTER_STOP_6PCT | Beş eşit pay | Açılıştan −%6 |
| ATR_STOP_2X_HOLD | Beş eşit pay | Sinyal günündeki 2 × ATR14 / kapanış, %3–%12 aralığında |

Kâr tavanı yoktur. Stopun altında açılış varsa açılış fiyatı kullanılır. Seans içi temasta fiyat simülasyonu stop seviyesinden çıkar ve EXIT_UNVERIFIED yazar. Satış kanıtı olmadan gerçekleşme kabul edilmez. Alış ve satış kayması her iki yönde ayrı ayrı 5, 10 veya 15 baz puandır. Komisyon sıfırdır. Net getiri satış fiyatının (1 − kayma) ile, giriş fiyatının (1 + kayma) ile çarpılmasından sonra hesaplanır.

`PROXY` fiyat sonucunu, `checked` tüm kontrolleri geçen sepeti gösterir. İkincisi de emir gerçekleşmesi kanıtı değildir. CAPACITY, VBTS, GROSS_SETTLEMENT, LOCKED, OPEN_UNVERIFIED ve EXIT_UNVERIFIED birlikte bulunabilir. Kapasite hem 10 bin TL hem 100 bin TL'lik portföydeki gerçek sıra tutarında ölçülür. Belirsiz sonuç sıfıra dönüştürülmez. Kalan hisselerin ağırlıkları artırılmaz.

Tarihsel kontrol sabit üye listesini ve XU100 seanslarını kullanır. 2018–2023 için endekste bulunan tarihlerden sabit tatiller ve [Borsa İstanbul'un iptal ve kapanış duyurusundaki](https://www.kap.org.tr/tr/Bildirim/1111497) 8–14 Şubat 2023 aralığı çıkarılır. 2024–2026 için depo tatil takvimi de uygulanır. 100 bar ısınma sonrasında H adımla ilerlenir. İleri istatistiklerde çakışan kararlar bileşik hesaba katılmaz. Standart sapma örneklem üzerinden hesaplanır. Yıllıklandırma 252/H ölçeğindedir. Eksik sepet varsa bütün dönemin bileşik ölçüleri boş kalır. `observed_only` yalnızca hem sepeti hem evreni hesaplanabilen gözlemleri birleştirir. `annualized_observed` bu seçili gözlemlerin yıllıklandırılmış hızıdır. Atlanan dönem sayısı `omitted` içinde, fiyatlanamayan tarihler `unpriced` içinde gösterilir. [9 Nisan 2024 yarım seansı](https://www.borsaistanbul.com/files/pay-piyasasi-2024-yili-tatil-tablosu.pdf) eksik hacim ve fiyat verisine rağmen takvimde kalır. OOS kesiti 2024 başından itibaren girişleri alır. Yıl kesitlerine giriş ve çıkışı o yılda olan sepetler girer.

Geçmişte günlük VBTS ve açılış/kapanış lot kanıtı tam değildir. Güncel üye listesi geçmişteki üyeliği garanti etmez. Bu nedenle tüm tarihsel sonuçlar HISTORICAL_PROXY olarak saklanır. Round 1–4 sayıları tasarım girdisidir. Orijinal testin dönem başlangıçları, tam faktör tanımları ve evreniyle bire bir eşleşme varsayılmaz.
