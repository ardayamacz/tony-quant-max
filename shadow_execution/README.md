# XTONY · Hisse seçimi ve işlem yönetimi

**Araştırma dalı** `research/xtony-execution-shadow-v1` · **Sabit kaynak** `9a7ff3b` · **Son kapanış** 31 Aralık 2026.

Bu paket yalnızca SHADOW karşılaştırmaları üretir. Emir göndermez, üretim seçimini değiştirmez ve modeli terfi ettiremez. Kaynak arşivleri okunur. Geçmiş bir gün için yeni tahmin kaydedilmez. Arşiv karşılaştırmaları ileri performans serisinden ayrı tutulur.

## Tekrarlama

Depo kökünde Python 3.11 ve izole bir ortamla çalışın.

```sh
python -m pip install -r requirements-ml.txt
python -m unittest discover -s shadow_execution -t . -q
python -m unittest discover -s tests -p 'test_adaptive_ml.py' -q
python -m adaptive_ml verify
python -m shadow_execution audit
```

Özel dosyaları depoya eklemeden kapsamlı kontrol için arşivlenmiş Excel dosyasının ve doğrulanmış dakika verisinin yolunu verin.

```sh
python -m shadow_execution audit --full --xlsx /data/XTONY_ArGe_Denetimi.xlsx --paths /data/paths.json.gz > replay.json
```

`audit` internete bağlanmaz. Sabit referanstaki 1.188 lot hücresi, 50 pozisyon ve %40–45 aralığındaki 9 ek aday Excel ile denetlenir. Dakikalık seriler hem kayıt özeti hem de ilk arşivle bire bir eşleşmelidir. Dosyasız çalışmada 15 dakika ve takip eden stop örnek sayıları 0 görünür. İlk veri toplama çalışması [53219357492](https://github.com/ardayamacz/tony-quant-max/actions/runs/53219357492) ile bir kere yapıldı.

## İlk inceleme

| Sıra | Uygulama | Sonuç ve sınır |
|---|---|---|
| 1 | Sıra başına 36, 28, 20, 11, 5 bin TL. Son 20 seansın 18'inde hem açılış hem kapanış eşleşmesi | 31 Aralık'ta 198 adayın sırasıyla 122, 137, 154, 192, 198'i yeterli. Geçmeyen sıranın parası nakit. |
| 2 | Standart stopa karşı 0,5 ve 1 ATR, 15 dakika erteleme, kâr %2'yi gördükten sonra önceki dakika zirvesinden %1 ve %2 takip | Eşleştirilmiş pozisyon başına farklar +0,391 puan (7), −0,168 puan (42), −0,107 puan (42). 8 tam seri doğrulanamadı. |
| 3 | LightGBM yön, net getiri, risk ve ilk beş sıralaması | 669 etiket, 2/102 gün, 0 gerçek ileri ML listesi. Eğitim testi sentetik. |
| 4 | Lot, işlem yöntemi, brüt takas, VBTS ve eksik bilgi ayrı | 11 engel, 35 doğrulanamayan, 4 açık uyarısız. Kapsam dışı olanlar gerçekleşmiş sayılmaz. |
| 5 | Sabit %45 ile rejime göre %40–55 paralel | Salt %40 denemesinde ölçülebilir 7 ek adaydan 2'si hedefi geçti, 5'i zarar yazdı. Başarılı iki aday 4. ve 12. sırada kaldı. |
| 6 | Regime Desk sınıfları ve eğilim, hacim, destek, sıkışma, kırılım, göreli güç, istikrar | 1 ortak günde fiyat karşılaştırması %1,689 ve %2,205. Sert satışta nakit, yüksek oynaklıkta yarım büyüklük deneniyor. |
| 7 | 5/3/1/0 sabit üst sınır ve ayrı kalibrasyon | 11 seansta arşiv simülasyonu sırasıyla +%5,09, +%4,52, +%3,41 ve %0. Uyarılı satırlar dahil. Dinamik sonuç bekliyor. |
| 8 | Ana sektör başına en çok iki hisse ve %50, 20 günlük getirilerde korelasyon eşiği +0,70 | 31 Aralık sinyalinde hizmet payı %59'dan %48'e iner. 16 bin TL nakit. 4 Ocak getirisi hesaplanmadı. |
| 9 | Birlikte ölçülmüş model getirileri | Önceki araştırma modellerinin 15 ortak son test gününün yalnızca 1'inde ağırlık değişebildi. Ortalama fark yuvarlandığında 0. |

Yüzde puanları her yöntemin kendi eşleşen alt kümesine göre hesaplanır. Kâr basamakları %2, %4,5 ve %6,5. Kademeli çıkışlarda arşivle aynı ilk temas sırası kullanılır. Açılış boşluğu gerçekleşen açılış fiyatını dikkate alır. Aynı dakika içinde sıra belirsizse stop önceliklidir. Kalan payı kapanıştan değerleyen eski sonuç önce aynen üretilir. Karşılaştırmada bütün paylara alışta ve satışta ayrı ayrı binde bir maliyet uygulanır. Fiyat serisi emir gerçekleşmesini ispatlamaz.

### Seçim ve satışın birlikte değerlendirilebildiği seans

30 Aralık sinyalinde KPEKS, INDES ve NUHCM için lot eşleşme sayıları 16, 15 ve 9. Sadece YEOTK ve CRFSA geçince 84 bin TL nakit kalır. 31 Aralık fiyatları üzerinden aynı nakitli portföyde standart satış +%0,361, ATR +%0,396. Orijinal sepetin +%2,376 fiyat senaryosunda NUHCM açılış kapasitesi yetersiz. 10 seans için karar anında tam 20 seans kanıtı bulunmadığından birleşik karşılaştırma üretilemedi. Bu örnekler üstünlük kanıtı sağlamıyor.

## Ölçüm ve zaman sırası

- `models.py` mevcut dokuz eşzamanlı girdiyi kullanır. Pozitif kapanış açılışa göre ölçülür. Risk modeli, net %3 veya daha çok kayıp ile %1 aşağı teması ayrı tahmin eder. Günlük çubukta son kâr hedefi de görülmüşse sıra belirsizdir ve stop etiketi kullanılmaz. Sıralama faydası net getiriden pozitif endeks getirisini ve en büyük olumsuz hareketin yarısını düşer.
- İlk eğitimde 60 gün, bir boşluk, 20 doğrulama, bir boşluk ve 20 son test günü gerekir. Her ayırma tarihinde yalnızca o tarihten önce yayımlanmış sonuçlar alınır. Aynı günler birlikte tutulur. Son test değerlendirmesinden sonraki yeniden eğitim yalnız sonraki kararlar içindir.
- Kalibrasyon için en az 20 sonuç günü ve sabit olasılıktan iyi Brier skoru gerekir. Her aralık en az 10 güne yayılmış 20 örnek içermelidir. İlk 5/3/1'in her birinde kalibre olasılık tabanı %65/58/52, tahmini net pozitif, sert düşüş riski %15 ve stop riski %50'nin altında olmalıdır. Yeterli güven yoksa bu deney nakitte kalır.
- Dört model başta eşit ağırlıklı. Ağırlıkların hareket etmesi için tüm modellerde pozisyonu ve sonucu bulunan, karar gününden önce kesinleşmiş 20 gün gerekir. Son 60 günün günlük sıraları 20 gün yarı ömürle ağırlıklandırılıp eşit dağılımla yarı yarıya birleştirilir. Ayrıca %75 model ve %25 rejim birleşimi izlenir. Bunlar sınanacak varsayımlardır.
- Mevcut `research_race.qualifies` geçidi için TRUE_FORWARD, 60 eşleşme, 20 düşüş günü, 20 değişen karar, iki rejim, pozitif güven aralığı alt sınırı, düzeltilmiş p ≤ 0,05 ve bağımsızlık, çoklu test, risk, son test kontrolleri gerekir. SHADOW bu geçidi açamaz.

## Seans sonu

`shadow_execution/requests/YYYY-MM-DD.json` içinde yalnızca `{"day":"YYYY-MM-DD"}` yer alır. İstek yalnız bu araştırma dalında, İstanbul günüyle eşleşiyorsa işlenir. Testler sabit kaynağı kullanır. Kapanış adımı güncel ana dal verisini ayrı bir klasöre alır ve sadece araştırma dalındaki Python kodunu kullanır. `python -m shadow_execution close` takvim, zaman, kapanış kimliği, kaynak mühürleri ve ayrı araştırma zincirini doğrular. Başarılıysa `observations` altında bir sıkıştırılmış gözlem ve yanında okunabilir özet tutulur. Aynı gün iki kez eklenmez, geciken günler doldurulmaz.

Kapasite veya işlem durumu şüpheliyse getiri eksik tutulur. Önceden nakit bırakılan tutar sıfır getirili sayılır. Seans sonunda önceki karara ait doğrulanmış fiyat uçları varsa standart, ATR, kâr basamakları ve taşıma izlenir. 15 dakikalık erteleme ve takip stopu için tam seri gerekir. Kısa arşivden bu iki sonuç tahmin edilmez. Yeni bir piyasa verisi isteği yapılmaz.

## Ek ML ölçümleri

Aynı SHADOW kapanışında 10 hedef, 8 tekil değişken deneyi, maliyet ve nakit karşılaştırmaları izlenir. [Deney kuralları ve 31 Aralık incelemesi](../shadow_ml_lab/README.md) veri kapsamını, belirsiz örnekleri ve doğrulama komutlarını içerir.
