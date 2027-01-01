# XTONY Adaptive ML

[Terminal](https://xtonyy.streamlit.app) → Diğer → Araştırma → Makine öğrenmesi

[Son durum](../output/xtony/adaptive_ml_v1/status.json) · [Otomatik kontroller](https://github.com/ardayamacz/tony-quant-max/actions/workflows/adaptive-ml.yml)

Günlük fiyat sıralamasını araştıran ayrı bir SHADOW çalışmasıdır. BASE-3 ve BIRLESIK-1 referans olarak okunur. Gerçek emir, hesap güncellemesi ve otomatik terfi yolu yoktur. Çalışma mevcut TRUE_FORWARD sayacına gözlem eklemez.

## İlk eğitimin koşulları

31 Aralık 2026 kapanışına kadar iki karar gününün 669 uygun bir seanslık fiyat etiketi vardı. 29 Aralık için 331, 30 Aralık için 338 etiket bulundu. 31 Aralık kararının hedefi 4 Ocak 2027. Eski arşivler, sonradan üretilen taramalar, geç kayıtlar ve sonuçlanmamış kararlar eğitime girmez. Kurulumda yalnız durum özeti yazıldı.

- Modelin amacı ertesi açılıştan kapanışa masraf sonrası pozitif ve XU100 üzeri hareketi öğrenmek. Her örnekte tam lot ve 10.000 TL için kaydedilmiş açılış ve kapanış kapasitesi aranır. Seçilmeyen likit hisseler de etiketlenir. Bir hissenin birkaç filtreden kalması birden fazla eğitim satırı oluşturmaz.
- Fiyat etiketi işlem gerçekleşme kanıtı sayılmaz. Örneğin 30 Aralık kararındaki 338 uygun fiyat etiketinin 30'u o günkü tedbir listesinde de yer alıyordu. Bu hisseler fiyat ilişkisini öğrenmeye katkı verir. İleri seçim ve sepet değerlendirmesi ayrıca işlem kısıtlarını uygular.
- En az 102 farklı karar günü gerekir. İlk ayrımda 60 eğitim, bir ara gün, 20 doğrulama, bir ara gün ve 20 son test günü vardır. Zaman içindeki her kesimde yalnız o anda bilinen sonuç revizyonları kullanılır. Kesimle aynı zamanda gelen etiket dışarıda kalır. Yetersiz sınıf sayısı veya eksik gün varsa eğitim bekler.
- Uygun ilk kapanışta ve sonraki haftaların ilk uygun kapanışında bir kez eğitim yapılır. Eğitim kümesi zamanla genişler. Değişmeyen parametrelerle yapılan testin ardından ileri sıralama için o ana kadarki kullanılabilir etiketlerle yeniden eğitim yapılır. Haftalık test pencereleri örtüşür. Bunlar bağımsız ileri sonuç sayılmaz.
- Sıralama korelasyonu ve lojistik regresyonun Brier hatası, sonucu ölçülebilen örneklerde tanısal olarak hesaplanır. İleri performans yalnız hedef seans öncesinde kaydedilen yeni listelerden gelir.

## Modeller ve seçim

L2 lojistik regresyon depodaki mevcut dokuz girdiyi ve sabit 20 düzenlileştirme katsayısını kullanır. LightGBM Ranker aynı tarihteki hisseleri bir grup olarak işler. Net pozitif ve endeks üstü sonuçlara o günkü göreli sıralarına göre 1–4, kalanlara 0 verir. İlk beşin sıralaması için LambdaRank kullanır. Puan eşitliğinde hisse kodu belirleyicidir. İki modelde de en güçlü üç katkı gösterilir. Lojistik modelde bunlar logaritmik olasılık oranına, ağaçlarda ham skora ait yerel katkılardır.

[40 girdinin listesi](../adaptive_ml/inputs.py) göreli güç, endeks hareketi, hacim, düşüş günlerinde dayanıklılık, trend, gösterge farkları, oynaklık, işlem kapasitesi ve BASE-3 eleme bilgilerini kapsar. Düzeltilmiş göstergeler mevcut en az 100 barlık ortak seriden okunur. Seans eksikse ilgili özellik boş kalır. Hedef, gerçekleşen getiri ve ilerideki işlem kapasitesi modele girdi olamaz.

İleri listede iki model aynı evreni kullanır. Güncel ve geçerli fiyat, en az 10 milyon TL medyan ciro, doğrulanmış göstergeler ve son 20 seansta en az 18 kez 10.000 TL büyüklüğünde tam lot eşleşmesi gerekir. Önceden kaydedilen VBTS, tek fiyat ve brüt takas engelleri uygulanır. Yeterli aday yoksa liste beşten kısa kalabilir.

İlk modellerin liste ürettiği ve bir seanslık eğitim verisi oluşan 50 günden sonra ilk haftalık eğitimde ek modeller devreye girer. Random Forest, LightGBM'in RF kipinde çalışır. XGBoost CPU kullanır. Yukarı/yatay ve aşağı piyasalara ayrı L2 modelleri için her grupta en az 15 gün ve her sınıfta 10 örnek gerekir. Birleşik model mevcut modellerin gün içi yüzdelik sıralarının ortalamasıdır. Otomatik parametre araması yoktur.

## Sonuçları okuma

Her modelin ilk üçü BASE-3, ilk beşi BIRLESIK-1 ile karşılaştırılır. Sonraki açılıştan 1, 2, 3, 5, 10 ve 20. seansın kapanışına kadar gözlem yapılır. Her dilim 10.000 TL, tam lot, her yönde binde bir masraf ve kullanılmayan nakitte sıfır getiri varsayılır. Endeks farkı aynı açılış ve kapanışı kullanır. Eksik üyenin yerine başka hisse eklenmez.

Ana tabloda yalnız iki tarafın da tam ve ölçülebilir olduğu günler yer alır. Ölçülemeyenler ayrı kodlarla gösterilir. Kısıtlar çakışabilir. Fiyat hareketi hesaplanabilse bile kapasite veya VBTS engeli olan bir sepetin işlem getirisi boş kalır. Aylık karşılaştırma ilk seansın ayına göre gruplanır. Azami düşüş yalnız tek seanslık eşleşen günlerde sabit tutarlı sepetin birikimli sonucundan hesaplanır. Seçilen karşılaştırma günleri piyasanın tamamını temsil etmeyebilir.

## İşletim ve doğrulama

Ayrı GitHub Actions işi ana kapanış başarıyla yayımlandıktan sonra çalışır. Aynı kaynak çalışma kimliği, İstanbul tarihi ve mühürlü defter aranır. Hafta sonu tekrarı veya geçmiş kapanışa yeni tahmin yazılmaz. Ana işin saatine ve paketlerine dokunulmaz. Yeni fiyat isteği yapılmaz. Terminal yalnız küçük JSON özetini okur.

Yalnız `output/xtony/adaptive_ml_v1/` altına yazılır. Haftalık model ve günlük karar dosyaları eklemelidir. Günlük kayıtlar kaynağa, modele ve önceki kayda bağlanır. Sadece `status.json` yenilenir. Karşılaştırmalar güncel doğrulanmış sonuçlardan yeniden hesaplanır. Geçmiş sürümler Git'te kalır.

Linux üzerinde depo kökünden ayrı bir Python ortamında çalıştırın.

```bash
python -m pip install -r requirements-ml.txt
python -m unittest discover -s tests -p 'test_adaptive_ml.py' -v
python -m adaptive_ml inspect
python -m adaptive_ml verify
```

`inspect` ve `verify` yalnız okur. Eğitim ve tahmin testlerinde sentetik örnekler geçici dizindedir. Gerçek yatırım performansı olarak raporlanmaz. Otomatik çalışmayı durdurmak için yalnız XTONY Adaptive ML iş akışını kapatmak yeterlidir.
