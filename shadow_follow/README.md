# XTONY · İşlem denetimi ve ileri ölçümler

Yalnız `research/xtony-execution-shadow-v1` dalında çalışır. Üretim seçimi, adaptif model, geçmiş defter ve terfi yetkisi içermez. İleri gözlemler ile arşiv denemeleri ayrı veri kümeleridir.

## Tekrarlama

Depo kökünde Python 3.11 veya 3.12 ile izole ortamda çalıştırın. Paket içindeki `paths.json.gz`, `windows.json.gz` ve `recon.json.gz` özel girdi klasöründe kalır. Klasör yolunu son komuta verin. İnceleme yeni veri çağırmaz.

```sh
python -m pip install -r requirements-ml.txt
python -m unittest discover -s shadow_execution -t . -q
python -m unittest discover -s tests -p 'test_adaptive_ml.py' -q
python -m adaptive_ml verify
python -m shadow_follow.history /veri > tekrar.json
```

`sources.py` [tek seferlik kanıt kontrolünde](https://github.com/ardayamacz/tony-quant-max/actions/runs/53277049217) kullanıldı. İleri akışa bağlı değildir. Üç girdi dosyasının özeti değişirse tekrarlama durur. Bültenin dosya özeti ve eldeki alanları, kabul edilen dakika dizisinin SHA-256 değeri ve fiyat uçları arşivle eşleşmelidir.

## Aralık karşılaştırması

- 50 eski gözlemin 11'i uyarılı, 35'i hem yöntem hem tedbir kanıtı eksik, 4'ü uyarısız. Tarihli THB dosyalarıyla 43 yöntem boşluğu kapandı. 35'ten 13'ünde KAP bildirimi geçerli. Kredi ve açığa satış tedbiri, ihtiyatlı araştırma filtresinin gerekçesidir. Nakit emirlerin gerçekleşmesi konusunda hüküm vermez. Kalan 22'nin zamanında alınmış tedbir listesi eksik.
- 42 seriye 5 tam eşleşme eklendi. Tam seri gerektiren uygulamalar 3 uyuşmazlığı dışlar. 16 Aralık'ın 5 girişinde fiyat penceresi asıl sinyalden sonra fakat ertesi açılıştan önce kaydedildi. İki başka sinyalde karar gününün zirvesi kaynaklar arasında farklı. Bu 7 ek gözlem ana karşılaştırmadan ayrı.
- Aynı 40 pozisyonda ortalamalar standart +%0,455, ATR +%0,417, erteleme +%0,279 ve takip +%0,222. Aynı günün gözlemleri bağımsız kabul edilemez. Referans stopu tek başına ölçmek için kâr kademeleri sabit tutulur. Maliyet her iki yönde binde bir. Standart stopla 10 iyileşme ve 17 kötüleşme asıl 50 pozisyondadır.
- Nakit hesaplarında ilk sıralar korunur. Her dışlanan bütçe kendi yerinde sıfır katkı verir. Maske işlem sonrasında edinilen kanıtı kullanabildiğinden yeni bir işlem stratejisi üretilmez. Arşiv karşılaştırması eski net10 değerlemesidir. Tüm payları aynı satış maliyetiyle kapatan hesap `liquidated` altında ayrıca sunulur.
- Sektör ve korelasyon kesintileri işlem sonucu ve gerçekleşme maskesinden önce sabitlenir. Aynı günler eşleştirilir. Sektör için tam karar anında 1, açılış öncesinde 4 seans bulunur. Korelasyonda 10 ve 11 seans bulunur. Yedi günlük eksik üyelik sonraki sektör listeleriyle doldurulmaz. 31 Aralık sinyalinin hedefi 4 Ocak'tır.

## İleri gözlem

`monitor.py` sadece önceki SHADOW kayıtlarındaki tahminleri vadesi gelmiş ve eşleşmiş fiyat etiketleriyle değerlendirir. Üretilmemiş tahmine hata skoru verilmez. Yön ve iki risk olasılığı için Brier, AUC, alarm, kaçan ve yanlış alarm sayısı, net getiri için MAE ve sıralama için günlük sıra korelasyonu ile ilk beş kesişimi tutulur. Sert kayıp sınırı net −%3, ilk stop teması −%1. Kâr kademesinin sonuncusuyla aynı gün görülen belirsiz stop teması puanlanmaz. Tek sınıf varsa AUC boş bırakılır. Eşit ve performans ağırlıklı sepetlerin her iki tarafı da işlemli ortak günleri ve etkin ağırlık alt kümesi ayrıca ölçülür.

İşlem kontrollerinde `execution_review` ile sadece önceki seçimde dışlanan ve eşleşmesi ölçülebilen fiyat fırsatları kaydedilir. ATR katkısı aynı sembol ve tutarla ölçülür. `tracking` sonuç ve kapsamı, `receipt` kaynak sürümünü, arşiv mührünü ve sıkıştırılmış dosya özetini taşır. Eksik fiyat ve eksik işlem kanıtı nakit getirisine çevrilmez. Üretim dalı sadece okunur. İstek tekrarı yeni kayıt oluşturmaz. İşlem veya model terfisi yapılmaz.
