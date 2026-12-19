# XTONY V9.8.2 · Yayın kontrolü

Streamlit giriş noktası `app.py`. Güncel radar ve araştırma verileri ayrı tutulur. Uygulama GitHub'daki mevcut piyasa raporlarını kullanır. Dondurulmuş modeller yeni bir canlı seçim kuralı olarak devreye alınmadı.

## Düzeltilen hesaplar

- Açılışta yalnızca önceki kapanış ve mevcut açılış kullanılır. Sembol başına günlük kapasite önceki seansın TL hacmine göre tüm dilimler için ortak hesaplanır. Bu, açılış likiditesinin yaklaşık tahminidir.
- Sinyal bir kez kaydırılır. İlk günün hareketi ve komisyonu başlangıç sermayesine göre hesaplanır.
- Bağımsız defter her gün hisse lotlarını, valörü, fon hareketlerini ve gerçekleşen fon vergisini kontrol eder. PPF serisi sentetiktir. Fonun elde kalan kısmı itfa öncesi değerlenir.
- Yeniden kullanılan dönem 2 Ocak 2025 – 17 Aralık 2026. 18 Aralık araştırma panelinde 27/575 kapanış olduğundan son değerlemede kapsam eşiği uygulanmıştır. Güncel radar ayrı beslenir.
- 10 koşuda günlük en büyük defter sapması 0,000001 TL altındadır. Ayrıntılar `output/xtony/v982_recomputed_vs_v981.csv` içinde. Önceki rapordaki getiriler geçersizdir. Tarihsel simülasyonlar, doğrulanmamış kurumsal işlemler ve evren seçimi nedeniyle ileri dönem kanıtı sayılmaz.
- Tahmin kontrolü gelecek OHLCV değerlerini değiştirip geçmiş özellikleri yeniden hesaplar. 128.149 satırda seçimler değişmedi.
- Gerçek ileri tahmin için doğrulanmış seans takvimi, açılış öncesi zaman ve en az %90 kapanış kapsamı aranır. Takip eden seans eksikse sonuç beklemede tutulur.

## Çalıştırma

Terminal için `pip install -r requirements.txt` ve `streamlit run app.py`. Dağıtım kontrolleri için `python -m unittest discover -s tests -v`.

Tam araştırma testleri için V9.8.2 araştırma paketinin veri tabanları ayrı bir çalışma kopyasında gereklidir. GitHub'daki aktif veri tabanını araştırma kopyasıyla değiştirmeyin. Model ortamı için `pip install -r requirements-forward.txt` çalıştırın. Tam veri kopyasında `python v982_recompute_and_audit.py` ve `python -m unittest discover -s research_checks -v` kullanılabilir.

Yeni forward zamanlayıcısı etkinleştirilmedi. Üretim akışı tam evren için kalıcı fiyat geçmişi ve sonuç defteri gerektirir. `python run_daily_forward.py --mode status` ile araştırma kopyasının durumunu denetleyin. Mevcut radar zamanlaması değişmedi.
