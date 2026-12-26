# XTONY · Araştırma kontrol noktası

26 Aralık 2026 · Ana dal · 100.000 TL sanal · 0 TL ek hizmet · Gerçek emir yok

## Başlangıç · UYGULANDI & DOĞRULANDI

- Kaynak `a63db8a8a392b0a16a3042f3948c412860e576a9` (9.8.5). 345 dosya Git nesne kimlikleriyle eşleşti. [Değişiklik öncesi ölçümler](research/baseline-985.json) SHA-256 `879bd35ff0e5e76472bc8fca8870b40ba8b87f5e33c7ba537791ed7282c3c8a7`. Farklı bir sürüm için yeni dosya açılır. Git, silinemez depolama garantisi vermez.
- 5 karar, 2.875 satır, 8 olgunlaşmış sonuç paketi. Bazı kararlar aktarım günü kaydedildi. İleri izleme eşleşmesi 0. 5 eksik pay, 11 bloke hesap, eksik sektör ve tarihli ikinci kaynak sorunu açık. KAYIT YOK alanları korunur.
- Finansal baz son beş seansın daha önce yayımlanan kontrol hesabıdır. Sharpe ve Sortino günlük, nakit sıfır, yıllıklaştırma yok. Rank IC günlük sıralama korelasyonu, ICIR bu değerlerin ortalamasının örnek standart sapmasına oranı. Diğer ölçülemeyen alanlar JSON null. Teknik baz yedi yeni Python süreci, her birinde bir soğuk ve üç sıcak AppTest çalışması, ardından arşivdeki ilk adayla grafik. Tarayıcı ve ağ hariç. Yüzde 95 değeri yukarı yuvarlanan sıra.
- Mevcut ve yeterli modüller: feedback_store (özet, eklemeli kayıt ve revizyon), market_rules (takvim), bist_daily (fiyat), scripts/publish-reports.sh (çakışma kontrolü). feedback_research, decision_watch, selection_watch ve weekly_study kısmen yeterli. Birleşik öğrenme veri seti, gölge kayıtları ve kalıcılık denetimi geliştirilecek. app ve chart_xtony ölçülecek. Önceki v9 araştırmaları benzer hipotezler içeriyor, arşivde kalacak. Üretimde ikinci bir grafik paketi gereksiz.
- Sırada Faz A, ardından B, C, D. Önceden belirlenen tek yönlü gider binde bir, eşit başlangıç sermayesi, en çok üç pay ve pay başına %10. Üretim sıralaması kilitli. Test verisiyle ayar seçilmez. 21–25 Aralık önceki tanı haftasıdır, ileri gözlem sayılamaz. Önceden incelenmiş tekrarlar bağımsız kanıt sağlamaz.
