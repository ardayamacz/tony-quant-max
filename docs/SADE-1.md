# SADE-1 · 30 Aralık 2026 kapanışı

**Yalnız SHADOW.** İlk çalışma 38 × 3 = 114 ölçüm. 3 likidite kontrolüyle toplam 117. 528 pay, 42.099 pay-gün, 197/197 bülten. 16 Nisan–30 Aralık 2026. Sabit 15 Aralık evreni, sonradan düzeltilmiş fiyatlar ve daha önce incelenen dönem kullanıldı. İleri gözlem sayısı sıfır. Haftalık %25 optimizasyona ve terfiye girmez.

[Çalışma](https://github.com/ardayamacz/tony-quant-max/actions/runs/52950718481) · [Mühürlü sonuçlar](research/sade-2026-12-30.json.gz) · [Karşılaştırma kodu](../sade_shadow.py) · [Testler](../tests/test_sade_shadow.py)


## Tek seri · 277 bar

| Pay | RSI 7 | RSI 14 | SMA 8 / 20 / 21 | EMA 8 / 21 | MACD / sinyal | Eşleşme |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ULUFA | 79,82 | 69,11 | 1,4937 / 1,4310 / 1,4276 | 1,5071 / 1,4598 | 0,0281 / 0,0053 | 15/20 |
| GRSEL | 88,96 | 71,03 | 225,2500 / 216,9350 / 217,6476 | 229,9276 / 225,0788 | −0,4704 / −6,3586 | 17/20 |
| ALCAR | 62,73 | 62,64 | 682,7500 / 655,0750 / 650,0714 | 680,8699 / 655,2291 | 26,4088 / 26,2185 | 18/20 |
| BASGZ | 84,39 | 70,41 | 34,0175 / 32,1680 / 32,2476 | 34,7865 / 33,3831 | 0,5706 / −0,3916 | 16/20 |

RSI için ilk 14 veya 7 değişimin aritmetik ortalaması ve Wilder RMA kullanılır. EMA standart 2/(n+1) ile hesaplanır. Veri boşluğu ısınmayı sıfırlar. Kesişim için bir önceki barda da 100 kapanış gerekir. 21 seanslık bültenler hacim, piyasa ve eşleşme kontrolünde kalır. Eski mühürlerin doğrulanması için eski hesap ayrıdır.

## SADE-1 · dört walk-forward dilimi

Yüzdeler örtüşmeyen test sepetlerinin ortalama fiyat getirisidir. Komisyon %0. Tek yönde 5 / 10 / 15 baz puan kayma uygulanır. Kazanç, zarar ve bileşik azami düşüş 10 bp net üzerinden hesaplanır.

| Seans | Sepet | Ham % | Net % · 5 / 10 / 15 bp | Ort. kazanç / zarar % | Azami düşüş % | DSR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 57 | −0,40 | −0,50 / −0,60 / −0,70 | 2,15 / −1,98 | −41,91 | 0,0065 |
| 2 | 30 | −1,29 | −1,38 / −1,48 / −1,58 | 3,45 / −4,34 | −53,18 | 0,0248 |
| 3 | 17 | −1,22 | −1,32 / −1,42 / −1,52 | 1,36 / −3,36 | −26,60 | — |

| Seans | Yükselen % (n) | Yatay % (n) | Düşen % (n) | Dört dilimde net % | Ortak n | SADE / BIRLESIK net % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | −1,21 (20) | 0,06 (11) | −0,41 (26) | −0,22 / −1,61 / −1,35 / 1,51 | 55 | −0,54 / −0,82 |
| 2 | −3,48 (8) | −1,47 (4) | −0,60 (18) | −0,97 / −4,25 / −3,05 / 7,08 | 29 | −1,56 / −1,44 |
| 3 | −0,95 (4) | −0,81 (5) | −2,03 (8) | −0,60 / −3,73 / 1,77 / 0,31 | 17 | −1,42 / −1,50 |

Rejim karar günündeki XU100 değişimine göre ±%0,25 sınırında ayrılır. İlk 60 seans, vade kadar boşluk, genişleyen geçmiş ve en fazla 30 seanslık test blokları kullanılır. Ayar seçimi yoktur. [DSR](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf) ilk çalışmadaki 114 ölçüme göre hesaplanır. En az 30 örtüşmeyen gözlem gerekir. Önceki bağımsız projelerin taramaları bu sayıya dahil değildir.

## Fiyat ve işlem koşulları

Tüm tarihsel seçili paylar. Bir pay birden fazla kısıta girebilir. Eksik VBTS geçmişi nedeniyle hiçbir fiyat gerçekleşmiş işlem sayılmaz.

| Kural · seans | PROXY / toplam | Kapasite | Açılış / kapanış teyitsiz | Tek fiyat / yöntem | Brüt | VBTS eksik |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BIRLESIK-1* · 1 | 872 / 876 | 34 | 16 | 0 | 1 | 876 |
| SADE-1 · 1 | 270 / 271 | 2 | 3 | 0 | 0 | 271 |
| BIRLESIK-1* · 2 | 863 / 871 | 37 | 17 | 0 | 1 | 871 |
| SADE-1 · 2 | 269 / 271 | 1 | 1 | 1 | 0 | 271 |
| BIRLESIK-1* · 3 | 856 / 866 | 38 | 16 | 4 | 2 | 866 |
| SADE-1 · 3 | 266 / 270 | 1 | 3 | 1 | 0 | 270 |

\* BIRLESIK-1 geçmiş puanlama yaklaşımıdır. O gün bilinen VBTS ve beş ardışık seçim kayıtları tam olarak geri kurulamadı. BASE-3 ve BIRLESIK-1 ileri listeleri kendi mühürlerinden okunur. Lig ve referans hesabının blokajı aşağıda ayrıştırıldı.

## 18/20 likidite kontrolü

**Filtre kapasite engellerini azalttı. Üç vadede de ortalama net fiyat getirisi negatif kaldı.** SADE-1 yalnız SHADOW’da izlenir. Mevcut hesapların blokajı kaldırılmadı.

### 30 Aralık hesap mutabakatı

Ligde **96/103** hesap bloke. Ayrı referans **1/1** ile toplam **97/104**. Her olay için önceki kapanışta bilinen 20 seans kullanıldı. Lot hesabı 10.000 TL’lik örnek emir içindir. Geçmiş hesap bakiyeleri veya emir büyüklükleri değişmedi.

| Olay · pay | Lig + referans | Önceki kapanış · eşleşme | Gereken / kapanış lotu | 18/20 sonucu |
| --- | ---: | ---: | ---: | --- |
| 25 Ara · BAHKM | 11 + 0 | 24 Ara · 18/20 | 48 / 1.905 | Geçer. Çıkışta alıcı teyitsiz |
| 28 Ara · USHOL | 8 + 0 | 25 Ara · 18/20 | 182 / 1.838 | Geçer. Çıkışta alıcı teyitsiz |
| 30 Ara · RTALB | 77 + 1 | 29 Ara · 14/20 | 2.096 / 100 | Elenir. Kapanış lotu yetersiz |

[Hesap ve bülten kontrolü](https://github.com/ardayamacz/tony-quant-max/actions/runs/52952792348) · [Olay kayıtları](research/sade-blocks-2026-12-30.json.gz)

### Filtre kapalı → açık

Aynı sıralamada en fazla beş pay seçildi. Yalnız 18/20 şartı değişti. İlk iki sayısal sütun tüm dönemdeki **kapasite engeli / seçim** sayılarını verir. Getiriler her iki sepetin de tam fiyatlandığı örtüşmeyen walk-forward test günlerine aittir. Komisyon sıfır, tek yön 10 bp. VBTS geçmişi eksik olduğundan tüm getiriler PROXY.

| Seans | Kapalı | Açık | Ortak gün | Net % kapalı → açık | Fark (puan) | Tamamen elenen gün | DSR kapalı → açık |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6/298 | 2/271 | 57 | −0,513 → −0,601 | −0,088 | 4 | 0,0026 → 0,0044 |
| 2 | 7/297 | 1/271 | 30 | −1,561 → −1,483 | +0,078 | 1 | 0,0197 → 0,0210 |
| 3 | 8/296 | 1/270 | 17 | −1,462 → −1,419 | +0,043 | 2 | — |

| Seans | Testte kapasite kapalı → açık | Elenen seçim | VBTS hariç engel görünmeyen | Bunlardan net artıda | En iyi / en kötü elenen PROXY |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 3/148 → 0/131 | 19 | 16 | 8 | CEOEM +%6,57 / IHGZT −%6,49 |
| 2 | 2/76 → 0/67 | 10 | 8 | 3 | BOSSA +%7,96 / IHGZT −%10,42 |
| 3 | 1/51 → 0/45 | 6 | 5 | 2 | BOSSA +%7,19 / SKYMD −%6,16 |

Eşleşmesiz ve boş sepetlere sıfır getiri atanmadı. Eşleştirilmiş fark için 5 gözlemlik dairesel bloklarla 4.000 yeniden örneklemede betimsel %95 aralıkları 1 seansta [−0,178, −0,011], 2 seansta [−0,216, +0,405] puan. 3 seansta 20 ortak gözlem yok. DSR her kolun tüm fiyatlanmış test sepetleriyle 114 + 3 = **117** ölçüm üzerinden yeniden hesaplandı. Yeni eşik aranmadı.

197 bültenin özeti, dört payın 277 barlık hesapları, 528 pay ve 42.099 satır ile SADE-1 getiri ve kısıt özetleri ilk çalışmayla uyuştu. Tekrar indirilen tam veri setinin SHA-256 değeri farklı. İki kol yalnız ikinci veri seti içinde karşılaştırıldı. İlk çalışmanın kayıtları ve DSR değerleri korundu.

[Kontrol çalışması](https://github.com/ardayamacz/tony-quant-max/actions/runs/52952606835) · [Eşleştirilmiş örneklem](research/sade-pair-2026-12-30.json.gz) · [Çevrimdışı hesap](../sade_liquidity.py)

## Tek başına ve çıkararak

Her hücre **Spearman Rank IC / üst %20 − alt %20 (baz puan)** gösterir. Günlük kesitlerin ortalaması alınır. Eşit puanlar dilim sınırındaki ağırlığı paylaşır. Getiri, sonraki açılıştan ilgili kapanışa ölçülür.

| Gösterge | Tek · 1 | Tek · 2 | Tek · 3 | Çıkar · 1 | Çıkar · 2 | Çıkar · 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMA 8/20 | 0,0092 / 5,72 | 0,0089 / 10,98 | 0,0073 / 13,74 | −0,0054 / −4,50 | −0,0035 / −4,87 | −0,0074 / −9,72 |
| RSI 14 < 70 | −0,0271 / −5,81 | −0,0271 / −8,88 | −0,0249 / −10,57 | 0,0013 / 1,16 | 0,0028 / 3,50 | −0,0025 / 1,55 |
| CMF 10 | 0,0319 / 15,39 | 0,0228 / 14,44 | 0,0203 / 15,83 | 0,0007 / 1,14 | 0,0030 / 2,49 | −0,0025 / −0,24 |
| Aroon 14 | 0,0095 / 3,76 | 0,0067 / 4,37 | 0,0036 / 5,87 | 0,0009 / −0,18 | 0,0031 / 1,44 | −0,0025 / −0,48 |
| Pivot | 0,0189 / 10,79 | 0,0100 / 9,50 | 0,0034 / 8,74 | 0,0009 / 0,18 | 0,0029 / 1,26 | −0,0022 / −0,42 |
| Momentum 5 | 0,0106 / 7,65 | 0,0083 / 9,99 | 0,0050 / 6,86 | 0,0044 / 2,22 | 0,0043 / 7,10 | 0,0023 / 6,82 |

Çıkar sütunları kalan modelin değerlerini verir. Örneğin Momentum 5 çıkarıldığında Rank IC üç vadede artar. Bu gözlem kilitli modeli değiştirmez.

## Sert ve sürekli puan

| Kural | 1 seans | 2 seans | 3 seans |
| --- | ---: | ---: | ---: |
| BIRLESIK-1* | 0,0011 / −0,03 | 0,0031 / 1,20 | −0,0024 / −0,99 |
| CMF · sert | 0,0012 / 0,85 | 0,0031 / 2,49 | −0,0022 / 1,43 |
| CMF · sürekli | 0,0010 / −0,34 | 0,0031 / 1,00 | −0,0024 / −1,06 |
| Aroon · sert | 0,0010 / −0,11 | 0,0027 / 0,85 | −0,0027 / −0,42 |
| Aroon · sürekli | 0,0010 / −0,20 | 0,0031 / 1,28 | −0,0024 / −0,66 |
| Pivot · sert | 0,0011 / −0,74 | 0,0033 / 0,61 | −0,0023 / −0,72 |
| Pivot · sürekli | 0,0009 / −0,61 | 0,0030 / 0,60 | −0,0023 / −1,17 |

Sert kural yalnız tam puan eşiğinde puan verir. Sürekli puan tanh eğrisini kullanır. Ölçekler CMF için 0,15, Aroon için 50, pivot mesafesi için %2. Orijinal CMF ve Aroon ara puan da verir. Aroon 0 ve Pivot 0 karşılaştırmaları çıkarma tablosundadır.

## Sade kurallar

| Kural | 1 seans | 2 seans | 3 seans |
| --- | ---: | ---: | ---: |
| SMA 8/21 kesişimi | −0,0031 / 1,30 | −0,0050 / 1,64 | −0,0074 / −0,22 |
| EMA 8/21 kesişimi | −0,0124 / −2,79 | −0,0111 / −3,24 | −0,0135 / −4,51 |
| SMA 5/20 − 1 | 0,0242 / 10,17 | 0,0209 / 13,05 | 0,0184 / 17,41 |
| SMA 10/30 − 1 | 0,0237 / 11,12 | 0,0245 / 18,90 | 0,0281 / 26,05 |
| SMA 8/20 − 1 | 0,0226 / 6,02 | 0,0196 / 9,46 | 0,0182 / 14,19 |
| RSI 14 düzeyi | 0,0175 / 11,53 | 0,0167 / 16,90 | 0,0165 / 24,87 |
| RSI 7 devam | 0,0008 / −0,78 | 0,0006 / −4,05 | 0,0002 / −4,51 |
| RSI 7 dönüş | 0,0014 / 1,30 | 0,0011 / 3,93 | 0,0040 / 5,29 |
| RSI 14 devam | 0,0079 / 5,20 | 0,0085 / 6,48 | 0,0098 / 15,36 |
| RSI 14 dönüş | −0,0140 / −10,32 | −0,0146 / −16,10 | −0,0127 / −19,83 |
| MACD çizgisi > 0 | 0,0175 / 7,95 | 0,0215 / 13,98 | 0,0221 / 21,18 |
| 5 seans < %30 | −0,0425 / −4,79 | −0,0265 / −3,22 | −0,0170 / −3,48 |
| Kapanış / Pivot − 1 | 0,0043 / 7,00 | −0,0002 / 9,92 | 0,0003 / 14,41 |
| Hacim oranı × 1 seans | −0,0167 / −2,10 | −0,0171 / −0,30 | −0,0186 / −11,58 |
| Hacim oranı × 2 seans | 0,0005 / 1,59 | −0,0070 / −5,02 | −0,0054 / −4,65 |
| Hacim oranı × 3 seans | 0,0007 / −3,30 | −0,0036 / −5,51 | −0,0091 / −11,76 |
| Hacim oranı × 4 seans | 0,0025 / −1,37 | −0,0046 / −8,13 | −0,0110 / −14,25 |
| Hacim oranı × 5 seans | 0,0018 / 1,38 | −0,0018 / −0,21 | −0,0059 / −4,13 |
| SADE-1 | 0,0044 / 1,13 | 0,0053 / 1,42 | 0,0029 / 0,82 |

SADE-1 yeni SMA 8/21 yukarı kesişimini, RSI 14 [20, 80] bandını, MACD(12,26,9) çizgisi > 0 ve beş seanslık getiri < %30 koşullarını arar. Aroon ve Pivot ağırlıkları sıfırdır. Son 20 seansın en az 18'inde 10.000 TL ile alınabilen tam lot sayısı hem açılış hem kapanışta karşılanmalıdır. Uygun paylar SMA fark oranına göre sıralanır. Boş sıralar tamamlanmaz.

Sonuçlar → model karşılaştırması. Diğer → Araştırma → SADE-1 ve tekil testler. Geçmiş sonuçlar için `feedback_store.read(Path("docs/research/sade-2026-12-30.json.gz"))` kullanılır. Kaynak değişiklikleri yeni hesapları etkileyebilir.

