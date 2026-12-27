"""Read-only Streamlit panel for paired research and frozen live observations."""
import streamlit as st

from radar_review_view import pp, fraction, names, lines
from ui_kit_xtony import number, pct, short_date

LABELS={"BASE":"Mevcut ilk üç","CONTEXT":"Piyasa yönü","ADAPT":"Aylık model",
        "TAIL":"Kayıp riskini azalt","SELECTIVE":"Seçici eşik","DISTINCT":"Tekil oy",
        "SECTOR":"Sektör çeşitliliği"}
PERIODS={"Tüm dönem":"all_20","2025":"2025_20","2026":"2026_20","Düşen piyasa":"DOWN_20",
         "Yükselen piyasa":"UP_20","Yatay piyasa":"FLAT_20","50 baz puan":"all_50",
         "100 baz puan":"all_100","Ek endeks verisi olmadan":"raw"}
SECTORS={"XUSIN":"Sanayi","XUHIZ":"Hizmet","XUMAL":"Mali","XUTEK":"Teknoloji"}


def checks(signal):
    if not signal:
        return
    data=signal["context"]
    late=signal["kind"]=="RETROSPECTIVE_PREVIEW"
    with st.expander(f"{short_date(signal['session'])} · İkinci kaynakla kapanış kontrolü"):
        st.write(f"{data['count']} adaydan {data['matched']} tanesi eşleşti. "
                 f"{data['mismatched']} uyuşmazlık, {data['missing']} eksik kaynak var.")
        st.caption("Fark sınırı %0,2. Kontrol yalnızca aday hisseleri kapsar. "
                   + ("Fiyatları ve sektörleri sonradan kontrol ettik. İlk raporun durumu korunuyor." if late else ""))
        if data["rows"]:
            lines([{"Hisse":r["symbol"].split(".")[0],"Radar (TL)":number(r["provider_close"]),
                    "Diğer kaynak (TL)":number(r["reference_close"]),
                    "Fark (%)":number(r["deviation_pct"],5),
                    "Sektör":SECTORS.get(data["sectors"].get(r["symbol"]),"—"),
                    "Kaynak":r["reference"]} for r in data["rows"]])


def recent_cases(history, archive):
    """A miss is limited to the frozen radar pool, never inferred from the whole exchange."""
    from radar_review import measured_baskets, record_for, points, LABELS as FACTORS
    result=[]
    for b,h,ret in list(measured_baskets(history,first_three=True))[-3:]:
        cutoff=max(0.,h["benchmark"])
        first=b["symbols"][:3]
        missed=[s for s in b["symbols"][3:] if s in ret and ret[s]>cutoff]
        low=min(first,key=ret.get)
        components=points(record_for(b,archive))
        def drivers(sym):
            row=components.get(sym,{})
            return " · ".join(FACTORS.get(k,k) for k in sorted(row,key=row.get,reverse=True)[:2]) or "—"
        result.append(dict(signal=b["session"],day=h["entry"],index=h["benchmark"],
            top=sum(ret[s] for s in first)/len(first),n=len(first),wins=sum(ret[s]>cutoff for s in first),
            missing=len(b["symbols"])-len(ret),weakest=low,weak_net=ret[low],drivers=drivers(low),
            missed=[(s,ret[s],drivers(s)) for s in missed]))
    return result


def show_cases(read):
    rows=recent_cases(read("history.json"),read("archive.json"))
    if not rows:
        return
    with st.expander("Son üç sonuç · İlk üç neleri kaçırdı?"):
        st.caption("Kapanışta ilk üç sırayı alanlara eşit ağırlık verildi. Tablodaki gün, ertesi seanstaki ölçüm günüdür.")
        lines([{"Gün":short_date(r["day"],False),"İlk üç":pct(r["top"]),"BIST 100":pct(r["index"]),
                "Başarı":f'{r["wins"]}/{r["n"]}',"İlk üç dışındaki başarılılar":names([s for s,_,_ in r["missed"]]) if r["missed"] else ("Eksik veri" if r["missing"] else "Yok")}
               for r in rows])
        for r in reversed(rows):
            st.write(f"**{short_date(r['day'],False)}** · En düşük getiri {names([r['weakest']])} ({pct(r['weak_net'])})")
            st.caption("Puanına en çok katkı yapanlar · "+r["drivers"])
            if r["missing"]:
                st.caption(f'İlk üç dışındaki {r["missing"]} hissenin sonucu henüz ölçülemedi.')
            for sym,net,why in r["missed"]:
                st.caption(f"İlk üç dışında · {names([sym])} ({pct(net)}) · {why}")
        st.caption("Yalnızca yayımlanmış adaylara bakılır. Katkılar sıralamayı açıklar. Fiyat hareketinin nedeni bu veriden çıkarılamaz.")


def show_forward(read,expected):
    latest=read("shadow_monitor.json")
    warning=read("shadow_error.json")
    now=latest or read("selection_preview.json")
    f=now.get("forward",{})
    if warning and warning.get("session","")>=now.get("session",""):
        st.warning("Seçim deneyi tamamlanamadı. Son sağlam kayıt korunuyor.")
    st.markdown("#### İleriye dönük takip")
    st.caption("Her karar kapanışta sabitlenir. Ertesi seansın açılış ve kapanış fiyatlarıyla karşılaştırılır.")
    if not latest:
        st.info("Yeni kuralların henüz sonuçlanmış bir ileri dönem seçimi yok. Aşağıdaki örnek geçmiş kayıtlarla hazırlandı.")
    elif latest.get("session")!=expected:
        st.warning("Bu ekran en son kapanışa ait değil. Güncel kayıt bekleniyor.")
    if f.get("incomplete"):
        st.warning("Bazı fiyatları eksik seanslar · " + ", ".join(map(short_date, f["incomplete"][-5:])))
    if latest:
        st.write(f"**{f.get('observed',0)}** ilk üç sonucu · **{len(f.get('pending',[]))}** bekleyen seans")
        if f.get("observed"):
            lines([{"Kural":LABELS[k],"Ortak gün":r["n"],"Farklı sepet":r["changed"],
                    "Aktif":r["active"],"Başarı":r["hits"],"Mevcut":r["base_hits"],
                    "Düşüşte pozitif":f"{r['down_positive']}/{r['down_active']}" if r["down_active"] else "—",
                    "≥ %3 kayıp":fraction(r["loss_rate"]),"Mevcut kayıp":fraction(r["base_loss"]),
                    "Net fark":pp(r["net_diff"])} for k,r in f["rules"].items() if r["n"]])
            st.caption("Her karşılaştırmada iki sepetin de tüm fiyatları gerekir. İlk inceleme için en az 60 ortak aktif seans, 20 aktif düşüş seansı ve 20 farklı aktif seçim gerekiyor. Otomatik geçiş yok.")
    s=now.get("signal")
    if not s:
        st.caption("Yeni bir sepet kaydedilmedi.")
        return
    v=s["votes"]
    heading="Kayıt örneği" if s["kind"]=="RETROSPECTIVE_PREVIEW" else "Dondurulmuş deney"
    with st.expander(f"{short_date(s['session'])} · {heading}"):
        st.caption("Bu sepetler araştırma içindir. Canlı radar sıralamasını değiştirmez.")
        lines([{"Yöntem":LABELS[k],"İlk üç":names(x)} for k,x in s["picks"].items()])
        if "SECTOR" not in s["picks"]:
            st.caption("Aynı güne ait tüm sektör kodları doğrulanmadan sektör deneyi çalışmaz.")
        st.write(f"**{v['accounts']}** hesaptan **{v['active']}** seçim yaptı. "
                 f"Aynı hisseleri içeren listeler birleştirildiğinde **{v['distinct']}** sepet kaldı.")
        lines([{"Hisse":t.split(".")[0],"Ham oy":a["raw"],"Tekil oy":a["distinct"],
                "Sektör":SECTORS.get(s["context"]["sectors"].get(t),"—")} for t,a in v["by_symbol"].items()])
        st.caption("Farklı sepetler de aynı göstergeleri kullanabilir. Oy sayısı başarı olasılığı değildir.")
    checks(s)


def show(read,expected):
    st.subheader("Seçim deneyleri")
    st.caption("Başarı için sepetin maliyet sonrası getirisi hem sıfırı hem de BIST 100’ü aşmalı.")
    show_cases(read)
    show_forward(read,expected)
    data=read("selection_study.json")
    if not data:
        st.info("Geçmiş karşılaştırması bekleniyor.")
        return
    st.markdown("#### Geçmişte ne değişti?")
    st.caption("Ocak 2025 – "+short_date(data["through"])+" · Tekrar kullanılan geçmiş veri · Bir seanslık eşit ağırlıklı sepet")
    option=st.selectbox("Karşılaştırma",list(PERIODS),key="sx_period")
    key=PERIODS[option]
    sample=data["without_references"] if key=="raw" else data["periods"][key]
    r=sample["rules"]
    if sample.get("skipped"):
        missing=sum(m["days"] for m in sample["skipped"].values())
        st.caption(f"Eğitim verisi eski kaldığı için {missing} ek seçim günü karşılaştırmaya girmedi.")
    st.caption("Piyasa yönü seçim gününün kapanışına göre belirlenir. Varsayılan toplam maliyet 20 baz puan. "
               "Her yöntem yalnızca aynı günlerdeki mevcut ilk üçle eşleştirilir.")
    lines([{"Yöntem":LABELS[k],"Ortak gün":v["paired"],"Aktif gün":v["active_paired"],
            "Başarı":fraction(v["basket_joint"]),"Aynı gün ilk üç":fraction(v["base_joint"]),
            "Net fark":pp(v["net_diff"]),"Eksik":v["missing"]} for k,v in r.items()])
    st.caption("Başarı aktif günlerde ölçülür. Net fark tüm ortak günlerdeki ortalama getiri farkıdır. "
               "Seçim yapılmazsa getiri sıfır sayılır. Eksik bir fiyat varsa o sepet ölçüme girmez.")
    focus=st.selectbox("Yöntemi incele",list(LABELS)[1:5],format_func=LABELS.get,key="sx_rule")
    v=r[focus]
    if v["net_ci"]:
        left,right=v["net_ci"]
        st.write(f"Net farkın %95 güven aralığı **{pp(left)} ile {pp(right)}** arasında.")
        if left<=0<=right:
            st.caption("Bu ölçüm, ortalama net getiride bir üstünlük göstermeye yetmiyor.")
    st.caption(f"Ertesi gün endeksin düştüğü {v['down']} aktif seansta pozitif kapanış oranı "
               f"{fraction(v['down_positive'])}. Aynı günlerde mevcut yöntem {fraction(v['down_base'])}.")
    if v["loss_rate"] is not None:
        st.caption(f"Ortak aktif günlerde en az %3 kaybeden hisselerin günlük ortalama payı "
                   f"{fraction(v['loss_rate'])}. Mevcut ilk üçte {fraction(v['base_loss'])}.")
    if key in ("all_20","raw"):
        p=(sample if key=="raw" else data)["joint_tests"][focus]["holm_p"]
        st.caption(f"Dört karşılaştırma sonrası başarı farkının Holm p değeri {number(p,4)}. "
                   "Bu testte seçim yapılmayan gün başarı sayılmaz. Sonuç tek başına geçiş gerekçesi olamaz.")
    if key=="all_20":
        with st.expander("Kayıplar ve kaçırılan fırsatlar"):
            lo,hi=v["worst_best_joint_diff"]
            st.caption(f"Eksik sonuçlar tümüyle lehte veya aleyhte olsaydı başarı farkı {pp(lo)} ile "
                       f"{pp(hi)} arasında kalırdı. Bunlar eksik veri sınırlarıdır.")
            lines([{"Yöntem":LABELS[k],"Ölçülen hisse":d["measured"],"Başarı":d["hits"],
                    "En az %3 kayıp":d["large_loss"],"Başarılı ama seçilmemiş":d["missed"]}
                   for k,d in data["errors"].items()])
            st.caption("İlk 15 aday içindeki hisse ve seans çiftleri sayılır. Fiyatı eksik olanlar dışarıda kalır.")
    diag=sample["diagnostic"]
    if diag:
        with st.expander("Olasılık tahminlerini denetle"):
            st.write(f"{diag['scored']} tahmin · {diag['missing']} eksik sonuç")
            st.caption("Brier beceri puanı, önceki dönem başarı sıklığına göre iyileşmeyi ölçer. Sıfırın altı kötüleşmedir.")
            st.write(f"Ortak başarı **{number(diag['joint']['bss'],4)}** · En az %3 kayıp **{number(diag['crash']['bss'],4)}**")
            lines([{"Dilim":fraction(q["low"])+" – "+fraction(q["high"]),"Gözlem":q["count"],
                    "Tahmin":fraction(q["forecast"]),"Gözlenen":fraction(q["observed"]),
                    "Net":pct(q["mean_net"])} for q in diag["bins"] if q["count"]])
    with st.expander("Yöntemler ve sınırlar"):
        st.write("Aylık model son 180 uygun seçim gününden öğrenir. Kayıp riski yöntemi, başarı tahmininden "
                 "en az %3 kayıp olasılığının yarısını düşer. Seçici eşik, başarı tahmini %50’ye ulaşmazsa "
                 "veya kayıp riski eğitim ortalamasını aşarsa hisseyi dışarıda bırakır.")
        st.write("Piyasa yönü yöntemi %0,25 ve üzeri yükselişte momentuma, %0,25 ve üzeri düşüşte savunmaya ağırlık verir. "
                 "Aradaki günlerde dengeli puan kullanır.")
        st.caption("Bugünkü hisse listesi ve düzeltilmiş fiyat geçmişi kullanıldı. Ek endeks verisi üç eksik günün "
                   "açılış ve kapanışını kapsar. 5 günlük bloklarla 4.000 tekrar yapıldı. "
                   "Bunlar günlük gösterge sonuçlarıdır. Emir gerçekleşmesi ve toplam portföy kazancı ölçülmedi.")
