"""Selection journal for the terminal. Render archived evidence without regenerating signals."""
import streamlit as st
from table_view import dataframe
from radar_review import (GATES, LABELS, VARIANTS, paired_monitor, alternatives, outcome, paper, points,
                          recent, record_for, target)
from ui_kit_xtony import number, pct, short_date


def names(values):
    return " · ".join(x.removesuffix(".IS") for x in values) or "Seçim yok"


def pp(v):
    return "—" if v is None else ("+" if v > 0 else "") + number(v*100) + " yp"


def fraction(v):
    return "—" if v is None else "%" + number(v*100,1)


def lines(rows):
    dataframe(rows, hide_index=True, width="stretch", height=min(380, 39+35*len(rows)))


def risk_notes(item):
    alerts = []
    if item.get("volume_ratio") is not None and item["volume_ratio"] < 1:
        alerts.append("Hacim ortalama altında")
    if item.get("down_excess") is not None and item["down_excess"] < .002:
        alerts.append("Düşüş avantajı < 0,20 yp")
    if item.get("down_hit_rate") is not None and item["down_hit_rate"] < .46:
        alerts.append("Dayanıklılık eşiğine yakın")
    matrix = item.get("diagnostics",{}).get("matrix",{})
    if matrix.get("available")==4 and matrix.get("positive",4)<2:
        alerts.append("Zayıf teknik uyum")
    return " · ".join(alerts) or "—"


def switch():
    st.session_state["xt_navigation"] = "Hisse Radar"
    st.session_state["v982_radar"] = "Seçim günlüğü"


def render(history, archive, read):
    league=read("league.json")
    rows=recent(history,league,7)
    st.subheader("Seçim günlüğü")
    if not rows:
        st.info("Henüz kaydedilmiş bir kapanış sepeti yok.")
        return
    st.caption("Kapanışta seçilen hisseler ertesi seansın açılışından kapanışına ölçülür. "
               "Net hesapta alış ve satışta 10’ar baz puan düşülür. Endeks aynı saatler arasındaki brüt değişimdir.")
    lines([{"Seçim":short_date(r["signal"],False),"Ölçüm":short_date(r["execution"],False),
            "Sepet":pct(r["net"]) if r["net"] is not None else
                    ("Bekliyor" if r["status"]=="PENDING" else "Eksik veri"),
            "BIST 100":pct(r["benchmark"]), "Sanal hesap":pct(r["paper"]),
            "Pozitif":f"{r['positive']}/{r['members']}" if r["positive"] is not None else "—",
            "Pozitif ve endeks üstü":f"{r['joint']}/{r['members']}" if r["joint"] is not None else "—"}
           for r in rows])
    baskets = {}
    for basket in sorted(history["baskets"], key=lambda x:x["generated_utc"]):
        baskets.setdefault(basket["session"],basket)
    dates=sorted(baskets,reverse=True)
    default=next((r["signal"] for r in rows if r["net"] is not None),dates[0])
    day=st.selectbox("Seçim kapanışı",dates,index=dates.index(default),format_func=short_date,key="review_session")
    b=baskets[day]
    frozen=record_for(b,archive)
    scored=points(frozen)
    h,net=outcome(b)
    acct,orders=paper(b,league)
    items=frozen["candidates"]
    if net:
        best=max(net,key=net.get)
        worst=min(net,key=net.get)
        st.markdown(f"**{short_date(target(b))}**  ·  Eşit ağırlıklı sepet **{pct(h['net_proxy'])}** "
                    f" · BIST farkı **{pp(h['net_proxy']-h['benchmark'])}**")
        if len(net)>1:
            st.caption(f"En yüksek net getiri {names([best])} {pct(net[best])} · "
                       f"En düşük {names([worst])} {pct(net[worst])}")
    elif h["status"]=="PENDING":
        st.info(f"Bu listenin ilk ölçümü {short_date(target(b))} kapanışından sonra yapılabilir.")
    else:
        st.warning("Tarih veya fiyat verisi eksik. Seçimin sonucu hesaplanmadı.")
    st.markdown("**Hangi hisseler öne çıktı?**")
    longer={n:outcome(b,n)[1] for n in (2,3,5,10,15,20)}
    lines([{"Hisse":names([s]),"Puan":number(x.get("score")),"1g net":pct(net.get(s)),
            "BIST farkı":pp(net[s]-h["benchmark"]) if s in net else "—",
            "Katkı":pp(net[s]/len(net)) if s in net else "—",
            **{f"{n}g net":pct(rr.get(s)) for n,rr in longer.items() if rr},
            "İzlenecek nokta":risk_notes(x)} for x in items for s in [x["symbol"]]])
    st.caption("Katkı, hissenin eşit ağırlıklı sepet getirisine eklediği yüzde puandır. "
               "Birden fazla seansın sonucu aynı girişten hesaplanır. Uyarılar puanı değiştirmez.")
    if acct:
        st.markdown(f"**Ana sanal hesap**  ·  {pct(acct['net_return'])}  ·  "
                    f"Sermaye kullanımı {fraction(acct['exposure'])}  ·  "
                    f"{number(acct['equity']-acct['starting_cash'])} TL")
        st.caption("Sanal hesap en fazla üç hisse seçer. Lot, risk sınırı, nakit ve stop kuralı sepetle fark yaratabilir.")
        if orders:
            with st.expander("Sanal işlemlerin dökümü"):
                lines([{"Hisse":names([s]),"Lot":o["quantity"],"Giriş TL":number(o["entry"]),
                        "Çıkış TL":number(o["exit"]),"Net TL":number(o["pnl"]),
                        "Çıkış":"Stop" if o["exit_reason"]=="STOP_PROXY" else "Kapanış"}
                       for s,o in orders.items()])
    with st.expander("Neden seçildiler?"):
        st.caption("Hisse pozitif olmalı, endeksi hem o gün hem son 20 seansta geçmeli. "
                   "Önceki 20 seansın medyan cirosu en az 10 milyon TL olmalı. Önceki 60 seansta en az 10 düşüş aranır. "
                   "Bu düşüşlerin en az %45’inde hisse yükselmeli, ortalama endeks farkı pozitif olmalı.")
        lines([{"Hisse":names([x["symbol"]]),"Günlük":pct(x.get("daily_return")),
                "BIST farkı":pp(x.get("daily_excess")),"20g fark":pp(x.get("relative_20")),
                "Düşüşte pozitif":fraction(x.get("down_hit_rate")),
                "Düşüşte fark":pp(x.get("down_excess")),
                "Hacim":number(x["volume_ratio"])+"×" if x.get("volume_ratio") is not None else "—",
                "Ciro (mn TL)":number(x["median_turnover_try"]/1e6,1) if x.get("median_turnover_try") else "—"}
               for x in items])
    with st.expander("Puanın bileşenleri ve teknik göstergeler"):
        st.caption("Günlük fark %25, 20 günlük fark %25, düşüşte pozitif oranı %25, "
                   "düşüşte ortalama fark %15 ve göreli hacim %10. "
                   "Puan yalnızca aynı gün koşulları geçen hisseler arasındaki sırayı gösterir.")
        if scored:
            lines([{"Hisse":names([s]), **{LABELS[k]:number(v) for k,v in row.items()}}
                   for s,row in scored.items()])
        else:
            st.caption("Puan dağılımını doğrulamak için tam sıralama bulunamadı.")
        st.write("Trend için SMA50, EMA20/50 ve Supertrend, momentum için RSI14, MACD ve ROC10 izlenir. "
                 "Para akışında CMF20, OBV ve MFI14, fiyat yapısında 20 günlük orta bant ve Ichimoku kullanılır. "
                 "Bu kontroller ayrıca gösterilir. Ana puana eklenmez.")
        votes=[]
        for x in items:
            families=x.get("diagnostics",{}).get("matrix",{}).get("families",[])
            if families:
                votes.append({"Hisse":names([x["symbol"]]),**{f["family"]:{1:"Olumlu",-1:"Olumsuz",0:"Nötr"}.get(f["vote"],"—") for f in families}})
        if votes:
            lines(votes)
    with st.expander("Diğer kurallar hangi hisseleri seçti?"):
        show_alternatives(b, read)
    with st.expander("Ana sıra ve savunmacı sıra · gerçekleşen günler"):
        pairs,missed = paired_monitor(history,read)
        if pairs:
            dn=[r for r in pairs if r["market"] < 0]
            st.write(f"{len(pairs)} ortak gün · {sum(not r['same_names'] for r in pairs)} farklı sepet · "
                     f"{len(dn)} düşüş günü · {missed} eşleştirilemeyen sonuç")
            lines([{"Gün":short_date(r["day"]),"Ana ilk üç":pct(r["base"]),
                    "Savunmacı":pct(r["defensive"]),"Fark":pp(r["defensive"]-r["base"]),
                    "BIST":pct(r["market"]),"Aynı hisseler":"Evet" if r["same_names"] else "Hayır"}
                   for r in reversed(pairs)])
            for k,name in [("base","Ana ilk üç"),("defensive","Savunmacı")]:
                good = sum(r[k]>max(r["market"],0) for r in pairs)
                rising = sum(r[k]>0 for r in dn)
                st.caption(f"{name} · Hem pozitif hem endeks üstü {good}/{len(pairs)}" +
                           (f" · Düşüşte pozitif {rising}/{len(dn)}" if dn else ""))
            st.caption("İki sırada da en fazla üç hisseye eşit ağırlık verilir. Savunmacı puanın %40’ı dayanıklılık, "
                       "%25’i risk, %15’i göreli güç, %10’u trend, %5’i likidite ve %5’i hacimdir. "
                       "Endeks yönü yalnızca kapanıştan sonra ölçülür. Seçimler otomatik değişmez.")
        else:
            st.caption("Henüz karşılaştırılabilir sonuç yok.")
    evidence=read("radar_evidence.json")
    audit=frozen.get("selection_audit") or evidence.get("replay",{}).get(day,{})
    if audit and audit.get("symbols",b["symbols"])==b["symbols"]:
        show_gates(audit)
    if evidence:
        st.caption("Geçmiş kural karşılaştırmaları Araştırma bölümünde.")


def show_alternatives(b, read):
    day=b["session"]
    st.markdown("**Aynı gün başka hangi hisseler öne çıktı?**")
    events=[e for e in read("intraday_events.json").get("events",[]) if e.get("session")==day]
    seen={e["symbol"] for e in events}
    if events:
        st.write("Seans içinde görünüp kapanışa kalmayanlar · "+names(sorted(seen-set(b["symbols"]))))
        with st.expander("Gecikmeli seans içi uyarılar"):
            st.caption("Saat, seçime temel olan 15 dakikalık barın bitişidir. Getiri önceki kapanıştan itibaren ölçülür.")
            lines([{"Hisse":names([e["symbol"]]),"Bar sonu":e["bar_end"][11:16],"O ana kadar":pct(e.get("daily_return")),
                    "Kapanış listesi":"Evet" if e["symbol"] in b["symbols"] else "Hayır"} for e in events])
    views=alternatives(b,read("score_research/score-"+day+".json"),read("lab.json"))
    if views:
        st.caption("Her kuralın o akşam kaydedilmiş ilk üç adayı. Karşılaştırma için seçilenlere eşit ağırlık verildi. "
                   "Tekrarlanan hisseler bağımsız kanıt sayılmaz.")
        lines([{"Kural":k,"İlk üç":names(s),"1g net":pct(v)} for k,s,v in views])
    else:
        st.caption("Aynı güne ait doğrulanabilir alternatif sıralama bulunamadı.")


def show_gates(audit):
    with st.expander("Kimler hangi koşula takıldı?"):
        if audit.get("origin")=="RETROSPECTIVE_REPLAY":
            st.caption("Sonradan hesaplanan tarama, kayıtlı seçim ve puanlarla eşleşti. Eleme nedenleri geçmiş fiyatlardan yeniden oluşturuldu.")
        st.caption("Her hisse ilk takıldığı koşulda bir kez sayılır.")
        lines([{"İlk engel":GATES.get(k,k),"Hisse":v} for k,v in
               sorted(audit["rejected"].items(), key=lambda p:-p[1])])
        if audit.get("single_gate"):
            st.markdown("**Yalnızca bir fiyat veya dayanıklılık koşuluna takılanlar**")
            lines([{"Hisse":names([x["symbol"]]),"Koşul":GATES.get(x["gate"],x["gate"]),
                    "Günlük":pct(x.get("daily_return")),"BIST farkı":pp(x.get("daily_excess")),
                    "20g fark":pp(x.get("relative_20")),"Düşüşte pozitif":fraction(x.get("down_hit_rate")),
                    "Düşüşte fark":pp(x.get("down_excess"))} for x in audit["single_gate"]])
        if audit.get("below_cap"):
            st.caption("Koşulları geçtiği halde ilk 15’e giremeyenler · "+names([x["symbol"] for x in audit["below_cap"]]))


def show_study(e):
    with st.expander("Kural, dönem ve kaynak karşılaştırması"):
        st.caption(f"Sabit {e['universe']} hisselik evren, {short_date(e['through'])} kapanışına kadar. Araştırmada aynı dönem daha önce kullanıldı. "
                   "Düşüş, endeksin işlem gününde açılıştan kapanışa gerilemesidir. Bu bilgi seçimde kullanılmaz.")
        variant=st.radio("Veri kapsamı", ["Eksik endeks günleri ayrı kaynaktan", "Yalnızca ana kaynak"],
                         horizontal=True, key="review_source")
        data=e["sensitivity"] if variant.startswith("Eksik") else e
        period=st.selectbox("Araştırma dönemi",["2025-26","2026","2025","2024"],key="review_period")
        result=data["periods"][period]
        st.caption(f"{result['setups']} seçim günü. Sonucu eksik sepetler karşılaştırmaya girmez. "
                   "Farklar aynı günlerdeki ana ilk üçle hesaplanır. Her sütunun gözlem sayısı değişebilir.")
        if result.get("ranks"):
            display_rank_check(result["ranks"])
        st.markdown("**13 seçim kuralı**")
        labels=dict(VARIANTS, ALL="Tüm liste",BASE3="Ana ilk üç",BASE1="Ana ilk sıra",VOLUME="Hacim ≥ 1×",
                    RSI14="RSI 50–70",TREND="Trend",CMF20="CMF ve hacim",LOW_BETA="Düşük beta")
        lines([{"Kural":labels.get(k,k),"Ölçülen":x["evaluated"],"Eksik":x["missing"],
                "Ort. net":pct(x["mean_net"]),"Ortak gün":x["paired"],"Net fark":pp(x["diff_vs_base3"]),
                "Ortak düşüş":x["common_down"],"Düşüşte pozitif oran farkı":pp(x["down_diff"]),
                "Pozitif ve endeks üstü sepet":fraction(x["joint_basket"])}
               for k,x in result["rules"].items()])
        st.caption("Üç adet 25 Aralık endeks boşluğu için Anadolu Ajansı açılış ve kapanışları yalnızca ikinci hesapta kullanıldı. "
                   "Geçmişteki endeks üyeliği, gerçekleşebilir fiyatlar ve çoklu deneme etkisi belirsiz. "
                   "Sonuçlar tanımlayıcıdır. Canlı sıralama değişmedi.")

def display_rank_check(r):
    st.markdown("**İlk sıradaki hisse daha mı başarılı?**")
    st.caption(f"{r['measured']} tam seans · {r['fewer_than_three']} günde üç aday yok · "
               f"{r['missing']} günde sonuç eksik. Eksik hissenin yerine yedek alınmadı.")
    lines([{"Sıra":x["rank"],"Pozitif ve endeks üstü":fraction(x["joint"]),
            "Düşüşte pozitif":fraction(x["positive_down"]), "Ort. net":pct(x["mean_net"])}
           for x in r["slots"]])
    if r.get("ci95"):
        lo, hi = r["ci95"]
        txt = " Fark sıfırla da uyumlu." if lo <= 0 <= hi else ""
        st.caption(f"İlk sıranın başarı oranı ile ikinci ve üçüncü sıraların ortalaması arasındaki fark "
                   f"{pp(r['first_vs_next'])}. %95 aralık {pp(lo)} ile {pp(hi)} arasında.{txt} "
                   "Beş günlük bloklarla 4.000 tekrar. Sonuçlar araştırma amaçlıdır.")
