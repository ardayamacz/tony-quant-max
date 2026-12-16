"""Streamlit strategy league; no real trade instructions."""
import pandas as pd
import streamlit as st

def pct(v):return f"{v*100:+.2f}%" if isinstance(v,(float,int)) else "—"
def tr(v):return f"{v:,.2f} TL" if isinstance(v,(float,int)) else "—"
def view(d):
    st.subheader("XTONY · Strateji ligi")
    st.caption("Bağımsız sanal hesaplar, aynı risk ve işlem maliyeti kuralları. Tüm sonuçlar ileriye dönük varsayımsal günlük işlemlerdir; yatırım tavsiyesi veya gerçek gerçekleşme değildir.")
    if not d or not d.get("accounts"):st.info("İlk lig kaydı henüz üretilmedi.");return
    accounts=d["accounts"];rows=d["scoreboard"]
    from walk_forward_xtony import filter_surviving_portfolios
    with st.expander("Deneysel portföy dayanıklılık filtresi"):
        shortlist=filter_surviving_portfolios([dict(strategy=r['strategy'], sessions=r['days'], net_return=r['total_net'], max_drawdown=r['max_drawdown']) for r in rows if r.get('evidence')=='PRELIMINARY_ONLY'])
        if shortlist:
            st.dataframe(pd.DataFrame(shortlist),hide_index=True,width='stretch')
        else:
            st.info('Yeterli pozitif ileri gözlem yok.')
        st.caption('Bu kısa liste bağımsız OOS doğrulaması veya otomatik strateji seçimi değildir.')
    ready=[r for r in rows if r["evidence"]=="PRELIMINARY_ONLY"]
    a,b,c=st.columns(3)
    a.metric("Bağımsız hesap",len(accounts))
    b.metric("Her hesap başlangıcı","100.000 TL")
    c.metric("Ön incelemeye yeterli",len(ready))
    st.caption(f"Son kayıt: {d.get('as_of')} · Sürüm: {d.get('version')} · Dondurulan seçim günü: {len(d.get('cohorts',[]))}")
    if not ready:st.info("Henüz yeterli ileri gözlem yok; kazanan strateji ilan edilmiyor.")
    cat=st.selectbox("Strateji grubu",["Tümü","Orijinal 10","Tek gösterge","Kombinasyon","Piyasa rejimi"])
    market=st.selectbox("Karşılaştırma rejimi",["Tümü","Negatif BIST (tüm)","DOWN ≤ -%0,25","FLAT ±%0,25","UP ≥ +%0,25"])
    def accept(k):
        return cat=="Tümü" or cat=="Tek gösterge" and k.startswith("IND:") or cat=="Kombinasyon" and k.startswith("PAIR_") or cat=="Piyasa rejimi" and k.startswith("REGIME_") or cat=="Orijinal 10" and not k.startswith(("IND:","PAIR_","REGIME_"))
    subset=[r for r in rows if accept(r["strategy"])]
    labels={"DOWN ≤ -%0,25":"DOWN","FLAT ±%0,25":"FLAT","UP ≥ +%0,25":"UP"}
    result=[]
    for r in subset:
        q=r["down"] if market=="Negatif BIST (tüm)" else r["regimes"][labels[market]] if market in labels else {}
        result.append({"Strateji":r["strategy"],"Durum":r["status"],"Kanıt":r["evidence"],"Sermaye":r["equity"],"Toplam %":100*r["total_net"],"Maks. düşüş %":100*r["max_drawdown"],"Seans":q.get("days",r["days"]),"İşlemli seans":q.get("trading_days",r["active_days"]),"Rejim ort. net":pct(q.get("mean_net")),"Rejim pozitif oranı":pct(q.get("positive_rate")),"Ortak düşüş seansı":r["common_down_days"],"BASE farkı (düşüş)":pct(r["common_down_difference"])})
    st.dataframe(pd.DataFrame(result),hide_index=True,width="stretch",column_config={"Sermaye":st.column_config.NumberColumn(format="%.2f TL"),"Toplam %":st.column_config.NumberColumn(format="%.3f"),"Maks. düşüş %":st.column_config.NumberColumn(format="%.3f")})
    st.caption("Nakit seansları sıfır getiri; eksik veri bloklanan hesaba sıfır yazılmaz. Toplam sermaye tüm dönem içindir; rejim sütunları seçilen koşulu gösterir.")
    if not subset:return
    k=st.selectbox("Strateji hesabı",[r["strategy"] for r in subset])
    account=accounts[k];base=accounts["BASE"]
    st.caption(d.get("definitions",{}).get(k,""))
    a,b,c=st.columns(3);a.metric("Sanal özsermaye",tr(account["equity"]));b.metric("Net getiri",pct(account["equity"]/account["initial_cash"]-1));c.metric("Kapanan işlem",len(account["orders"]))
    if account.get("blocked"):st.warning("Eksik veri nedeniyle durdu: "+str(account["blocked"]))
    if account.get("review",{}).get("paused_after"):st.warning("Yeni sanal tahsis durduruldu: "+account["review"]["paused_after"])
    def curve(a,name):
        return pd.Series({r["day"]:r["equity"] for r in a["sessions"]},dtype=float,name=name)
    chart=pd.concat([curve(account,k),curve(base,"BASE referans")],axis=1)
    if not chart.empty:st.line_chart(chart)
    else:st.info("İlk işlem seansı henüz tamamlanmadı.")
    cs=d.get("cohorts",[])
    if cs:
        day=st.selectbox("Dondurulmuş sinyal tarihi",[c["session"] for c in cs[::-1]])
        cohort=next(c for c in cs if c["session"]==day)
        syms=cohort["strategies"].get(k,[])
        st.write("Seçim: "+(", ".join(syms) if syms else "Aday yok"))
        if k.startswith("CANDLE"):st.caption("Bir sonraki kapanış teyidinden sonraki açılış beklenir.")
        if k.startswith("REGIME_"):st.caption("Sinyal seansı rejimi: "+cohort.get("setup_regime","UNKNOWN"))
    with st.expander("İşlemler ve risk denetimi"):
        if account["orders"]:st.dataframe(pd.DataFrame(account["orders"]),hide_index=True,width="stretch")
        if account["sessions"]:st.dataframe(pd.DataFrame(account["sessions"]),hide_index=True,width="stretch")
        st.json(account["review"]);st.json(account["rules"])
    st.subheader("Hisse × strateji performansı")
    stats=d.get("stock_stats",[])
    if stats:
        sym=st.selectbox("Hisse",[x for x in sorted({r["symbol"] for r in stats})])
        sr=[r for r in stats if r["symbol"]==sym]
        st.dataframe(pd.DataFrame([{"Strateji":r["strategy"],"İşlem":r["trades"],"Düşüş işlemi":r["down_trades"],"Ort. net":pct(r["mean_net"]),"Pozitif":pct(r["hit_rate"]),"Düşüş ort.":pct(r["down_mean"]),"Düşüşte pozitif":pct(r["down_hit"]),"Kanıt":r["evidence"]} for r in sr]),hide_index=True,width="stretch")
        st.caption("Aynı hisse ve gün farklı stratejilerde tekrar edebilir; bağımsız örnek sayılmaz.")
    else:st.info("Henüz hisse bazında gerçekleşmiş sanal işlem yok.")
    with st.expander("Lig yöntemi ve eleme kriterleri"):st.write(d.get("policy",""))
