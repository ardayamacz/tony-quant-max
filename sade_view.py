"""SHADOW comparison and fixed historical study, independent of account totals."""
from pathlib import Path

from feedback_store import digest, read
from sade_shadow import (checked, compare, controls, location, references,
                         settle)
from ui_kit_xtony import number, pct, short_date

AUDIT = Path(__file__).resolve().parent/"docs/research/sade-2026-12-30.json.gz"
STATUSES = dict(NOT_STARTED="Başlamadı", NO_SIGNAL="Seçim yok", PENDING="Bekliyor",
                PARTIAL="Fiyat eksik", RESTRICTED="Kısıt / eksik teyit", PROXY="Fiyat teyitli")


def snapshot(root, day, h):
    if not location(root,day).exists():
        return compare(controls(*references(root,day)),None), None
    book = checked(root,day)
    file = location(root,day,h)
    result = read(file) if file.exists() else None
    if result and result != settle(root, book, h, result["recorded"]):
        raise ValueError("SADE outcome inconsistent")
    return compare(book["picks"],result),book


def summary(root, through):
    import streamlit as st

    st.subheader("BASE-3 · BIRLESIK-1 · SADE-1")
    calendar = sorted((p.name[6:16] for p in (root/"technical_v1").glob("picks-*.json.gz")
                       if "2026-12-30" <= p.name[6:16] <= through),reverse=True)
    if not calendar:
        st.caption("İlk mühürlü teknik karar bekleniyor.")
        return
    a,b = st.columns(2)
    day = a.selectbox("Karar kapanışı",calendar,format_func=short_date,key="sade_day")
    h = b.selectbox("Vade (seans)",[1,2,3],key="sade_h")
    try:
        data,book = snapshot(root,day,h)
    except (ValueError,KeyError,OSError,EOFError,TypeError):
        st.warning("Karşılaştırma doğrulanamadı. Kayıtlar korunuyor.")
        return
    table=[]
    for row in data:
        prices, checks = row["proxy"] or {}, row["checked"] or {}
        count = len(row["symbols"] or [])
        table.append({"Model":row["model"],"Durum":STATUSES[row["status"]],
                      "Hisseler":", ".join(s.removesuffix(".IS") for s in row["symbols"] or []) or "—",
                      "Fiyat":f'{row["count"]}/{count}' if count else "—",
                      "Ham":pct(prices.get("raw")), "Net 5 bp":pct(prices.get("net5")),
                      "Net 10 bp":pct(prices.get("net10")), "Net 15 bp":pct(prices.get("net15")),
                      "Kısıtları geçen":f'{row["eligible"]}/{count}' if prices else "—",
                      "Teyitli net 10 bp":pct(checks.get("net10")),
                      "Kısıtlar":", ".join(f"{k} × {v}" for k,v in row["restrictions"].items()) or "—"})
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Ertesi açılıştan seçilen kapanışa eşit ağırlıklı PROXY. Komisyon sıfır. "
               "Kayma tek yönlü. Kısıtlı sepet yalnız fiyat sütunlarında yer alır. "
               "Emir, hesap getirisi veya terfi üretilmez.")
    if not book:
        st.caption("Bu tarihte ortak SHADOW kaydı yok. Geçmiş listeler geriye dönük doldurulmaz.")
    else:
        st.caption(f'{short_date(book["targets"][0])} → {short_date(book["targets"][h-1])} · '
                   f'{book["eligible"]} uygun · {book["coverage"].get("LIQUIDITY_18_20",0)} pay 18/20 altında.')
        from sade_liquidity_view import show_exclusions
        show_exclusions(book)
        with st.expander("Sinyal ve eşleşme kontrolü"):
            st.write("SMA 8/21 yeni yukarı kesişim, RSI 14 [20, 80], MACD çizgisi pozitif, "
                     "5 seanslık artış %30 altında. 20 seansta en az 18 kez 10.000 TL’lik "
                     "açılış lotunun tamamı açılış ve kapanışta karşılanmalı. En çok beş pay.")
            st.dataframe([{"Hisse":r["symbol"].removesuffix(".IS"),"Eşleşme":r["matches"],
                           "SMA farkı":pct(r["gap"]), "Eleme":", ".join(r["failed"]) or "—"}
                          for r in book["rows"]],hide_index=True,width="stretch")


def audit():
    import streamlit as st
    data = read(AUDIT)
    if data["source_hash"] != digest(data["source"]) or data["label"]!="HISTORICAL_PROXY":
        raise ValueError("unverified SADE study")
    st.subheader("Tekil gösterge testleri")
    st.caption(f'16 Nisan – 30 Aralık 2026 · {data["securities"]} pay · {data["trials"]} ölçüm. '
               "Sabit evren ve geçmiş fiyatlar. VBTS geçmişi eksik. İleri sayaca girmez.")
    h = st.selectbox("Test vadesi (seans)",[1,2,3],key="sade_audit_h")
    table = data["results"][str(h)]
    output=[]
    for name in ("B1","SADE",*sorted(set(table)-{"B1","SADE"})):
        r=table[name]
        p=r["prices"]
        reg=r["regimes"]
        output.append({"Kural":{"B1":"BIRLESIK-1 (yaklaşık)","SADE":"SADE-1"}.get(name,name),
                       "Rank IC":number(r["ic"],4),"Dilim farkı":pct(r["spread"],3),
                       "Δ IC":number(r["delta_ic"],4),"Δ dilim":pct(r["delta_spread"],3),
                       "Test IC":number(r["oos_ic"],4),"Sepet":p["n"],"Ham":pct(p.get("raw")),
                       "Net 5 bp":pct(p.get("net5")),"Net 10 bp":pct(p.get("net10")),
                       "Net 15 bp":pct(p.get("net15")),"Ort. kazanç":pct(p.get("win")),
                       "Ort. zarar":pct(p.get("loss")),"Azami düşüş":pct(p.get("maxdd")),
                       "Yükselen":pct(reg["up"].get("net10")),"Yatay":pct(reg["flat"].get("net10")),
                       "Düşen":pct(reg["down"].get("net10")),"DSR":number(r["dsr"],4)})
    st.dataframe(output,hide_index=True,width="stretch")
    st.caption("Dilim farkı üst %20 eksi alt %20. Δ değerleri ortak günlerde BIRLESIK-1 farkıdır. "
               "Getiriler örtüşmeyen test sepetlerine aittir. Kazanç, zarar ve rejimler 10 bp net. "
               "no_ çıkarma, step_ sert eşik, soft_ sürekli puan. 30'dan az gözlemde DSR boş.")
    st.dataframe([{"Eğitim":w["train"],"İlk gün":short_date(w["start"]),
                   "Son gün":short_date(w["end"]),"SADE-1 IC":number(w["ic"],4),
                   "Net 10 bp":pct(w["net"])} for w in table["SADE"]["wf"]],
                 hide_index=True,width="stretch")
