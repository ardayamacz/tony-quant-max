"""Render only saved first-touch evidence. No feed access, look-ahead or reranking."""
from datetime import date
from pathlib import Path

from weighted_sim import compound
from weighted_book import BEGIN, CUT, LATE, REPORT, RESET, dates, records, totals

FLAG={"GROSS":"Brüt", "SINGLE_PRICE":"Tek fiyat", "OPEN_CAPACITY":"Açılış lotu",
      "CLOSE_CAPACITY":"Kapanış lotu","EXIT_UNVERIFIED":"Çıkış teyitsiz"}
NOTE=("Fiyat simülasyonu · 09.55 TSİ, Yahoo Finance 1 dk ve BIST açılış eşleşmesi. "
      "Satılan K/Z başlangıç pozisyonuna göredir. Kalan paylar resmî kapanışla değerlenir. "
      "Eksik sıralar nakitte kalır. Net hesapta komisyon sıfır, alış ve satılan kısımda tek yön %0,10 kayma vardır. "
      "Lot kontrolleri 100.000 TL örnek sermayeye göredir. VBTS ve emir gerçekleşmesi teyit edilmemiştir.")


def pct(v):
    return "—" if v is None else f"{v*100:+.2f}%".replace(".",",").replace("-","−")


def price(v):
    return "—" if v is None else f"{v:.2f}".replace(".",",")


def stamp(day):
    return date.fromisoformat(day).strftime("%d.%m.%Y")


def triggers(row):
    def label(e):
        level=f'{e["bp"]/100:+g}'.replace(".",",").replace("-","−")
        size=" ×2" if e["thirds"]==2 else ""
        gap=f' ({price(e["price"])} TL)' if e["gap"] else ""
        return f'{e["at"]} {level}%{size}{gap}'
    return " · ".join(label(e) for e in row["events"]) or "—"


def details(book):
    rows=[]
    for r in book["rows"]:
        err=r.get("error")
        flags=[FLAG[k] for k in r.get("flags",[])]
        if r.get("ties"):
            flags.append("Önce stop "+" / ".join(r["ties"]))
        rows.append({"Pay":r["symbol"].removesuffix(".IS"),"Ağırlık":str(r["weight"])+"%",
                     "09.55 TL":price(r.get("entry")),"Saat · seviye":"Eksik" if err else triggers(r),
                     "Satılan K/Z":pct(r.get("realized")), "Kalan":"—" if err else f'{r["remaining"]}/3',
                     "Kapanış TL":price(r.get("close")), "Toplam":pct(r.get("gross")),
                     "Net":pct(r.get("net10")), "Kontrol":err or ", ".join(flags) or "—"})
    t=book["total"] or {}
    rows.append({"Pay":"Portföy","Ağırlık":f'{100-book["cash"]}%',"09.55 TL":"—",
                 "Saat · seviye":f'Nakit %{book["cash"]}', "Satılan K/Z":pct(t.get("realized")),
                 "Kalan":"—","Kapanış TL":"—","Toplam":pct(t.get("gross")),"Net":pct(t.get("net10")),
                 "Kontrol":"Eksik" if not t else "Fiyat simülasyonu"})
    return rows


def daily(items,start,through):
    lookup={x["day"]:x for x in items}
    rows=[]
    for d in dates(start,through):
        b=lookup.get(d,{})
        t=b.get("total") or {}
        status="Geç liste · hariç" if d==LATE else ("Kayıt bekleniyor" if not b else
                "Dakika eksik" if not t else f'%{b["cash"]} nakit' if b["cash"] else "Tam sepet")
        rows.append({"Seans":stamp(d),"Pay":str(len(b["rows"])) if b else "—",
                     "Satılan K/Z":pct(t.get("realized")),"Kalan katkısı":pct(t.get("mark")),
                     "Toplam":pct(t.get("gross")),"Yeni net":pct(t.get("net10")),
                     "Eski net":pct((b.get("old") or {}).get("net")),"Durum":status})
    return rows


def comparison(items):
    t=totals(items)
    if not t["common"]:
        return "Eski hesapla ortak seans bekleniyor."
    points=f'{100*t["delta"]:+.2f}'.replace(".",",").replace("-","−")
    return (f'{t["common"]} ortak seans · Eski sanal hesap {pct(t["old"])} → '
            f'yeni net {pct(t["new"])} · Fark {points} yüzde puan.')


def aggregate(items):
    t=totals(items)
    return f'{t["days"]} ölçülebilen seans · Bileşik brüt {pct(t["gross"])} · Net {pct(t["net"])}'


def revision_note(items):
    if not any(x["day"]==LATE for x in items):
        return ""
    all_days=compound([(x["total"] or {}).get("net10") for x in items])
    return (f'Geç liste de hesaba katılırsa {len(items)} seansın varsayımsal neti {pct(all_days)}. '
            '29 Aralık RTALB 10.00 mumunda iki yön görüldü. Önce stop uygulandı.')


def table(rows):
    def line(xs):
        return "| "+" | ".join(str(s).replace("|","/").replace("\n"," ") for s in xs)+" |"
    return "\n".join([line(rows[0]),line(["---"]*len(rows[0])),*[line(r.values()) for r in rows]])


def publish(root):
    history=records(root,"9999-12-31")
    old=[b for b in history if b["day"]<=CUT]
    new=[b for b in history if b["day"]>=RESET]
    last=history[-1]
    text=["# Sanal portföy · 09.55",f'## Son seans · {stamp(last["day"])}',
          table(details(last)),NOTE,
          "Her kademe 1/3, ×2 kalan 2/3’ün satışıdır. Fiyat boşluğunda stop için daha düşük ilk işlem fiyatı parantezde gösterilir. "
          "Açılıştan sonra yön sırası çözülemiyorsa önce stop uygulanır ve satırda belirtilir. "
          "Mum olmayan dakikalar doldurulmaz. Kapanış değerlemesi satış sayılmaz."]
    if new:
        text.extend(["## 4 Ocak 2027’den itibaren",aggregate(new),table(daily(new,RESET,last["day"])[-20:])])
    text.extend(["## 16–31 Aralık 2026 · Geçmiş revizyonu",aggregate(old),
                 table(daily(old,BEGIN,CUT)), "**"+comparison(old)+"**", revision_note(old),
                 "İlk beş 30 Aralık işlem günü dahil arşiv sırasındadır. 31 Aralık’tan itibaren "
                 "bir önceki kapanışın mühürlü BIRLESIK-1 sırası kullanılır. 29 Aralık geç listesi ana toplama katılmaz. "
                 "Eski hesapta getiri bulunmayan günler fark hesabına girmez. Yeni dönem ayrı başlar.",
                 "## Geçmiş revizyonu · Hisse ayrıntıları"])
    rows=[{"Seans":stamp(b["day"])+(" *" if b["day"]==LATE else ""),**v}
          for b in old for v in details(b)[:-1]]
    if rows:
        text.append(table(rows))
    text.append("[Dakikalık arşiv](https://github.com/ardayamacz/tony-quant-max/actions/runs/52954872684) · "
                "[31 Aralık kapanışı](https://github.com/ardayamacz/tony-quant-max/actions/runs/52993362115) · "
                "[29 Aralık eksik kaydı](https://github.com/ardayamacz/tony-quant-max/actions/runs/52993563812) · "
                "[BIST bülteni](https://www.borsaistanbul.com/data/thb/2026/12/thb202612311.zip)")
    (root/REPORT).write_text("\n\n".join(text)+"\n",encoding="utf-8")


def show(root,through):
    import streamlit as st
    st.subheader("09.55 · Kademeli sanal portföy")
    try:
        history=records(Path(root),through)
    except (KeyError,TypeError,ValueError,OSError,EOFError):
        st.warning("Kademeli portföy kaydı doğrulanamadı.")
        return
    if not history:
        st.caption("Seans sonu dakikalık veri bekleniyor.")
        return
    lookup={x["day"]:x for x in history}
    d=st.selectbox("İşlem günü",sorted(lookup,reverse=True),format_func=stamp,key="weighted_session")
    book=lookup[d]
    if d==LATE:
        st.warning("Açılış sonrasında oluşturulan liste. Ana sonuç ve eski hesap karşılaştırması dışında.")
    elif d<RESET:
        st.caption("Geçmiş revizyonu · 4 Ocak 2027’de ayrı dönem başlar.")
    if through not in lookup and through!=LATE:
        st.caption(stamp(through)+" kapanışı için yeni kayıt bekleniyor.")
    st.dataframe(details(book),hide_index=True,width="stretch")
    st.caption("Her kademe 1/3, ×2 kalan 2/3’ün satışıdır. Parantez içindeki fiyat, stopu aşan ilk işlemdir. "
               "Belirsiz aynı dakika sırasına önce stop yazılır. "+NOTE)
    past=[x for x in history if x["day"]<=CUT]
    new=[x for x in history if x["day"]>=RESET]
    if new:
        st.markdown("**4 Ocak 2027’den itibaren** · "+aggregate(new))
    if past:
        with st.expander("16–31 Aralık · Günlük revizyon ve eski hesap",expanded=not new):
            st.dataframe(daily(past,BEGIN,CUT),hide_index=True,width="stretch")
            st.markdown("**"+comparison(past)+"**")
            st.caption(aggregate(past)+" · Geç liste ve eksik günler hariç. "+revision_note(past))
