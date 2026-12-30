"""Render a dated, sealed screen. Never re-rank a historic selection from new quotes."""
import logging
from html import escape

import streamlit as st

from feedback_store import digest, read, window
from technical_radar import VERSION, RULES
from ui_kit_xtony import pct, number, short_date, tone

UI_VERSION = "9.13.1"
REASON = {
    "above8":"günlük artış %8’i aştı", "below5":"günlük kayıp %5’i aştı",
    "ceiling":"tavana dokundu", "market":"BIST 100 − 1 puan eşiğinin altında",
    "hot_week":"5 seansta en az %30 artış", "momentum":"5 seanslık getiri pozitif değil",
    "repeat":"5 kez üst üste listede, bugün ara", "trend":"8 günlük ortalama 20 günlüğü aşmadı",
    "volume":"20 seanslık medyan işlem tutarı 10 milyon TL’nin altında",
    "missing":"güncel bülten kaydı yok", "action":"sermaye işlemi veya işlem durdurma",
    "history":"21 seanslık seride kurumsal işlem, eksik veri veya fiyat kopukluğu",
    "invalid":"fiyat kontrolü geçmedi", "no_volume":"işlem hacmi yok",
}
STATUS = {"PROXY":"Fiyatlar doğrulandı", "CAPACITY":"Yetersiz hacim",
          "OPEN_UNVERIFIED":"Açılış teyitsiz","EXIT_UNVERIFIED":"Kapanış teyitsiz",
          "LOCKED":"Fiyat kilitli","GROSS_SETTLEMENT":"Brüt takas","MISSING":"Fiyat eksik",
          "INVALID_PATH":"Kesintili veri","DISCONTINUITY":"Fiyat kopukluğu","MISSING_INDEX":"Endeks eksik"}


def symbol(s):
    return s.removesuffix(".IS")


def ordered(doc):
    return sorted((r for r in doc["rows"] if r["symbol"] in doc["picks"]),key=lambda r:r['rank'])


def published(root, day):
    for prefix, kind in (("picks","FORWARD_SCREEN"),("preview","PREVIEW")):
        f = root/"technical_v1"/f"{prefix}-{day}.json.gz"
        if f.exists():
            doc = read(f)
            pred = read(root/"feedback_v1"/f"prediction-{day}.json.gz")
            picks = ordered(doc)
            if (doc["day"] != day or doc["model"] != VERSION or doc["rules"] != RULES
                    or doc["evidence"] != kind or doc["target"] != window(day,1)[0]
                    or doc["source"] != digest(pred) or doc["market"] != pred["market"]
                    or doc["missing"] or len(doc["sources"]) != 21
                    or [x["symbol"] for x in picks] != doc["picks"] or any(x["failed"] for x in picks)
                    or len(picks) != min(doc["eligible"],5)
                    or [x["rank"] for x in picks] != list(range(1,len(picks)+1))):
                raise ValueError("technical selection integrity")
            return doc


def grid(doc):
    preview = doc["evidence"] == "PREVIEW"
    live = doc["evidence"] == "INTRADAY"
    label = "Seans içi" if live else ("Geriye dönük deneme" if preview else "Kapanış listesi")
    rows = []
    for x in ordered(doc):
        trend = "Yeni kesişim" if x["cross"] else "8 > 20"
        rsi_color = ' class="minus"' if x["hot"] else ''
        rows.append(f'<tr><th scope="row"><span>{x["rank"]}</span>{escape(symbol(x["symbol"]))}</th>'
                    f'<td><b>{trend}</b></td><td>{number(x["close"])}</td>'
                    f'<td class="{tone(x["daily"])}">{pct(x["daily"])}</td>'
                    f'<td class="{tone(x["week"])}">{pct(x["week"])}</td>'
                    f'<td{rsi_color}>{number(x["rsi14"],1)}</td><td>{number(x["volume_ratio"])}×</td></tr>')
    title = "Teknik tarama · İlk 5" if len(rows)==5 else f"Teknik tarama · {len(rows)} aday"
    if live:
        note = "Gecikmeli fiyat. Biriken hacim önceki 20 tam seansın ortalamasına bölünür. Liste kapanışta değişebilir."
    elif preview:
        note = "Bu liste kapanıştan sonra deneme amacıyla hesaplandı. İleri teste ve başarı oranına katılmadı."
    else:
        note = f'{short_date(doc["target"])} için kaydedildi. Yüzdeler seçim öncesindeki fiyat hareketini gösterir.'
    head = ("Hisse","SMA 8/20","Fiyat ₺" if live else "Kapanış ₺","Günlük","5 seans","RSI 14","Hacim")
    return (f'<div class="qh qh-five"><div class="qh-head">{title}'
            f'<small>{short_date(doc["day"],False)} · {label}</small></div>'
            '<div style="overflow-x:auto"><table aria-label="Teknik tarama"><thead><tr>'
            + "".join(f'<th>{h}</th>' for h in head)
            + f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div><p>{note}</p></div>')


def overview(doc):
    live = doc["evidence"] == "INTRADAY"
    if doc["picks"]:
        st.html(grid(doc))
    else:
        st.info("Koşulların tamamını geçen hisse yok. Liste boş bırakıldı.")
    coverage = (f'{doc["fresh"]}/{doc["prefiltered"]} gecikmeli fiyat' if live else
                f'{doc["fresh"]}/{doc["universe"]} güncel fiyat · {doc["complete"]} geçerli seri')
    st.caption(f'{coverage} · BIST 100 {pct(doc["market"])} · Alt eşik {pct(doc["threshold"])} · '
               f'{doc["eligible"]} hisse geçti')
    if live:
        if doc.get("repaired_5m"):
            st.caption("Tam 5 dakikalık seriyle doğrulandı · " + ", ".join(map(symbol,doc["repaired_5m"])))
        if doc.get("missing"):
            st.caption("Eksik veya tutarsız seans içi veri · " + ", ".join(map(symbol,doc["missing"])))
    else:
        blocked = [x for x in doc["rows"] if x["base_selected"] and x["failed"]]
        if blocked:
            def explanation(x):
                reasons = [REASON[k] for k in x["failed"][:3]]
                return symbol(x["symbol"]) + " (" + ", ".join(reasons) + ")"
            st.caption("BASE-3’te seçilip teknik taramada elenenler · " + " · ".join(map(explanation,blocked)))


def explain(x):
    if x["failed"]:
        st.write("Elendi · " + " · ".join(REASON[k] for k in x["failed"]))
    elif x["rank"]>5:
        st.write(f'Koşulları geçti. Sırası {x["rank"]} olduğu için ilk beşe girmedi.')
    else:
        st.write(f'{x["rank"]}. sıra · ' + ("8 günlük ortalama 20 günlüğü bugün yukarı kesti."
                 if x["cross"] else "8 günlük ortalama 20 günlüğün üzerinde kalmayı sürdürüyor."))
    if "daily" in x:
        st.caption(f'Fiyat {number(x["close"])} TL · Günlük {pct(x["daily"])} · 5 seans {pct(x.get("week"))} '
                   f'· Gün içi en yüksek {number(x["high"])} TL · Tavan '
                   f'{"tahmini " if x["cap_source"]=="tick_estimate" else ""}{number(x["ceiling"])} TL')
    if "sma8" in x:
        st.caption(f'SMA 8 / 20 · {number(x["sma8"],4)} / {number(x["sma20"],4)} TL · '
                   f'RSI 14 · {number(x["rsi14"])}' + (" (21 seanslık seri)" if x["rsi_source"]=="THB21" else "") +
                   f' · Hacim {number(x["volume_ratio"])}× · Medyan işlem tutarı {number(x["median"],0)} TL')
        if x["hot"]:
            st.warning("RSI en az 70. Bu hisse sıralamada daha düşük öncelik aldı.")
    if x.get("gross"):
        st.warning("Bültende brüt takas var. Aynı gün alım ve satım varsayımıyla sonuç hesaplanamaz.")


def details(doc, company=None):
    import pandas as pd
    rows = ordered(doc)
    if rows:
        choices = {x["symbol"]:x for x in rows}
        topics = ["Seçim gerekçesi","Grafik ve göstergeler"]
        if company:
            topics.append("Şirket ve haberler")
        for k, keys in (("qh_stock",choices),("qh_topic",topics)):
            if k in st.session_state and st.session_state[k] not in keys:
                del st.session_state[k]
        a,b=st.columns([1,2])
        chosen=a.selectbox("Hisse",list(choices),format_func=symbol,key="qh_stock")
        topic=b.selectbox("İnceleme",topics,key="qh_topic")
        if topic==topics[0]:
            explain(choices[chosen])
        elif topic==topics[1]:
            import chart_xtony
            try:
                chart_xtony.chart_view(choices[chosen],doc["day"],intraday=doc["evidence"]=="INTRADAY")
            except Exception:
                logging.exception("Technical chart")
                st.warning("Geçmiş grafik yüklenemedi. Seçim verileri değişmedi.")
        else:
            company(chosen)
    if doc["evidence"]=="INTRADAY":
        return
    with st.expander("Detaylar ve CSV"):
        st.markdown("**Tarama kuralları**")
        st.write("Günlük getiri en az BIST 100 eksi 1 yüzde puan olmalı. −%5 ve +%8 sınırları dahil. "
                 "Tavana değenler elenir. Tavan bilgisi yoksa standart fiyat marjı ve fiyat adımıyla tahmin edilir. "
                 "Son 5 seansın getirisi sıfırın üzerinde ve %30’un altında olmalı. "
                 "Önceki 20 seansın medyan işlem tutarı en az 10 milyon TL olmalı.")
        st.write("8 günlük basit ortalama 20 günlüğün üzerinde olmalı. Önce RSI 14 değeri 70’in altında "
                 "olanlar, ardından yeni yukarı kesişimler öne çıkar. Devamında 20 seansa göre hacim oranı, "
                 "5 seanslık getiri ve hisse kodu sıralamayı belirler. Beş kez üst üste seçilen hisse bir seans dinlenir.")
        universe={x["symbol"]:x for x in doc["rows"]}
        other=st.selectbox("Herhangi bir hissenin sırasını veya elenme nedenini bul",sorted(universe),
                          format_func=symbol,index=None,placeholder="Hisse kodu ara",key="tech_why")
        if other:
            explain(universe[other])
        table=pd.DataFrame([{"Hisse":symbol(x["symbol"]), "Sıra":x.get("rank"),"Kapanış":x.get("close"),
              "Günlük":pct(x.get("daily")),"5 seans":pct(x.get("week")), "SMA8":x.get("sma8"),
              "SMA20":x.get("sma20"),"RSI14":x.get("rsi14"),"Hacim katı":x.get("volume_ratio"),
              "Elenme":", ".join(REASON[k] for k in x["failed"])} for x in doc["rows"]])
        st.download_button("Tüm taramayı indir",table.to_csv(index=False).encode("utf-8-sig"),
                           f'teknik-{doc["day"]}.csv',"text/csv",key="technical_csv")


def daily(root, day, *, detail=False, company=None):
    try:
        doc = published(root,day)
        if not doc:
            st.warning("Bu kapanışın teknik taraması henüz doğrulanmadı. Önceki adaylar taşınmadı.")
            return
        overview(doc)
        if detail:
            details(doc,company)
    except (ValueError,KeyError,TypeError,OSError,EOFError,IndexError):
        logging.exception("Technical publication")
        st.warning("Teknik kaydın bütünlüğü doğrulanamadı. Adaylar için veri kontrolü gerekiyor.")


def quality(root, day):
    try:
        doc = published(root,day)
        if not doc:
            return
        st.write(f'**Teknik tarama · Borsa İstanbul**  ·  {doc["fresh"]}/{doc["universe"]} güncel fiyat, '
                 f'{doc["complete"]} geçerli 21 seanslık seri.')
        restored = [symbol(x["symbol"]) for x in doc["rows"] if "not_fresh" in x["base_issue"] and "daily" in x]
        if restored:
            st.caption("İlk kaynakta eksik olup bültende kapanışı bulunanlar · " + ", ".join(restored))
        for k in ("no_volume","missing","invalid","action","history"):
            names = [symbol(x["symbol"]) for x in doc["rows"] if k in x["failed"]]
            if names:
                title = "İşlem hacmi yok" if k=="no_volume" else REASON[k].capitalize()
                st.caption(f"{title} ({len(names)}) · " + ", ".join(names))
    except (ValueError,KeyError,TypeError,OSError,EOFError,IndexError):
        st.warning("Teknik veri kontrolü okunamadı.")


def outcomes(root, expected):
    """Read sealed technical picks only. Keep incomplete/capacity-limited rows out of the denominator."""
    st.subheader("Teknik ilk 5 · İleri izleme")
    folder = root/"technical_v1"
    days = sorted([f.name[6:16] for f in folder.glob("picks-????-??-??.json.gz")
                   if f.name[6:16] <= expected], reverse=True)
    if not days:
        st.caption("İlk zamanında kaydedilmiş teknik liste bekleniyor. Geçmiş denemeler ve seans içi veriler sayılmıyor.")
        return
    day = st.selectbox("Teknik liste tarihi",days,format_func=short_date,key="technical_day")
    try:
        doc = published(root,day)
        target = doc["target"]
        st.caption(f'{short_date(target)} · Açılıştan kapanışa, alış ve satışta ayrı ayrı binde bir gider. '
                   'Hisse başına 10.000 TL işlem kapasitesi kontrol edilir.')
        if not doc["picks"]:
            st.caption("Aday yok. Başarı oranına girmedi.")
            return
        f = folder / f"result-{day}.json.gz"
        if target > expected or not f.exists():
            st.write(" · ".join(map(symbol,doc["picks"])) + "  —  Teyitli sonuç bekleniyor.")
            return
        result = read(f)
        market = read(root/"feedback_v1"/f"market-{target}.json.gz")
        picks = sorted((x for x in result["rows"] if x["pick"]),key=lambda x:x["rank"])
        if (result["screen"] != digest(doc) or result["market"] != digest(market) or result["day"] != day
                or result["target"] != target or [x["symbol"] for x in picks] != doc["picks"]):
            raise ValueError("unmatched result")
        allowed = [x for x in picks if x["status"]=="PROXY"]
        hits = sum(x["hit"] for x in allowed)
        if allowed:
            st.write(f'{len(allowed)}/{len(picks)} ölçülebilir · Net pozitif ve BIST üzeri '
                     f'{hits}/{len(allowed)} (%{number(hits*100/len(allowed),1)})')
        else:
            st.caption("Ölçülebilir sonuç yok. Başarı oranı hesaplanmadı.")
        for x in picks:
            status=STATUS.get(x["status"],"Teyit yok")
            st.caption(f'{symbol(x["symbol"])} · {status} · Net {pct(x.get("net"))} · BIST 100 {pct(x.get("bm"))}')
    except (ValueError,KeyError,TypeError,OSError,EOFError,IndexError):
        st.warning("Teknik tahmin ve gerçekleşme eşleştirilemedi. Başarı oranı bekletildi.")
