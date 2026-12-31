"""Render a dated, sealed screen. Never re-rank a historic selection from new quotes."""
import logging
from html import escape

import streamlit as st

from feedback_store import digest, read, window
from technical_radar import VERSION, RULES
from daily_score import priority
import daily_score as scoring
from ui_kit_xtony import pct, number, short_date, tone

UI_VERSION = "9.14.0"
REASON = {
    "VBTS":"VBTS veya işlem tedbiri", "GROSS_SETTLEMENT":"brüt takas",
    "SINGLE_PRICE":"tek fiyat veya kilitli işlem", "METHOD_MISSING":"işlem yöntemi teyitsiz",
    "VBTS_PENDING":"tedbir listesi bekleniyor", "FACTOR_MISSING":"puan girdisi eksik",
    "INTRADAY_ABOVE8":"gün içinde %8 artış sınırını aştı",
    "above8":"günlük artış %8’i aştı", "below5":"günlük kayıp %5’i aştı",
    "ceiling":"tavana dokundu", "market":"BIST 100 − 1 puan eşiğinin altında",
    "hot_week":"5 seansta en az %30 artış", "momentum":"5 seanslık getiri pozitif değil",
    "repeat":"5 kez üst üste listede, bugün ara", "trend":"8 günlük ortalama 20 günlüğü aşmadı",
    "volume":"20 seanslık medyan işlem tutarı 10 milyon TL’nin altında",
    "missing":"güncel bülten kaydı yok", "action":"sermaye işlemi veya işlem durdurma",
    "adjusted_history":"düzeltilmiş seri veya önceki kesişim değeri doğrulanamadı",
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
            if doc["model"] == scoring.MODEL:
                scoring.verify(doc,priority)
            if (doc["day"] != day or doc["model"] not in (VERSION,scoring.MODEL) or doc["rules"] != RULES
                    or doc["evidence"] != kind or doc["target"] != window(day,1)[0]
                    or doc["source"] != digest(pred) or doc["market"] != pred["market"]
                    or doc["missing"] or len(doc["sources"]) != 21
                    or [x["symbol"] for x in picks] != doc["picks"] or any(x["failed"] for x in picks)
                    or len(picks) != min(doc["eligible"],5)
                    or [x["rank"] for x in picks] != list(range(1,len(picks)+1))):
                raise ValueError("technical selection integrity")
            return doc


def grid(doc):
    combined = doc.get("model")==scoring.MODEL
    body = []
    for x in ordered(doc):
        score = f'<td><b>{number(x["birlesik_score"])}</b></td>' if combined else ""
        signal = "Yeni kesişim" if x["cross"] else "8 > 20"
        body.append(f'<tr><th scope="row"><span>{x["rank"]}</span>{escape(symbol(x["symbol"]))}</th>{score}'
                    f'<td>{number(x["close"])}</td><td class="{tone(x["daily"])}">{pct(x["daily"])}</td>'
                    f'<td class="qh-extra">{signal}</td><td class="qh-extra">{number(x["rsi14"],1)}</td>'
                    f'<td>{number(x["volume_ratio"])}×</td></tr>')
    title = "İlk 5" if len(body)==5 else f"{len(body)} aday"
    label = "Birleşik puan" if combined else "Eski kayıt"
    if doc["evidence"]=="PREVIEW":
        label = "Geriye dönük deneme"
    score = '<th>Puan / 100</th>' if combined else ""
    return (f'<div class="qh qh-five qh-daily"><div class="qh-head">{title}'
            f'<small>{short_date(doc["day"],False)} · {label}</small></div>'
            f'<table aria-label="Günlük tarama"><thead><tr><th>Hisse</th>{score}'
            '<th>Fiyat ₺</th><th>Günlük</th><th class="qh-extra">SMA 8/20</th>'
            '<th class="qh-extra">RSI 14</th><th>Hacim</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def overview(doc):
    if doc["picks"]:
        st.html(grid(doc))
    else:
        st.info("Koşulların tamamını geçen hisse yok. Liste boş bırakıldı.")
    suffix = ("Deneme, ileri teste girmez." if doc["evidence"]=="PREVIEW" else
              f'{short_date(doc["target"],False)} için kaydedildi.')
    st.caption(f'{doc["fresh"]}/{doc["universe"]} fiyat · {doc["complete"]} tam seri · '
               f'Alt eşik {pct(doc["threshold"])} · {doc["eligible"]} uygun · {suffix}')


def explain(x):
    if x.get("birlesik_score") is not None:
        pts=x["points"]
        parts=" · ".join(f"{n} {number(pts[k])}/{top}" for n,k,top in
                         (("Temel","base",70),("CMF","cmf",12),("Aroon","aroon",10),("Pivot","pivot",8)))
        st.html(f'<div class="qh qh-card qh-pick"><div class="qh-head">{escape(symbol(x["symbol"]))}'
                f'<span class="qh-score">{number(x["birlesik_score"])} / 100</span></div>'
                f'<small>{parts}</small></div>')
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
                   f'RSI 14 · {number(x["rsi14"])}' + (" (eski kayıt, 21 seans)" if x["rsi_source"]=="THB21" else
                   f' ({x["series_bars"]} düzeltilmiş kapanış)' if "series_bars" in x else "") +
                   f' · Hacim {number(x["volume_ratio"])}× · Medyan işlem tutarı {number(x["median"],0)} TL')
        if x["hot"]:
            st.warning("RSI en az 70. Bu hisse sıralamada daha düşük öncelik aldı.")
    if x.get("gross") and "GROSS_SETTLEMENT" not in x["failed"]:
        st.warning("Bültende brüt takas var. Aynı gün alım ve satım varsayımıyla sonuç hesaplanamaz.")


def details(doc, company=None, update=None, now=None):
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
            if update and update.get("status")=="PRICE_UPDATE" and now:
                try:
                    price=scoring.checked_prices(update,doc,now).get(chosen)
                    if price:
                        st.caption(f'Gecikmeli fiyat · {update["bar_end"][11:16]} · {number(price)} TL')
                except (KeyError,ValueError,TypeError):
                    logging.warning("Unmatched price update suppressed")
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
        if doc["model"]==scoring.MODEL:
            st.write("Gün içinde %8’i aşanlar elenir. Temel sıra 70 puana çevrilir. İlk 70, son 0 puan alır. Tek aday varsa 70 alır. "
                     "CMF(10) −0,15 ile +0,15 arasında 0–12, Aroon(14) farkı −50 ile +50 arasında 0–10 puandır. "
                     "Bu aralıkların dışında puan uç değerde kalır. Önceki seansın pivotu ile R1 arasında 8 puan verilir, "
                     "R2’ye kadar sıfıra iner. Pivot altında puan yoktur. Tedbirli, brüt takastaki ve tek fiyatlı paylar elenir. "
                     "Eşitlikte temel sıra korunur. Puan bir olasılık değildir.")
        universe={x["symbol"]:x for x in doc["rows"]}
        other=st.selectbox("Herhangi bir hissenin sırasını veya elenme nedenini bul",sorted(universe),
                          format_func=symbol,index=None,placeholder="Hisse kodu ara",key="tech_why")
        if other:
            explain(universe[other])
        table=pd.DataFrame([{"Hisse":symbol(x["symbol"]), "Sıra":x.get("rank"),"Kapanış":x.get("close"),
              "Günlük":pct(x.get("daily")),"5 seans":pct(x.get("week")), "SMA8":x.get("sma8"),
              "SMA20":x.get("sma20"),"RSI14":x.get("rsi14"),"Hacim katı":x.get("volume_ratio"),
              "Elenme":", ".join(REASON[k] for k in x["failed"])} for x in doc["rows"]])
        if doc["model"]==scoring.MODEL:
            table.insert(2,"Birleşik puan",[x["birlesik_score"] for x in doc["rows"]])
            table["Kod"]=[",".join(x["decision_codes"]) for x in doc["rows"]]
            table.sort_values(["Sıra","Hisse"],inplace=True)
        st.download_button("Tüm taramayı indir",table.to_csv(index=False).encode("utf-8-sig"),
                           f'teknik-{doc["day"]}.csv',"text/csv",key="technical_csv")


def daily(root, day, *, detail=False, company=None, update=None, now=None):
    try:
        doc = published(root,day)
        if not doc:
            st.warning("KAYIT YOK · Kapanış verisi veya tedbir teyidi bekleniyor. Önceki liste taşınmadı.")
            return
        overview(doc)
        if detail:
            details(doc,company,update,now)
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
    st.subheader("Günlük ilk 5 · İleri izleme")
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
