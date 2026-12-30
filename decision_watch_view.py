"""Read-only views of the controlled account and the predeclared comparison groups."""

import json
from html import escape

import streamlit as st
from table_view import dataframe

from ui_kit_xtony import number, pct, short_date, tone


def short(value):
    return short_date(value, False)


def symbol(v):
    return v.removesuffix(".IS")


def verified(read, expected):
    s = read("feedback.json")
    w = read("decision_watch.json")
    if not w or not s or read("feedback_error.json") or s.get("issues"):
        return {}
    if (
        w.get("day") != expected
        or w.get("promoted") is not False
        or w.get("version") != "boundary-1"
    ):
        return {}
    if not all(w.get(k) and w[k] == s.get(k) for k in ("day", "seen", "run")):
        return {}
    return w


def benchmark_gap(read, w):
    """Use only a stored comparison for this exact account and period."""
    from feedback_store import digest
    from learning_view import HOME, OFF

    cash = w.get("cash", {})
    day = w.get("day")
    if not day or cash.get("status") != "PROXY" or cash.get("end") != day:
        return None
    ref = read(HOME + "reference.json") or read(OFF + "reference-" + day + ".json")
    if (
        isinstance(ref, dict)
        and ref.get("day") == day
        and cash.get("start")
        and ref.get("start") == cash["start"]
        and ref.get("account") == digest(cash)
    ):
        return ref.get("benchmark_gap")
    return None


def account_card(w, gap=None):
    a = w.get("cash", {})
    if a.get("status") == "MISSING" and a.get("end") == w.get("day") and a.get("start"):
        from feedback_store import window
        days = [a["start"], *window(a["start"], 4)]
        known = [r.get("day") for r in a.get("daily", [])]
        if days[-1] == a["end"] and len(known) < 5 and known == days[:len(known)]:
            return (f'<div class="qh-card"><div class="qh-head">BASE-3 kontrolü · {len(known)}/5 seans</div>'
                    f'<p>{short(days[len(known)])} hesabı eksik. Beş seanslık net getiri hesaplanmadı.</p>'
                    '<small>Eksik gün sıfır getiri sayılmadı.</small></div>')
    if a.get("status") != "PROXY" or a.get("end") != w.get("day"):
        return '<div class="qh-card"><div class="qh-head">BASE-3 kontrolü · 5 seans</div><p>Güncel hesap doğrulanamadı. Eksik seanslar getiriye katılmadı.</p></div>'
    relative = ""
    if number(gap) != "—":
        sign = "+" if gap > 0 else "−" if gap < 0 else ""
        relative = (
            f'<small class="qh-gap">BIST 100 farkı (seans içi) '
            f'<b class="{tone(gap)}">{sign}{number(abs(gap)*100, 3)} yüzde puan</b></small>'
        )
    return f"""<div class="qh-card qh-result">
        <div class="qh-head">BASE-3 kontrolü <small>{short(a["start"])} – {short(a["end"])}</small></div>
        <div class="qh-numbers"><span class="qh-num {tone(a["net"])}">{pct(a["net"])}</span>
        <small>5 seans · Net</small></div>
        <div class="qh-facts"><div><span>Bakiye</span><strong>{number(a["balance"])} TL</strong></div>
        <div><span>İşlem</span><strong>{int(a["orders"])}</strong></div>
        <div><span>Toplam gider</span><strong>{number(a["fees"])} TL</strong></div></div>
        <small>100.000 TL başlangıç · Stop ve işlem kısıtları dahil</small>{relative}</div>"""


def flagged(w):
    return [r for r in w.get("latest", []) if r["alert"] != "CHECK_OPEN"]


def alerts(w):
    from feedback_view import tr

    items = flagged(w)
    lines = "".join(
        f"<span><b>{escape(symbol(r['symbol']))}</b> · {escape(tr(r['alert']))}</span>"
        for r in items
    )
    if not lines:
        return ""
    return (f'<div class="qh qh-watch" role="note">{lines}'
            f'<span>{short(w.get("day"))} işlem kısıtları · Hedef seansta yeniden kontrol edilir.</span></div>')


def source(r):
    return "İleri kayıt" if r["source"] == "TRUE_FORWARD" else "Tarihsel tekrar"


def rate(x):
    return "—" if x is None else number(100 * x, 3)


def show(read, w):
    from feedback_view import tr

    if not w:
        st.warning("Karar ve izleme raporları henüz eşleşmedi.")
        return
    coverage = w["coverage"]
    choices = ["Eşik ve sıra", "Veri ve işlem sorunları", "Giriş zamanı", "Geçmiş test"]
    part = st.selectbox("İzleme alanı", choices, key="watch_section")
    if part == choices[0]:
        st.write("**%45 eşiğinin hemen altındakiler**")
        st.caption(
            "Yalnız düşüşte pozitiflik filtresine takılan, oranı %40 ile %45 arasında kalanlar. Deneyde %40 sınırıyla tüm puanlar yeniden hesaplanır. İlk üçe girmek ayrıca sıralamaya bağlıdır."
        )
        band = w["band"]
        if band:
            st.caption(
                f"{len(band)} kayıt · Deneyde ilk üçe giren ve giremeyen tüm sınır adayları. "
                "Aynı pay farklı karar günlerinde ayrı kaydedilir. Bekleyen ve kısıtlı işlemler kendi durumlarıyla gösterilir."
            )
            dataframe(
                [
                    {
                        "Karar": short(x["day"]),
                        "Hisse": symbol(x["symbol"]),
                        "Düşüşte pozitif": "%" + number(x["rate"] * 100),
                        "Deney sırası": x["rank"],
                        "Deney puanı": number(x["score"]),
                        "En düşük yüzdelik": tr(x["weak"]),
                        "Deneyde ilk üç": "Evet" if x["trial"] else "Hayır",
                        "1 seans": pct(x["net"]) if x["net"] is not None else tr(x["status"]),
                        "Kayıt": source(x),
                    }
                    for x in reversed(band)
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Bu aralıkta aday yok.")
        st.write("**Aynı koşullarda sepet karşılaştırması**")
        st.caption(
            "Her seçimde 100.000 TL, hisse başı en çok 10.000 TL, tam lot, iki yönde binde bir maliyet. Ertesi açılıştan kapanışa stop uygulanmaz. Brüt takas ve tek fiyat payı nakitte kalır. Eksik veya yetersiz eşleşme varsa o gün kıyasa girmez."
        )
        names = {"BASE": "İlk üç", "NEXT": "4–6. sıra", "RELAXED": "%40 deneyi"}
        dataframe(
            [
                {
                    "Karar": short(x["day"]),
                    "Sepet": names[k],
                    "Net": pct(a["net"]) if a["net"] is not None else tr(a["status"]),
                    "Hisseler": ", ".join(map(symbol, a["symbols"])),
                    "Kayıt": source(x),
                    "Kısıt": ", ".join(
                        symbol(sym) + " · " + tr(v) for sym, v in a["blocks"].items()
                    )
                    or "—",
                }
                for x in reversed(w["trials"])
                for k, a in x["portfolios"].items()
            ],
            hide_index=True,
            width="stretch",
        )
        st.write("**İleri izleme**")
        st.caption(
            "Yalnız hedef seanstan önce kayda giren deneyler. İkinci karşılaştırma, sektör dağılımı bilinen ve eşit olan sepetleri kapsar. Geçmiş tekrarlar sayılmaz."
        )
        dataframe(
            [
                {
                    "Deney": names[k],
                    "Koşul": "Tümü" if mode == "all" else "Aynı sektör dağılımı",
                    "Ortak gün": r["n"],
                    "Farklı seçim": r["changed"],
                    "Öne geçti": r["wins"],
                    "Ana farkı (puan)": rate(r["delta"]),
                }
                for k, v in w["forward"].items()
                for mode, r in v.items()
            ],
            hide_index=True,
            width="stretch",
        )
    elif part == choices[1]:
        c = coverage["counts"]
        st.write(
            f"Son beş karar gününde {c.get('intraday', 0)} gün içi kayıt · {c.get('lost', 0)} kapanış veri sorunu · {c.get('recovered', 0)} kurtarılan veri"
        )
        st.caption(
            "Yeniden deneme yalnız yeni taramalarda çalışır. Arşivdeki bir kayıp sonradan seçime dönüştürülmez."
        )
        if coverage["events"]:
            dataframe(
                [
                    {
                        "Karar": short(x["day"]),
                        "Hisse": symbol(x["symbol"]),
                        "Durum": tr(x["event"]),
                        "İşlem seansı": short(x["target"]) if x.get("target") else "—",
                        "Neden": " · ".join(map(tr, x.get("failed", []))) or "—",
                        "Tekrar": tr(x.get("retry") or "—"),
                    }
                    for x in reversed(coverage["events"])
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Bu dönemde kayıtlı veri veya işlem sorunu yok.")
    elif part == choices[2]:
        st.write("**Kısıtlı hisselerde giriş ve çıkış**")
        st.caption(
            "İlk seans brüt takas varsa ikinci seans kapanışı incelenir. Tek fiyat varsa sonraki en çok üç seans içinde ilk serbest açılış izlenir. Kötü sonuç atlanmaz. Sadece fiyat çalışmasıdır. Sanal hesaba eklenmez."
        )
        if w["waiting"]:
            dataframe(
                [
                    {
                        "Karar": short(x["day"]),
                        "Hisse": symbol(x["symbol"]),
                        "Engel": tr(x["reason"]),
                        "Giriş": short(x["entry"]) if x.get("entry") else "—",
                        "Çıkış": short(x["end"]) if x.get("end") else "—",
                        "Hisse neti": pct(x["net"]) if "net" in x else tr(x["status"]),
                        "XU100 farkı (puan)": rate(x.get("excess")),
                        "Kayıt": source(x),
                    }
                    for x in reversed(w["waiting"])
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Kısıtlı bir giriş gözlenmedi.")
    else:
        hist = read("boundary_history.json")
        if not hist or hist.get("kind") != "HISTORICAL_REPLAY":
            st.info("Geçmiş sınama henüz yok.")
            return
        st.write("**19 Aralık öncesi sınama**")
        st.caption(
            "Denetlenen hafta dışarıda bırakıldı. 15 Aralık evreni geçmişe taşındı. Ham fiyat ve üyelik yanlılığı var. Tarihsel sonuçlar yeni ileri gözlem sayılmaz."
        )
        parts = {"train": "İlk dönem", "validation": "Doğrulama", "test": "Son test"}
        dataframe(
            [
                {
                    "Dönem": parts[tag],
                    "Seçim günleri": short(p["first"]) + " – " + short(p["last"]),
                    "Deney": label,
                    "Ortak": str(p[k]["n"]) + "/" + str(p["days"]),
                    "Farklı": p[k]["changed"],
                    "Ana": pct(p[k]["base"], 3),
                    "Deney neti": pct(p[k]["trial"], 3),
                    "Fark (puan)": rate(p[k]["delta"]),
                }
                for tag, p in hist["periods"].items()
                for k, label in [("RELAXED", "%40 eşiği"), ("NEXT", "4–6. sıra")]
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Farklar eşleşen seansların ortalamasıdır. Doğrulama ve son test aynı yönde sonuç vermediği için ana sıralama korundu."
        )
    st.download_button(
        "Deney ve veri kayıtlarını indir",
        json.dumps(w, ensure_ascii=False),
        "xtony-izleme-" + w["day"] + ".json",
        "application/json",
    )


UI_VERSION = "9.13.0"
