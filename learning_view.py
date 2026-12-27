"""Read only. Keep the research clock, live close and archived experiments distinct."""

from html import escape
from datetime import datetime
from zoneinfo import ZoneInfo
import streamlit as st
from ui_kit_xtony import number, short_date, pct

UI_VERSION = "9.9.0"
HOME = "research_v1/"
OFF = HOME + "offline/"
LABELS = {
    "MEAN_REVERT_CHOP": "Dalgalı piyasa",
    "QUIET_TREND": "Sakin trend",
    "VOL_EXPANSION": "Yüksek oynaklık",
    "MACRO_EVENT_RISK": "Olay riski",
}
REASONS = {
    "rr": "Zirveye kalan mesafe yetersiz",
    "locked": "Tek fiyat",
    "stale": "Fiyat uyuşmuyor",
    "suspended": "İşlem durdu",
    "missing": "Eksik veri",
    "action": "Kurumsal işlem",
    "atr_pct": "Yüksek veya belirsiz oynaklık",
    "adv": "Düşük likidite",
}
NAMES = {
    "BASE": "BASE · ana model",
    "HIST": "HistGradientBoosting",
    "LOGIT": "Lojistik regresyon",
    "TREES": "ExtraTrees",
    "ADAPT": "Uyarlamalı ağırlık",
    "LTR": "Günlük sıralama",
    "CASH": "Nakit",
    "EXCESS": "Pozitif ayrışma",
    "PULLBACK": "Geri çekilme",
    "REGIME": "Rejim",
    "EQUAL": "Eşit ağırlık",
    "RS": "Göreli güç",
    "ENSEMBLE": "Birleşik sıralama",
    "RIDGE": "Ridge",
}


def percent(x):
    return "%" + number(100 * x, 1) if isinstance(x, (int, float)) else "—"


def point(x):
    return number(x * 100, 3) if isinstance(x, (int, float)) else "—"


def paired(read, latest, expected):
    if (
        not latest
        or latest.get("session") != expected
        or read(HOME + "desk_error.json")
        or read("feedback_error.json")
    ):
        return {}
    plan = read(HOME + "desk.json") or read(OFF + "desk-replay.json")
    if (
        not isinstance(plan, dict)
        or plan.get("kind") not in ("REPLAY", "SHADOW")
        or plan.get("day") != expected
        or not plan.get("source")
        or plan.get("source") != latest.get("generated_utc")
    ):
        return {}
    if not isinstance(plan.get("rows"), list) or not isinstance(
        plan.get("regime"), dict
    ):
        return {}
    actual = [(r.get("symbol"), r.get("score")) for r in latest.get("candidates", [])]
    if any(
        not isinstance(r, dict)
        or not isinstance(r.get("risk"), dict)
        or not isinstance(r.get("timing") or {}, dict)
        for r in plan["rows"]
    ):
        return {}
    if [(r.get("symbol"), r.get("selection")) for r in plan["rows"]] != actual:
        return {}
    return plan


def navigate():
    st.session_state.xt_navigation = "Araştırma"
    st.session_state.qh_research = "Öğrenme ve rejim"


def brief(read, latest, expected, watch):
    plan = paired(read, latest, expected)
    if not plan:
        st.caption("Rejim ve giriş incelemesi için aynı kapanışa ait kayıt bekleniyor.")
        return {}
    mode = "Tarihsel tekrar" if plan["kind"] == "REPLAY" else "Gölge izleme"
    s = plan["regime"]
    name = LABELS.get(s.get("state"), "Yetersiz veri")

    def cell(label, text, detail):
        return f"<div><small>{escape(label)}</small><strong>{escape(text)}</strong><small>{escape(detail)}</small></div>"

    def breadth(k):
        v = s.get("above" + str(k))
        w = v * 100 if isinstance(v, (float, int)) and 0 <= v <= 1 else 0
        n = number(s.get("n" + str(k)), 0)
        return f'<div><small>EMA{k} üstü · {n} pay</small><strong>{percent(v)}</strong><span class="breadth"><i style="width:{w:.2f}%"></i></span></div>'

    stamp = datetime.fromisoformat(plan["source"]).astimezone(
        ZoneInfo("Europe/Istanbul")
    )
    html = cell(
        mode,
        name,
        number(s.get("duration"), 0) + " seans · " + stamp.strftime("%d.%m %H.%M"),
    )
    html += breadth(20) + breadth(50)
    html += cell(
        "Ana model · BASE-3",
        str(len(plan.get("picks", []))) + " / " + str(len(plan["rows"])) + " aday",
        "Gölge girişine uygun",
    )
    st.html('<div class="qh qh-desk">' + html + "</div>")
    cash = watch.get("cash", {})
    if cash.get("status") == "PROXY" and cash.get("end") == expected:
        from feedback_store import digest

        ref = read(HOME + "reference.json") or read(
            OFF + "reference-" + expected + ".json"
        )
        if ref and ref.get("account") == digest(cash):
            st.caption(
                f"5 seans · BIST 100 farkı {point(ref['benchmark_gap'])} yp · TLREF farkı {point(ref['tlref_gap'])} yp · Yalnız seans saatleri"
            )
    st.button(
        "Rejim, giriş ve model sonuçları",
        on_click=navigate,
        key="desk_link",
        width="stretch",
    )
    return {a["symbol"]: (a["timing"] or {}).get("entry") for a in plan["rows"]}


def reasons(row):
    r = row["risk"]
    items = (
        [REASONS.get(a, a) for a in r.get("stock", [])]
        + r.get("portfolio", [])
        + r.get("system", [])
    )
    if (row.get("timing") or {}).get("entry", 0) < 50:
        items.append("Giriş puanı 50 altında")
    return " · ".join(items) or "Eşikler geçti"


def candidate(read, latest, item):
    p = paired(read, latest, latest["session"])
    row = next((v for v in p.get("rows", []) if v["symbol"] == item["symbol"]), None)
    if not row:
        return
    t = row.get("timing") or {}
    st.caption(
        f"{p['kind']} · Seçim {number(row['selection'], 1)} · Giriş {number(t.get('entry'), 0)} / 100 · {reasons(row)}"
    )


def strategy_table(a, b, model=False):
    out = []
    for k, x in a.items():
        v = x["metrics"]["validation"] if model else x
        o = x["metrics"]["oos"] if model else b[k]
        r = {
            "Yöntem": NAMES.get(k, k) if model else k,
            "Doğrulama n": v["n"],
            "Fark (yp)": point(v["delta"]),
            "Test n": o["n"],
            "Test net": pct(o.get("avg"), 3),
            "Test farkı (yp)": point(o["delta"]),
            "En düşük": pct(o.get("worst"), 3),
            "En yüksek": pct(o.get("best"), 3),
            "Düşüş": pct(o.get("dd"), 3),
            "BIST farkı (yp)": point(o["benchmark_diff"]),
            "Rank IC": number(o["ic"], 3),
            "İlk 3 başarı": percent(o["precision3"]),
            "Gider TL": number(o["cost"]),
        }
        if model:
            r.update({"Aşama": x["state"]})
        else:
            r.update({"TLREF farkı (yp)": point(o["tlref_delta"])})
        out.append(r)
    st.dataframe(
        out, hide_index=True, width="stretch", height=min(545, len(out) * 36 + 40)
    )
    st.caption(
        "Her satır kendi ortak günlerinde BASE ile karşılaştırılır. Farklar yüzde puan (yp), getiriler günlük ortalamadır. — ölçüm yok."
    )


def show(read, root, expected):
    st.subheader("Öğrenme ve rejim")
    choice = st.selectbox(
        "İnceleme alanı",
        [
            "Piyasa ve giriş",
            "Model yarışı",
            "Strateji ve gölge",
            "İşlem senaryoları",
            "Öğrenme günlüğü",
        ],
        key="desk_section",
    )
    if choice == "Piyasa ve giriş":
        latest = read("latest.json")
        p = paired(read, latest, expected)
        if not p:
            st.warning(
                "Güncel kapanışla eşleşen kayıt yok. Eski giriş puanları gösterilmiyor."
            )
            return
        a = p["regime"]
        st.markdown(
            "**"
            + LABELS.get(a["state"], "Sınıf yok")
            + "** · "
            + short_date(p["day"])
            + " · "
            + p["kind"]
        )
        st.caption(
            f"Yükselen {number(a.get('adv'), 0)} · Düşen {number(a.get('dec'), 0)} · Yeni tepe {number(a.get('new_high'), 0)} · Yeni dip {number(a.get('new_low'), 0)}"
        )
        st.dataframe(
            [
                {
                    "Ortalama": "EMA " + str(k),
                    "Ölçülen pay": int(a["n" + str(k)]),
                    "Üzerinde": percent(a.get("above" + str(k))),
                }
                for k in (20, 50, 150, 200)
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"ATR {percent(a.get('atr_pct'))} · ADX {number(a.get('adx'), 1)} · Bant genişliği {percent(a.get('bbw'))} · Kural uyumu {percent(a.get('confidence'))}. Bu oran getiri olasılığı vermez."
        )
        st.markdown("**Seçim, giriş ve risk denetimi**")
        rows = []
        for r in p["rows"]:
            y = r.get("timing") or {}
            rows.append(
                {
                    "Hisse": r["symbol"].removesuffix(".IS"),
                    "Seçim": number(r["selection"], 1),
                    "Giriş": number(y.get("entry"), 0),
                    "Gölge": "Uygun" if r["symbol"] in p["picks"] else "Bekle",
                    "Denetim": reasons(r),
                    "Geri çekilme": number(y.get("pullback"), 0),
                    "EMA açıklığı": percent(y.get("compression")),
                    "Aşırı uzama": y.get("extended"),
                    "Başarısız kırılım": y.get("failed"),
                    "İvme tükenmesi": y.get("climax"),
                }
            )
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "Gölge kuralı girişte en az 50 puan ve önceki 20 seanslık tepeye kadar en az 1,5 kat risk mesafesi arar. Yeni zirve yapan paylar bu kuralla dışarıda kalabilir. Ana seçimler korunur."
        )
        with st.expander("Risk kontrolleri ve geçişler"):
            st.write(
                "Hisse, portföy ve sistem ayrı kontrol edilir. Boş kayıtta kontrol sonucu bilinmiyor."
            )
            st.json(
                {
                    k: p.get(k)
                    for k in [
                        "system",
                        "portfolio",
                        "transitions",
                        "origin",
                        "macro",
                        "sector",
                    ]
                }
            )
        return
    if choice == "Öğrenme günlüğü":
        idx = read(HOME + "index.json")
        s = read("feedback.json")
        if (
            not s
            or not idx
            or idx.get("day") != expected
            or any(s.get(k) != idx.get(k) for k in ("day", "run", "seen"))
            or s.get("issues")
            or read("feedback_error.json")
        ):
            st.warning("Kayıt ve sonuç zamanları doğrulanamadı.")
            return
        ct = idx["counts"]
        st.write(
            f"{number(idx['predictions'], 0)} karar · {number(ct.get('completed_rows'), 0)} tamamlanan karar ve ufuk · {number(idx['pending_or_missing'], 0)} bekleyen veya eksik"
        )
        st.caption(
            "Fiyat etiketi olan ilk seans örnekleri. Kapasite, işlem hatalarından ayrı sayılır."
        )
        st.dataframe(
            [
                {"Sınıf": v, "Adet": ct.get(k, 0)}
                for k, v in [
                    ("selected", "Seçilen"),
                    ("unselected", "Diğer aday"),
                    ("order_size_ok", "Yeterli kapasite"),
                    ("TP", "Doğru pozitif"),
                    ("FP", "Yanlış pozitif"),
                    ("FN_CANDIDATE", "Olası kaçırma"),
                    ("TN", "Doğru negatif"),
                ]
            ],
            hide_index=True,
            width="stretch",
        )
        drift = read(HOME + "drift.json")
        if drift:
            st.caption(
                f"Son haftalık kontrol · {short_date(drift['day'])} · Gerçek ileri gün {drift['days']} / {drift['minimum']} · {drift['state']}"
            )
        files = sorted((root / HOME / "weeks").glob("*.json"))
        if files:
            a = read(str(files[-1].relative_to(root)))
            if a:
                st.write(
                    f"Haftalık kayıt · {short_date(a['day'])} · {a['distinct_days']} / {a['needs']} olgun gün · {a['state']}"
                )
        st.markdown("**Sınanacak hipotezler**")
        for row in s.get("hypotheses", []):
            st.write("• " + row)
        st.download_button(
            "Veri seti dizini",
            (root / HOME / "index.json").read_bytes(),
            "index.json",
            mime="application/json",
        )
        return
    st.caption(
        "Tarihsel tekrar · 18 Aralık 2026 veri kesimi · 100.000 TL · her yönde binde bir gider · ileri işlem sayılmaz."
    )
    if choice == "Model yarışı":
        race = read(OFF + "race.json")
        if not race or race.get("promoted") is not False or not race.get("models"):
            st.warning("Deney kaydı doğrulanamadı.")
            return
        st.markdown("**BASE-3 korunuyor** · 14 yöntem · 61 eğitim günü")
        st.write(
            "Hiçbir yöntem iki dönemde de yeterli sayıda ortak gün ve güven aralığı koşullarını birlikte karşılamadı."
        )
        strategy_table(race["models"], {}, True)
        with st.expander("Faktörler ve model kayıtları"):
            st.dataframe(
                [{"Faktör": k, **v} for k, v in race["features"]["factors"].items()],
                hide_index=True,
                width="stretch",
            )
            st.download_button(
                "Tüm model sonuçları",
                (root / OFF / "race.json").read_bytes(),
                "race.json",
                mime="application/json",
            )
    else:
        data = read(OFF + "strategy.json")
        if not data:
            st.warning("Strateji kaydı bulunamadı.")
            return
        a, b = data["validation"], data["oos"]
        if choice == "Strateji ve gölge":
            st.write(
                "Son testte 20 günün tamamı dalgalı piyasa sınıfında. Diğer rejimlere genelleme yapılamıyor."
            )
            strategy_table(a["strategy"], b["strategy"])
            st.caption(
                "TLREF karar gününün yıllık oranı / 365 ile günlük kıstastır. Atıl nakit getirisi sıfır."
            )
            book = read(HOME + "desk.json")
            if (
                book
                and book.get("kind") == "SHADOW"
                and book.get("day") == expected
                and not read(HOME + "desk_error.json")
            ):
                st.write("Gölge seans sayısı", book["observations"])
            else:
                st.caption(
                    "Güncel gölge defteri bekleniyor. Geçmiş tekrarlar ayrı tutuluyor."
                )
        else:
            group = st.selectbox(
                "Ölçüm",
                ["timing", "risk", "exits", "day2"],
                format_func={
                    "timing": "Giriş",
                    "risk": "Risk bütçesi",
                    "exits": "İlk gün çıkışı",
                    "day2": "İkinci gün çıkışı",
                }.get,
            )
            st.caption(
                "Giriş tablosu pay getirisini, diğer tablolar tek pozisyonun sermayeye katkısını gösterir. Sıfır eşleşmede nakit dahil sonuç sıfırdır."
            )
            st.dataframe(
                [
                    {
                        "Yöntem": "%" + number(float(k) * 100, 2)
                        if group == "risk"
                        else k,
                        "Eşleşme": f"{v['fills']}/{v['n']}",
                        "Doğrulama": pct(
                            a["execution"][group][k]["avg_including_cash"], 3
                        ),
                        "Test, nakit dahil": pct(v["avg_including_cash"], 3),
                        "Yalnız eşleşen": pct(v["mean_filled"], 3),
                        "En düşük": pct(v["min"], 3),
                        "En yüksek": pct(v["max"], 3),
                    }
                    for k, v in b["execution"][group].items()
                ],
                hide_index=True,
                width="stretch",
            )
        st.download_button(
            "Tüm strateji sonuçları",
            (root / OFF / "strategy.json").read_bytes(),
            "strategy.json",
            mime="application/json",
        )
