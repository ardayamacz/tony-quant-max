"""Türkçe kapanış denetimi. Yalnızca yerel, doğrulanmış kayıtları okur."""

import json
from pathlib import Path

import streamlit as st

from feedback_store import HORIZONS, ledger, window

LABELS = {
    "PROXY": "Ölçüldü",
    "LOST": "Gün içi adayda kapanış eksiği",
    "RECOVERED": "Tekrarla doğrulandı",
    "RETRY_FAILED": "Tekrar başarısız",
    "UNVERIFIED": "Doğrulanamadı",
    "PARTIAL": "Üç pay yok",
    "EXPIRED": "Bekleme doldu",
    "INVALID_PATH": "Eksik veya kesintili veri",
    "DISCONTINUITY": "Fiyat kopukluğu",
    "history_or_alignment": "Eksik geçmiş",
    "reference_mismatch": "Referans uyuşmuyor",
    "nonfinite": "Geçersiz fiyat",
    "invalid_liquidity": "Eksik hacim",
    "PRICE_CONFLICT": "Fiyat uyuşmuyor",
    "GROSS_SETTLEMENT": "Brüt takas",
    "LOCKED": "Tek fiyat",
    "PENDING": "Bekliyor",
    "CORPORATE_OR_HALT": "Kurumsal işlem veya duraklama",
    "EXIT_UNVERIFIED": "Çıkış belirsiz",
    "CAPACITY": "Yetersiz eşleşme",
    "MISSING": "Eksik veri",
    "ABSTAIN": "Çekimser",
    "CASH": "Nakit",
    "OPEN_UNVERIFIED": "Açılış belirsiz",
    "daily_excess": "Günlük fark",
    "relative_20": "20 seans göreli güç",
    "down_hit_rate": "Düşüşte pozitiflik",
    "down_excess": "Düşüşte endeks farkı",
    "volume_ratio": "Hacim oranı",
    "not_positive_today": "Pozitif gün",
    "not_fresh": "Güncel veri yok",
    "liquidity": "Likidite",
    "corporate_action_or_anomaly": "Fiyat anomalisi",
    "NEAR": "İlk üçün dışında",
    "BELOW_CAP": "Liste sınırı",
    "BASE": "İlk üç",
    "UNKNOWN": "Gerekçe kayıtsız",
    "COLLECTING": "Veri birikiyor",
    "SHADOW": "Gölge izleme",
    "RESEARCH_ONLY": "Araştırma",
    "INSUFFICIENT_CLASSES": "Yetersiz sınıf örneği",
}


def tr(v):
    return LABELS.get(v, v)


def pct(v):
    return "—" if v is None else f"{100 * v:+.2f}%".replace(".", ",")


def navigate():
    st.session_state.xt_navigation = "Araştırma"
    st.session_state.qh_research = "Karar denetimi"
    st.session_state.feedback_part = "Ana seçimler"


def brief(read, expected):
    s = read("feedback.json")
    if not s:
        return
    if s["day"] != expected or read("feedback_error.json"):
        st.warning("Yeni karar denetimi bekleniyor. Son kayıt " + s["day"])
    else:
        b = s["groups"]["1"]["base"]
        st.caption(
            f"Karar denetimi · {len(s['days'])} kapanış · {b['valid']}/{b['total']} ana seçim ölçüldü · "
            f"İlk seans ortalaması {pct(b['net'])} · Bekleyen {s['states'].get('PENDING', 0)} · "
            f"Ölçüm dışı {b['total'] - b['valid'] - s['states'].get('PENDING', 0)}"
        )
    st.button("Seçimleri ve kaçan fırsatları incele", on_click=navigate, key="feedback_link")


@st.cache_data(max_entries=3, show_spinner=False)
def details(folder, day, seen):
    return list(ledger(Path(folder), day, seen, limit=5))


def result(r, h, d):
    v = r["outcomes"].get(h, {})
    return (
        pct(v["net"])
        if "net" in v
        else tr(v.get("status", "PENDING" if window(r["day"], h)[-1] > d else "MISSING"))
    )


def show(read, root, expected):
    st.subheader("Karar denetimi")
    options = [
        "Ana seçimler",
        "Diğer adaylar",
        "Filtreler",
        "Sepetler",
        "Öğrenme",
        "Mutabakat",
        "Sınır adayları",
    ]
    section = st.radio("İnceleme", options, horizontal=True, key="feedback_part")
    from decision_watch_view import show as show_watch, verified
    from ui_kit_xtony import number

    if section == "Mutabakat":
        st.caption(
            "Her beş seanslık dönem 100.000 TL ile başlar. İşlem başına risk sınırı %0,5, "
            "pay ağırlığı en çok %10, hacim sınırı önceki medyanın %1’i. Tam lot ve iki yönde "
            "binde bir gider uygulanır. Stop iki ATR uzaklıktadır. Brüt takas ve tek fiyatta "
            "gün içi işlem varsayılmaz. Açılış ve stop fiyatından gerçekleşme garanti edilemez."
        )
        w = verified(read, expected)
        if w and w["cash"]["status"] == "PROXY":
            v = w["cash"]
            st.write(f"**Son beş seans · {v['start']} – {v['end']}**")
            st.metric("100.000 TL ile kontrol hesabı", number(v["balance"]) + " TL", pct(v["net"]))
            st.caption(
                f"{v['orders']} işlem · {number(v['fees'])} TL maliyet · {len(v['excluded'])} kayıt dışarıda. Orijinal emirler ve risk duraklamaları korunur. Stop gerçekleşmesi varsayımdır."
            )
            st.dataframe(
                [
                    {
                        "Seans": t["day"],
                        "Günlük fark (TL)": number(t["pnl"]),
                        "Bakiye (TL)": number(t["balance"]),
                    }
                    for t in v["daily"]
                ],
                hide_index=True,
                width="stretch",
            )
            if v["excluded"]:
                st.write("**İlk defterde yer alan ve kontrol hesabına girmeyen işlemler**")
                st.dataframe(
                    [
                        {
                            "Seans": x["day"],
                            "Hisse": x["symbol"],
                            "İlk sonuç (TL)": x["original"],
                            "Gerekçe": tr(x["reason"]),
                        }
                        for x in v["excluded"]
                    ],
                    hide_index=True,
                    width="stretch",
                )
        else:
            st.warning("Son beş seansın mutabakatı tamamlanmadı.")
        st.divider()
        historical_check(read, number)
        original_files(root)
        return
    s = read("feedback.json")
    if not s:
        st.info("İlk denetim bekleniyor.")
        return
    if s["day"] != expected or read("feedback_error.json") or s["issues"]:
        st.warning("Son denetimde eksik veya eski kanıt var. Kesim günü " + s["day"])
    try:
        rows = details(str(root / "feedback_v1"), s["day"], s["seen"])
    except Exception:
        st.error("Karar ve sonuç kayıtları eşleşmedi. Hesap durduruldu.")
        return
    if len({r["day"] for r in rows}) != len(s["days"]) or not rows:
        st.error("Eksik karar kaydı")
        return
    st.caption(
        f"{min(s['days'])} – {s['day']} · Kapanışta ilk üç · Ertesi açılış · Her yönde binde bir maliyet"
    )
    if section == "Sınır adayları":
        show_watch(read, verified(read, expected))
        return
    h = st.selectbox(
        "Ölçüm ufku", list(HORIZONS), format_func=lambda n: f"{n} seans", key="feedback_h"
    )
    m = s["groups"][str(h)]
    a, b, c = st.columns(3)
    a.metric("İlk üç", pct(m["base"]["net"]))
    b.metric("Diğer sıralılar", pct(m["others"]["net"]))
    c.metric("Ölçülen ana seçim", f"{m['base']['valid']} / {m['base']['total']}")
    st.caption(
        f"Diğer sıralılarda {m['others']['valid']} / {m['others']['total']} gözlem ölçüldü. "
        "Geçerli hisse gözlemlerinin basit ortalaması. Nakit, stop ve lot içeren sanal hesap ayrı izlenir. Günlük bülten emir sırasını kanıtlamaz."
    )
    if section in options[:2]:
        day = st.selectbox("Karar tarihi", ["Tümü"] + list(reversed(s["days"])), key="feedback_day")
        source = [r for r in rows if day in ("Tümü", r["day"])]
        if section == options[0]:
            chosen = [r for r in source if r["selected"]]
        else:
            what = st.selectbox(
                "Aday grubu", ["Sıralı", "Tek filtre", "Tüm elenenler", "Tüm evren"]
            )
            chosen = [
                r
                for r in source
                if not r["selected"]
                and (
                    (what == "Sıralı" and r.get("rank"))
                    or (what == "Tek filtre" and len(r["failed"]) == 1)
                    or (what == "Tüm elenenler" and r["failed"])
                    or what == "Tüm evren"
                )
            ]
        tab = []
        for r in sorted(chosen, key=lambda x: (x["day"], x.get("rank", 9999))):
            pts = r.get("points", {})
            y = r["outcomes"].get(h, {})
            reason = " · ".join(tr(k) for k in r["failed"]) or tr(r["status"])
            if r["selected"] and pts:
                reason = " + ".join(tr(k) for k in sorted(pts, key=pts.get, reverse=True)[:2])
            tab.append(
                {
                    "Tarih": r["day"],
                    "Hisse": r["symbol"].split(".")[0],
                    "Sıra": r.get("rank"),
                    "Puan": r.get("score"),
                    "Net": result(r, h, s["day"]),
                    "Gerekçe": reason,
                    "Açılış": y.get("open"),
                    "XU100": pct(y.get("bm")),
                    "Fark (yp)": round(100 * y["excess"], 2) if "net" in y else None,
                    "MAE": pct(y.get("mae")),
                    "MFE": pct(y.get("mfe")),
                    **{str(n) + "G": result(r, n, s["day"]) for n in HORIZONS},
                    "Model": r["model"],
                    "Rejim": r["regime"],
                    "Kayıt": r["source"],
                }
            )
        if tab:
            st.dataframe(tab, hide_index=True, width="stretch")
            st.download_button(
                "Kararları ve sonuçları indir",
                json.dumps(chosen, ensure_ascii=False),
                "xtony-kararlar.json",
                "application/json",
            )
        else:
            st.info("Bu grupta kayıt yok.")
        st.caption(
            "Önceki arşivlerde gerekçesi eksik hisselere sonradan puan atanmadı. Brüt takaslı aynı gün işlemleri ve tek fiyatlı açılışlar getiriye katılmaz."
        )
    elif section == "Filtreler":
        st.dataframe(
            [
                {
                    "Filtre": tr(x["gate"]),
                    "Elenen": x["count"],
                    "Tek engel": x["sole"],
                    "Ölçülen": x["valid"],
                    "Pozitif": x.get("wins"),
                    "Negatif": x.get("losses"),
                    "Yanlış eleme": pct(x.get("rejection_error")),
                    "Ort. katkı": pct(x.get("contribution")),
                    "MAE": pct(x.get("mae")),
                }
                for x in m["filters"]
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Katkı, yalnız bu filtreye takılan ölçülebilir hisselerin ortalama net getirisinin ters işaretlisidir. Eksik arşivde yalnız adı kaydedilenler sayılır."
        )
    elif section == "Sepetler":
        st.caption(
            "100.000 TL, eşit nakit dilimleri, tam lot. Kısıtlı giriş payı nakitte bekler. Çıkış belirsizse tüm sepet ölçüm dışında kalır."
        )
        tab = [
            {
                "Karar": x["day"],
                "Sepet": x["key"],
                "Üye": x["size"],
                "İşlem": x["active"],
                "Net": pct(x["net"]),
                "Durum": tr(x["status"]),
                "Hisseler": ", ".join(z.split(".")[0] for z in x["symbols"]),
            }
            for x in s["baskets"]
            if x["h"] == h
        ]
        if tab:
            st.dataframe(tab, hide_index=True, width="stretch")
            st.dataframe(
                [{k: v for k, v in x.items() if k != "h"} for x in s["rank"] if x["h"] == h],
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Rank IC ölçülebilen hisselerde hesaplanır. Eksik hisse varsa sıra kaydırılmaz. NDCG için tüm listenin ölçülmesi gerekir."
            )
        else:
            st.info("Bu ufuk henüz dolmadı.")
    elif section == "Öğrenme":
        l = s["learning"]
        st.write(tr(l["status"]) + f" · {l['days']} etiketli gün · {l['labels']} gözlem")
        st.progress(
            min(l["days"] / l["requires"], 1.0), text=f"İlk sınama için en az {l['requires']} gün"
        )
        st.caption(
            "60 eğitim, 20 doğrulama, 20 örneklem dışı gün ve iki ayırma günü. Eski arşivlerden alınan etiketler ancak sisteme girişlerinden sonra kullanılabilir."
        )
        for line in s["hypotheses"]:
            st.write("• " + line)
        st.write(
            f"Gölge model ile {s['forward']['paired']} ortak gün ölçüldü. Otomatik terfi kapalı."
        )
        if "oos" in l:
            st.json(l)
        study = read("feedback_replay_dec2026.json")
        if study:
            st.write("Ayrı tarihsel sınama · L2 lojistik model")
            st.caption(
                "Bugünkü evrenin ham fiyat geçmişi kullanıldı. Kurumsal işlem içeren yollar çıkarıldı. İleri sayaçlara katılmaz."
            )
            st.dataframe(
                [
                    {
                        "Bölüm": name,
                        "Başlangıç": p["start"],
                        "Bitiş": p["end"],
                        "Ortak seans": p["n"],
                        "Ana": pct(p["base"]),
                        "Aday": pct(p["trial"]),
                        "Fark (yp)": round(p["delta"] * 100, 3) if p["delta"] is not None else None,
                    }
                    for name, p in [
                        ("Doğrulama", study["validation"]),
                        ("Örneklem dışı", study["oos"]),
                    ]
                ],
                width="stretch",
                hide_index=True,
            )


def historical_check(read, number):
    a = read("audit_dec2026.json")
    if a:
        st.write("21–25 Aralık 2026 · Sanal hesap mutabakatı")
        left, right = st.columns(2)
        left.metric(
            "Özgün sanal hesap",
            number(a["daily"][-1]["Kayıtlı bakiye"]) + " TL" if a.get("daily") else "—",
            pct(a["legacy"]),
        )
        right.metric("100.000 TL ile kontrol hesabı", number(a["balance"]) + " TL")
        st.caption(
            "İlk defter 18 Aralık kapanışındaki 100.246,57 TL ile başlar. "
            "Kontrol hesabı 100.000 TL ile başlar ve lotları yeniden hesaplar. "
            "Günlük fark sütunu kontrol hesabının o seanstaki kazanç veya kaybını gösterir."
        )
        st.caption(
            "21 Aralık işlemleri 18 Aralık listesine dayanır. 25 Aralık listesinin hedef seansı 28 Aralık. Brüt takas nedeniyle kontrol hesabına girmeyen iki DMRGD işlemi özgün defterde duruyor."
        )
        st.dataframe(a["daily"], width="stretch", hide_index=True)
        st.dataframe(a["orders"], width="stretch", hide_index=True)
        st.caption(
            "Stop fiyatı günlük en düşük değere göre varsayıldı. Açılış ve kapanışta emir gerçekleşmesi garanti edilemez."
        )



def original_files(root):
    """Pass committed public JSON files through verbatim, independent of page selections."""
    st.write("**Kaynak dosyaları**")
    st.caption("Dosyalar tüm kayıtları ve özgün hassasiyeti korur. Ekrandaki yuvarlama ve seçimler dosyaları etkilemez.")
    files = (
        ("league.json", "Sanal hesaplar ve emirler"),
        ("history.json", "Sepet geçmişi"),
        ("audit_dec2026.json", "Aralık mutabakatı"),
        ("feedback.json", "Karar özeti"),
        ("decision_watch.json", "İzleme ve kontrol hesabı"),
        ("boundary_history.json", "Geçmiş deney"),
    )
    with st.container(horizontal=True, gap="small"):
        for filename, title in files:
            try:
                data = (Path(root) / filename).read_bytes()
            except OSError:
                st.warning(f"{filename} kaynağına ulaşılamadı.")
                continue
            st.download_button(
                title, data, file_name=filename, mime="application/json",
                key="source_" + filename, on_click="ignore",
            )
    st.markdown(
        "[Tüm karar, piyasa ve sonuç kayıtları](https://github.com/ardayamacz/tony-quant-max/tree/main/output/xtony/feedback_v1)"
        " · [Hesap yöntemi](https://github.com/ardayamacz/tony-quant-max/blob/main/docs/karar-denetimi.md)"
    )


UI_VERSION = "9.9.0"
