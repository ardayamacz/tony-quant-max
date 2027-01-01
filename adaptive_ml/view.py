"""Read only the small derived view. No model runtime, training or market fetch in Streamlit."""

import json

import streamlit as st

from . import AREA, VERSION

GATES = {
    "down_hit_rate": "Düşüşte pozitiflik",
    "daily_excess": "Günlük endeks farkı",
    "relative_20": "20 seanslık endeks farkı",
    "down_excess": "Düşüşte endeks farkı",
    "not_positive_today": "Pozitif kapanış",
    "BELOW_TOP_3": "İlk üçün dışında",
}


def fmt(x):
    return "—" if x is None else ("%" + f"{x * 100:.2f}").replace(".", ",")


def show(read, expected):
    st.subheader("Makine öğrenmesi")
    data = read(f"{AREA}/status.json")
    if not data or data.get("version") != VERSION or data.get("promoted") is not False:
        st.info("Doğrulanmış ML raporu bekleniyor.")
        return
    h = data["history"]
    day = data["day"]
    current = day == expected and data["run"] == read("feedback.json").get("run")
    st.caption(f"Araştırma · SHADOW · {day} kapanışı · Hedef seans {data['target']}")
    if not current:
        st.warning("Güncel kapanışla eşleşme yok. Son rapor yalnız geçmiş incelemesi için gösteriliyor.")
    a, b, c = st.columns(3)
    a.metric("Tamamlanan karar günü", f"{h['days']} / {data['needs']}")
    b.metric("Eğitim etiketi", f"{h['labels']:,}".replace(",", "."))
    c.metric("İleri seçim günü", data["comparison"]["decisions"])
    if data["status"] == "COLLECTING":
        st.progress(min(1.0, h["days"] / data["needs"]))
        st.info(
            f"İlk eğitim için en az {data['needs'] - h['days']} uygun karar günü daha gerekiyor. "
            "60 gün eğitim, 20 gün doğrulama, 20 gün son test ve iki ara gün ayrılıyor."
        )
    elif data["status"] == "WAITING_FOR_FIT":
        st.info("Haftalık eğitim için yeterli zamanında etiket ve iki sonuç sınıfı bekleniyor.")
    elif data["status"] == "NO_CANDIDATES":
        st.info("Kısıtları geçen hisse yok. Bu seansta seçim yapılmadı.")
    st.write(
        "L2 lojistik regresyon ve LightGBM Ranker aynı aday havuzunu sıralar. "
        "BASE-3 ve BIRLESIK-1 kararları korunur. Otomatik model değişikliği veya emir iletimi yoktur."
    )
    if current and data["picks"]:
        st.markdown("#### İlk beş")
        for name, rows in data["picks"].items():
            st.markdown(f"**{name}**")
            if rows:
                st.dataframe(
                    [
                        {
                            "Sıra": i,
                            "Hisse": r["symbol"].removesuffix(".IS"),
                            "Model skoru": round(r["score"], 5),
                            "Öne çıkan katkılar": ", ".join(
                                f"{k} {v:+.3f}" for k, v in r["drivers"].items()
                            ),
                        }
                        for i, r in enumerate(rows, 1)
                    ],
                    hide_index=True,
                )
        st.caption(
            "Modellerin skor ölçekleri farklıdır. Katkılar modelin ham skorundadır. "
            "Herhangi bir hisse için getiri garantisi vermez."
        )
    st.markdown("#### İleri sonuçlar")
    comparison = data["comparison"]
    if comparison["summary"]:
        horizon = st.selectbox("Seans sayısı", [1, 2, 3, 5, 10, 20], key="adaptive_h")
        st.dataframe(
            [
                {
                    "Model": r["model"],
                    "Referans": r["reference"],
                    "Eşleşen gün": r["n"],
                    "Net": fmt(r["net"]),
                    "Referans net": fmt(r["base"]),
                    "İsabet": fmt(r["hit"]),
                    "Endeks farkı (puan)": None if r["excess"] is None else round(r["excess"] * 100, 3),
                    "Azami düşüş": fmt(r["drawdown"]),
                    "Dışarıda kalanlar": ", ".join(f"{k} {v}" for k, v in r["skipped"].items()),
                }
                for r in comparison["summary"]
                if r["h"] == horizon
            ],
            hide_index=True,
        )
        with st.expander("Aylık karşılaştırma · İlk seans"):
            if comparison["monthly"]:
                st.dataframe(
                    [
                        {
                            "Ay": r["month"],
                            "Model": r["model"],
                            "Referans": r["reference"],
                            "Gün": r["n"],
                            "Net": fmt(r["net"]),
                            "Referans net": fmt(r["base"]),
                            "İsabet": fmt(r["hit"]),
                        }
                        for r in comparison["monthly"]
                    ],
                    hide_index=True,
                )
            else:
                st.caption("Tam eşleşme bekleniyor.")
    else:
        st.caption("Henüz karşılaştırılabilir ileri seçim yok. Geçmiş testler bu sayaca eklenmez.")
    st.caption(
        "İlk üç BASE-3 ile, ilk beş BIRLESIK-1 ile aynı tarihlerde karşılaştırılır. "
        "Her hisse için 10.000 TL, tam lot ve her yönde binde bir gider varsayılır."
    )
    with st.expander("Öğrenme verisi ve kaçan fırsatlar"):
        st.caption(
            "Etiketler, fiyat hareketini ve işlem kapasitesini ölçer. VBTS kısıtları ileri sepet hesabında ayrıca denetlenir."
        )
        st.write(
            f"Uygun sonuçların {h['selected']} tanesi BASE-3 seçimi, "
            f"{h['labels'] - h['selected']} tanesi diğer hisselerdir. "
            f"Bekleyen hisse sonucu sayısı {h['counts'].get('PENDING', 0)}."
        )
        if h["filters"]:
            st.dataframe(
                [
                    {
                        "Filtre": GATES.get(k, k),
                        "Gözlem": x["observed"],
                        "Net pozitif ve endeks üstü": x["won"],
                        "Net zararda": x["lost"],
                    }
                    for k, x in h["filters"].items()
                ],
                hide_index=True,
            )
        st.caption("Bir hisse birden çok filtreden kalabilir. Satırlar toplanamaz.")
        if data.get("eligible") is not None:
            st.caption(f"Son kapanışta {data['eligible']} aday likidite ve işlem kontrollerini geçti.")
        st.json(h["counts"])
        if data["fit"]:
            st.json(data["fit"]["audit"])
        st.download_button(
            "Araştırma raporunu indir",
            json.dumps(data, ensure_ascii=False, indent=2),
            file_name=f"xtony-ml-{day}.json",
            mime="application/json",
        )
