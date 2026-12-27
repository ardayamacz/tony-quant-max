"""XTONY scoring comparison, experimental IC weights, walk-forward combo survivors, and forward observations."""
import pandas as pd
import streamlit as st
from table_view import dataframe

from ui_kit_xtony import pct as percent, short_date


def pct(v):
    return percent(v, 3)


LABELS = {
    "resilience": "Düşüş dayanıklılığı",
    "relative": "Göreli güç",
    "trend": "Trend",
    "risk": "Risk dayanıklılığı",
    "liquidity": "Likidite",
    "volume": "Hacim",
}

def metrics(rows):
    return pd.DataFrame([
        {
            "Model": r.get("rule", r.get("name", "")),
            "Ortak seans": r.get("common"),
            "Düşüş": r.get("down"),
            "Aktif": r.get("active"),
            "Ort. net": pct(r.get("mean")),
            "Düşüşte net": pct(r.get("down_mean")),
            "Düşüşte pozitif": pct(r.get("down_hit")),
            "BASE farkı": pct(r.get("diff")),
            "Düşüşte BASE farkı": pct(r.get("down_diff")),
        }
        for r in rows
    ])

def view(d, replay, usage, leaderboard_v82=None):
    st.subheader("Puanlama ve optimizasyon laboratuvarı")
    st.caption("Puan, başarı olasılığı değildir. Eski sıralama korunuyor; yeni mutlak puanlar ve IC ağırlıkları deneyseldir.")

    if d and d.get("status") != "ERROR":
        st.caption("Seans · " + short_date(d.get("session")))
        weights = d.get("weights", {})
        if weights:
            dataframe(pd.DataFrame(weights).rename(index=LABELS) * 100, width="stretch")

        # Experimental Spearman IC Suggested Weights
        exp_w = d.get("experimental_suggested_weights", {})
        if exp_w:
            with st.expander("Deneysel Spearman IC Ağırlık Önerisi (%50 Regularizasyon)", expanded=True):
                st.caption(f"Durum: {exp_w.get('status')} · Geçerli seans: {exp_w.get('valid_sessions', 0)} · Üretim değişti mi: {exp_w.get('production_changed', False)}")
                if exp_w.get("suggested_weights"):
                    w_rows = [
                        {
                            "Bileşen": LABELS.get(k, k),
                            "Mevcut %": round(float(weights.get("BALANCED", {}).get(k, 0)) * 100, 1) if weights.get("BALANCED") else None,
                            "Önerilen (Deneysel) %": round(float(v) * 100, 1),
                            "Ortalama Spearman IC": round(float(exp_w.get("feature_ic", {}).get(k, 0)), 4) if exp_w.get("feature_ic") else None,
                        }
                        for k, v in exp_w["suggested_weights"].items()
                    ]
                    dataframe(pd.DataFrame(w_rows), hide_index=True, width="stretch")

        choices = d.get("current", {})
        if choices:
            k = st.selectbox("Puanlama modeli", list(choices), index=list(choices).index("BALANCED") if "BALANCED" in choices else 0)
            dataframe(
                pd.DataFrame([{"Hisse": r["symbol"], "Puan": r["score"], **{LABELS.get(c, c): v for c, v in r["components"].items()}} for r in choices[k]]),
                hide_index=True,
                width="stretch",
            )

        m = d.get("macro_context", {})
        if m:
            st.caption("Makro deney modeli: " + str(m.get("variant")) + " · " + m.get("note", ""))
        h = d.get("history", {})
        st.subheader("Tarihsel test · eğitim / dış dönem")
        st.caption(h.get("note", ""))
        if h.get("outer_summary"):
            dataframe(metrics([dict(v, name=k + " seans") for k, v in h["outer_summary"].items()]), hide_index=True, width="stretch")

        with st.expander("Tüm parametre ve çıkış deneyleri"):
            st.caption("Bu bölüm tarihsel keşiftir; en yüksek geçmiş sonuç otomatik seçilmez.")
            if h.get("historical"):
                dataframe(metrics(h["historical"]), hide_index=True, width="stretch")
            if h.get("outer_folds"):
                dataframe(pd.DataFrame(h["outer_folds"]), hide_index=True, width="stretch")

        f = d.get("forward", {})
        st.subheader("Gerçek ileri gözlemler")
        st.caption(f.get("note", ""))
        if f.get("scores"):
            dataframe(metrics([dict(v, name=k) for k, v in f["scores"].items()]), hide_index=True, width="stretch")
        st.caption(f"Dondurulmuş seçim: {f.get('frozen', 0)} · Tamamlanan seans: {f.get('observed', 0)} · Kapsam: {d.get('coverage', {}).get('eligible_today', 0)} güncel uygun hisse")
    else:
        st.info("Puan araştırma çıktısı henüz hazır değil.")

    st.subheader("83.253 kombinasyonun tarihsel tekrarı & Walk-Forward")
    if replay and (replay.get("finalists") is not None or replay.get("walk_forward_survivors") is not None):
        st.caption(f"Eğitim: {replay.get('train_days')} seans · Sonraki test: {replay.get('test_days')} seans · Son kayıt: {short_date(replay.get('as_of'))}")
        wf_surv = replay.get("walk_forward_survivors", [])
        if wf_surv:
            st.write("Walk-Forward Elemesini Geçen Kombinasyonlar")
            dataframe(pd.DataFrame(wf_surv), hide_index=True, width="stretch")
        rows = []
        for z in replay.get("finalists", []):
            a, b = z["train"], z["test"]
            rows.append({
                "Kombinasyon": " + ".join(a["indicators"]),
                "Eğitim düşüş farkı": pct(a["paired_down_difference"]),
                "Test düşüş farkı": pct(b["paired_down_difference"]),
                "Test düşüşte pozitif": pct(b["down_positive_rate"]),
                "Test ortak": b["common"],
                "Test ortak düşüş": b["common_down"],
            })
        if rows:
            dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("Eğitim kriterlerini geçen aday yok.")
    else:
        st.info("Tarihsel kombinasyon tekrarı henüz hazır değil.")

    if leaderboard_v82 and leaderboard_v82.get("diverse_leaders"):
        with st.expander("V8.2 Çeşitlilik & FDR Filtreli Kombinasyon Liderleri", expanded=True):
            st.caption(f"Toplam test edilen kural: {leaderboard_v82.get('total_trials', 0):,} · FDR hayatta kalan: {leaderboard_v82.get('fdr_survivors', 0)} · {leaderboard_v82.get('p_value_note', '')}")
            dataframe(
                pd.DataFrame([
                    {
                        "Kombinasyon": " + ".join(x.get("indicators", [])),
                        "Test Ort. %": round(float(x["mean_net"]) * 100, 3) if isinstance(x.get("mean_net"), (int, float)) else None,
                        "Walk-Forward": x.get("walk_forward_status", "—"),
                        "Kalite Puanı": x.get("quality_score"),
                        "FDR Anlamlı": "Evet" if x.get("fdr_significant") else "Hayır",
                    }
                    for x in leaderboard_v82["diverse_leaders"]
                ]),
                hide_index=True,
                width="stretch",
            )

    with st.expander("Kaynak ve kullanım kontrolü"):
        st.link_button("BIST resmi günlük bültenleri", "https://borsaistanbul.com/veriler/pay-piyasasi-verileri/bulten-verileri")
        st.caption("Bağımsız fiyat doğrulaması kısmi; ikinci tam OHLCV sağlayıcısı yok.")
        if usage:
            st.json(usage)
        st.link_button("GitHub kullanım ve bütçe", "https://github.com/settings/billing")
