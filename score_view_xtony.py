"""XTONY scoring comparison, experimental IC weights, walk-forward combo survivors, and forward observations."""
import pandas as pd
import streamlit as st

from ui_kit_xtony import pct, short_date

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
            "Ort. net": pct(r.get("mean"), 3),
            "Düşüşte net": pct(r.get("down_mean"), 3),
            "Düşüşte pozitif": pct(r.get("down_hit"), 3),
            "BASE farkı": pct(r.get("diff"), 3),
            "Düşüşte BASE farkı": pct(r.get("down_diff"), 3),
        }
        for r in rows
    ])

def view(d, replay, usage):
    st.subheader("Puan karşılaştırması")
    st.caption("Deneysel puanlar hisseleri karşılaştırmak içindir. Başarı olasılığı göstermez ve radardaki sırayı değiştirmez.")

    if d and d.get("status") != "ERROR":
        st.caption(short_date(d.get("session")))
        weights = d.get("weights", {})
        if weights:
            with st.expander("Modellerin puan ağırlıkları (%)"):
                st.dataframe(pd.DataFrame(weights).rename(index=LABELS) * 100, width="stretch")

        # Experimental Spearman IC Suggested Weights
        exp_w = d.get("experimental_suggested_weights", {})
        if exp_w:
            with st.expander("Deneysel ağırlıklar nasıl hesaplanıyor?", expanded=False):
                st.caption("Her bileşenin sıralaması ile sonraki getiri arasındaki ilişki en az 30 geçerli seansta ölçülür. Deneysel ağırlıklarda mevcut modelin payı %50’dir.")
                suggested = exp_w.get("suggested_weights") or exp_w.get("weights", {})
                if suggested:
                    w_rows = [
                        {
                            "Bileşen": LABELS.get(k, k),
                            "Mevcut %": round(float(weights.get("BALANCED", {}).get(k, 0)) * 100, 1) if weights.get("BALANCED") else None,
                            "Önerilen (Deneysel) %": round(float(v) * 100, 1),
                            "Geçerli seans": exp_w.get("ic_sessions", {}).get(k),
                            "Ortalama Spearman IC": round(float(exp_w.get("feature_ic", {}).get(k, 0)), 4) if exp_w.get("feature_ic") else None,
                        }
                        for k, v in suggested.items()
                    ]
                    st.dataframe(pd.DataFrame(w_rows), hide_index=True, width="stretch")

        choices = d.get("current", {})
        if choices:
            k = st.selectbox("Puanlama modeli", list(choices), index=list(choices).index("BALANCED") if "BALANCED" in choices else 0)
            st.dataframe(
                pd.DataFrame([{"Hisse": r["symbol"], "Puan": r["score"], **{LABELS.get(c, c): v for c, v in r["components"].items()}} for r in choices[k]]),
                hide_index=True,
                width="stretch",
            )

        m = d.get("macro_context", {})
        if m:
            st.caption("Makro göstergeye göre izlenen model · " + str(m.get("variant") or "—"))
        h = d.get("history", {})
        st.subheader("Geçmiş dönem testi")
        st.caption("Model geçmiş verilerle seçilir ve sonraki dönemde sınanır. Bugünkü hisse listesi kullanılır. Çok günlük test dönemleri örtüşebilir.")
        if h.get("outer_summary"):
            st.dataframe(metrics([dict(v, name=k + " seans") for k, v in h["outer_summary"].items()]), hide_index=True, width="stretch")

        with st.expander("Geçmiş sonuçlar ve test dönemleri"):
            st.caption("Bu bölüm tarihsel keşiftir; en yüksek geçmiş sonuç otomatik seçilmez.")
            if h.get("historical"):
                st.dataframe(metrics(h["historical"]), hide_index=True, width="stretch")
            if h.get("outer_folds"):
                st.dataframe(pd.DataFrame(h["outer_folds"]), hide_index=True, width="stretch")

        f = d.get("forward", {})
        st.subheader("Kayıtlı seçimlerin takibi")
        st.caption("Yayımlandığı gün kaydedilen seçimler, sonraki seansın açılışı ile kapanışı arasında sanal olarak izlenir.")
        if f.get("scores") and f.get("observed"):
            st.dataframe(metrics([dict(v, name=k) for k, v in f["scores"].items()]), hide_index=True, width="stretch")
        st.caption(f"Dondurulmuş seçim: {f.get('frozen', 0)} · Tamamlanan seans: {f.get('observed', 0)} · Kapsam: {d.get('coverage', {}).get('eligible_today', 0)} güncel uygun hisse")
    else:
        st.info("Puan araştırma çıktısı henüz hazır değil.")

    st.subheader("Gösterge kombinasyonları")
    if replay and (replay.get("finalists") is not None or replay.get("walk_forward_survivors") is not None):
        st.caption(f"Eğitim: {replay.get('train_days')} seans · Sonraki test: {replay.get('test_days')} seans · Son kayıt: {replay.get('as_of')}")
        wf_surv = replay.get("walk_forward_survivors", [])
        if wf_surv:
            st.write("Dönemsel testleri geçen kombinasyonlar")
            st.dataframe(pd.DataFrame(wf_surv), hide_index=True, width="stretch")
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
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("Eğitim kriterlerini geçen aday yok.")
    else:
        st.info("Tarihsel kombinasyon tekrarı henüz hazır değil.")

    with st.expander("Kaynak ve kullanım kontrolü"):
        st.link_button("BIST resmi günlük bültenleri", "https://borsaistanbul.com/veriler/pay-piyasasi-verileri/bulten-verileri")
        st.caption("Bağımsız fiyat doğrulaması kısmi; ikinci tam OHLCV sağlayıcısı yok.")
        if usage:
            st.json(usage)
        st.link_button("GitHub kullanım ve bütçe", "https://github.com/settings/billing")
