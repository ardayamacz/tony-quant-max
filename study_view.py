"""Small Streamlit views over precomputed private reports."""

import pandas as pd
import streamlit as st
from table_view import dataframe
from ui_kit_xtony import number, short_date, pct as percent

LABELS = {
    "resilience": "Düşüş dayanıklılığı",
    "relative": "Göreli güç",
    "trend": "Trend",
    "risk": "Düşük risk",
    "liquidity": "Likidite",
    "volume": "Hacim",
}
PATTERNS = {
    "bull_engulf": "Boğa yutan",
    "bear_engulf": "Ayı yutan",
    "bull_hammer": "Çekiç",
    "bear_star": "Kayan yıldız",
    "bull_cont": "Üç yükselen mum",
    "bear_cont": "Üç düşen mum",
    "bull_inside": "Yükselişte iç mum",
    "bear_inside": "Düşüşte iç mum",
}


def pct(x):
    return percent(x, 3)


def detail(item, radar, scores, league):
    sym = item["symbol"]
    session = radar["session"]
    scores = scores if scores.get("session") == session else {}
    model = next(
        (
            q
            for q in scores.get("current", {}).get("BALANCED", [])
            if q["symbol"] == sym
        ),
        {},
    )
    with st.expander("Puanın bileşenleri ve strateji seçimleri", expanded=True):
        left, right = st.columns(2)
        left.metric("Göreli puan", f"{number(item['score'], 1)} / 100")
        right.metric("Mutlak kalite", f"{number(model['score'], 1)} / 100" if model else "—")
        n = radar["eligible_count"]
        st.caption(
            f"Sıralama {n} adayın günlük ve 20 seanslık göreli getirisine, düşüş performansına ve hacmine dayanır. Puanlar olasılık göstermez."
        )
        if n < 5:
            st.warning("Aday sayısı az. Tek aday varsa göreli puan 100 olur.")
        weights = scores.get("weights", {}).get("BALANCED", {})
        if model and weights:
            rows = []
            for key, w in weights.items():
                value = model["components"].get(key)
                if value is None:
                    continue
                rows.append(
                    {
                        "Faktör": LABELS.get(key, key),
                        "Puan": value,
                        "Ağırlık (%)": round(w * 100),
                        "Katkı": round(w * value, 2),
                    }
                )
            dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "Mutlak kalite deneysel BALANCED modelinden gelir. Düşük risk puanında yüksek değer daha sınırlı oynaklığa ve betaya karşılık gelir."
            )
        if league.get("as_of") == session:
            matches = [
                k
                for k, syms in league.get("latest_selection", {}).items()
                if sym in syms
            ]
            st.write(f"İlk kayıt sırasında seçen strateji sayısı **{len(matches)}**")
            if matches:
                st.caption(" · ".join(matches))
        tags = []
        for name in scores.get("patterns", {}).get(sym, []):
            label = PATTERNS.get(
                name.removesuffix("_confirmed").removesuffix("_cancelled")
            )
            if label:
                tags.append(
                    label
                    + (
                        " (teyit)"
                        if name.endswith("_confirmed")
                        else " (iptal)"
                        if name.endswith("_cancelled")
                        else " (oluşum)"
                    )
                )
        if tags:
            st.write(" · ".join(tags))
        st.caption(
            "Fiyat eşleşmesi bulundu."
            if item.get("reference_matched")
            else "Bu hisse için aynı seansa ait ikinci kapanış teyidi yok."
        )


def weekly(data):
    if not data:
        return st.info("Haftalık araştırma çıktısı bekleniyor.")
    score = data["score"]
    combo = data["combinations"]
    st.subheader("V7 · Haftalık tarihsel araştırma")
    st.caption(
        f"{short_date(data['from'])} – {short_date(data['as_of'])} · {data['benchmark_sessions']} endeks seansı · Güncel BIST 100 listesi · Revize fiyatlar"
    )
    st.info(
        "Bu sonuçlar kronolojik simülasyonlardan gelir. Geçmiş endeks üyelikleri doğrulanmadı. Üretim puanı değişmedi."
    )
    a, b, c = st.columns(3)
    a.metric("Taranan kural", f"{combo['rules']:,}".replace(",", "."))
    b.metric("Parametre", score["parameters"])
    c.metric("Çıkış modeli", score["exits"])
    h = st.selectbox(
        "Taşıma süresi", list(score["horizons"]), format_func=lambda v: f"{v} seans"
    )
    r = score["horizons"][h]
    start, end, n = r["splits"][-1]
    st.caption(
        f"Dış test sinyalleri {short_date(start)} – {short_date(end)} · {n} olası seans · Sonraki açılış · Her yönde 10 baz puan · En fazla üç adet %10 pozisyon"
    )
    st.caption(
        "Düşüş, ilk işlem gününün önceki kapanışa göre BIST 100 değişimidir. Birden uzun vadelerde sinyal sepetleri örtüşür."
    )
    rows = []
    for name, x in r["outer"].items():
        t = x["test"]
        m = x.get("equal_slots_down", {})
        rows.append(
            {
                "Model": name,
                "Ortak gün": t["common"],
                "Eksik": t["missing"],
                "Nakit": t["cash"],
                "Düşüşte işlemli": t["down_active"],
                "Düşüşte net": pct(t["down_mean"]),
                "İşlemli düşüşte isabet": pct(t["down_trade_hit"]),
                "Tüm günler net": pct(t["mean"]),
                "Eşit pozisyon sayısında fark": pct(m.get("diff")),
                "Örtüşmeyen sepet": x["nonoverlap"]["common"],
            }
        )
    dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "Ortalama net getiriler nakit günlerini içerir. Eksik sonuçlar çiftlerden çıkarılır. Son fark aynı gün ve aynı sayıda BASE pozisyonuyla hesaplanır."
    )
    with st.expander("Doğrulamadan geçen kombinasyonların dış testi"):
        st.caption(
            f"Eğitimde {combo['rules']} kural, doğrulamada {combo['validation_count']} kural. İlk {len(combo['results'])} aday doğrulama sırasındadır. Karşılaştırma göstergesiz likit havuzla yapılır."
        )
        dataframe(
            pd.DataFrame(
                [
                    {
                        "Kural": " · ".join(x["indicators"]),
                        "Koşul": x["operator"],
                        "Ortak gün": x["test"]["common"],
                        "İşlemli düşüş": x["test"]["down_active"],
                        "Düşüşte net": pct(x["test"]["down_mean"]),
                        "Ortalama net": pct(x["test"]["mean"]),
                    }
                    for x in combo["results"]
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if combo.get("matched"):
        with st.expander("Kombinasyonlarda eşit sayıda pozisyonla karşılaştırma"):
            st.caption(
                f"İlk gün endeksin düştüğü ve iki sepetin de ölçülebildiği işlemler · {h} seans. Aynı tarihlerde aynı sayıda pozisyon alan likit havuzla fark gösterilir. Kurallar bir seansa göre seçildi. Diğer vadeler ek incelemedir."
            )
            rows = []
            for rule in combo["matched"]:
                stats = rule["horizons"][str(h)]
                rows.append(
                    {
                        "Kural": " · ".join(rule["indicators"]),
                        "Koşul": rule["operator"],
                        "İşlemli düşüş": stats["active_down"],
                        "Net": pct(stats["down_mean"]),
                        "Pozitif": pct(stats["hit"]),
                        "Eşit ağırlıklı fark": pct(stats["down_diff"]),
                        "Örtüşmeyen düşüş": stats["nonoverlap_down"],
                        "Örtüşmeyen fark": pct(stats["nonoverlap_diff"]),
                    }
                )
            dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        with st.expander("Hisseye göre gösterge araştırması"):
            per = combo["per_stock"]
            st.caption(
                f"Bir seanslık net hisse getirisi · {per['tested_indicator_symbol_pairs']} hisse ve gösterge eşleşmesi. Her hisse için eğitim döneminde tek gösterge seçildi. Düşüş günleri sonuçları az gözlem içerebilir."
            )
            dataframe(
                pd.DataFrame(
                    [
                        {
                            "Hisse": r["symbol"],
                            "Gösterge": r["indicator"],
                            "Eğitim n": r["train"]["n"],
                            "Doğrulama n": r["validation"]["n"],
                            "Doğrulama": pct(r["validation"]["mean"]),
                            "Test n": r["test"]["n"],
                            "Test": pct(r["test"]["mean"]),
                            "Filtresiz hisse": pct(r["test"]["baseline"]),
                        }
                        for r in per["frozen"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
    if data.get("accounts"):
        with st.expander("Sürekli sanal hesapların tarihsel testi"):
            st.caption(
                "Başlangıç 100.000 TL · Gün içi kapanan pozisyonlar · Her hesap ilk çözülemeyen veride durur. Bu simülasyon ileri hesapları değiştirmez."
            )
            dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": k,
                            "İlk gün": x["first"],
                            "Son gün": x["last"],
                            "İşlem": x["trades"],
                            "Bakiye TL": round(x["end_cash"], 2),
                            "Toplam net": pct(x["net"]),
                            "Azami düşüş": pct(x["max_drawdown"]),
                            "İsabet": pct(x["win_rate"]),
                            "Kâr faktörü": x["profit_factor"],
                            "Durduğu gün": x["blocked"][0]["day"]
                            if x["blocked"]
                            else "—",
                        }
                        for k, x in data["accounts"].items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
    with st.expander("Model hataları ve formasyonlar"):
        targets = {
            "beat": "Endeksi geçme",
            "positive": "Net pozitif",
            "down_positive": "Düşüşte net pozitif",
            "net1": "Net getiri",
            "abs_move": "Mutlak hareket",
        }
        dataframe(
            pd.DataFrame(
                [
                    {
                        "Hedef": targets.get(k, k),
                        "Model": v["model"],
                        "Ölçü": v["metric"],
                        "Hata": v["error"],
                        "Eğitim ortalaması hatası": v["null_error"],
                        "Gün": v["days"],
                    }
                    for k, v in data["models"].items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Daha düşük hata daha iyi. Modellerin olasılık çıktıları adaylara yansıtılmaz. Ayı formasyonları uzun pozisyon riskini ölçer."
        )
        dataframe(
            pd.DataFrame(
                [
                    {
                        "Mum": PATTERNS.get(k, k),
                        "Oluşumdan sonra": pct(v["raw"]["mean"]),
                        "Teyit sonrası": pct(v["confirmed"]["mean"]),
                        "Teyit günü sayısı": v["confirmed"]["complete_days"],
                        "İptal": v["cancelled"],
                    }
                    for k, v in data["patterns"].items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )


def warning_label(msg):
    if msg.endswith("unavailable symbols"):
        return msg.split()[0] + " hissede güncel fiyat eksik"
    if msg.endswith("blocked portfolios"):
        return msg.split()[0] + " portföy bekliyor"
    return {
        "Legacy freshness overcount": "Önceki güncellik sayısı düzeltildi",
        "sectors partial or failed": "Sektör verisi eksik",
        "model partial or failed": "Model verisi eksik",
        "No dated external matches": "İkinci kaynak doğrulaması eksik",
        "Partial macro data": "Makro veri eksik",
        "Market ledger date mismatch": "Veri tabanı farklı seansa ait",
        "Score module incomplete": "Puan araştırması eksik",
        "Candidate diagnostic errors": "Aday analizinde hata",
        "Reference mismatch": "Referans fiyat farkı",
        "Missing scores": "Puan dosyası eksik",
    }.get(msg, msg)
