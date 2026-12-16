"""Streamlit strategy league with stability shortlist, regime leaders, and risk/stress analytics."""
import pandas as pd
import streamlit as st

from portfolio_analytics_xtony import (
    analyze_portfolio_correlations,
    compute_portfolio_metrics,
    pareto_frontier,
    stress_test_portfolio,
)
from stats_reliability_xtony import build_strategy_reliability_card


from ui_kit_xtony import number, pct, render_kpi_strip, short_date


def tr(v):
    return f"{number(v)} TL" if isinstance(v, (float, int)) else "—"


def selection_details(d, k, account):
    cs = d.get("cohorts", [])
    if cs:
        day = st.selectbox("Kayıtlı seçim tarihi", [c["session"] for c in cs[::-1]])
        cohort = next(c for c in cs if c["session"] == day)
        syms = cohort["strategies"].get(k, [])
        st.write("Seçilen hisseler · " + (", ".join(x.removesuffix(".IS") for x in syms) if syms else "Aday yok"))
        if k.startswith("CANDLE"):
            st.caption("Bir sonraki kapanış teyidinden sonraki açılış beklenir.")
        if k.startswith("REGIME_"):
            st.caption("Sinyal seansı rejimi: " + cohort.get("setup_regime", "UNKNOWN"))

    with st.expander("İşlemler ve risk denetimi"):
        if account["orders"]:
            st.dataframe(pd.DataFrame(account["orders"]), hide_index=True, width="stretch")
        if account["sessions"]:
            st.dataframe(pd.DataFrame(account["sessions"]), hide_index=True, width="stretch")
        st.json(account["review"])
        st.json(account["rules"])

def view(d):
    st.subheader("Strateji ligi")
    st.caption("Her strateji ayrı bir sanal hesapta aynı risk ve maliyet kurallarıyla izlenir.")
    if not d or not d.get("accounts"):
        st.info("İlk lig kaydı henüz üretilmedi.")
        return

    accounts = d["accounts"]
    rows = d["scoreboard"]
    ready = [r for r in rows if r.get("evidence") == "PRELIMINARY_ONLY"]

    render_kpi_strip([
        dict(label="Sanal hesap", value=len(accounts)),
        dict(label="İlk bakiye", value=number(accounts["BASE"]["initial_cash"], 0) + " ₺"),
        dict(label="Seçim günü", value=len(d.get("cohorts", []))),
        dict(label="Ön incelemeye hazır", value=len(ready)),
    ])
    st.caption(f"Son kayıt · {short_date(d.get('as_of'))}")
    if not any(a.get("sessions") or a.get("blocked") or a.get("orders") for a in accounts.values()):
        st.write("İlk seans bekleniyor")
        st.caption("Hesapların getirileri ilk seans tamamlanınca görünecek. Şimdilik her stratejinin seçtiği hisseleri inceleyebilirsin.")
        k = st.selectbox("Strateji hesabı", list(accounts))
        if k == "BASE":
            st.caption("BASE hesabı kapanış radarının ilk üç adayını izler.")
        else:
            st.caption(d.get("definitions", {}).get(k, ""))
        selection_details(d, k, accounts[k])
        with st.expander("Lig yöntemi ve eleme kriterleri"):
            st.write(d.get("policy", ""))
        return

    # 1. Stability shortlist & Pareto frontier
    with st.expander("İstikrarlı stratejiler ve risk karşılaştırması", expanded=False):
        shortlist = d.get("stability_shortlist") or []
        if not shortlist:
            from walk_forward_xtony import filter_surviving_portfolios

            shortlist = filter_surviving_portfolios(
                [
                    dict(
                        strategy=r["strategy"],
                        sessions=r["days"],
                        net_return=r["total_net"],
                        max_drawdown=r["max_drawdown"],
                    )
                    for r in rows
                    if r.get("evidence") == "PRELIMINARY_ONLY"
                ]
            )
        if shortlist:
            st.dataframe(pd.DataFrame(shortlist), hide_index=True, width="stretch")
        else:
            st.info("60 ortak seans ve istikrar eşiğini geçen strateji henüz yok.")

        pareto = pareto_frontier(rows, return_key="total_net", dd_key="max_drawdown")
        if pareto:
            st.write("Pareto-Optimal Stratejiler (En düşük düşüşe karşı en yüksek getiri)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Strateji": p["strategy"],
                            "Toplam %": round(p["total_net"] * 100, 2),
                            "Maks. Düşüş %": round(p["max_drawdown"] * 100, 2),
                            "Seans": p["days"],
                        }
                        for p in pareto[:10]
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

    # 2. Regime Leaders (DOWN / FLAT / UP)
    reg_leaders = d.get("regime_leaders", {})
    if reg_leaders:
        with st.expander("Piyasa yönüne göre sıralama", expanded=False):
            cols = st.columns(3)
            for idx, reg_key in enumerate(("DOWN", "FLAT", "UP")):
                with cols[idx]:
                    st.markdown(f"**{reg_key} Rejimi**")
                    items = reg_leaders.get(reg_key, [])
                    if items:
                        st.dataframe(pd.DataFrame(items[:5]), hide_index=True, width="stretch")
                    else:
                        st.caption("Yeterli aktif seans yok.")

    if not ready:
        st.info("Henüz yeterli ileri gözlem yok; kazanan strateji ilan edilmiyor.")

    cat = st.selectbox("Strateji grubu", ["Tümü", "Orijinal 10", "Tek gösterge", "Kombinasyon", "Piyasa rejimi"])
    market = st.selectbox("Karşılaştırma rejimi", ["Tümü", "Negatif BIST (tüm)", "DOWN ≤ -%0,25", "FLAT ±%0,25", "UP ≥ +%0,25"])

    def accept(k):
        return (
            cat == "Tümü"
            or (cat == "Tek gösterge" and k.startswith("IND:"))
            or (cat == "Kombinasyon" and k.startswith("PAIR_"))
            or (cat == "Piyasa rejimi" and k.startswith("REGIME_"))
            or (cat == "Orijinal 10" and not k.startswith(("IND:", "PAIR_", "REGIME_")))
        )

    subset = [r for r in rows if accept(r["strategy"])]
    labels = {"DOWN ≤ -%0,25": "DOWN", "FLAT ±%0,25": "FLAT", "UP ≥ +%0,25": "UP"}
    result = []
    for r in subset:
        q = r["down"] if market == "Negatif BIST (tüm)" else (r["regimes"][labels[market]] if market in labels else {})
        result.append(
            {
                "Strateji": r["strategy"],
                "Durum": r["status"],
                "Kanıt": r["evidence"],
                "Sermaye": r["equity"],
                "Toplam %": 100 * r["total_net"],
                "Maks. düşüş %": 100 * r["max_drawdown"],
                "Seans": q.get("days", r["days"]),
                "İşlemli seans": q.get("trading_days", r["active_days"]),
                "Rejim ort. net": pct(q.get("mean_net")),
                "Rejim pozitif oranı": pct(q.get("positive_rate")),
                "Ortak düşüş seansı": r["common_down_days"],
                "BASE farkı (düşüş)": pct(r["common_down_difference"]),
            }
        )
    st.dataframe(
        pd.DataFrame(result),
        hide_index=True,
        width="stretch",
        column_config={
            "Sermaye": st.column_config.NumberColumn(format="%.2f TL"),
            "Toplam %": st.column_config.NumberColumn(format="%.3f"),
            "Maks. düşüş %": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    if not subset:
        return

    k = st.selectbox("Strateji hesabı incele", [r["strategy"] for r in subset])
    account = accounts[k]
    base = accounts["BASE"]
    st.caption(d.get("definitions", {}).get(k, ""))

    a, b, c = st.columns(3)
    a.metric("Sanal özsermaye", tr(account["equity"]))
    b.metric("Net getiri", pct(account["equity"] / account["initial_cash"] - 1))
    c.metric("Kapanan işlem", len(account["orders"]))

    if account.get("blocked"):
        st.warning("Eksik veri nedeniyle durdu: " + str(account["blocked"]))
    if account.get("review", {}).get("paused_after"):
        st.warning("Yeni sanal tahsis durduruldu: " + account["review"]["paused_after"])

    def curve(acc, name):
        return pd.Series({r["day"]: r["equity"] for r in acc["sessions"]}, dtype=float, name=name)

    chart = pd.concat([curve(account, k), curve(base, "BASE referans")], axis=1)
    if not chart.empty:
        st.line_chart(chart)
    else:
        st.info("İlk işlem seansı henüz tamamlanmadı.")

    # Advanced Risk, Reliability & Stress Testing Panel for selected strategy
    sess_list = account.get("sessions", [])
    if len(sess_list) >= 10:
        ret_s = pd.Series([s["net_return"] for s in sess_list], dtype=float).to_numpy()
        with st.expander(f"Gelişmiş Risk, Güvenilirlik & Stres Testi ({k})", expanded=False):
            metrics = compute_portfolio_metrics(ret_s)
            if metrics.get("status") == "OK":
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Sharpe / Sortino", f"{metrics['sharpe']} / {metrics['sortino']}")
                m2.metric("Calmar / Omega", f"{metrics['calmar']} / {metrics['omega']}")
                m3.metric("Maks. DD Süresi", f"{metrics['max_dd_duration_bars']} seans")
                m4.metric("VaR %95 / ES %95", f"{pct(metrics['var_95'])} / {pct(metrics['es_95'])}")
            rel = build_strategy_reliability_card(ret_s, n_trials=len(accounts))
            st.caption(f"Güvenilirlik Kartı: {rel.get('label')} ({rel.get('status')})")
            stress = stress_test_portfolio(ret_s)
            if stress.get("status") == "OK":
                st.caption(stress["note"])
                st.dataframe(pd.DataFrame(stress["scenarios"]), hide_index=True, width="stretch")

    # Correlation & Clustering across top strategies
    with st.expander("Portföy Korelasyon & Kümeleme Analizi", expanded=False):
        ret_dict = {}
        for name, acc in list(accounts.items())[:30]:
            s_rows = acc.get("sessions", [])
            if len(s_rows) >= 15:
                s_eq = pd.Series({x["day"]: float(x["net_return"]) for x in s_rows})
                ret_dict[name] = s_eq.dropna()
        if len(ret_dict) >= 2:
            ret_df = pd.DataFrame(ret_dict).dropna(how="all")
            corr_res = analyze_portfolio_correlations(ret_df)
            if corr_res.get("status") == "OK":
                st.caption(f"İncelenen portföy: {corr_res['n_portfolios']} · Küme sayısı: {corr_res['n_clusters']}")
                if corr_res["duplicate_pairs"]:
                    st.dataframe(pd.DataFrame(corr_res["duplicate_pairs"][:10]), hide_index=True, width="stretch")
                else:
                    st.info("0.85 eşiği üzerinde neredeyse özdeş portföy çifti bulunmadı.")
        else:
            st.info("Korelasyon analizi için yeterli ortak seans henüz oluşmadı.")


    selection_details(d, k, account)

    st.subheader("Hisse × strateji performansı")
    stats = d.get("stock_stats", [])
    if stats:
        sym = st.selectbox("Hisse", sorted({r["symbol"] for r in stats}))
        sr = [r for r in stats if r["symbol"] == sym]
        st.dataframe(
            pd.DataFrame([
                {
                    "Strateji": r["strategy"],
                    "İşlem": r["trades"],
                    "Düşüş işlemi": r["down_trades"],
                    "Ort. net": pct(r["mean_net"]),
                    "Pozitif": pct(r["hit_rate"]),
                    "Düşüş ort.": pct(r["down_mean"]),
                    "Düşüşte pozitif": pct(r["down_hit"]),
                    "Kanıt": r["evidence"],
                }
                for r in sr
            ]),
            hide_index=True,
            width="stretch",
        )
        st.caption("Aynı hisse ve gün farklı stratejilerde tekrar edebilir; bağımsız örnek sayılmaz.")
    else:
        st.info("Henüz hisse bazında gerçekleşmiş sanal işlem yok.")
    with st.expander("Lig yöntemi ve eleme kriterleri"):
        st.write(d.get("policy", ""))
