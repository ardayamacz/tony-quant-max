"""Read-only presentation. Account events and research samples stay separate."""
from feedback_store import read
from sade_blocks import breakdown, totals
from sade_liquidity import PAIR, results, forward_exclusions
from ui_kit_xtony import number, pct, short_date


def show_blocks(health, summary, paper):
    import streamlit as st

    try:
        check = totals(health)
        groups = breakdown(health, summary, paper)
        if health.get("account_counts", check) != check:
            raise ValueError("account totals disagree")
    except (ValueError, KeyError, TypeError, AttributeError):
        st.warning("Lig ve referans aynı kapanış için doğrulanamadı. Neden dağılımı bekliyor.")
        return
    labels = {"AUCTION_CAPACITY": "Eşleşen lot yetersiz", "EXIT_UNVERIFIED": "Çıkış teyitsiz"}
    rows = []
    for event in groups:
        reason, _, ticker = event["reason"].partition(" ")
        rows.append({"Blokaj günü": short_date(event["day"]), "Pay": ticker.removesuffix(".IS") or "—",
                     "Neden": labels.get(reason,reason), "Lig":event["league"],
                     "Referans":event["reference"], "Toplam": event["league"]+event["reference"]})
    st.table(rows)


def show_exclusions(book):
    import streamlit as st

    try:
        picks = forward_exclusions(book)
    except (ValueError, TypeError, KeyError):
        st.warning("Eşleşme filtresinin tekil etkisi doğrulanamadı.")
        return
    def labels(key):
        return ", ".join(f'{x["symbol"].removesuffix(".IS")} ({x["matches"]}/20)'
                         for x in picks[key]) or "yok"
    st.caption(f'İlk beşten yalnızca 18/20 ile elenenler · {labels("removed")} · '
               f'Yerine girenler · {labels("added")}')


def show_liquidity(h):
    import streamlit as st

    st.subheader("18/20 eşleşme filtresinin etkisi")
    try:
        report = results(read(PAIR))
        stat = report["results"][str(h)]
    except (ValueError, TypeError, KeyError, OSError, EOFError):
        st.warning("Eşleşme karşılaştırması doğrulanamadı.")
        return
    if not report["same_panel"]:
        note = ("SADE-1 getiri ve kısıt özetleri aynı." if stat["reproduced"]
                else "SADE-1 özeti ilk ölçümden farklı.")
        st.caption("Yeni veri setinin SHA-256 değeri ilk çalışmadan farklı. " + note +
                   " Filtrenin etkisi yalnız bu örneklemin içinde hesaplandı.")
    table = []
    for key,label in (("control","Filtre kapalı"), ("strict","18/20")):
        counts = stat["all"][key]
        pairs, price = stat["paired"][key], stat["prices"][key]
        table.append({"Kural": label, "Seçim": counts["n"], "Kapasite engeli": counts["capacity"],
                      "Teyitsiz eşleşme": counts["auction"], "Brüt": counts["gross"],
                      "VBTS eksik": counts["pending"], "Ortak gün": pairs["n"],
                      "Ham":pct(pairs.get("raw")), "Net 5 bp":pct(pairs.get("net5")),
                      "Net 10 bp":pct(pairs.get("net10")), "Net 15 bp":pct(pairs.get("net15")),
                      "DSR (tüm test)": number(price["dsr"],4)})
    st.dataframe(table, hide_index=True, width="stretch")
    delta = stat["paired_delta"]
    if delta is not None:
        st.caption(f'18/20 ile ortak günlerde net değişim · {number(delta*100,3)} yüzde puan '
                   '(tek yönde 10 bp kayma, komisyon sıfır).')
    eliminated = stat["test"]["removed"]
    st.caption(f'{h} seans · Engeller tüm tarihsel seçimlerde, getiriler iki tam sepetin bulunduğu '
               f'örtüşmeyen test günlerinde ölçüldü. {stat["changed"]} ortak günde sepet değişti. '
               f'{stat["no_signal"]} test gününde filtre seçim bırakmadı. '
               f'DSR ilk 114 ve 3 kontrol olmak üzere {report["trials"]} ölçüme dayanır.')
    st.caption(f'Testte elenen {eliminated["n"]} seçimden {eliminated["no_known_block"]} tanesinde '
               f'VBTS dışında bilinen engel yok. Bunların {eliminated["positive_no_known_block"]} tanesinde '
               '10 bp kayma sonrası fiyat getirisi pozitif. İşlem gerçekleşmesi doğrulanmadı.')
