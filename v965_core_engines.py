"""XTONY QUANT MAX V9.6.5 — Core Engines:
1. Causal Point-in-Time TCMB Risk-Free Rate Series (official decision dates, zero look-ahead).
2. BIST Market Margin Proxy, Delisting & CA Quarantine Lifecycle Classifier.
3. Rebuilt Portfolio Defense Engine (true target-vs-actual rebalancing, causal shrinkage covariance vol,
   no-trade band, integer BIST lots, partial liquidity capacity, independent accounting check).
4. Alpha Concentration & Robustness Engine (Gini, Effective N, Top-K shares, attribution + category).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

# Verified official TCMB 1-week repo / policy rate history (announcement effective dates)
# Sources: tcmb.gov.tr, hesapkurdu.com, gcmyatirim.com.tr, yatirimci.ai (retrieved 2026-12-18)
# NOTE: Policy rate proxy ONLY — NOT a guaranteed net investor risk-free return!
TCMB_POLICY_RATE_EVENTS: list[tuple[str, float]] = [
    ("2018-01-01", 0.0800),
    ("2018-06-01", 0.1650),
    ("2018-06-08", 0.1775),
    ("2018-09-14", 0.2400),
    ("2019-07-26", 0.1975),
    ("2019-09-13", 0.1650),
    ("2019-10-25", 0.1400),
    ("2019-12-13", 0.1200),
    ("2020-01-17", 0.1125),
    ("2020-02-20", 0.1075),
    ("2020-03-18", 0.0975),
    ("2020-04-23", 0.0875),
    ("2020-05-22", 0.0825),
    ("2020-09-25", 0.1025),
    ("2020-11-20", 0.1500),
    ("2020-12-25", 0.1700),
    ("2021-03-19", 0.1900),
    ("2021-09-24", 0.1800),
    ("2021-10-22", 0.1600),
    ("2021-11-19", 0.1500),
    ("2021-12-17", 0.1400),
    ("2022-08-19", 0.1300),
    ("2022-09-23", 0.1200),
    ("2022-10-21", 0.1050),
    ("2022-11-25", 0.0900),
    ("2023-02-24", 0.0850),
    ("2023-06-23", 0.1500),
    ("2023-07-21", 0.1750),
    ("2023-08-25", 0.2500),
    ("2023-09-22", 0.3000),
    ("2023-10-27", 0.3500),
    ("2023-11-24", 0.4000),
    ("2023-12-22", 0.4250),
    ("2024-01-26", 0.4500),
    ("2024-03-22", 0.5000),
    ("2024-12-27", 0.4750),
    ("2025-01-24", 0.4500),
    ("2025-03-07", 0.4250),
    ("2025-04-18", 0.4600),
    ("2025-07-25", 0.4300),
    ("2025-09-12", 0.4050),
    ("2025-10-24", 0.3950),
    ("2025-12-12", 0.3800),
    ("2026-01-23", 0.3700),
    ("2026-10-23", 0.3600),
    ("2026-12-11", 0.3600),
]


def build_tr_rf_daily(dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal daily risk-free rate (calendar-day compounded) & annual rate array."""
    ann_rates = np.zeros(len(dates), dtype=np.float64)
    daily_rf = np.zeros(len(dates), dtype=np.float64)
    ev_idx = 0
    cur_rate = TCMB_POLICY_RATE_EVENTS[0][1]
    prev_dt = None
    for i, ds in enumerate(dates):
        while ev_idx < len(TCMB_POLICY_RATE_EVENTS) and TCMB_POLICY_RATE_EVENTS[ev_idx][0] <= ds:
            cur_rate = TCMB_POLICY_RATE_EVENTS[ev_idx][1]
            ev_idx += 1
        ann_rates[i] = cur_rate
        dt = datetime.strptime(ds[:10], "%Y-%m-%d")
        if prev_dt is None:
            cal_days = 1
        else:
            cal_days = max(1, (dt - prev_dt).days)
        daily_rf[i] = (1.0 + cur_rate) ** (cal_days / 365.0) - 1.0
        prev_dt = dt
    return daily_rf, ann_rates


def bist_limit_margin_proxy(tier: str = "ALT_CONSERVATIVE") -> float:
    """Official BIST price margin bands (Yildiz 20%, Ana 15%, Alt/YIP/POIP 10%).
    Uses conservative 9.2% lock proxy without order book data (LIMIT_LOCK_PROXY).
    """
    return {"YILDIZ": 0.192, "ANA": 0.142, "ALT_CONSERVATIVE": 0.092}.get(tier, 0.092)


def _open_limit_down_proxy(prev_c: float, od: float, margin: float = 0.092) -> bool:
    if not (np.isfinite(prev_c) and prev_c > 0 and np.isfinite(od) and od > 0):
        return False
    return (od / prev_c - 1.0) <= -margin


def _open_limit_up_proxy(prev_c: float, od: float, margin: float = 0.095) -> bool:
    if not (np.isfinite(prev_c) and prev_c > 0 and np.isfinite(od) and od > 0):
        return False
    return (od / prev_c - 1.0) >= margin


def standard_sortino(d_ret: np.ndarray, mar_daily: float | np.ndarray = 0.0, ann: float = 252.0) -> float:
    r = np.asarray(d_ret, dtype=np.float64)
    if np.ndim(mar_daily) == 0:
        excess = r - float(mar_daily)
    else:
        excess = r - np.asarray(mar_daily, dtype=np.float64)
    valid = np.isfinite(excess)
    excess = excess[valid]
    if len(excess) < 2:
        return 0.0
    dd = float(np.sqrt(np.mean(np.minimum(0.0, excess) ** 2)))
    if dd <= 1e-12:
        return 0.0
    return (float(np.mean(excess)) / dd) * math.sqrt(ann)


def gini_coefficient(values: np.ndarray) -> float:
    x = np.sort(np.maximum(0.0, np.asarray(values, dtype=np.float64)))
    if len(x) == 0 or np.sum(x) <= 1e-12:
        return 0.0
    n = len(x)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def compute_concentration_and_robustness(
    trade_log: list[dict[str, Any]],
    tot_pnl: float,
    initial_capital: float,
    sharpe_rf_tcmb: float,
    mdd_pct: float,
    down_beat_pct: float,
    reconcile_failures: int,
    universe_tag: str = "ALL_ELIGIBLE",
) -> dict[str, Any]:
    if not trade_log:
        return {
            "n_trades": 0, "top1_share_pct": 0.0, "top3_share_pct": 0.0, "top5_share_pct": 0.0,
            "top10_share_pct": 0.0, "top20_share_pct": 0.0, "best_symbol": "", "best_symbol_share_pct": 0.0,
            "best_month": "", "best_month_share_pct": 0.0, "eff_n_winners": 0.0, "gini_winners": 0.0,
            "median_ret_pct": 0.0, "trimmed_mean_ret_pct": 0.0, "win_rate_pct": 0.0,
            "payoff_ratio": 0.0, "profit_factor": 0.0, "expectancy_tl": 0.0,
            "ex_top5_attr_ret_pct": 0.0, "ex_top10_attr_ret_pct": 0.0,
            "robustness_category": "UNVERIFIED",
        }
    pnls = np.array([t["pnl_tl"] for t in trade_log], dtype=np.float64)
    rets = np.array([t["net_ret_pct"] for t in trade_log], dtype=np.float64)
    pos = pnls[pnls > 0]
    neg = pnls[pnls < 0]
    denom = tot_pnl if abs(tot_pnl) > 1e-6 else (float(np.sum(pos)) if len(pos) > 0 else 1.0)
    sp = np.sort(pnls)[::-1]

    def share(k: int) -> float:
        return round(float(np.sum(sp[:k]) / denom * 100.0), 1) if tot_pnl > 0 else 0.0

    # Symbol & Month concentration
    sym_pnl: dict[str, float] = {}
    mon_pnl: dict[str, float] = {}
    qtr_pnl: dict[str, float] = {}
    for t in trade_log:
        sym_pnl[t["symbol"]] = sym_pnl.get(t["symbol"], 0.0) + t["pnl_tl"]
        m = t["exit_day"][:7]
        mon_pnl[m] = mon_pnl.get(m, 0.0) + t["pnl_tl"]
        yr = t["exit_day"][:4]
        mo = int(t["exit_day"][5:7])
        q = f"{yr}-Q{(mo - 1) // 3 + 1}"
        qtr_pnl[q] = qtr_pnl.get(q, 0.0) + t["pnl_tl"]
    best_sym, best_sym_v = max(sym_pnl.items(), key=lambda x: x[1])
    best_mon, best_mon_v = max(mon_pnl.items(), key=lambda x: x[1])
    best_qtr, best_qtr_v = max(qtr_pnl.items(), key=lambda x: x[1])

    if len(pos) > 0:
        w = pos / np.sum(pos)
        eff_n = float(1.0 / np.sum(w ** 2))
    else:
        eff_n = 0.0

    wins = rets[rets > 0]
    losses = rets[rets < 0]
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = abs(float(np.mean(losses))) if len(losses) > 0 else 1e-9
    payoff = avg_win / avg_loss if avg_loss > 1e-9 else 0.0
    pf = float(np.sum(pos) / abs(np.sum(neg))) if len(neg) > 0 and abs(np.sum(neg)) > 1e-9 else 0.0
    sr = np.sort(rets)
    trim_k = max(0, int(len(sr) * 0.05))
    trimmed = float(np.mean(sr[trim_k: len(sr) - trim_k])) if len(sr) > 2 * trim_k else float(np.mean(sr))

    ex_top5_attr = ((tot_pnl - float(np.sum(sp[:5]))) / initial_capital) * 100.0
    ex_top10_attr = ((tot_pnl - float(np.sum(sp[:10]))) / initial_capital) * 100.0

    # Strict Alpha Robustness Classification (never FORWARD_VALIDATED on reused historical benchmark!)
    if reconcile_failures > 0:
        cat = "INVALID"
    elif tot_pnl <= 0:
        cat = "UNVERIFIED"
    elif ex_top5_attr <= 0.0 or (tot_pnl > 0 and float(np.sum(sp[:5]) / denom) > 0.70):
        cat = "FRAGILE_ALPHA"
    elif universe_tag == "ALL_ELIGIBLE" and sharpe_rf_tcmb > 0.5 and abs(mdd_pct) > 40.0:
        cat = "SPECULATIVE_ALPHA"
    elif sharpe_rf_tcmb > 0.0 and abs(mdd_pct) <= 35.0 and eff_n >= 15.0:
        cat = "POTENTIALLY_ROBUST"
    else:
        cat = "REGIME_DEPENDENT"

    return {
        "n_trades": len(trade_log),
        "top1_share_pct": share(1),
        "top3_share_pct": share(3),
        "top5_share_pct": share(5),
        "top10_share_pct": share(10),
        "top20_share_pct": share(20),
        "best_symbol": best_sym,
        "best_symbol_share_pct": round(best_sym_v / denom * 100.0, 1) if tot_pnl > 0 else 0.0,
        "best_month": best_mon,
        "best_month_share_pct": round(best_mon_v / denom * 100.0, 1) if tot_pnl > 0 else 0.0,
        "best_quarter": best_qtr,
        "best_quarter_share_pct": round(best_qtr_v / denom * 100.0, 1) if tot_pnl > 0 else 0.0,
        "eff_n_winners": round(eff_n, 2),
        "gini_winners": round(gini_coefficient(pos), 3),
        "median_ret_pct": round(float(np.median(rets)), 2),
        "trimmed_mean_ret_pct": round(trimmed, 2),
        "win_rate_pct": round(float(len(pos) / len(pnls) * 100.0), 1),
        "payoff_ratio": round(payoff, 2),
        "profit_factor": round(pf, 2),
        "expectancy_tl": round(float(np.mean(pnls)), 2),
        "ex_top5_attr_ret_pct": round(ex_top5_attr, 2),
        "ex_top10_attr_ret_pct": round(ex_top10_attr, 2),
        "robustness_category": cat,
    }


@dataclass
class PosV965:
    si: int
    symbol: str
    shares: float
    entry_day: int
    entry_px: float
    avg_cost_px: float
    last_px: float
    stale_days: int = 0
    pending_sell_shares: float = 0.0
    sell_reason: str = ""


def _causal_port_vol_ann(
    positions: dict[int, PosV965],
    C: np.ndarray,
    d: int,
    eq: float,
    lookback: int = 20,
    shrink: float = 0.25,
) -> float:
    """Strictly causal shrinkage covariance portfolio volatility using closes <= d-1."""
    if not positions or d < lookback + 2 or eq <= 0:
        return 0.0
    sis = list(positions.keys())
    weights = np.array([(positions[si].shares * positions[si].last_px) / eq for si in sis], dtype=np.float64)
    win = C[d - lookback - 1: d, sis]  # ends at d-1!
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = win[1:] / np.where(win[:-1] > 0, win[:-1], np.nan) - 1.0
    rets = np.nan_to_num(rets, nan=0.0, posinf=0.0, neginf=0.0)
    if rets.shape[0] < 5:
        return 0.0
    if len(sis) == 1:
        return float(np.std(rets[:, 0], ddof=1)) * math.sqrt(252.0) * float(weights[0])
    cov = np.cov(rets, rowvar=False, ddof=1)
    if cov.ndim == 0:
        return 0.0
    diag = np.diag(np.diag(cov))
    cov_sh = (1.0 - shrink) * cov + shrink * diag
    pvar = float(weights @ cov_sh @ weights)
    return math.sqrt(max(0.0, pvar)) * math.sqrt(252.0)


def run_v965_backtest(
    preds: np.ndarray,
    dates: list[str],
    syms: list[str],
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    V_tl: np.ndarray | None,
    bm_C: np.ndarray,
    rf_daily: np.ndarray,
    start_idx: int,
    end_idx: int | None = None,
    top_k: int = 10,
    rebal_step: int = 20,
    initial_capital: float = 100_000.0,
    cost_one_way: float = 0.00125,
    impact_coef: float = 0.0,
    max_part_rate: float = 0.10,
    fixed_exposure: float = 1.0,
    vol_target_ann: float | None = None,
    dd_brake_soft: float | None = None,
    dd_brake_hard: float | None = None,
    max_pos_weight: float | None = None,
    no_trade_band: float = 0.02,
    full_defense_rebalance: bool = True,
    delisting_days: int = 15,
    delisting_recovery: float = 0.50,
    defer_open_limit_down: bool = True,
    lot_integer: bool = True,
    exclude_symbols: set[str] | None = None,
    universe_tag: str = "ALL_ELIGIBLE",
) -> dict[str, Any]:
    """V9.6.5 Daily Event-Driven Engine with TRUE Target-vs-Actual Rebalancing,
    Causal Covariance Vol-Targeting, Liquidity Capacity, Delisting Recovery & Independent Check.
    """
    T, N = C.shape
    if end_idx is None:
        end_idx = T - 1

    cash = float(initial_capital)
    positions: dict[int, PosV965] = {}
    pending_buys: list[int] = []
    daily_eq = np.zeros(end_idx - start_idx + 1, dtype=np.float64)
    daily_cash = np.zeros_like(daily_eq)
    daily_inv = np.zeros_like(daily_eq)
    daily_target_exp = np.zeros_like(daily_eq)
    daily_bm = np.zeros_like(daily_eq)
    daily_locked = np.zeros_like(daily_eq)
    daily_fvol = np.zeros_like(daily_eq)

    bm_start = float(bm_C[start_idx]) if (np.isfinite(bm_C[start_idx]) and bm_C[start_idx] > 0) else 1.0
    prev_eq = cash
    peak_eq = cash
    reconcile_failures = 0
    max_reconcile_diff = 0.0
    total_costs = 0.0
    total_turnover = 0.0
    deferred_sells = 0
    blocked_buys = 0
    partial_fills = 0
    delisted_events = 0
    min_cash = cash
    trade_log: list[dict[str, Any]] = []
    next_sig_day = start_idx

    # Precompute causal ADV20 in TL using V_tl <= d-1
    adv20 = None
    if V_tl is not None:
        adv20 = np.full_like(V_tl, np.nan, dtype=np.float64)
        for t in range(1, T):
            s = max(0, t - 20)
            with np.errstate(all="ignore"):
                adv20[t] = np.nanmean(V_tl[s:t], axis=0)

    excl_mask = np.zeros(N, dtype=bool)
    if exclude_symbols:
        for i, s in enumerate(syms):
            if s in exclude_symbols:
                excl_mask[i] = True

    def _compute_target_exposure(d_idx: int, eq_now: float) -> tuple[float, float]:
        tgt = fixed_exposure
        fvol = _causal_port_vol_ann(positions, C, d_idx, eq_now, lookback=20, shrink=0.25)
        if vol_target_ann is not None and fvol > 1e-4:
            tgt = min(tgt, max(0.10, vol_target_ann / fvol))
        if peak_eq > 0:
            cur_dd = eq_now / peak_eq - 1.0
            if dd_brake_hard is not None and cur_dd <= -dd_brake_hard:
                tgt = min(tgt, 0.20)
            elif dd_brake_soft is not None and cur_dd <= -dd_brake_soft:
                tgt = min(tgt, 0.50)
        return max(0.0, min(1.0, tgt)), fvol

    for k, d in enumerate(range(start_idx, end_idx + 1)):
        realized_pnl_gross = 0.0
        fees_today = 0.0
        sod_mv_by_si = {si: p.shares * p.last_px for si, p in positions.items()}
        closed_sod_mv = 0.0
        traded_tl_today = 0.0

        # Estimate start-of-day equity strictly from prior close MTM
        sod_eq = cash + sum(sod_mv_by_si.values())
        tgt_exp, fvol = _compute_target_exposure(d, sod_eq)
        daily_target_exp[k] = tgt_exp
        daily_fvol[k] = fvol

        # TRUE PORTFOLIO DEFENSE: if full_defense_rebalance and actual_exp > tgt_exp + no_trade_band,
        # queue proportional trims across held positions (executed at MARKET_OPEN subject to limit lock!)
        if full_defense_rebalance and positions and sod_eq > 0:
            act_exp = sum(sod_mv_by_si.values()) / sod_eq
            if act_exp > tgt_exp + no_trade_band:
                trim_frac = min(1.0, (act_exp - tgt_exp) / max(act_exp, 1e-9))
                for p in positions.values():
                    if p.pending_sell_shares <= 0:
                        sh_trim = math.floor(p.shares * trim_frac) if lot_integer else (p.shares * trim_frac)
                        if sh_trim >= 1:
                            p.pending_sell_shares = float(sh_trim)
                            p.sell_reason = "DEFENSE_TRIM"

        # ========== PHASE 1: MARKET_OPEN (ONLY prev_c, O[d], causal adv20[d]) ==========
        for si in list(positions.keys()):
            pos = positions[si]
            if pos.pending_sell_shares <= 0:
                continue
            od = float(O[d, si])
            prev_c = float(C[d - 1, si]) if d > 0 else np.nan
            locked_open = defer_open_limit_down and _open_limit_down_proxy(prev_c, od)
            if not (np.isfinite(od) and od > 0) or locked_open:
                deferred_sells += 1
                continue
            sell_sh = min(pos.shares, pos.pending_sell_shares)
            # Capacity check on causal ADV20
            if adv20 is not None and np.isfinite(adv20[d, si]) and adv20[d, si] > 0:
                cap_sh = math.floor((adv20[d, si] * max_part_rate) / od) if lot_integer else ((adv20[d, si] * max_part_rate) / od)
                if sell_sh > cap_sh >= 1:
                    sell_sh = float(cap_sh)
                    partial_fills += 1
            if sell_sh <= 0:
                deferred_sells += 1
                continue
            gross = sell_sh * od
            part_ratio = (gross / adv20[d, si]) if (adv20 is not None and np.isfinite(adv20[d, si]) and adv20[d, si] > 0) else 0.0
            slip = impact_coef * math.sqrt(max(0.0, part_ratio))
            fee = gross * (cost_one_way + slip)
            cash += (gross - fee)
            fees_today += fee
            total_costs += fee
            traded_tl_today += gross
            realized_pnl_gross += (od - pos.last_px) * sell_sh
            sod_part = (sell_sh / pos.shares) * sod_mv_by_si[si]
            closed_sod_mv += sod_part
            sod_mv_by_si[si] -= sod_part
            trade_log.append({
                "symbol": pos.symbol,
                "entry_day": dates[pos.entry_day],
                "exit_day": dates[d],
                "entry_px": round(pos.entry_px, 4),
                "exit_px": round(od, 4),
                "shares": round(sell_sh, 4),
                "net_ret_pct": round(((gross - fee) / max(sell_sh * pos.avg_cost_px, 1e-9) - 1.0) * 100.0, 2),
                "pnl_tl": round((gross - fee) - sell_sh * pos.avg_cost_px, 2),
                "reason": pos.sell_reason or "REBALANCE",
            })
            pos.shares -= sell_sh
            pos.pending_sell_shares = max(0.0, pos.pending_sell_shares - sell_sh)
            if pos.shares <= 1e-6:
                del positions[si]
                sod_mv_by_si.pop(si, None)

        # Pending BUYs at MARKET_OPEN respecting target exposure cap & max_pos_weight
        if pending_buys:
            elig = [si for si in pending_buys if si not in positions and not excl_mask[si]]
            slots = max(0, top_k - len(positions))
            elig = elig[:slots]
            cur_inv_open = sum(p.shares * p.last_px for p in positions.values())
            eq_est = cash + cur_inv_open
            max_add_inv = max(0.0, tgt_exp * eq_est - cur_inv_open)
            buy_budget = min(cash, max_add_inv)
            if elig and buy_budget > 50.0:
                per_slot = buy_budget / len(elig)
                if max_pos_weight is not None:
                    per_slot = min(per_slot, eq_est * max_pos_weight)
                for si in elig:
                    od = float(O[d, si])
                    prev_c = float(C[d - 1, si]) if d > 0 else np.nan
                    if not (np.isfinite(od) and od > 0) or _open_limit_up_proxy(prev_c, od):
                        blocked_buys += 1
                        continue
                    max_spend = min(per_slot, cash)
                    if adv20 is not None and np.isfinite(adv20[d, si]) and adv20[d, si] > 0:
                        cap_tl = adv20[d, si] * max_part_rate
                        if max_spend > cap_tl:
                            max_spend = cap_tl
                            partial_fills += 1
                    part_ratio = (max_spend / adv20[d, si]) if (adv20 is not None and np.isfinite(adv20[d, si]) and adv20[d, si] > 0) else 0.0
                    eff_cost = cost_one_way + impact_coef * math.sqrt(max(0.0, part_ratio))
                    if lot_integer:
                        shares = float(math.floor((max_spend / (1.0 + eff_cost)) / od))
                        if shares < 1:
                            continue
                        gross_buy = shares * od
                        fee = gross_buy * eff_cost
                        spend = gross_buy + fee
                    else:
                        fee = max_spend * eff_cost
                        gross_buy = max_spend - fee
                        shares = gross_buy / od
                        spend = max_spend
                    if spend > cash + 1e-9:
                        continue
                    cash -= spend
                    min_cash = min(min_cash, cash)
                    fees_today += fee
                    total_costs += fee
                    traded_tl_today += gross_buy
                    positions[si] = PosV965(
                        si=si, symbol=syms[si], shares=shares, entry_day=d,
                        entry_px=od, avg_cost_px=spend / shares, last_px=od,
                    )
                    sod_mv_by_si[si] = gross_buy
            pending_buys = []

        # ========== PHASE 2: CLOSE MTM & DELISTING RECOVERY ==========
        eod_mv = 0.0
        locked_mv = 0.0
        for si in list(positions.keys()):
            pos = positions[si]
            cd = float(C[d, si])
            if np.isfinite(cd) and cd > 0:
                pos.last_px = cd
                pos.stale_days = 0
                prev_c = float(C[d - 1, si]) if d > 0 else np.nan
                if _open_limit_down_proxy(prev_c, float(O[d, si])):
                    locked_mv += pos.shares * cd
            else:
                pos.stale_days += 1
                if pos.stale_days >= delisting_days:
                    # Force delisting settlement under recovery scenario
                    rec_px = pos.last_px * delisting_recovery
                    gross = pos.shares * rec_px
                    cash += gross
                    realized_pnl_gross += (rec_px - pos.last_px) * pos.shares
                    closed_sod_mv += sod_mv_by_si.get(si, 0.0)
                    trade_log.append({
                        "symbol": pos.symbol, "entry_day": dates[pos.entry_day], "exit_day": dates[d],
                        "entry_px": round(pos.entry_px, 4), "exit_px": round(rec_px, 4),
                        "shares": round(pos.shares, 4),
                        "net_ret_pct": round((rec_px / max(pos.avg_cost_px, 1e-9) - 1.0) * 100.0, 2),
                        "pnl_tl": round(gross - pos.shares * pos.avg_cost_px, 2),
                        "reason": f"DELIST_REC_{int(delisting_recovery * 100)}",
                    })
                    del positions[si]
                    sod_mv_by_si.pop(si, None)
                    delisted_events += 1
                    continue
            eod_mv += pos.shares * pos.last_px

        rem_sod_mv = sum(sod_mv_by_si.values())
        delta_unreal = eod_mv - rem_sod_mv
        expected_eq = prev_eq + realized_pnl_gross + delta_unreal - fees_today
        actual_eq = cash + eod_mv
        diff = abs(expected_eq - actual_eq)
        max_reconcile_diff = max(max_reconcile_diff, diff)
        if diff > 1e-2 or cash < -1e-6:
            reconcile_failures += 1

        daily_eq[k] = actual_eq
        daily_cash[k] = cash
        daily_inv[k] = eod_mv
        daily_locked[k] = locked_mv
        bm_now = float(bm_C[d]) if (np.isfinite(bm_C[d]) and bm_C[d] > 0) else bm_start
        daily_bm[k] = initial_capital * (bm_now / bm_start)
        prev_eq = actual_eq
        peak_eq = max(peak_eq, actual_eq)
        total_turnover += traded_tl_today / max(actual_eq, 1.0)

        # ========== PHASE 3: END-OF-DAY SIGNAL FOR NEXT OPEN (strictly <= d) ==========
        if d >= next_sig_day and d < end_idx:
            scores = preds[d].copy()
            if exclude_symbols:
                scores[excl_mask] = np.nan
            ok = np.isfinite(scores)
            if ok.any():
                cand_idx = np.where(ok)[0]
                order = cand_idx[np.argsort(-scores[cand_idx])]
                chosen = [int(i) for i in order[:top_k]]
                chosen_set = set(chosen)
                for si, pos in positions.items():
                    if si not in chosen_set:
                        pos.pending_sell_shares = pos.shares
                        pos.sell_reason = "REBALANCE"
                pending_buys = [si for si in chosen if si not in positions]
            next_sig_day = d + rebal_step

    # Metrics
    d_ret = daily_eq[1:] / np.where(daily_eq[:-1] > 0, daily_eq[:-1], np.nan) - 1.0
    bm_ret = daily_bm[1:] / np.where(daily_bm[:-1] > 0, daily_bm[:-1], np.nan) - 1.0
    rf_slice = rf_daily[start_idx + 1: end_idx + 1]
    tot_ret = (daily_eq[-1] / initial_capital - 1.0) * 100.0
    bm_tot = (daily_bm[-1] / initial_capital - 1.0) * 100.0
    years = max(len(d_ret) / 252.0, 1e-6)
    cagr = ((daily_eq[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if daily_eq[-1] > 0 else -100.0
    mu_d = float(np.nanmean(d_ret))
    sd_d = float(np.nanstd(d_ret, ddof=1))
    sharpe_rf0 = (mu_d / max(sd_d, 1e-9)) * math.sqrt(252.0)
    excess_rf_tcmb = d_ret - rf_slice
    sharpe_rf_tcmb = (float(np.nanmean(excess_rf_tcmb)) / max(float(np.nanstd(excess_rf_tcmb, ddof=1)), 1e-9)) * math.sqrt(252.0)
    rf_cum = float(np.prod(1.0 + rf_slice) - 1.0) * 100.0
    sortino_std = standard_sortino(d_ret, mar_daily=0.0)
    peaks = np.maximum.accumulate(daily_eq)
    mdd = float(np.min(daily_eq / np.where(peaks > 0, peaks, 1.0) - 1.0)) * 100.0
    dn_mask = bm_ret < 0
    dn_beat = float(np.mean(d_ret[dn_mask] > bm_ret[dn_mask])) * 100.0 if dn_mask.any() else 0.0
    dn_pos = float(np.mean(d_ret[dn_mask] > 0)) * 100.0 if dn_mask.any() else 0.0

    act_exp_arr = daily_inv / np.where(daily_eq > 0, daily_eq, 1.0)
    exp_te = float(np.mean(np.abs(act_exp_arr - daily_target_exp))) * 100.0
    conc = compute_concentration_and_robustness(
        trade_log, daily_eq[-1] - initial_capital, initial_capital,
        sharpe_rf_tcmb, mdd, dn_beat, reconcile_failures, universe_tag=universe_tag,
    )

    return {
        "ret_pct": round(tot_ret, 2),
        "bm_ret_pct": round(bm_tot, 2),
        "rf_tcmb_cum_pct": round(rf_cum, 2),
        "excess_vs_rf_pct": round(tot_ret - rf_cum, 2),
        "cagr_pct": round(cagr, 2),
        "realized_vol_ann_pct": round(sd_d * math.sqrt(252.0) * 100.0, 2),
        "forecast_vol_ann_pct": round(float(np.mean(daily_fvol)) * 100.0, 2),
        "sharpe_rf0": round(sharpe_rf0, 3),
        "sharpe_rf_tcmb": round(sharpe_rf_tcmb, 3),
        "sortino_std": round(sortino_std, 3),
        "mdd_pct": round(mdd, 2),
        "down_beat_pct": round(dn_beat, 2),
        "down_pos_pct": round(dn_pos, 2),
        "target_exp_pct": round(float(np.mean(daily_target_exp)) * 100.0, 2),
        "actual_exp_pct": round(float(np.mean(act_exp_arr)) * 100.0, 2),
        "exp_tracking_err_pct": round(exp_te, 2),
        "locked_cap_pct": round(float(np.mean(daily_locked / np.where(daily_eq > 0, daily_eq, 1.0))) * 100.0, 2),
        "turnover_ann_pct": round((total_turnover / years) * 100.0, 1),
        "total_costs_tl": round(total_costs, 2),
        "deferred_sells": deferred_sells,
        "blocked_buys": blocked_buys,
        "partial_fills": partial_fills,
        "delisted_events": delisted_events,
        "reconcile_failures": reconcile_failures,
        "max_reconcile_diff_tl": round(max_reconcile_diff, 6),
        "min_cash_tl": round(min_cash, 2),
        "daily_eq": daily_eq,
        "trade_log": trade_log,
        **conc,
    }
