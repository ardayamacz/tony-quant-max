"""XTONY Portfolio Analytics & Stress Testing Engine (V8.4).
Fixes:
  - Sortino downside deviation computed across ALL valid observations (target=MAR).
  - No artificial 99.0 caps on Omega, Profit Factor, or Payoff Ratio (None when undefined).
  - Separates completed recovery periods from ongoing drawdown bars.
  - Separates daily_hit_rate from trade_win_rate (trade stats only when trade_returns supplied).
  - Date-aligned correlations reporting common_obs per pair; INSUFFICIENT_DATA when zero valid pairs.
  - 14 stress scenarios (9 core + 5 BIST macro/market shocks), labeled HYPOTHETICAL_STRESS.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd


def _clean(arr: Sequence[float] | np.ndarray) -> np.ndarray:
    x = np.asarray(list(arr), dtype=float)
    return x[np.isfinite(x)]


def compute_portfolio_metrics(
    returns: Sequence[float] | np.ndarray,
    trade_returns: Sequence[float] | np.ndarray | None = None,
    turnover: float | None = None,
    periods_per_year: int = 252,
    mar: float = 0.0,
) -> dict[str, Any]:
    r = _clean(returns)
    if len(r) < 10:
        return {"status": "INSUFFICIENT_DATA", "n_sessions": len(r)}

    eq = np.cumprod(1.0 + r)
    total_net = float(eq[-1] - 1.0)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = eq / peak - 1.0
    max_dd = float(dd.min())

    # Separate completed drawdown recoveries from ongoing drawdown
    underwater = dd < 0.0
    cur_dur = 0
    max_dur = 0
    completed_recoveries: list[int] = []
    for uw in underwater:
        if uw:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        else:
            if cur_dur > 0:
                completed_recoveries.append(cur_dur)
            cur_dur = 0
    ongoing_dd_bars = int(cur_dur)
    avg_completed_recovery = float(np.mean(completed_recoveries)) if completed_recoveries else None

    mean_r = float(r.mean())
    std_r = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    ann_ret = float((1.0 + total_net) ** (periods_per_year / max(len(r), 1)) - 1.0) if total_net > -0.99 else -1.0
    ann_vol = std_r * math.sqrt(periods_per_year)

    sharpe = (mean_r / std_r * math.sqrt(periods_per_year)) if std_r > 1e-12 else None

    # Proper Sortino downside deviation across ALL valid observations
    downside_diff = np.minimum(r - mar, 0.0)
    down_dev = float(np.sqrt(np.mean(downside_diff ** 2)))
    sortino = ((mean_r - mar) / down_dev * math.sqrt(periods_per_year)) if down_dev > 1e-12 else None
    calmar = (ann_ret / abs(max_dd)) if abs(max_dd) > 1e-9 else None

    gains = float(np.sum(np.maximum(r - mar, 0.0)))
    losses = float(np.abs(np.sum(np.minimum(r - mar, 0.0))))
    omega = (gains / losses) if losses > 1e-12 else None  # No artificial 99.0 cap

    # VaR & Expected Shortfall (95%)
    if len(r) >= 20:
        var_95 = float(np.quantile(r, 0.05))
        tail = r[r <= var_95]
        es_95 = float(tail.mean()) if len(tail) > 0 else var_95
    else:
        var_95 = None
        es_95 = None

    daily_hit_rate = float(np.mean(r > 0.0))

    # Trade-level stats ONLY when actual trade_returns are explicitly supplied
    trade_win_rate = payoff = profit_factor = expectancy = None
    if trade_returns is not None:
        tr = _clean(trade_returns)
        if len(tr) >= 5:
            wins = tr[tr > 0.0]
            loss_tr = tr[tr < 0.0]
            trade_win_rate = float(len(wins) / len(tr))
            avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
            avg_loss = float(np.abs(loss_tr.mean())) if len(loss_tr) > 0 else 0.0
            payoff = (avg_win / avg_loss) if avg_loss > 1e-12 else None
            gross_win = float(wins.sum())
            gross_loss = float(np.abs(loss_tr.sum()))
            profit_factor = (gross_win / gross_loss) if gross_loss > 1e-12 else None
            expectancy = float(tr.mean())

    return {
        "status": "OK",
        "n_sessions": int(len(r)),
        "total_net": round(total_net, 6),
        "ann_return": round(ann_ret, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 3) if sharpe is not None else None,
        "sortino": round(sortino, 3) if sortino is not None else None,
        "calmar": round(calmar, 3) if calmar is not None else None,
        "omega": round(omega, 3) if omega is not None else None,
        "max_drawdown": round(max_dd, 6),
        "max_dd_duration_bars": int(max_dur),
        "ongoing_dd_bars": ongoing_dd_bars,
        "completed_dd_count": len(completed_recoveries),
        "avg_recovery_bars": round(avg_completed_recovery, 1) if avg_completed_recovery is not None else None,
        "var_95": round(var_95, 6) if var_95 is not None else None,
        "es_95": round(es_95, 6) if es_95 is not None else None,
        "daily_hit_rate": round(daily_hit_rate, 4),
        "win_rate": round(trade_win_rate, 4) if trade_win_rate is not None else None,
        "payoff_ratio": round(payoff, 3) if payoff is not None else None,
        "profit_factor": round(profit_factor, 3) if profit_factor is not None else None,
        "expectancy": round(expectancy, 6) if expectancy is not None else None,
        "turnover": round(float(turnover), 4) if turnover is not None else None,
    }


def analyze_portfolio_correlations(
    returns_df: pd.DataFrame,
    corr_threshold: float = 0.85,
    min_periods: int = 15,
) -> dict[str, Any]:
    """Date-aligned pairwise correlations (no zero-fill!).
    Returns INSUFFICIENT_DATA if zero pairs share >= min_periods common non-null observations.
    """
    if returns_df is None or returns_df.empty or returns_df.shape[1] < 2 or len(returns_df) < min_periods:
        return {"status": "INSUFFICIENT_DATA", "valid_pairs": 0, "clusters": [], "duplicate_pairs": []}

    cols = list(returns_df.columns)
    dup_pairs: list[dict[str, Any]] = []
    pair_obs: dict[str, int] = {}
    adj: dict[str, set[str]] = {c: set() for c in cols}
    valid_pairs = 0

    for i in range(len(cols)):
        s_i = returns_df[cols[i]]
        for j in range(i + 1, len(cols)):
            s_j = returns_df[cols[j]]
            common_mask = s_i.notna() & s_j.notna()
            common_n = int(common_mask.sum())
            if common_n < min_periods:
                continue
            a = s_i[common_mask].to_numpy(dtype=float)
            b = s_j[common_mask].to_numpy(dtype=float)
            if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
                continue
            c_val = float(np.corrcoef(a, b)[0, 1])
            if not math.isfinite(c_val):
                continue
            valid_pairs += 1
            pair_obs[f"{cols[i]}|{cols[j]}"] = common_n
            if c_val >= corr_threshold:
                dup_pairs.append({"a": cols[i], "b": cols[j], "corr": round(c_val, 3), "common_obs": common_n})
                adj[cols[i]].add(cols[j])
                adj[cols[j]].add(cols[i])

    if valid_pairs == 0:
        return {
            "status": "INSUFFICIENT_DATA",
            "reason": "no_pairs_with_sufficient_common_sessions",
            "valid_pairs": 0,
            "clusters": [],
            "duplicate_pairs": [],
        }

    visited: set[str] = set()
    clusters: list[list[str]] = []
    for c in cols:
        if c in visited:
            continue
        stack = [c]
        comp: list[str] = []
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            comp.append(node)
            stack.extend(adj[node] - visited)
        clusters.append(sorted(comp))

    return {
        "status": "OK",
        "n_portfolios": len(cols),
        "valid_pairs": valid_pairs,
        "min_periods": int(min_periods),
        "n_clusters": len(clusters),
        "duplicate_pairs": sorted(dup_pairs, key=lambda x: -x["corr"]),
        "clusters": sorted(clusters, key=lambda x: -len(x)),
    }


def pareto_frontier(
    portfolios: list[dict[str, Any]],
    return_key: str = "total_net",
    dd_key: str = "max_drawdown",
) -> list[dict[str, Any]]:
    valid = [
        p for p in portfolios
        if isinstance(p.get(return_key), (int, float)) and isinstance(p.get(dd_key), (int, float))
    ]
    if not valid:
        return []
    sorted_p = sorted(valid, key=lambda p: (-float(p[return_key]), abs(float(p[dd_key]))))
    frontier: list[dict[str, Any]] = []
    best_abs_dd = float("inf")
    for p in sorted_p:
        cur_abs_dd = abs(float(p[dd_key]))
        if cur_abs_dd < best_abs_dd:
            frontier.append(p)
            best_abs_dd = cur_abs_dd
    return frontier


def stress_test_portfolio(
    returns: Sequence[float] | np.ndarray,
    extra_cost_bps: float = 30.0,
) -> dict[str, Any]:
    """14-scenario stress test (9 core + 5 BIST macro/market shocks) labeled HYPOTHETICAL_STRESS."""
    r = _clean(returns)
    if len(r) < 20:
        return {"status": "INSUFFICIENT_DATA", "mode": "HYPOTHETICAL_STRESS", "scenarios": []}

    mean_r = float(r.mean())
    active = r != 0.0

    def _eval(name: str, desc: str, mod_r: np.ndarray) -> dict[str, Any]:
        # Floor at -1.0 (total equity loss) only for hypothetical shock arithmetic
        safe_r = np.maximum(mod_r, -1.0)
        eq = np.cumprod(1.0 + safe_r)
        peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
        max_dd = float((eq / np.where(peak > 0, peak, 1e-12) - 1.0).min())
        return {
            "scenario": name,
            "mode": "HYPOTHETICAL_STRESS",
            "description": desc,
            "total_net": round(float(eq[-1] - 1.0), 4),
            "max_drawdown": round(max(max_dd, -1.0), 4),
        }

    scenarios = [
        _eval("1_MARKET_CRASH", "Ani -%15 tek günlük şok + 2x kayıp günleri", np.where(r < 0, r * 2.0, r) - np.eye(1, len(r), 0)[0] * 0.15),
        _eval("2_PROLONGED_BEAR", "Günlük -%0.35 sürekli ayı sürüklenmesi", r - np.where(active, 0.0035, 0.001)),
        _eval("3_LOW_VOL_SIDEWAYS", "Yatay düşük volatilite (0.3x getiri genliği)", (r - mean_r) * 0.30),
        _eval("4_VOLATILITY_SPIKE", "Volatilite patlaması (2.5x getiri genliği)", mean_r + (r - mean_r) * 2.5),
        _eval("5_HIGH_COST", f"İşlem maliyeti +{extra_cost_bps:.0f} bps/aktif seans", r - np.where(active, extra_cost_bps / 10000.0, 0.0)),
        _eval("6_ILLIQUIDITY_SLIPPAGE", "Likidite sıkışması (+50 bps kayma)", r - np.where(active, 0.0050, 0.0)),
        _eval("7_OVERNIGHT_GAP", "Her 15. seansta -%4 gece boşluğu", np.array([val - (0.04 if i % 15 == 14 else 0.0) for i, val in enumerate(r)])),
        _eval("8_MISSING_BARS_CASH", "Her 10. seans veri kaybı / nakitte kalma varsayımı", np.array([0.0 if i % 10 == 9 else val for i, val in enumerate(r)])),
        _eval("9_CONCENTRATION_SHOCK", "Sektör / korelasyon yoğunlaşması (1.5x negatif beta)", np.where(r < 0, r * 1.5, r * 0.9)),
        _eval("10_RATE_SHOCK", "Ani faiz şoku (ilk 5 seansta -%2/gün)", np.array([val - (0.02 if i < 5 else 0.0) for i, val in enumerate(r)])),
        _eval("11_FX_SHOCK", "Kur şoku (3x aşağı volatilite, ilk 3 gün -%3)", np.where(r < 0, r * 3.0, r * 0.7) - np.array([0.03 if i < 3 else 0.0 for i in range(len(r))])),
        _eval("12_CIRCUIT_BREAKER", "Endeks devre kesici (-%7 tek gün şoku)", np.array([val - (0.07 if i == len(r) // 2 else 0.0) for i, val in enumerate(r)])),
        _eval("13_CONSECUTIVE_FLOOR", "Ardışık 2 taban fiyat (-%9.9 x 2)", np.array([-0.099 if i in (len(r) // 3, len(r) // 3 + 1) else val for i, val in enumerate(r)])),
        _eval("14_DATA_PROVIDER_OUTAGE", "5 seanslık sağlayıcı kesintisi (nakitte bekleme)", np.array([0.0 if (len(r) - 5 <= i < len(r)) else val for i, val in enumerate(r)])),
    ]

    return {
        "status": "OK",
        "mode": "HYPOTHETICAL_STRESS",
        "note": "Bu sonuçlar varsayımsal stres testleridir; gerçek tarihsel gerçekleşme değildir. Gerçekleşmiş getiriler kırpılmamıştır.",
        "scenarios": scenarios,
    }


def compute_concentration_and_turnover(
    weights_history: Sequence[dict[str, float]],
    category_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Computes portfolio concentration (HHI, effective N, top-1/top-3 share),
    turnover across consecutive rebalances, and optional family/sector concentration."""
    if not weights_history:
        return {"status": "INSUFFICIENT_DATA"}

    last_w = {k: max(0.0, float(v)) for k, v in weights_history[-1].items() if float(v) > 0.0}
    total = sum(last_w.values())
    if total <= 0.0:
        return {"status": "INSUFFICIENT_DATA"}
    norm = {k: v / total for k, v in last_w.items()}
    vals = sorted(norm.values(), reverse=True)
    hhi = float(sum(v * v for v in vals))
    eff_n = (1.0 / hhi) if hhi > 0.0 else None

    turnovers: list[float] = []
    for i in range(1, len(weights_history)):
        prev_w = {k: float(v) for k, v in weights_history[i - 1].items()}
        curr_w = {k: float(v) for k, v in weights_history[i].items()}
        keys = set(prev_w) | set(curr_w)
        one_way = 0.5 * sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in keys)
        turnovers.append(float(one_way))

    cat_conc: dict[str, float] = {}
    if category_map:
        for k, v in norm.items():
            cat = category_map.get(k, "UNKNOWN")
            cat_conc[cat] = cat_conc.get(cat, 0.0) + v
        cat_conc = {k: round(v, 4) for k, v in sorted(cat_conc.items(), key=lambda x: -x[1])}

    return {
        "status": "OK",
        "hhi": round(hhi, 4),
        "effective_n": round(eff_n, 2) if eff_n is not None else None,
        "top1_share": round(vals[0], 4),
        "top3_share": round(sum(vals[:3]), 4),
        "mean_one_way_turnover": round(float(np.mean(turnovers)), 4) if turnovers else None,
        "category_concentration": cat_conc,
    }


def compute_drawdown_breakdown(returns: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Explicitly separates COMPLETED drawdown/recovery episodes from an ONGOING drawdown."""
    r = _clean(returns)
    if len(r) < 2:
        return {"status": "INSUFFICIENT_DATA", "completed_episodes": [], "ongoing_episode": None}

    eq = np.cumprod(1.0 + r)
    peak = eq[0]
    in_dd = False
    start_idx = 0
    trough_val = 0.0
    trough_idx = 0
    completed: list[dict[str, Any]] = []

    for i in range(1, len(eq)):
        if eq[i] >= peak:
            if in_dd:
                completed.append({
                    "start_bar": start_idx,
                    "trough_bar": trough_idx,
                    "recovery_bar": i,
                    "duration_bars": i - start_idx,
                    "max_dd": round(float(trough_val), 6),
                })
                in_dd = False
            peak = eq[i]
        else:
            dd = float(eq[i] / peak - 1.0)
            if not in_dd:
                in_dd = True
                start_idx = i - 1
                trough_val = dd
                trough_idx = i
            elif dd < trough_val:
                trough_val = dd
                trough_idx = i

    ongoing = None
    if in_dd:
        ongoing = {
            "start_bar": start_idx,
            "trough_bar": trough_idx,
            "bars_underwater": (len(eq) - 1) - start_idx,
            "current_dd": round(float(eq[-1] / peak - 1.0), 6),
            "max_dd": round(float(trough_val), 6),
        }

    return {
        "status": "OK",
        "completed_count": len(completed),
        "completed_episodes": completed,
        "ongoing_episode": ongoing,
        "max_completed_recovery_bars": max((e["duration_bars"] for e in completed), default=None),
    }
