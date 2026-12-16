"""XTONY Portfolio Analytics & Stress Testing Engine.
Computes Sharpe, Sortino, Calmar, Omega, Drawdown duration/recovery, Profit Factor,
Win Rate, Payoff, Expectancy, VaR/ES, correlation clustering, Pareto frontier,
and 9-scenario stress tests (separating historical vs HYPOTHETICAL_STRESS).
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
) -> dict[str, Any]:
    r = _clean(returns)
    if len(r) < 10:
        return {"status": "INSUFFICIENT_DATA", "n_sessions": len(r)}

    eq = np.cumprod(1.0 + r)
    total_net = float(eq[-1] - 1.0)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = eq / peak - 1.0
    max_dd = float(dd.min())

    # Drawdown duration & recovery time (bars)
    underwater = dd < 0.0
    cur_dur = 0
    max_dur = 0
    recoveries: list[int] = []
    for uw in underwater:
        if uw:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        else:
            if cur_dur > 0:
                recoveries.append(cur_dur)
            cur_dur = 0
    avg_recovery = float(np.mean(recoveries)) if recoveries else (float(max_dur) if max_dur > 0 else 0.0)

    mean_r = float(r.mean())
    std_r = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    ann_ret = float((1.0 + total_net) ** (periods_per_year / max(len(r), 1)) - 1.0) if total_net > -0.99 else -1.0
    ann_vol = std_r * math.sqrt(periods_per_year)

    sharpe = (mean_r / std_r * math.sqrt(periods_per_year)) if std_r > 1e-12 else 0.0
    downside = r[r < 0.0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = (mean_r / down_std * math.sqrt(periods_per_year)) if down_std > 1e-12 else 0.0
    calmar = (ann_ret / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    gains = float(np.sum(r[r > 0.0]))
    losses = float(np.abs(np.sum(r[r < 0.0])))
    omega = (gains / losses) if losses > 1e-12 else (99.0 if gains > 0 else 1.0)

    # VaR & Expected Shortfall (95%)
    if len(r) >= 20:
        var_95 = float(np.quantile(r, 0.05))
        tail = r[r <= var_95]
        es_95 = float(tail.mean()) if len(tail) > 0 else var_95
    else:
        var_95 = None
        es_95 = None

    # Trade-level stats (use trade_returns if provided, else active non-zero sessions)
    tr = _clean(trade_returns) if trade_returns is not None else r[r != 0.0]
    if len(tr) >= 5:
        wins = tr[tr > 0.0]
        loss_tr = tr[tr < 0.0]
        win_rate = float(len(wins) / len(tr))
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(np.abs(loss_tr.mean())) if len(loss_tr) > 0 else 0.0
        payoff = (avg_win / avg_loss) if avg_loss > 1e-12 else (99.0 if avg_win > 0 else 0.0)
        gross_win = float(wins.sum())
        gross_loss = float(np.abs(loss_tr.sum()))
        profit_factor = (gross_win / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_win > 0 else 0.0)
        expectancy = float(tr.mean())
    else:
        win_rate = payoff = profit_factor = expectancy = None

    return {
        "status": "OK",
        "n_sessions": int(len(r)),
        "total_net": round(total_net, 6),
        "ann_return": round(ann_ret, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "omega": round(omega, 3),
        "max_drawdown": round(max_dd, 6),
        "max_dd_duration_bars": int(max_dur),
        "avg_recovery_bars": round(avg_recovery, 1),
        "var_95": round(var_95, 6) if var_95 is not None else None,
        "es_95": round(es_95, 6) if es_95 is not None else None,
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "payoff_ratio": round(payoff, 3) if payoff is not None else None,
        "profit_factor": round(profit_factor, 3) if profit_factor is not None else None,
        "expectancy": round(expectancy, 6) if expectancy is not None else None,
        "turnover": round(float(turnover), 4) if turnover is not None else None,
    }


def analyze_portfolio_correlations(
    returns_df: pd.DataFrame,
    corr_threshold: float = 0.85,
) -> dict[str, Any]:
    """Detects duplicate/near-duplicate strategies and groups correlated portfolios into clusters."""
    if returns_df is None or returns_df.empty or returns_df.shape[1] < 2 or len(returns_df) < 15:
        return {"status": "INSUFFICIENT_DATA", "clusters": [], "duplicate_pairs": []}

    corr = returns_df.corr().fillna(0.0)
    cols = list(corr.columns)
    dup_pairs: list[dict[str, Any]] = []
    adj: dict[str, set[str]] = {c: set() for c in cols}

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c_val = float(corr.iloc[i, j])
            if c_val >= corr_threshold:
                dup_pairs.append({"a": cols[i], "b": cols[j], "corr": round(c_val, 3)})
                adj[cols[i]].add(cols[j])
                adj[cols[j]].add(cols[i])

    # Connected components as clusters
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
        "n_clusters": len(clusters),
        "duplicate_pairs": sorted(dup_pairs, key=lambda x: -x["corr"]),
        "clusters": sorted(clusters, key=lambda x: -len(x)),
    }


def pareto_frontier(
    portfolios: list[dict[str, Any]],
    return_key: str = "total_net",
    dd_key: str = "max_drawdown",
) -> list[dict[str, Any]]:
    """Returns non-dominated Pareto-optimal portfolios (higher return, shallower drawdown)."""
    valid = [
        p for p in portfolios
        if isinstance(p.get(return_key), (int, float)) and isinstance(p.get(dd_key), (int, float))
    ]
    if not valid:
        return []
    # Sort descending by return, then ascending by abs(drawdown)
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
    """9-scenario stress test clearly labeled HYPOTHETICAL_STRESS (separate from real history)."""
    r = _clean(returns)
    if len(r) < 20:
        return {"status": "INSUFFICIENT_DATA", "mode": "HYPOTHETICAL_STRESS", "scenarios": []}

    mean_r = float(r.mean())
    active = r != 0.0

    def _eval(name: str, desc: str, mod_r: np.ndarray) -> dict[str, Any]:
        eq = np.cumprod(1.0 + np.clip(mod_r, -0.95, 5.0))
        peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
        max_dd = float((eq / peak - 1.0).min())
        return {
            "scenario": name,
            "mode": "HYPOTHETICAL_STRESS",
            "description": desc,
            "total_net": round(float(eq[-1] - 1.0), 4),
            "max_drawdown": round(max_dd, 4),
        }

    scenarios = [
        _eval("1_MARKET_CRASH", "Ani -%15 tek günlük şok + 2x kayıp günleri", np.where(r < 0, r * 2.0, r) - np.eye(1, len(r), 0)[0] * 0.15),
        _eval("2_PROLONGED_BEAR", "Günlük -%0.35 sürekli ayı sürüklenmesi", r - np.where(active, 0.0035, 0.001)),
        _eval("3_LOW_VOL_SIDEWAYS", "Yatay düşük volatilite (0.3x getiri genliği)", (r - mean_r) * 0.30),
        _eval("4_VOLATILITY_SPIKE", "Volatilite patlaması (2.5x getiri genliği)", mean_r + (r - mean_r) * 2.5),
        _eval("5_HIGH_COST", f"İşlem maliyeti +{extra_cost_bps:.0f} bps/aktif seans", r - np.where(active, extra_cost_bps / 10000.0, 0.0)),
        _eval("6_ILLIQUIDITY_SLIPPAGE", "Likidite sıkışması (+50 bps kayma)", r - np.where(active, 0.0050, 0.0)),
        _eval("7_OVERNIGHT_GAP", "Her 15. seansta -%4 gece boşluğu", np.array([val - (0.04 if i % 15 == 14 else 0.0) for i, val in enumerate(r)])),
        _eval("8_MISSING_BARS", "Her 10. seans veri kaybı / atlanan giriş", np.array([0.0 if i % 10 == 9 else val for i, val in enumerate(r)])),
        _eval("9_CONCENTRATION_SHOCK", "Sektör / korelasyon yoğunlaşması (1.5x negatif beta)", np.where(r < 0, r * 1.5, r * 0.9)),
    ]

    return {
        "status": "OK",
        "mode": "HYPOTHETICAL_STRESS",
        "note": "Bu sonuçlar varsayımsal stres testleridir; gerçek tarihsel gerçekleşme değildir.",
        "scenarios": scenarios,
    }
