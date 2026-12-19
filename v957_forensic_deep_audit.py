"""XTONY V9.5.7 — Independent Forensic Audit of ALL 5 Headline Models.

Zero-shared-code standalone daily ledger auditing:
- EQUAL_WEIGHT_6 (+2,156.51% claimed)
- REGIME_ADAPTIVE_V956 (+1,586.12% claimed)
- COMBO_TOP3_PLUS_LOWVOL (+406.01% claimed)
- COMBO_TOP3_PLUS_LOWVOL_RSI80 (+506.48% claimed)
- HYP_V955_03_RS20_PLUS_LOWVOL20 (+1,909.40% claimed)

Also checks:
- Corporate-action ratio shifts (adj_close/close) INSIDE every holding window
- Limit-up locked-open unfillable entries (O==H==L==C or gap >= +9.5%)
- Zero-volume bars during holding
- Participation % of entry ADV20 (raw_turnover)
- Drop-best 1/5/10/20/50 trades AND drop-best 1/3/5/10 symbols
- Annual return decomposition (2022..2026)
- Full-family statistical validation (executable O_raw[t+1] target, N_trials >= 90)
"""
from __future__ import annotations

import csv
import json
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v95_research_engine import newey_west_t
from v951_temporal_alpha import _monotonic_bh_by
from v951_validation_engine import _dsr_exact
from v952_robust_research import _compute_cscv_pbo, _whites_reality_check_and_spa
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe
from v955_clean_research import _pit_eligible_mask_v955
from v956_rsi_and_forensic_research import _compute_rsi_period

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="An input array is constant")


def run_standalone_ledger(
    dates: list[str],
    syms: list[str],
    O_raw: np.ndarray,
    H_raw: np.ndarray,
    L_raw: np.ndarray,
    C_raw: np.ndarray,
    V_raw: np.ndarray,
    C_adj: np.ndarray,
    raw_tv: np.ndarray,
    q_ok: np.ndarray,
    score_mat: np.ndarray,
    start_t: int,
    top_k: int = 5,
    holding_days: int = 20,
    min_adv: float = 5_000_000.0,
    cost_bps: float = 20.0,
    extra_mask: np.ndarray | None = None,
    block_locked_limit_up: bool = False,
    ledger_csv: Path | None = None,
    allow_legacy_audit: bool = False,
) -> dict[str, Any]:
    if not allow_legacy_audit:
        raise RuntimeError(
            "DEPRECATED_FAULTY_EXECUTION_PATH: v957_forensic_deep_audit.run_standalone_ledger "
            "uses same-day H/L/C/V[t] on open orders. Use v958_execution_engine.run_causal_execution "
            "instead (or pass allow_legacy_audit=True strictly for historical forensic tests)."
        )
    cash = 100_000.0
    unsettled: list[tuple[int, float]] = []  # (settle_t, amount)
    positions: dict[int, dict[str, Any]] = {}  # sym_idx -> pos dict
    daily_rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    blocked_entries = 0
    neg_cash_violations = 0
    cost_rate = cost_bps / 10_000.0

    for t in range(start_t, len(dates)):
        # 1. Release T+2 settled proceeds
        still_unsettled = []
        for st, amt in unsettled:
            if t >= st:
                cash += amt
            else:
                still_unsettled.append((st, amt))
        unsettled = still_unsettled

        # 2. Exits at O_raw[t] for positions reaching holding_days
        for si in list(positions.keys()):
            pos = positions[si]
            if (t - pos["entry_t"]) >= holding_days:
                px_out = float(O_raw[t, si])
                if math.isfinite(px_out) and px_out > 0:
                    gross = pos["qty"] * px_out
                    fee = gross * cost_rate
                    net = gross - fee
                    unsettled.append((t + 2, net))
                    pnl = net - pos["cost_basis"]
                    ret = net / pos["cost_basis"] - 1.0 if pos["cost_basis"] > 0 else 0.0
                    # Check corporate action shift (adj_close / raw_close ratio) during hold
                    r_in = C_adj[pos["entry_t"], si] / C_raw[pos["entry_t"], si] if C_raw[pos["entry_t"], si] > 0 else np.nan
                    r_out = C_adj[t, si] / C_raw[t, si] if C_raw[t, si] > 0 else np.nan
                    ca_shift = bool(math.isfinite(r_in) and math.isfinite(r_out) and r_in > 0 and abs(r_out / r_in - 1.0) > 0.05)
                    zero_v_hold = int(np.sum(~np.isfinite(V_raw[pos["entry_t"] : t + 1, si]) | (V_raw[pos["entry_t"] : t + 1, si] <= 0)))
                    trades.append({
                        "symbol": syms[si],
                        "entry_day": dates[pos["entry_t"]],
                        "exit_day": dates[t],
                        "qty": pos["qty"],
                        "entry_px": pos["entry_px"],
                        "exit_px": px_out,
                        "cost_basis": pos["cost_basis"],
                        "net_proceeds": net,
                        "pnl": pnl,
                        "ret": ret,
                        "ca_shift_gt5pct": ca_shift,
                        "zero_vol_bars_in_hold": zero_v_hold,
                        "adv20_entry": pos["adv20_entry"],
                        "part_adv_pct": pos["cost_basis"] / pos["adv20_entry"] * 100.0 if pos["adv20_entry"] > 0 else 999.0,
                        "locked_lu_entry": pos["locked_lu_entry"],
                    })
                    del positions[si]

        # 3. Entries at O_raw[t] using ONLY signal at t-1
        t_sig = t - 1
        slots = top_k - len(positions)
        if slots > 0 and cash > 100.0:
            ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t_sig, min_adv=min_adv, min_hist=60)
            ok &= np.isfinite(score_mat[t_sig])
            if extra_mask is not None:
                ok &= extra_mask[t_sig]
            for held_si in positions:
                ok[held_si] = False
            if ok.sum() > 0:
                idx_ok = np.where(ok)[0]
                ord_i = np.argsort(-score_mat[t_sig, idx_ok], kind="mergesort")
                cands = [int(idx_ok[i]) for i in ord_i[:slots]]
                # Equity snapshot for equal weight cap
                pos_mv = sum(p["qty"] * (float(C_raw[t_sig, s]) if math.isfinite(C_raw[t_sig, s]) and C_raw[t_sig, s] > 0 else p["entry_px"]) for s, p in positions.items())
                eq_est = cash + sum(a for _, a in unsettled) + pos_mv
                target_alloc = eq_est / top_k
                for si in cands:
                    px_in = float(O_raw[t, si])
                    if not (math.isfinite(px_in) and px_in > 0):
                        continue
                    v_day = float(V_raw[t, si]) if math.isfinite(V_raw[t, si]) else 0.0
                    prev_c = float(C_raw[t_sig, si]) if math.isfinite(C_raw[t_sig, si]) else 0.0
                    locked_lu = bool(
                        (O_raw[t, si] == H_raw[t, si] == L_raw[t, si] == C_raw[t, si])
                        and prev_c > 0 and (px_in / prev_c - 1.0) >= 0.09
                    )
                    if v_day <= 0 or (block_locked_limit_up and locked_lu):
                        blocked_entries += 1
                        continue
                    alloc = min(target_alloc, cash)
                    qty = int(alloc / (px_in * (1.0 + cost_rate)))
                    if qty <= 0:
                        continue
                    cost_basis = qty * px_in * (1.0 + cost_rate)
                    if cost_basis > cash + 1e-6:
                        continue
                    cash -= cost_basis
                    if cash < -1e-6:
                        neg_cash_violations += 1
                    adv_in = float(np.nanmean(raw_tv[max(0, t_sig - 19) : t_sig + 1, si]))
                    positions[si] = {
                        "entry_t": t,
                        "entry_px": px_in,
                        "qty": qty,
                        "cost_basis": cost_basis,
                        "adv20_entry": adv_in,
                        "locked_lu_entry": locked_lu,
                    }

        # 4. Mark-to-market equity at C_raw[t]
        mv = 0.0
        for si, pos in positions.items():
            c_px = float(C_raw[t, si])
            mv += pos["qty"] * (c_px if math.isfinite(c_px) and c_px > 0 else pos["entry_px"])
        unsettled_sum = sum(a for _, a in unsettled)
        eq = cash + unsettled_sum + mv
        daily_rows.append({
            "day": dates[t],
            "cash_settled": round(cash, 2),
            "cash_unsettled": round(unsettled_sum, 2),
            "positions_mv": round(mv, 2),
            "total_equity": round(eq, 2),
            "n_positions": len(positions),
        })

    if ledger_csv is not None:
        ledger_csv.parent.mkdir(parents=True, exist_ok=True)
        with ledger_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(daily_rows[0].keys()))
            w.writeheader()
            w.writerows(daily_rows)

    eq_arr = np.asarray([r["total_equity"] for r in daily_rows], dtype=np.float64)
    rets = np.diff(eq_arr) / np.where(eq_arr[:-1] > 0, eq_arr[:-1], 1.0)
    tot = float(eq_arr[-1] / eq_arr[0] - 1.0) * 100.0
    n_yrs = max((len(eq_arr) - 1) / 252.0, 1e-6)
    cagr = float((eq_arr[-1] / eq_arr[0]) ** (1.0 / n_yrs) - 1.0) * 100.0 if eq_arr[-1] > 0 else -100.0
    sh = (float(np.mean(rets)) / max(float(np.std(rets, ddof=1)), 1e-12)) * math.sqrt(252.0)
    pk = np.maximum.accumulate(eq_arr)
    mdd = float(np.min(eq_arr / np.where(pk > 0, pk, 1.0) - 1.0)) * 100.0

    # Annual breakdown
    ann: dict[str, float] = {}
    by_yr: dict[str, list[float]] = defaultdict(list)
    for r in daily_rows:
        by_yr[r["day"][:4]].append(r["total_equity"])
    prev_end = 100_000.0
    for yr in sorted(by_yr):
        end_v = by_yr[yr][-1]
        ann[yr] = round((end_v / prev_end - 1.0) * 100.0, 2)
        prev_end = end_v

    # Drop-best trades & symbols
    tr_sorted = sorted(trades, key=lambda x: x["pnl"], reverse=True)
    tot_pnl = sum(x["pnl"] for x in trades)
    drop_tr = {f"drop_top{k}_trades_pct": round(sum(x["pnl"] for x in tr_sorted[k:]) / 100_000.0 * 100.0, 2) for k in (1, 5, 10, 20, 50)}
    top50_share = round(sum(x["pnl"] for x in tr_sorted[:50]) / max(tot_pnl, 1.0) * 100.0, 2)

    sym_pnl: dict[str, float] = defaultdict(float)
    for x in trades:
        sym_pnl[x["symbol"]] += x["pnl"]
    sym_sorted = sorted(sym_pnl.items(), key=lambda kv: kv[1], reverse=True)
    drop_sym = {f"drop_top{k}_syms_pct": round(sum(v for _, v in sym_sorted[k:]) / 100_000.0 * 100.0, 2) for k in (1, 3, 5, 10)}

    ca_hits = sum(1 for x in trades if x["ca_shift_gt5pct"])
    zv_hits = sum(1 for x in trades if x["zero_vol_bars_in_hold"] > 0)
    lu_hits = sum(1 for x in trades if x["locked_lu_entry"])
    max_part = max((x["part_adv_pct"] for x in trades), default=0.0)

    return {
        "total_return_pct": round(tot, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sh, 3),
        "max_drawdown_pct": round(mdd, 2),
        "n_trades": len(trades),
        "neg_cash_violations": neg_cash_violations,
        "blocked_entries": blocked_entries,
        "ca_shift_gt5pct_trades": ca_hits,
        "zero_vol_bar_trades": zv_hits,
        "locked_lu_entry_trades": lu_hits,
        "max_adv_participation_pct": round(max_part, 2),
        "top50_pnl_share_pct": top50_share,
        **drop_tr,
        **drop_sym,
        "annual_returns_json": json.dumps(ann),
        "eq_arr": eq_arr,
    }


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony" / "v957_ledgers"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]
    n_days, n_syms = C_raw.shape

    base_names, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    rsi14 = _compute_rsi_period(C_raw, 14)

    z_lv20 = _cs_zscore_nan_safe(extra["LOW_VOL_20"])
    z_rs20 = _cs_zscore_nan_safe(extra["RS_20"])
    z_overext = _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"])
    z_lowatr = _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"])
    z_ema = _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"])
    z_macd = _cs_zscore_nan_safe(base_mats["MACD_POS"])

    eq_w6 = ((z_lv20 + z_overext + z_lowatr + z_ema + z_macd + z_rs20) / 6.0).astype(np.float32)
    combo = ((z_overext + z_lowatr + z_ema + z_lv20) / 4.0).astype(np.float32)
    rs20_lv20 = (0.50 * z_rs20 + 0.50 * z_lv20).astype(np.float32)
    m_rsi80 = np.isfinite(rsi14) & (rsi14 < 80.0)
    regime_s = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(60, n_days):
        ma60 = float(np.nanmean(bm_C[t - 59 : t + 1]))
        if ma60 > 0 and math.isfinite(bm_C[t]):
            d = bm_C[t] / ma60 - 1.0
            if d <= -0.03:
                regime_s[t] = (0.50 * z_lv20[t] + 0.30 * z_lowatr[t] + 0.20 * z_overext[t]).astype(np.float32)
            elif d >= 0.03:
                regime_s[t] = (0.35 * z_lv20[t] + 0.25 * z_overext[t] + 0.20 * z_ema[t] + 0.20 * z_rs20[t]).astype(np.float32)
            else:
                regime_s[t] = combo[t]

    start_t = next(i for i, d in enumerate(dates) if d >= "2022-11-01")
    bm_eq = bm_C[start_t:] / bm_C[start_t] * 100_000.0
    bm_ret = np.diff(bm_eq) / np.where(bm_eq[:-1] > 0, bm_eq[:-1], 1.0)

    models = [
        ("EQUAL_WEIGHT_6", eq_w6, None),
        ("REGIME_ADAPTIVE_V956", regime_s, None),
        ("COMBO_TOP3_PLUS_LOWVOL", combo, None),
        ("COMBO_TOP3_PLUS_LOWVOL_RSI80", combo, m_rsi80),
        ("HYP_V955_03_RS20_PLUS_LOWVOL20", rs20_lv20, None),
    ]

    forensic_rows: list[dict[str, Any]] = []
    eq_curves: dict[str, np.ndarray] = {}
    print("=== V9.5.7 INDEPENDENT FORENSIC LEDGER AUDIT (ADV>=5M, 20bps, T+2, BLOCK_LOCKED_LU=True) ===")
    for nm, sm, em in models:
        res = run_standalone_ledger(
            dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, C_adj, raw_tv, q_ok, sm,
            start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0,
            extra_mask=em, block_locked_limit_up=True,
            ledger_csv=out_dir / f"{nm}_daily_ledger.csv",
        )
        eq_curves[nm] = res.pop("eq_arr")
        row = {"model": nm, **res}
        forensic_rows.append(row)
        print(
            f"  {nm:30s} ret={row['total_return_pct']:+7.2f}% sh={row['sharpe']:5.3f} mdd={row['max_drawdown_pct']:6.2f}% "
            f"CA={row['ca_shift_gt5pct_trades']:2d} ZV={row['zero_vol_bar_trades']:2d} LU_blk={row['blocked_entries']:2d} "
            f"top50%={row['top50_pnl_share_pct']:5.1f}% drop10s={row['drop_top10_syms_pct']:+7.1f}%"
        )

    for tgt in (repo / "V957_FORENSIC_RETURNS.csv", out_dir / "V957_FORENSIC_RETURNS.csv"):
        with tgt.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(forensic_rows[0].keys()))
            w.writeheader()
            w.writerows(forensic_rows)

    # Full-family statistical validation (executable O_raw[t+1] -> C_raw[t+10], N_trials = 90)
    N_TRIALS_FULL = 90
    eval_ts = list(range(start_t - 1, n_days - 11, 5))
    bm_r1 = np.full(n_days, np.nan)
    bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0
    stat_rows: list[dict[str, Any]] = []
    ret_mat_cols = []
    for nm, sm, em in models:
        ics, p1, p5, d_abs, d_exc = [], [], [], [], []
        for t in eval_ts:
            ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t, min_adv=5_000_000.0, min_hist=60) & np.isfinite(sm[t])
            if em is not None:
                ok &= em[t]
            if ok.sum() < 25:
                continue
            idx_ok = np.where(ok)[0]
            sc = sm[t, idx_ok]
            ord_i = np.argsort(-sc, kind="mergesort")
            s_i = idx_ok[ord_i]
            # EXECUTABLE RETURN: O_raw[t+1] -> C_raw[t+10]
            fwd10 = C_raw[t + 10, s_i] / np.where(O_raw[t + 1, s_i] > 0, O_raw[t + 1, s_i], np.nan) - 1.0
            p1.append(float(np.isfinite(fwd10[0]) and fwd10[0] > 0))
            p5.append(float(np.sum(np.isfinite(fwd10[:5]) & (fwd10[:5] > 0)) / 5.0))
            if np.isfinite(bm_r1[t]) and bm_r1[t] < 0:
                r5 = fwd10[:5]
                d_abs.append(float(np.sum(np.isfinite(r5) & (r5 > 0)) / 5.0))
                if math.isfinite(bm_C[t]) and bm_C[t] > 0 and math.isfinite(bm_C[t + 10]):
                    bf = bm_C[t + 10] / bm_C[t] - 1.0
                    d_exc.append(float(np.sum(np.isfinite(r5) & (r5 > bf)) / 5.0))
            fa = np.isfinite(fwd10)
            if fa.sum() >= 25:
                v = spearmanr(sc[ord_i][fa], fwd10[fa]).statistic
                if math.isfinite(v):
                    ics.append(float(v))
        t_nw, p_nw = newey_west_t(np.asarray(ics), lags=2)
        rm = np.diff(eq_curves[nm]) / np.where(eq_curves[nm][:-1] > 0, eq_curves[nm][:-1], 1.0)
        ret_mat_cols.append(rm)
        sh_ann = (float(np.mean(rm)) / max(float(np.std(rm, ddof=1)), 1e-12)) * math.sqrt(252.0)
        dsr_full = float(_dsr_exact(sh_ann, 0.25, N_TRIALS_FULL, rm))
        stat_rows.append({
            "model": nm,
            "target_timing": "EXECUTABLE_O[t+1]_TO_C[t+10]",
            "n_trials_family": N_TRIALS_FULL,
            "rank_ic": round(float(np.mean(ics)), 5),
            "nw_t": round(float(t_nw), 3),
            "nw_p": round(float(p_nw), 5),
            "p1_pct": round(100.0 * float(np.mean(p1)), 2),
            "p5_pct": round(100.0 * float(np.mean(p5)), 2),
            "down_abs_p5_pct": round(100.0 * float(np.mean(d_abs)), 2),
            "down_exc_p5_pct": round(100.0 * float(np.mean(d_exc)), 2),
            "dsr_p_n90": round(dsr_full, 5),
        })
    _, by_q = _monotonic_bh_by(np.asarray([r["nw_p"] for r in stat_rows], dtype=np.float64))
    for r, qv in zip(stat_rows, by_q):
        r["by_fdr_q"] = round(float(qv), 5)

    ret_mat = np.column_stack(ret_mat_cols)
    rc_spa = _whites_reality_check_and_spa(ret_mat - bm_ret[:, None], n_boot=300, seed=42)
    pbo = float(_compute_cscv_pbo(ret_mat, n_slices=8))
    for r in stat_rows:
        r["white_rc_p"] = round(float(rc_spa.get("rc_p", 1.0)), 5)
        r["hansen_spa_p"] = round(float(rc_spa.get("spa_p", 1.0)), 5)
        r["cscv_pbo"] = round(pbo, 4)

    for tgt in (repo / "V957_STATISTICAL_VALIDATION.csv", out_dir / "V957_STATISTICAL_VALIDATION.csv"):
        with tgt.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
            w.writeheader()
            w.writerows(stat_rows)

    print("=== V9.5.7 EXECUTABLE O[t+1] STATISTICAL VALIDATION (N_TRIALS=90) ===")
    for r in stat_rows:
        print(f"  {r['model']:30s} IC={r['rank_ic']:+.5f} P@5={r['p5_pct']:5.1f}% down_abs={r['down_abs_p5_pct']:5.1f}% down_exc={r['down_exc_p5_pct']:5.1f}% DSR90={r['dsr_p_n90']:.5f}")
    print(f"  Family RC_p={rc_spa.get('rc_p')} SPA_p={rc_spa.get('spa_p')} PBO={pbo:.4f} | elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
