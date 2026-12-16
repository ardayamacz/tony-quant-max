"""Out-of-sample validation and portfolio filtering."""
import numpy as np

def walk_forward_score(in_sample, out_of_sample, min_oos_sessions=15, cost_bps=20.0):
    is_arr = np.asarray(list(in_sample), dtype=float)
    oos_arr = np.asarray(list(out_of_sample), dtype=float)
    is_arr = is_arr[np.isfinite(is_arr)]
    oos_arr = oos_arr[np.isfinite(oos_arr)]
    if len(oos_arr) < min_oos_sessions:
        return {"status": "INSUFFICIENT_OOS", "oos_sessions": int(len(oos_arr)), "oos_mean_net": None, "oos_win_rate": None, "decay_ratio": None, "max_drawdown": None, "overfit_risk": True}
    cost = cost_bps / 10000.0
    is_net = is_arr - cost if len(is_arr) else np.array([], dtype=float)
    oos_net = oos_arr - cost
    is_mean = float(is_net.mean()) if len(is_net) else 0.0
    oos_mean = float(oos_net.mean())
    oos_win = float((oos_net > 0).mean())
    equity = np.r_[1.0, np.cumprod(1.0 + oos_net)]
    peaks = np.maximum.accumulate(equity)
    max_dd = float(((equity / peaks) - 1.0).min()) if len(equity) else 0.0
    decay = (oos_mean / is_mean) if is_mean > 1e-6 else (1.0 if oos_mean > 0 else 0.0)
    overfit = oos_mean <= 0 or (is_mean > 0 and decay < 0.35)
    return {"status": "PASS" if not overfit else "OVERFIT_OR_NEGATIVE", "oos_sessions": int(len(oos_net)), "is_mean_net": round(is_mean, 6), "oos_mean_net": round(oos_mean, 6), "oos_win_rate": round(oos_win, 4), "decay_ratio": round(float(decay), 4), "max_drawdown": round(max_dd, 4), "overfit_risk": bool(overfit)}


def evaluate_combo_pair(train_row, test_row, min_oos_sessions=15):
    """Evaluate already-net historical finalist returns without charging costs twice."""
    obs = int(test_row.get("observed") or 0)
    a, b = train_row.get("mean_net"), test_row.get("mean_net")
    down, paired = test_row.get("down_mean"), test_row.get("paired_down_difference")
    valid = lambda x: isinstance(x, (int, float)) and np.isfinite(x)
    if obs < min_oos_sessions or not all(valid(x) for x in (a,b,down,paired)) or test_row.get("common_down",0) < 5 or test_row.get("down_active",0) < 3:
        return {"status":"INSUFFICIENT_OOS","oos_sessions":obs,"decay_ratio":None,"overfit_risk":True}
    decay = b/a if a > 1e-6 else (1.0 if b > 0 else 0.0)
    risk = a <= 0 or b <= 0 or down <= 0 or paired <= 0 or decay < 0.35
    return {"status":"OVERFIT_OR_NEGATIVE" if risk else "PASS","oos_sessions":obs,"decay_ratio":round(float(decay),4),"overfit_risk":bool(risk)}

def filter_surviving_portfolios(accounts, min_sessions=15, top_n=10):
    surviving = []
    for acc in accounts:
        sessions = int(acc.get("sessions", acc.get("observed_sessions", 0)) or 0)
        net_ret = acc.get("net_return", acc.get("mean_excess"))
        max_dd = acc.get("max_drawdown", 0.0)
        if sessions < min_sessions or net_ret is None or not np.isfinite(net_ret):
            continue
        if net_ret <= 0:
            continue
        dd_penalty = abs(float(max_dd)) if isinstance(max_dd, (int, float)) and np.isfinite(max_dd) else 0.0
        stability_score = float(net_ret) / max(0.02, dd_penalty + 0.02)
        surviving.append(dict(acc, stability_score=round(stability_score, 4)))
    surviving.sort(key=lambda r: (-r["stability_score"], -float(r.get("net_return", 0.0))))
    return surviving[:top_n]

def suggest_regularized_weights(base_weights, feature_ic, shrinkage=0.5):
    keys = list(base_weights.keys())
    raw = np.array([max(0.0, float(feature_ic.get(k, 0.0))) for k in keys], dtype=float)
    base = np.array([float(base_weights[k]) for k in keys], dtype=float)
    base = base / base.sum()
    if raw.sum() <= 0:
        return dict(zip(keys, [round(float(x), 4) for x in base]))
    ic_weights = raw / raw.sum()
    blended = shrinkage * base + (1.0 - shrinkage) * ic_weights
    blended = blended / blended.sum()
    return dict(zip(keys, [round(float(x), 4) for x in blended]))
