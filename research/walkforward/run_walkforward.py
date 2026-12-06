"""Phase B: walk-forward re-validation of the TEMA momentum system.

Rules (frozen before any results were seen, approved Dec 6, 2026):
  Universe: 25 unleveraged US-listed ETFs, >=18y history, one per exposure.
  Walk-forward: choose each asset's EMA parameters on the previous 7 years
    only, trade the next calendar year, roll forward. Test years 2013-2026.
  Coarse grid (76 combos) to limit fitting by luck.
  Variants: equal weight vs vol target (target_vol 0.30), caps 30/45/60/none,
    spillover overlay on/off. Donchian pyramid on (production setting).
  Execution: weights change only when the target moves >2 percentage points
    or the signal turns off (no-trade band). Costs: 0.20% spread+slippage per
    unit traded plus IBKR Fixed commission ($0.005/share, $1 min, 1% max).
  Benchmark: VFV.TO and SPY, in CAD. Strategy converted to CAD daily.
  Luck check: stationary block bootstrap of the daily CAD return difference.
  Pass mark: higher Sharpe than VFV after costs, and a higher Sharpe than VFV
    in most test years.

Run:  python3 research/walkforward/run_walkforward.py
Reads data/prices/*.csv (from scripts/download_prices.py); writes
research/walkforward/results/.
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(ROOT / "utils")]
from signals import donchian_pyramid, tema_signal  # noqa: E402
from spillover import compute_spillover_scale      # noqa: E402

PRICES = ROOT / "data" / "prices"
OUT = HERE / "results"

UNIVERSE = ["SPY", "QQQ", "IWM", "EWC", "EFA", "EEM",
            "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "SMH",
            "TLT", "IEF", "LQD", "HYG", "TIP", "GLD", "SLV", "DBC", "VNQ"]
OVERLAY = ["TLT", "USO", "UUP", "FXY"]
CASH = "BIL"

E1, E2, E3 = [3, 5, 8, 13, 21], [21, 34, 55, 89], [100, 150, 200, 250]
GRID = [c for c in itertools.product(E1, E2, E3) if c[0] < c[1] < c[2]]
TRAIN_YEARS, TEST_YEARS = 7, list(range(2013, 2027))
MIN_TRAIN_DAYS = 756              # an asset needs >=3y of data in its train window
SELECT_COST = 0.002               # cost per unit of signal change, used in selection
SPREAD_SLIP = 0.002               # 0.20% per unit of turnover
BAND = 0.02                       # no-trade band, fraction of portfolio
TARGET_VOL, VOL_WINDOW = 0.30, 20
CAPS = [0.30, 0.45, 0.60, None]
ACCOUNTS_CAD = [1_500, 10_000, 50_000]
BOOT_REPS, BOOT_BLOCK = 5000, 20


def load(t):
    df = pd.read_csv(PRICES / f"{t}.csv", index_col=0, parse_dates=True)
    return df["Close"].astype(float)


def sharpe(r):
    r = r.dropna()
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0


def metrics(r):
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    dd = (eq / eq.cummax() - 1).min()
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    return {"cagr": cagr, "vol": r.std() * np.sqrt(252), "sharpe": sharpe(r),
            "max_dd": dd, "calmar": cagr / abs(dd) if dd < 0 else np.nan}


# ── data ────────────────────────────────────────────────────────────────
def load_all():
    spy = load("SPY")
    idx = spy.index
    px = pd.DataFrame({t: load(t).reindex(idx) for t in UNIVERSE})
    ov = pd.DataFrame({t: load(t).reindex(idx).ffill() for t in OVERLAY})
    cash = load(CASH).reindex(idx).ffill()
    fx = load("USDCAD=X").reindex(idx).ffill()
    vfv = load("VFV.TO")
    return idx, px, ov, cash, fx, vfv


# ── per-asset parameter selection ──────────────────────────────────────
def precompute_tema(px):
    """TEMA signal for every asset x combo over the full history (causal)."""
    out = {}
    for t in UNIVERSE:
        c = px[t].values
        out[t] = np.vstack([tema_signal(c, *g) for g in GRID])
    return out


def select_params(px, tema):
    """For each test year and asset, the combo with the best train-window Sharpe."""
    rets = px.pct_change()
    years = px.index.year
    chosen = {}
    for y in TEST_YEARS:
        tr = (years >= y - TRAIN_YEARS) & (years <= y - 1)
        chosen[y] = {}
        for t in UNIVERSE:
            r = rets[t].values[tr]
            valid = ~np.isnan(r)
            if valid.sum() < MIN_TRAIN_DAYS:
                continue
            sig = tema[t][:, tr]
            dsig = np.abs(np.diff(sig, axis=1, prepend=sig[:, :1]))
            strat = sig * np.nan_to_num(r) - SELECT_COST * dsig
            strat = strat[:, valid]
            sd = strat.std(axis=1)
            sh = np.where(sd > 0, strat.mean(axis=1) / sd, -np.inf)
            k = int(np.argmax(sh))
            chosen[y][t] = {"combo": GRID[k], "train_sharpe": float(sh[k] * np.sqrt(252))}
    return chosen


def build_signals(px, tema, chosen):
    """Stitch the traded signal (TEMA + Donchian pyramid) from each year's chosen combo."""
    years = px.index.year
    sig = pd.DataFrame(0.0, index=px.index, columns=UNIVERSE)
    for y, picks in chosen.items():
        m = years == y
        for t, p in picks.items():
            k = GRID.index(p["combo"])
            full = donchian_pyramid(px[t].values, tema[t][k])
            sig.loc[m, t] = full[m]
    return sig


# ── sizing ─────────────────────────────────────────────────────────────
def equal_weight(sig, avail, cap):
    n = avail.sum(axis=1).replace(0, np.nan)
    raw = sig.div(n, axis=0).fillna(0.0)
    tot = raw.sum(axis=1)
    raw = raw.mul((1 / tot).clip(upper=1.0).where(tot > 0, 1.0), axis=0)
    return raw.clip(lower=0, upper=cap)


_COV = {}


def vol_target(sig, rets, cap):
    rv = (rets.rolling(VOL_WINDOW).std() * np.sqrt(252)).shift(1)
    raw = (sig * (TARGET_VOL / rv).clip(lower=0, upper=cap)).fillna(0.0)
    if "covv" not in _COV:  # same for every variant: compute once
        cov = rets.shift(1).fillna(0.0).rolling(VOL_WINDOW).cov() * 252
        _COV["covv"] = cov.values.reshape(len(rets), len(rets.columns), len(rets.columns))
    covv = _COV["covv"]
    w = raw.values.copy()
    for i in range(VOL_WINDOW, len(w)):
        x = w[i]
        if x.sum() == 0:
            continue
        pv = float(x @ np.nan_to_num(covv[i]) @ x)
        if pv <= 0:
            w[i] = 0.0
            continue
        y = x * TARGET_VOL / np.sqrt(pv)
        y = np.clip(y, 0, cap if cap is not None else np.inf)
        if y.sum() > 1:
            y /= y.sum()
        w[i] = y
    w[:VOL_WINDOW] = 0.0
    return pd.DataFrame(w, index=rets.index, columns=rets.columns)


# ── execution + costs ──────────────────────────────────────────────────
@nb.njit(cache=True)
def execute(target, rets, prices, cash_ret, account0, band, spread_slip):
    """Apply the no-trade band, then simulate the account with IBKR Fixed costs.

    Timing matches the engine: target[i] is known at the close of day i-1
    (signals are shifted one bar), so we trade at that close and earn day i's return.
    """
    n, m = target.shape
    held = np.zeros(m)
    equity = account0
    out = np.zeros(n)
    turn = np.zeros(n)
    orders = np.zeros(n)
    comm_frac = np.zeros(n)
    for i in range(n):
        cost = 0.0
        for j in range(m):
            tgt = target[i, j]
            dw = 0.0
            if tgt == 0.0 and held[j] != 0.0:
                dw = held[j]
                held[j] = 0.0
            elif abs(tgt - held[j]) > band:
                dw = abs(tgt - held[j])
                held[j] = tgt
            if dw > 0.0:
                px = prices[i - 1, j] if i > 0 else prices[i, j]
                dollars = dw * equity
                c = max(1.0, 0.005 * dollars / px)
                c = min(c, 0.01 * dollars)
                cost += spread_slip * dw + c / equity
                turn[i] += dw
                orders[i] += 1
                comm_frac[i] += c / equity
        g = 0.0
        inv = 0.0
        for j in range(m):
            if held[j] != 0.0 and not np.isnan(rets[i, j]):
                g += held[j] * rets[i, j]
            inv += held[j]
        g += max(0.0, 1.0 - inv) * cash_ret[i]
        r = g - cost
        out[i] = r
        equity *= 1.0 + r
    return out, turn, orders, comm_frac


def run_variant(sizing, cap, overlay_on, account_usd, ctx, spread_slip=SPREAD_SLIP, band=BAND):
    sig, rets, px, avail, scale, cash_r = (ctx[k] for k in
                                           ("sig", "rets", "px", "avail", "scale", "cash_r"))
    w = equal_weight(sig, avail, cap) if sizing == "equal" else vol_target(sig, rets, cap)
    if overlay_on:
        w = w.mul(scale, axis=0)
    w = w.fillna(0.0)
    r, turn, orders, comm = execute(
        w.values, rets.fillna(0.0).values, px.ffill().bfill().values,
        cash_r.values, float(account_usd), band, spread_slip)
    return (pd.Series(r, index=w.index), pd.Series(turn, index=w.index),
            pd.Series(orders, index=w.index), pd.Series(comm, index=w.index), w)


def block_bootstrap_sharpe_diff(a, b, reps, block, seed=0):
    """Stationary bootstrap: share of resamples where Sharpe(a) <= Sharpe(b)."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([a, b])
    n = len(x)
    ar = np.arange(n)
    diffs = np.empty(reps)
    for k in range(reps):
        new = rng.random(n) < 1.0 / block
        new[0] = True
        bid = np.cumsum(new) - 1
        starts_pos = ar[new]
        starts = rng.integers(n, size=len(starts_pos))
        idx = (starts[bid] + ar - starts_pos[bid]) % n
        s = x[idx]
        diffs[k] = (s[:, 0].mean() / s[:, 0].std() - s[:, 1].mean() / s[:, 1].std()) * np.sqrt(252)
    worse = (diffs <= 0).mean()
    return float(worse), np.percentile(diffs, [5, 50, 95])


def main():
    OUT.mkdir(exist_ok=True)
    idx, px, ov, cash, fx, vfv = load_all()
    rets = px.pct_change()
    print(f"Grid: {len(GRID)} combos x {len(UNIVERSE)} ETFs; test years {TEST_YEARS[0]}-{TEST_YEARS[-1]}")

    tema = precompute_tema(px)
    chosen = select_params(px, tema)
    sig = build_signals(px, tema, chosen)
    avail = pd.DataFrame(False, index=idx, columns=UNIVERSE)
    for y, picks in chosen.items():
        avail.loc[idx.year == y, list(picks)] = True
    scale = compute_spillover_scale(ov).reindex(idx).fillna(1.0)
    ctx = {"sig": sig, "rets": rets, "px": px, "avail": avail, "scale": scale,
           "cash_r": cash.pct_change().fillna(0.0)}

    test = idx >= pd.Timestamp(f"{TEST_YEARS[0]}-01-01")
    fx_r = fx.pct_change().fillna(0.0)

    def to_cad(r):
        return ((1 + r) * (1 + fx_r) - 1)[test]

    vfv_r = vfv.pct_change().reindex(idx)[test].dropna()
    spy_cad = to_cad(px["SPY"].pct_change().fillna(0.0))
    usdcad0 = float(fx[test].iloc[0])

    rows, keep = [], {}
    for sizing in ["equal", "vol_target"]:
        for cap in CAPS:
            for ov_on in [True, False]:
                for acct in ACCOUNTS_CAD:
                    r, turn, orders, comm, w = run_variant(sizing, cap, ov_on, acct / usdcad0, ctx)
                    rc = to_cad(r)
                    m = metrics(rc)
                    rows.append({
                        "sizing": sizing, "cap": "none" if cap is None else f"{cap:.0%}",
                        "overlay": ov_on, "account_cad": acct, **m,
                        "avg_invested": float(w[test].sum(axis=1).mean()),
                        "turnover_yr": float(turn[test].mean() * 252),
                        "orders_yr": float(orders[test].mean() * 252),
                        "commission_yr": float(comm[test].mean() * 252),
                    })
                    keep[(sizing, cap, ov_on, acct)] = rc
                    print(f"{sizing:<10} cap={rows[-1]['cap']:<5} overlay={ov_on!s:<5} "
                          f"acct=${acct:>6,}  CAGR {m['cagr']:6.1%}  Sharpe {m['sharpe']:.2f}  "
                          f"MaxDD {m['max_dd']:6.1%}  orders/yr {rows[-1]['orders_yr']:5.0f}  "
                          f"commission/yr {rows[-1]['commission_yr']:.2%}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "variants.csv", index=False)

    bench = {"VFV (CAD)": metrics(vfv_r), "SPY (CAD)": metrics(spy_cad)}
    print("\nBenchmarks:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in bench.items()})

    # Headline variant: production settings (equal weight, 30% cap, overlay on), $10k
    head_key = ("equal", 0.30, True, 10_000)
    head = keep[head_key]
    common = head.index.intersection(vfv_r.index)
    a, b = head.reindex(common).fillna(0.0), vfv_r.reindex(common)
    p_worse, ci = block_bootstrap_sharpe_diff(a.values, b.values, BOOT_REPS, BOOT_BLOCK)

    yearly = []
    for y in TEST_YEARS:
        sa, sb = a[a.index.year == y], b[b.index.year == y]
        if len(sa) < 20:
            continue
        yearly.append({"year": y, "strat_ret": float((1 + sa).prod() - 1),
                       "vfv_ret": float((1 + sb).prod() - 1),
                       "strat_sharpe": sharpe(sa), "vfv_sharpe": sharpe(sb)})
    yearly = pd.DataFrame(yearly)
    yearly["beat_sharpe"] = yearly["strat_sharpe"] > yearly["vfv_sharpe"]
    yearly.to_csv(OUT / "yearly_headline.csv", index=False)

    # How often the per-year choice changed (parameter stability)
    stab = {}
    for t in UNIVERSE:
        seq = [chosen[y][t]["combo"] for y in TEST_YEARS if t in chosen[y]]
        stab[t] = {"years": len(seq), "distinct_combos": len(set(seq)),
                   "changes": sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])}

    summary = {
        "rules": {"universe": UNIVERSE, "grid_size": len(GRID), "train_years": TRAIN_YEARS,
                  "test_years": [TEST_YEARS[0], TEST_YEARS[-1]], "band": BAND,
                  "spread_slip": SPREAD_SLIP, "target_vol": TARGET_VOL},
        "data_end": str(idx[-1].date()),
        "benchmarks": bench,
        "headline": {"variant": "equal weight, 30% cap, overlay on, $10k CAD",
                     **metrics(head), "boot_p_sharpe_not_better": p_worse,
                     "boot_sharpe_diff_5_50_95": list(ci),
                     "years_beat_vfv_sharpe": int(yearly["beat_sharpe"].sum()),
                     "years_total": int(len(yearly))},
        "param_stability": stab,
        "chosen": {str(y): {t: list(p["combo"]) for t, p in v.items()} for y, v in chosen.items()},
    }
    head_m = summary["headline"]
    summary["pass"] = bool(head_m["sharpe"] > bench["VFV (CAD)"]["sharpe"]
                           and head_m["years_beat_vfv_sharpe"] > head_m["years_total"] / 2)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nHeadline:", json.dumps(head_m, default=float, indent=1))
    print("PASS" if summary["pass"] else "FAIL")
    print(yearly.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
