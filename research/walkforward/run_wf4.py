"""Phase B, test 4: test 3 with a low-turnover overlay switch.

Fixed Dec 6, 2026 before running. Identical to test 3 (same optimised picks,
reused from results_test3/cache) except the overlay: the combined spillover
scale drives a two-level switch with hysteresis. Exposure drops to 50% when
the scale falls below 0.7; it returns to 100% only after the scale has been
1.0 for 10 consecutive days. Headline = overlay switch on, $10k CAD.

Phase B, test 3: test 2 + the notebook's search space + the sturdier exit.

Fixed Dec 6, 2026 before running. Identical to test 2 except:
  (a) search space as in the notebooks: medium and slow may be in either order
      (fast < medium, fast < slow, |medium - slow| >= 20);
  (b) exit only when fast crosses below slow (entries unchanged).

Test 2 docstring follows.

Rules (fixed Dec 6, 2026 before running):
  1. Universe: the same 25 unleveraged ETFs.
  2. Per asset, per test year: search a large triple-EMA grid on the previous
     10 years (fast 2-30 step 1, medium 10-120 step 2, slow 50-300 step 5).
     Each combo is scored by the mean train Sharpe of its 3x3x3 neighbourhood
     (itself + adjacent grid points), so isolated lucky peaks lose to plateaus.
     Best neighbourhood score wins.
  3. Rank assets by that score; keep the top 10, skipping any asset whose train
     returns correlate > 0.8 with one already kept.
  4. Trade the next calendar year: binary TEMA signal (engine logic), 10% per
     selected asset, rest in BIL. No pyramid. Overlay on and off.
  5. Costs: 0.20% spread/slippage per unit traded + IBKR Fixed ($0.005/sh,
     $1 min, 1% max). Benchmark VFV in CAD. Block bootstrap. Pass mark: higher
     Sharpe than VFV after costs and in most test years.
"""
import json
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import run_walkforward as W          # noqa: E402  (data loading, execution, metrics)
from signals import ema               # noqa: E402

FAST = np.arange(2, 31, 1)
MED = np.arange(10, 121, 2)
SLOW = np.arange(50, 301, 5)
TRAIN_YEARS = 10
TEST_YEARS = list(range(2015, 2027))
MIN_TRAIN_DAYS = 1260
TOP_N = 10
MAX_CORR = 0.8
SELECT_COST = 0.002
OUT = HERE / "results_test4"
CACHE = HERE / "results_test3" / "cache"


@nb.njit(cache=True)
def _cross_up(a, b, i):
    if i == 0:
        return False
    if np.isnan(a[i]) or np.isnan(b[i]) or np.isnan(a[i - 1]) or np.isnan(b[i - 1]):
        return False
    return a[i] > b[i] and a[i - 1] < b[i - 1]


@nb.njit(cache=True)
def _signal(e1, e2, e3, out):
    n = len(e1)
    in_trade = False
    prev = 0.0
    for i in range(n):
        up = _cross_up(e1, e2, i) or _cross_up(e1, e3, i) or _cross_up(e2, e3, i)
        dn = _cross_up(e3, e1, i)
        if up and not in_trade:
            in_trade = True
        elif dn and in_trade:
            in_trade = False
        out[i] = prev                      # shifted one bar
        prev = 1.0 if in_trade else 0.0


@nb.njit(parallel=True, cache=True)
def grid_sharpes(emas_f, emas_m, emas_s, fast, med, slow, ret, valid, win_lo, win_hi, cost):
    """Train Sharpe for every (fast, med, slow) combo and every train window.

    Returns array [nf, nm, ns, n_windows]; NaN for invalid combos (f>=m or m>=s)
    or windows with too little data.
    """
    nf, nm, ns = len(fast), len(med), len(slow)
    nw = len(win_lo)
    n = len(ret)
    out = np.full((nf, nm, ns, nw), np.nan)
    for a in nb.prange(nf):
        sig = np.zeros(n)
        r = np.zeros(n)
        cs = np.zeros(n + 1)
        cs2 = np.zeros(n + 1)
        cv = np.zeros(n + 1)
        for b in range(nm):
            if fast[a] >= med[b]:
                continue
            for c in range(ns):
                if fast[a] >= slow[c] or abs(med[b] - slow[c]) < 20:
                    continue
                _signal(emas_f[a], emas_m[b], emas_s[c], sig)
                for i in range(n):
                    d = abs(sig[i] - sig[i - 1]) if i > 0 else 0.0
                    r[i] = sig[i] * ret[i] - cost * d if valid[i] else 0.0
                    cs[i + 1] = cs[i] + r[i]
                    cs2[i + 1] = cs2[i] + r[i] * r[i]
                    cv[i + 1] = cv[i] + (1.0 if valid[i] else 0.0)
                for w in range(nw):
                    lo, hi = win_lo[w], win_hi[w]
                    k = cv[hi] - cv[lo]
                    if k < 1260:
                        continue
                    m = (cs[hi] - cs[lo]) / k
                    v = (cs2[hi] - cs2[lo]) / k - m * m
                    if v > 0:
                        out[a, b, c, w] = m / np.sqrt(v) * np.sqrt(252.0)
    return out


def neighbourhood_mean(S):
    """Mean over the 3x3x3 cube around each point, ignoring invalid (NaN) points."""
    valid = ~np.isnan(S)
    X = np.where(valid, S, 0.0)
    tot = np.zeros_like(X)
    cnt = np.zeros_like(X)
    nf, nm, ns = S.shape
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            for dc in (-1, 0, 1):
                sa = slice(max(da, 0), nf + min(da, 0)); ta = slice(max(-da, 0), nf + min(-da, 0))
                sb = slice(max(db, 0), nm + min(db, 0)); tb = slice(max(-db, 0), nm + min(-db, 0))
                sc = slice(max(dc, 0), ns + min(dc, 0)); tc = slice(max(-dc, 0), ns + min(-dc, 0))
                tot[ta, tb, tc] += X[sa, sb, sc]
                cnt[ta, tb, tc] += valid[sa, sb, sc]
    out = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    out[~valid] = np.nan
    return out


def optimise_asset(t, close, idx):
    """Cache per asset: best combo per test year (smoothed) + raw best for comparison."""
    f = CACHE / f"{t}.json"
    if f.exists():
        return json.loads(f.read_text())
    c = close.values.astype(float)
    ret = np.nan_to_num(close.pct_change().values)
    valid = ~np.isnan(close.pct_change().values)
    ef = np.vstack([ema(c, int(s)) for s in FAST])
    em = np.vstack([ema(c, int(s)) for s in MED])
    es = np.vstack([ema(c, int(s)) for s in SLOW])
    years = idx.year.values
    lo, hi = [], []
    for y in TEST_YEARS:
        m = np.where((years >= y - TRAIN_YEARS) & (years <= y - 1))[0]
        lo.append(m[0]); hi.append(m[-1] + 1)
    S = grid_sharpes(ef, em, es, FAST, MED, SLOW, ret, valid,
                     np.array(lo), np.array(hi), SELECT_COST)
    res = {}
    for w, y in enumerate(TEST_YEARS):
        Sw = S[..., w]
        if np.all(np.isnan(Sw)):
            continue
        N = neighbourhood_mean(Sw)
        a, b, cc = np.unravel_index(np.nanargmax(N), N.shape)
        ra, rb, rc = np.unravel_index(np.nanargmax(Sw), Sw.shape)
        res[str(y)] = {"combo": [int(FAST[a]), int(MED[b]), int(SLOW[cc])],
                       "score": float(N[a, b, cc]), "own_sharpe": float(Sw[a, b, cc]),
                       "raw_best": [int(FAST[ra]), int(MED[rb]), int(SLOW[rc])],
                       "raw_best_sharpe": float(Sw[ra, rb, rc]),
                       "raw_best_neigh": float(N[ra, rb, rc])}
    f.write_text(json.dumps(res))
    return res


def overlay_switch(raw, off_below=0.7, clear_days=10, low=0.5):
    """Two-level exposure switch with hysteresis, driven by the spillover scale."""
    out = np.ones(len(raw))
    state, clear = 1.0, 0
    for i, v in enumerate(raw.values):
        if state == 1.0 and v < off_below:
            state, clear = low, 0
        elif state == low:
            clear = clear + 1 if v >= 1.0 else 0
            if clear >= clear_days:
                state = 1.0
        out[i] = state
    return pd.Series(out, index=raw.index)


def select_assets(opt, rets, idx):
    """Top-N by neighbourhood score, skipping assets correlated > MAX_CORR with a pick."""
    years = idx.year
    picks = {}
    for y in TEST_YEARS:
        cand = sorted([(o[str(y)]["score"], t) for t, o in opt.items() if str(y) in o], reverse=True)
        tr = rets[(years >= y - TRAIN_YEARS) & (years <= y - 1)]
        corr = tr.corr()
        chosen = []
        for score, t in cand:
            if all(abs(corr.loc[t, k]) <= MAX_CORR for k in chosen):
                chosen.append(t)
            if len(chosen) == TOP_N:
                break
        picks[y] = {t: opt[t][str(y)]["combo"] for t in chosen}
    return picks


def main(stage="all"):
    OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    idx, px, ov, cash, fx, vfv = W.load_all()
    n_combos = sum(1 for a in FAST for b in MED for c in SLOW if a < b and a < c and abs(b - c) >= 20)
    print(f"Grid: {n_combos:,} combos per ETF")
    opt = {}
    for t in W.UNIVERSE:
        done = (CACHE / f"{t}.json").exists()
        if stage == "optimise" or not done:
            import time; t0 = time.time()
            opt[t] = optimise_asset(t, px[t], idx)
            if not done:
                print(f"  {t}: optimised in {time.time()-t0:.0f}s", flush=True)
        else:
            opt[t] = optimise_asset(t, px[t], idx)
    if stage == "optimise":
        return

    rets = px.pct_change()
    picks = select_assets(opt, rets, idx)
    from signals import tema_signal_sturdy as tema_signal
    sig = pd.DataFrame(0.0, index=idx, columns=W.UNIVERSE)
    for y, p in picks.items():
        m = idx.year == y
        for t, (a, b, c) in p.items():
            sig.loc[m, t] = tema_signal(px[t].values.astype(float), a, b, c)[m]
    target = sig / TOP_N
    raw_scale = W.compute_spillover_scale(ov).reindex(idx).fillna(1.0)
    scale = overlay_switch(raw_scale)
    n_sw = int((scale.diff().abs() > 0)[idx >= pd.Timestamp(f"{TEST_YEARS[0]}-01-01")].sum())
    print(f"Overlay switches in test period: {n_sw} ({n_sw / len(TEST_YEARS):.1f}/yr); "
          f"time at 50%: {(scale[idx >= pd.Timestamp(f'{TEST_YEARS[0]}-01-01')] < 1).mean():.1%}")

    test = idx >= pd.Timestamp(f"{TEST_YEARS[0]}-01-01")
    fx_r = fx.pct_change().fillna(0.0)
    to_cad = lambda r: ((1 + r) * (1 + fx_r) - 1)[test]
    vfv_r = vfv.pct_change().reindex(idx)[test].dropna()
    u0 = float(fx[test].iloc[0])
    cash_r = cash.pct_change().fillna(0.0)

    rows, keep = [], {}
    for ov_on in [False, True]:
        w = target.mul(scale, axis=0) if ov_on else target
        gross = to_cad((w * rets.fillna(0)).sum(axis=1) + (1 - w.sum(axis=1)).clip(lower=0) * cash_r)
        gm = W.metrics(gross)
        rows.append({"overlay": ov_on, "account_cad": "before costs", **gm})
        for acct in W.ACCOUNTS_CAD:
            r, turn, orders, comm = W.execute(w.values, rets.fillna(0).values,
                                              px.ffill().bfill().values, cash_r.values,
                                              acct / u0, 1e-9, W.SPREAD_SLIP)
            rc = to_cad(pd.Series(r, index=idx))
            m = W.metrics(rc)
            rows.append({"overlay": ov_on, "account_cad": acct, **m,
                         "orders_yr": float(orders[test].mean() * 252),
                         "turnover_yr": float(turn[test].mean() * 252),
                         "commission_yr": float(comm[test].mean() * 252),
                         "avg_invested": float(w[test].sum(axis=1).mean())})
            keep[(ov_on, acct)] = rc
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "variants.csv", index=False)
    print(res.round(3).to_string(index=False))
    print("VFV:", {k: round(v, 3) for k, v in W.metrics(vfv_r).items()})

    head = keep[(True, 10_000)]
    common = head.index.intersection(vfv_r.index)
    a, b = head.reindex(common).fillna(0.0), vfv_r.reindex(common)
    p_worse, ci = W.block_bootstrap_sharpe_diff(a.values, b.values, W.BOOT_REPS, W.BOOT_BLOCK)
    yearly = pd.DataFrame([{"year": y, "strat": float((1 + a[a.index.year == y]).prod() - 1),
                            "vfv": float((1 + b[b.index.year == y]).prod() - 1),
                            "strat_sharpe": W.sharpe(a[a.index.year == y]),
                            "vfv_sharpe": W.sharpe(b[b.index.year == y])} for y in TEST_YEARS])
    yearly["beat"] = yearly.strat_sharpe > yearly.vfv_sharpe
    yearly.to_csv(OUT / "yearly_headline.csv", index=False)
    print(yearly.round(3).to_string(index=False))

    # Robustness diagnostics: did plateau picks hold up better than raw peaks?
    diag = []
    for t, o in opt.items():
        for y, v in o.items():
            yy = int(y); m = idx.year == yy
            r = rets[t].fillna(0).values
            def nxt(cmb):
                s = tema_signal(px[t].values.astype(float), *cmb)
                x = (s * r)[m]
                return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0.0
            diag.append({"asset": t, "year": yy, "plateau_train": v["own_sharpe"],
                         "plateau_next": nxt(v["combo"]), "peak_train": v["raw_best_sharpe"],
                         "peak_next": nxt(v["raw_best"])})
    diag = pd.DataFrame(diag)
    diag.to_csv(OUT / "plateau_vs_peak.csv", index=False)
    hm = W.metrics(head)
    summary = {
        "grid_combos": n_combos, "train_years": TRAIN_YEARS, "top_n": TOP_N, "max_corr": MAX_CORR,
        "headline": {"variant": "signals only, 10 x 10%, overlay switch, $10k CAD", **hm,
                     "boot_p_not_better": p_worse, "boot_diff_5_50_95": list(ci),
                     "years_beat": int(yearly.beat.sum()), "years": len(yearly)},
        "vfv": W.metrics(vfv_r),
        "plateau_vs_peak_mean": diag[["plateau_train", "plateau_next", "peak_train", "peak_next"]].mean().to_dict(),
        "picks": {str(y): p for y, p in picks.items()},
    }
    summary["pass"] = bool(hm["sharpe"] > summary["vfv"]["sharpe"] and yearly.beat.sum() > len(yearly) / 2)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("headline", "plateau_vs_peak_mean", "pass")}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
