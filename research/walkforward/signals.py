"""Fast (numba) versions of the engine's TEMA and Donchian-pyramid signals.

They must match src/portfolio_corrected.py exactly; tests/test_walkforward.py
checks that on real and synthetic prices.
"""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def ema(x, span):
    """EMA as vectorbt computes it (adjust=False), NaN until `span` values seen."""
    n = len(x)
    out = np.full(n, np.nan)
    alpha = 2.0 / (span + 1.0)
    m = np.nan
    count = 0
    for i in range(n):
        v = x[i]
        if np.isnan(v):
            continue
        if np.isnan(m):
            m = v
        else:
            m = alpha * v + (1 - alpha) * m
        count += 1
        if count >= span:
            out[i] = m
    return out


@nb.njit(cache=True)
def _above(a, b, i):
    # vectorbt crossed_above: a[i] > b[i] and a[i-1] < b[i-1] (NaN -> False)
    if i == 0:
        return False
    if np.isnan(a[i]) or np.isnan(b[i]) or np.isnan(a[i - 1]) or np.isnan(b[i - 1]):
        return False
    return a[i] > b[i] and a[i - 1] < b[i - 1]


@nb.njit(cache=True)
def tema_signal(close, e1n, e2n, e3n):
    """Binary TEMA crossover position, shifted one bar (no look-ahead)."""
    e1 = ema(close, e1n)
    e2 = ema(close, e2n)
    e3 = ema(close, e3n)
    n = len(close)
    pos = np.zeros(n)
    in_trade = False
    for i in range(n):
        entry = _above(e1, e2, i) or _above(e1, e3, i) or _above(e2, e3, i)
        exit_ = _above(e2, e1, i) or _above(e3, e1, i) or _above(e3, e2, i)
        if entry and not in_trade:
            in_trade = True
        elif exit_ and in_trade:
            in_trade = False
        pos[i] = 1.0 if in_trade else 0.0
    out = np.zeros(n)
    out[1:] = pos[:-1]
    return out


@nb.njit(cache=True)
def donchian_pyramid(close, tema, don_period=20, max_adds=2, add_size=0.5):
    """Scale an active TEMA position 1.0 -> 1.5 -> 2.0 as the prior 20-day high advances."""
    n = len(close)
    don_high = np.full(n, np.nan)
    for i in range(1, n):
        if i - don_period < 0:
            continue
        m = -np.inf
        ok = True
        for j in range(i - don_period, i):  # close.shift(1).rolling(don_period).max()
            if np.isnan(close[j]):
                ok = False
                break
            if close[j] > m:
                m = close[j]
        if ok:
            don_high[i] = m
    out = np.zeros(n)
    adds = 0
    last = np.nan
    in_trade = False
    for i in range(n):
        if tema[i] == 0:
            adds = 0
            last = np.nan
            in_trade = False
        elif not in_trade:
            in_trade = True
            adds = 0
            last = don_high[i]
            out[i] = 1.0
        else:
            cur = don_high[i]
            if (not np.isnan(cur)) and (not np.isnan(last)) and cur > last and adds < max_adds:
                adds += 1
                last = cur
            out[i] = 1.0 + adds * add_size
    return out


@nb.njit(cache=True)
def tema_signal_sturdy(close, e1n, e2n, e3n):
    """Enter on any upward cross (as the engine does); exit ONLY when fast crosses below slow."""
    e1 = ema(close, e1n)
    e2 = ema(close, e2n)
    e3 = ema(close, e3n)
    n = len(close)
    out = np.zeros(n)
    in_trade = False
    prev = 0.0
    for i in range(n):
        entry = _above(e1, e2, i) or _above(e1, e3, i) or _above(e2, e3, i)
        exit_ = _above(e3, e1, i)
        if entry and not in_trade:
            in_trade = True
        elif exit_ and in_trade:
            in_trade = False
        out[i] = prev
        prev = 1.0 if in_trade else 0.0
    return out
