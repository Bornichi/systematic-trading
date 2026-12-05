"""
Fibonacci Swing Trading Features — Stage 12 Experiment
Reference: Doguc & Erdogan (2006)

All public functions shift output by 1 bar before returning.
This makes them safe for direct use alongside existing signals
(weights[i] * returns[i] convention from portfolio_corrected.py).

ANTI-LOOKAHEAD GUARANTEES
--------------------------
- Swing detection uses left-side lookback only: close[i-lookback:i+1]
- Fibonacci anchors at bar i use swings through bar i (included)
- All outputs shifted 1 bar → trading signal at bar i is based on data through bar i-1
- No right-side confirmation (which would require future bars)
"""

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────
# INTERNAL HELPERS  (no shift — not for direct use in notebook)
# ──────────────────────────────────────────────────────────────

def _detect_swings_raw(close: pd.Series, lookback: int = 10) -> pd.DataFrame:
    """Return swing high/low flags and prices with NO shift applied."""
    n = len(close)
    vals = close.values
    sh = np.zeros(n)
    sl = np.zeros(n)
    sh_px = np.full(n, np.nan)
    sl_px = np.full(n, np.nan)

    for i in range(lookback, n):
        window = vals[i - lookback: i + 1]
        c = vals[i]
        c_prev = vals[i - 1]
        if c == window.max() and c > c_prev:
            sh[i] = 1.0
            sh_px[i] = c
        if c == window.min() and c < c_prev:
            sl[i] = 1.0
            sl_px[i] = c

    return pd.DataFrame({
        'swing_high':       sh,
        'swing_low':        sl,
        'swing_high_price': sh_px,
        'swing_low_price':  sl_px,
    }, index=close.index)


def _fib_levels_raw(
    close: pd.Series,
    swing_lookback: int = 10,
    retracement_window: int = 60,
) -> pd.DataFrame:
    """Return Fibonacci retracement levels with NO shift applied."""
    swings = _detect_swings_raw(close, lookback=swing_lookback)
    sh_px = swings['swing_high_price'].values
    sl_px = swings['swing_low_price'].values
    n = len(close)

    cols = ['fib_0', 'fib_236', 'fib_382', 'fib_500', 'fib_618',
            'fib_100', 'anchor_high', 'anchor_low']
    out = {k: np.full(n, np.nan) for k in cols}

    for i in range(retracement_window, n):
        start = max(0, i - retracement_window)
        h = np.nan
        l = np.nan
        # Search backwards within window for most recent swing high and low
        for j in range(i, start - 1, -1):
            if np.isnan(h) and not np.isnan(sh_px[j]):
                h = sh_px[j]
            if np.isnan(l) and not np.isnan(sl_px[j]):
                l = sl_px[j]
            if not np.isnan(h) and not np.isnan(l):
                break

        if np.isnan(h) or np.isnan(l):
            continue

        rng = h - l
        out['fib_0'][i]       = h
        out['fib_236'][i]     = h - 0.236 * rng
        out['fib_382'][i]     = h - 0.382 * rng
        out['fib_500'][i]     = h - 0.500 * rng
        out['fib_618'][i]     = h - 0.618 * rng
        out['fib_100'][i]     = l
        out['anchor_high'][i] = h
        out['anchor_low'][i]  = l

    return pd.DataFrame(out, index=close.index)


# ──────────────────────────────────────────────────────────────
# PUBLIC FUNCTIONS  (all shift output by 1 bar)
# ──────────────────────────────────────────────────────────────

def detect_swings(close: pd.Series, lookback: int = 10) -> pd.DataFrame:
    """
    Detect swing highs and swing lows using left-side lookback only.

    A swing high at bar i: close[i] is the highest close in [i-lookback, i]
    AND close[i] > close[i-1]. A swing low: symmetric.

    Returns DataFrame with columns:
        swing_high, swing_low (float 0.0/1.0)
        swing_high_price, swing_low_price (float, NaN where no swing)

    Output shifted 1 bar — safe to use as signal/filter alongside system signals.
    """
    raw = _detect_swings_raw(close, lookback=lookback).shift(1)
    # Shift makes first row NaN; fill flag columns with 0 (no swing), keep prices as NaN
    raw['swing_high'] = raw['swing_high'].fillna(0.0)
    raw['swing_low']  = raw['swing_low'].fillna(0.0)
    return raw


def fib_retracement_levels(
    close: pd.Series,
    swing_lookback: int = 10,
    retracement_window: int = 60,
) -> pd.DataFrame:
    """
    Compute Fibonacci retracement levels from the most recent swing high and low.

    At each bar, anchors are the most recent confirmed swing high and swing low
    within the past `retracement_window` bars. Levels:
        fib_0   = swing_high  (0% retracement = top of move)
        fib_236 = swing_high - 0.236 * range
        fib_382 = swing_high - 0.382 * range
        fib_500 = swing_high - 0.500 * range
        fib_618 = swing_high - 0.618 * range
        fib_100 = swing_low   (100% retracement = bottom of move)

    Returns DataFrame with columns: fib_0, fib_236, fib_382, fib_500, fib_618,
    fib_100, anchor_high, anchor_low. NaN when no valid anchor pair exists.

    Output shifted 1 bar before returning.
    """
    return _fib_levels_raw(close, swing_lookback, retracement_window).shift(1)


def fib_retracement_signal(
    close: pd.Series,
    swing_lookback: int = 10,
    retracement_window: int = 60,
    tolerance: float = 0.005,
    level: float = 0.382,
) -> pd.Series:
    """
    Binary signal (0.0 or 1.0) for counter-trend long entry at a Fibonacci level.

    Signal = 1 at bar i when all hold using data through bar i-1 (after shift):
      1. Close has recently (within 3 bars) touched the Fibonacci level price
         (within `tolerance` = 0.5% by default).
      2. Current close is now ABOVE the level (recovering, not still falling).
      3. Valid swing high and swing low anchors exist within `retracement_window`.

    Level 0.382 = 38.2% retracement (primary); 0.500 = 50% retracement.

    Output shifted 1 bar before returning.
    """
    raw_levels = _fib_levels_raw(close, swing_lookback, retracement_window)
    anchor_high = raw_levels['anchor_high'].values
    anchor_low  = raw_levels['anchor_low'].values
    vals = close.values
    n = len(close)
    signal = np.zeros(n)

    for i in range(retracement_window + 3, n):
        h = anchor_high[i]
        l = anchor_low[i]
        if np.isnan(h) or np.isnan(l):
            continue

        fib_price = h - level * (h - l)
        c = vals[i]

        # Condition 2: recovering (current close above the level)
        if c <= fib_price:
            continue

        # Condition 1: current or recent bars within tolerance of level
        touched = False
        for j in range(max(0, i - 3), i + 1):
            if abs(vals[j] - fib_price) / fib_price <= tolerance:
                touched = True
                break

        if touched:
            signal[i] = 1.0

    return pd.Series(signal, index=close.index).shift(1).fillna(0.0)


def swing_breakout_signal(
    close: pd.Series,
    swing_lookback: int = 10,
) -> pd.Series:
    """
    Binary signal (0.0 or 1.0) for Dow Theory closing breakout above prior swing high.

    Signal = 1 at bar i when (using data through bar i-1 after shift):
        close[i] > most recent confirmed swing high price in bars [0, i-1]

    This is the paper's primary long entry — a close above the most recent resistance
    peak on a daily closing basis.

    Output shifted 1 bar before returning.
    """
    swings = _detect_swings_raw(close, lookback=swing_lookback)
    sh_px = swings['swing_high_price'].values
    vals = close.values
    n = len(close)
    signal = np.zeros(n)

    for i in range(swing_lookback + 1, n):
        # Most recent swing high strictly before bar i
        recent_sh = np.nan
        for j in range(i - 1, -1, -1):
            if not np.isnan(sh_px[j]):
                recent_sh = sh_px[j]
                break

        if np.isnan(recent_sh):
            continue

        if vals[i] > recent_sh:
            signal[i] = 1.0

    return pd.Series(signal, index=close.index).shift(1).fillna(0.0)


def fib_fan_termination(
    close: pd.Series,
    swing_lookback: int = 10,
    retracement_window: int = 60,
    fan_ratio: float = 0.618,
) -> pd.Series:
    """
    Binary signal (0.0 or 1.0) for Fibonacci fan line termination (exit signal).

    The fan line originates at the most recent swing low (trend origin) and is
    projected through the 61.8% point of the swing range along the time axis.
    A close BELOW this line signals trend termination.

    Fan line price at bar i:
        fan[i] = origin_price + fan_ratio * (swing_high - origin_price)
                 * (days_from_origin / total_days)
    where total_days = bars from swing low to swing high.

    Signal = 1 when close[i] < fan_line[i].

    NOTE: This is a simplified linear approximation of the phi ellipse exit described
    in Doguc & Erdogan (2006). Phi ellipses require proprietary fitting software.
    The linear fan is a reasonable first-order proxy.

    Output shifted 1 bar before returning.
    """
    swings = _detect_swings_raw(close, lookback=swing_lookback)
    sh_px = swings['swing_high_price'].values
    sl_px = swings['swing_low_price'].values
    vals = close.values
    n = len(close)
    signal = np.zeros(n)

    for i in range(retracement_window, n):
        start = max(0, i - retracement_window)

        # Find most recent swing high and low indices within window (exclude bar i itself)
        sh_idx = None
        sl_idx = None
        for j in range(i - 1, start - 1, -1):
            if sh_idx is None and not np.isnan(sh_px[j]):
                sh_idx = j
            if sl_idx is None and not np.isnan(sl_px[j]):
                sl_idx = j
            if sh_idx is not None and sl_idx is not None:
                break

        if sh_idx is None or sl_idx is None:
            continue

        origin_price = sl_px[sl_idx]
        swing_high_p = sh_px[sh_idx]
        origin_idx   = sl_idx
        total_days   = sh_idx - origin_idx

        if total_days <= 0:
            continue

        days_from_origin = i - origin_idx
        fan_price = (
            origin_price
            + fan_ratio * (swing_high_p - origin_price)
            * (days_from_origin / total_days)
        )

        if vals[i] < fan_price:
            signal[i] = 1.0

    return pd.Series(signal, index=close.index).shift(1).fillna(0.0)


def fib_retrace_exit_signal(
    close: pd.Series,
    swing_lookback: int = 10,
    retracement_window: int = 60,
) -> pd.Series:
    """
    Exit signal for counter-trend longs entered at the 38.2% Fibonacci level.

    Returns 1 when close > 23.6% retracement level — the paper's profit target
    for the counter-trend bounce. The bounce has recovered to near-top territory;
    take profit and wait for the next 38.2% re-entry.

    Stateless: does not track whether a retrace position is open. The calling
    code must maintain that state (see stage12 Cell E).

    Output shifted 1 bar before returning.
    """
    raw = _fib_levels_raw(close, swing_lookback, retracement_window)
    f236 = raw['fib_236'].values
    vals = close.values
    n    = len(close)
    sig  = np.zeros(n)

    for i in range(retracement_window, n):
        if not np.isnan(f236[i]) and vals[i] > f236[i]:
            sig[i] = 1.0

    return pd.Series(sig, index=close.index).shift(1).fillna(0.0)


def pyramid_signal(
    close: pd.Series,
    swing_lookback: int = 10,
    retracement_window: int = 60,
    tolerance: float = 0.005,
) -> pd.Series:
    """
    Three-stage Fibonacci pyramid position sizing signal.

    Implements the position-building model from Doguc & Erdogan (2006):
      Stage 1 (signal = 1/6 ≈ 0.167): swing breakout above prior swing high
      Stage 2 (signal = 0.5):          price pulls back to 38.2% Fib and recovers
      Stage 3 (signal = 1.0):          price closes above a new, higher swing high

    When multiplied by a vol-target weight, stages 1/2/3 map to roughly
    1/6, 1/2, and full risk — equivalent to the paper's 10%/30%/60% of equity
    pyramid expressed as a fraction of the target position size.

    State transitions:
      0 → 1  Close > most recent prior swing high (Dow Theory breakout)
      1 → 2  Price touches 38.2% Fib level (within tolerance) then recovers above it
      1 → 3  Close > new swing high that is higher than entry swing high (skip Stage 2)
      2 → 3  Close > new swing high that is higher than entry swing high
      1 → 0  Close < 50% Fib level snapshotted at Stage 1 entry (failed breakout)
      2 → 0  Close < 50% Fib level snapshotted at Stage 1 entry (support broken)
      3 → 0  Close < 61.8% Fib level (rolling — trend termination)

    The 38.2% and 50% levels are snapshotted at Stage 1 entry so the stop and
    add-on target do not drift as new anchors form. The 61.8% exit in Stage 3
    uses the rolling level to track the current trend context.

    Output shifted 1 bar before returning.
    """
    swings = _detect_swings_raw(close, swing_lookback)
    raw    = _fib_levels_raw(close, swing_lookback, retracement_window)

    sh_px = swings['swing_high_price'].values
    f382  = raw['fib_382'].values
    f500  = raw['fib_500'].values
    f618  = raw['fib_618'].values
    vals  = close.values
    n     = len(close)

    sig_arr       = np.zeros(n)
    stage         = 0
    entry_sh      = np.nan   # swing high that triggered Stage 1
    snap_fib_382  = np.nan   # 38.2% level at Stage 1 entry (fixed reference)
    snap_fib_500  = np.nan   # 50% level at Stage 1 entry (fixed stop)
    touched_382   = False

    start = max(swing_lookback, retracement_window)

    for i in range(start, n):
        c = vals[i]

        # ── Stage 0: flat — scan for swing breakout ────────────────────────
        if stage == 0:
            recent_sh = np.nan
            for j in range(i - 1, max(0, i - retracement_window) - 1, -1):
                if not np.isnan(sh_px[j]):
                    recent_sh = sh_px[j]
                    break
            if not np.isnan(recent_sh) and c > recent_sh:
                stage        = 1
                entry_sh     = recent_sh
                snap_fib_382 = f382[i]
                snap_fib_500 = f500[i]
                touched_382  = False
                sig_arr[i]   = 1.0 / 6.0

        # ── Stages 1 & 2: in position, building ───────────────────────────
        elif stage in (1, 2):

            # Stop: price fell below 50% Fib (snapshotted at entry)
            if not np.isnan(snap_fib_500) and c < snap_fib_500:
                stage = 0
                entry_sh = snap_fib_382 = snap_fib_500 = np.nan
                touched_382 = False
                sig_arr[i]  = 0.0
                continue

            # Upgrade: new higher swing high breaks → Stage 3 (full size)
            new_sh = np.nan
            for j in range(i - 1, max(0, i - retracement_window) - 1, -1):
                if not np.isnan(sh_px[j]) and sh_px[j] > entry_sh:
                    new_sh = sh_px[j]
                    break
            if not np.isnan(new_sh) and c > new_sh:
                stage      = 3
                sig_arr[i] = 1.0
                continue

            if stage == 1:
                # Track whether 38.2% was touched (within tolerance, or below it)
                if not np.isnan(snap_fib_382):
                    if c <= snap_fib_382 * (1.0 + tolerance):
                        touched_382 = True
                    # Recover above 38.2% after touching → Stage 2
                    if touched_382 and c > snap_fib_382:
                        stage      = 2
                        sig_arr[i] = 0.5
                        continue
                sig_arr[i] = 1.0 / 6.0

            else:  # stage == 2
                sig_arr[i] = 0.5

        # ── Stage 3: full position — exit on trend termination ─────────────
        elif stage == 3:
            if not np.isnan(f618[i]) and c < f618[i]:
                stage = 0
                entry_sh = snap_fib_382 = snap_fib_500 = np.nan
                sig_arr[i] = 0.0
            else:
                sig_arr[i] = 1.0

    return pd.Series(sig_arr, index=close.index).shift(1).fillna(0.0)
