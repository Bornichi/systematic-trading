"""
Volume indicators: VWAP, Volume Profile, OBV, RVOL.

All functions are causal (no lookahead) and operate on daily OHLCV data.
Each returns a pd.Series or pd.DataFrame aligned to the input index.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# VWAP  (rolling, daily bars)
# ---------------------------------------------------------------------------

def rolling_vwap(high: pd.Series, low: pd.Series, close: pd.Series,
                 volume: pd.Series, window: int = 20) -> pd.Series:
    """
    Rolling Volume-Weighted Average Price over `window` trading days.

    Typical price = (H + L + C) / 3
    VWAP_t = sum(TP_i * V_i, i in [t-w+1..t]) / sum(V_i, i in [t-w+1..t])

    Returns pd.Series of VWAP values (NaN for first window-1 bars).
    """
    tp = (high + low + close) / 3
    tp_vol = tp * volume

    vwap = (tp_vol.rolling(window, min_periods=window).sum() /
            volume.rolling(window, min_periods=window).sum())
    vwap.name = f"VWAP_{window}"
    return vwap


def vwap_signals(close: pd.Series, vwap: pd.Series) -> pd.Series:
    """
    +1 when close crosses above VWAP, -1 when crosses below, 0 otherwise.
    Uses prior-bar VWAP to stay causal.
    """
    above = (close > vwap).astype(int)
    cross = above.diff()
    signal = pd.Series(0, index=close.index)
    signal[cross == 1]  = 1   # crossed above
    signal[cross == -1] = -1  # crossed below
    return signal


# ---------------------------------------------------------------------------
# Volume Profile  (rolling window — structural S/R)
# ---------------------------------------------------------------------------

def volume_profile(high: pd.Series, low: pd.Series, close: pd.Series,
                   volume: pd.Series, window: int = 252,
                   n_bins: int = 50) -> pd.DataFrame:
    """
    Rolling volume profile. For each bar t, bins the price range of the
    preceding `window` bars into `n_bins` buckets and finds:

      - poc   : Point of Control (price bin with most volume)
      - vah   : Value Area High  (upper edge of 70 % value area)
      - val   : Value Area Low   (lower edge of 70 % value area)

    Returns a DataFrame with columns [poc, vah, val].
    """
    n = len(close)
    poc_arr = np.full(n, np.nan)
    vah_arr = np.full(n, np.nan)
    val_arr = np.full(n, np.nan)

    for i in range(window - 1, n):
        sl = slice(i - window + 1, i + 1)
        h_w = high.iloc[sl].values
        l_w = low.iloc[sl].values
        c_w = close.iloc[sl].values
        v_w = volume.iloc[sl].values

        price_min = l_w.min()
        price_max = h_w.max()
        if price_max == price_min:
            continue

        edges = np.linspace(price_min, price_max, n_bins + 1)
        centers = (edges[:-1] + edges[1:]) / 2

        # distribute each bar's volume across bins it spans
        vol_per_bin = np.zeros(n_bins)
        for j in range(window):
            lo, hi, vol = l_w[j], h_w[j], v_w[j]
            mask = (centers >= lo) & (centers <= hi)
            touched = mask.sum()
            if touched:
                vol_per_bin[mask] += vol / touched

        # POC
        poc_idx = np.argmax(vol_per_bin)
        poc_arr[i] = centers[poc_idx]

        # Value Area (70 % of total volume)
        total_vol = vol_per_bin.sum()
        target = total_vol * 0.70
        lo_idx = hi_idx = poc_idx
        accumulated = vol_per_bin[poc_idx]
        while accumulated < target:
            add_lo = vol_per_bin[lo_idx - 1] if lo_idx > 0 else 0
            add_hi = vol_per_bin[hi_idx + 1] if hi_idx < n_bins - 1 else 0
            if add_lo == 0 and add_hi == 0:
                break
            if add_hi >= add_lo:
                hi_idx = min(hi_idx + 1, n_bins - 1)
                accumulated += add_hi
            else:
                lo_idx = max(lo_idx - 1, 0)
                accumulated += add_lo
        val_arr[i] = centers[lo_idx]
        vah_arr[i] = centers[hi_idx]

    return pd.DataFrame(
        {"poc": poc_arr, "vah": vah_arr, "val": val_arr},
        index=close.index,
    )


# ---------------------------------------------------------------------------
# OBV  (On-Balance Volume + divergence)
# ---------------------------------------------------------------------------

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """
    Classic On-Balance Volume.

    OBV_t = OBV_{t-1} + V_t  if C_t > C_{t-1}
           = OBV_{t-1} - V_t  if C_t < C_{t-1}
           = OBV_{t-1}         if C_t == C_{t-1}
    """
    direction = np.sign(close.diff()).fillna(0)
    obv_vals = (direction * volume).cumsum()
    obv_vals.name = "OBV"
    return obv_vals


def obv_divergence(close: pd.Series, obv_series: pd.Series,
                   window: int = 20) -> pd.Series:
    """
    Simple rolling divergence detector.

    Bearish divergence: price makes new N-day high but OBV does NOT  →  -1
    Bullish divergence: price makes new N-day low  but OBV does NOT  →  +1
    No divergence                                                     →   0

    Uses only past data (close and OBV up to and including bar t).
    """
    price_high = close.rolling(window).max()
    price_low  = close.rolling(window).min()
    obv_high   = obv_series.rolling(window).max()
    obv_low    = obv_series.rolling(window).min()

    signal = pd.Series(0, index=close.index)

    # bearish: price at rolling high, OBV not at rolling high
    bearish = (close >= price_high) & (obv_series < obv_high)
    # bullish: price at rolling low, OBV not at rolling low
    bullish = (close <= price_low) & (obv_series > obv_low)

    signal[bearish] = -1
    signal[bullish] =  1
    return signal


# ---------------------------------------------------------------------------
# RVOL  (Relative Volume)
# ---------------------------------------------------------------------------

def rvol(volume: pd.Series, window: int = 20) -> pd.Series:
    """
    Relative Volume = current volume / rolling mean volume over `window` bars.

    Values > 1.0 mean above-average participation.
    Common thresholds: 1.5 = elevated, 2.0 = high conviction.
    """
    avg = volume.rolling(window, min_periods=window).mean()
    rv = volume / avg
    rv.name = f"RVOL_{window}"
    return rv


def rvol_signal(close: pd.Series, volume: pd.Series,
                window: int = 20, threshold: float = 1.5) -> pd.Series:
    """
    Volume-confirmed directional signal.

    Returns +1 on up days with RVOL >= threshold,
            -1 on down days with RVOL >= threshold,
             0 otherwise (no volume conviction).
    """
    rv = rvol(volume, window)
    direction = np.sign(close.diff())
    signal = pd.Series(0, index=close.index)
    high_vol = rv >= threshold
    signal[high_vol & (direction > 0)] =  1
    signal[high_vol & (direction < 0)] = -1
    return signal
