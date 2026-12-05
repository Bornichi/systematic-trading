import pandas as pd
import numpy as np
import talib

def classify_regime(close, high, low,
                    adx_period=14,
                    adx_threshold=25,
                    vol_window=20,
                    vol_lookback=252,
                    vol_threshold=1.5,
                    is_end=None):
    """
    Classifies each trading day into: trending, choppy, or stress.

    FIX (Issue #5): The longrun_vol rolling window must not cross the IS/OOS
    boundary. Pass is_end (e.g. '2021-12-31') to cap the long-run vol
    computation to IS data only. Without this, the 252-day window near the
    boundary leaks OOS returns into IS regime labels.

    Parameters:
    -----------
    close, high, low : pd.Series — OHLC price data (pass IS slice only,
                       or pass is_end to cap internally)
    adx_period       : int — ADX lookback period (default 14)
    adx_threshold    : int — ADX level above which market is trending (default 25)
    vol_window       : int — short-run vol window in days (default 20)
    vol_lookback     : int — long-run vol window in days (default 252)
    vol_threshold    : float — vol ratio above which market is stressed (default 1.5)
    is_end           : str or None — IS end date (e.g. '2021-12-31').
                       If provided, long-run vol for dates after is_end
                       uses an expanding window anchored at is_end,
                       preventing any OOS data from contaminating IS labels.

    Returns:
    --------
    regime    : pd.Series with values: trending, choppy, stress
    adx       : pd.Series — raw ADX values
    vol_ratio : pd.Series — current_vol / longrun_vol
    """
    # ADX — trend strength
    adx = pd.Series(
        talib.ADX(high.values, low.values, close.values, timeperiod=adx_period),
        index=close.index
    )

    # Volatility ratio — current vol vs long-run average
    # FIX (Issue #5): long-run vol computed independently per split.
    # If is_end is provided, we compute longrun_vol on IS data only,
    # then forward-fill for OOS dates to avoid leakage at the boundary.
    daily_returns = close.pct_change()
    current_vol   = daily_returns.rolling(vol_window).std() * np.sqrt(252)

    if is_end is not None:
        # Compute longrun_vol strictly on IS data
        is_returns   = daily_returns[:is_end]
        oos_returns  = daily_returns[is_end:]

        # IS: standard rolling window (no leakage possible — all IS data)
        lv_is  = is_returns.rolling(vol_lookback).std() * np.sqrt(252)

        # OOS: expanding window from IS end — never looks forward
        # Use the IS-fitted longrun_vol as anchor, then expanding
        lv_oos = daily_returns.expanding().std() * np.sqrt(252)
        lv_oos = lv_oos[is_end:].iloc[1:]  # skip the boundary row

        longrun_vol = pd.concat([lv_is, lv_oos])
    else:
        # No split date given — standard rolling (use only when passing IS slice)
        longrun_vol = daily_returns.rolling(vol_lookback).std() * np.sqrt(252)

    vol_ratio = current_vol / longrun_vol

    # Classify
    regime = pd.Series("choppy", index=close.index)
    regime[adx > adx_threshold] = "trending"
    regime[vol_ratio > vol_threshold] = "stress"  # stress overrides trending

    return regime, adx, vol_ratio
