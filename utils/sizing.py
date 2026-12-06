import pandas as pd
import numpy as np

# SYSTEM PARAMETER — locked at Stage 5
# Selected by maximising VAL-period CAGR subject to Sharpe >= 1.2 and MaxDD >= -20%
# VAL period: 2022-01-01 to 2023-12-31 (legitimate selection set)
# TEST period evaluation recorded in vol_sizing.ipynb Cell 8b
DEFAULT_TARGET_VOL = 0.2  # 20.0% annualized

def vol_target_weights(returns, signals, assets,
                        target_vol=DEFAULT_TARGET_VOL,
                        vol_window=20,
                        max_weight_per_asset=0.35,
                        max_total_exposure=1.0):
    """
    Volatility-targeted position sizing.

    Each asset is sized so it contributes equal volatility
    to the portfolio regardless of its raw price volatility.

    Parameters:
    -----------
    returns              : pd.DataFrame — daily asset returns
    signals              : pd.DataFrame — 0/1 position signals per asset
    assets               : list — asset tickers
    target_vol           : float — annualized vol target per asset
                           Default: 0.2 (20.0%) — selected on VAL period
    vol_window           : int — rolling vol estimation window (default 20)
    max_weight_per_asset : float — max allocation per asset (default 0.35)
    max_total_exposure   : float — max total portfolio exposure (default 1.0)

    Returns:
    --------
    pd.DataFrame of daily weights per asset

    Notes:
    ------
    - Weights shifted by 1 day (yesterday vol sizes today position)
    - Only allocates when signal is active (signal = 1)
    - Total exposure capped at max_total_exposure
    - Selected from range 15% to 50% tested on VAL period (2022-2023)
    """
    weights = pd.DataFrame(index=returns.index,
                           columns=assets,
                           dtype=float)
    n = len(assets)

    for ticker in assets:
        realized_vol = returns[ticker].rolling(vol_window).std() * np.sqrt(252)
        vol_weight   = (target_vol / realized_vol / n).clip(0, max_weight_per_asset)
        vol_weight   = vol_weight.shift(1)
        weights[ticker] = signals[ticker] * vol_weight

    # Cap total exposure
    total  = weights.sum(axis=1)
    scale  = (max_total_exposure / total).clip(0, 1)
    weights = weights.mul(scale, axis=0)

    return weights


def equal_weights(signals, assets):
    """
    Simple 1/N equal weight — kept as baseline for comparison.
    """
    n = len(assets)
    return signals[assets] * (1/n)
