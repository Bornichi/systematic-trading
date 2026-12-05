import pandas as pd
import numpy as np
from scipy import stats

def signal_correlation(signals):
    """Returns pairwise correlation matrix of position signals."""
    return signals.corr()

def momentum_score(prices, lookback=252, skip=21):
    """
    Cross-sectional momentum: 12m-1m return, ranked 0-1.
    Returns (raw_scores, ranked_scores)
    """
    long_ret  = prices.pct_change(lookback)
    short_ret = prices.pct_change(skip)
    raw       = long_ret - short_ret
    ranked    = raw.rank(axis=1, pct=True)
    return raw, ranked

def alpha_beta(portfolio_returns, market_returns):
    """
    OLS decomposition: portfolio = alpha + beta * market.
    Returns dict with beta, alpha_annual, r_squared.
    """
    aligned = pd.DataFrame({
        "portfolio": portfolio_returns,
        "market":    market_returns
    }).dropna()

    slope, intercept, r, _, _ = stats.linregress(
        aligned["market"], aligned["portfolio"]
    )
    return {
        "beta":         round(slope, 3),
        "alpha_daily":  round(intercept, 6),
        "alpha_annual": round((1 + intercept) ** 252 - 1, 4),
        "r_squared":    round(r**2, 3)
    }
