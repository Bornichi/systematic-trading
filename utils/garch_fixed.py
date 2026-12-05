import pandas as pd
import numpy as np
from arch import arch_model

def compute_garch_vol(returns, burnin=252, refit_freq=21):
    """
    Computes rolling GARCH(1,1) 1-day-ahead vol forecasts.

    Use as: risk monitoring overlay, not primary sizing.
    Primary sizing uses rolling vol (utils/sizing.py).

    GARCH underperformed rolling vol on the 2022-2026 OOS period
    due to speed of 2022 rate-hike vol regime change.
    Revisit when more OOS data accumulates.

    FIX (Issue #12): Raw variance is now stored directly between
    refits (last_raw_var) instead of being reconstructed from
    annualized vol. The old approach:
        prev_var = (vol_forecasts.iloc[i-1] / np.sqrt(252) * 100) ** 2
    created compounding approximation error across the 21 inter-refit
    days — each step amplified the error from the previous step.
    The fix stores the raw variance in %-squared units and uses it
    directly in the GARCH(1,1) recursion.

    Parameters:
    -----------
    returns     : pd.Series — daily asset returns
    burnin      : int — days before GARCH kicks in (default 252)
    refit_freq  : int — refit every N days (default 21)

    Returns:
    --------
    pd.Series of annualized GARCH vol forecasts (shifted 1 day)
    """
    vol_forecasts = pd.Series(index=returns.index, dtype=float)
    n = len(returns)
    rolling_std = returns.rolling(20).std() * np.sqrt(252)
    vol_forecasts[:burnin] = rolling_std[:burnin]

    last_params  = None
    last_raw_var = None  # FIX (Issue #12): store raw variance in %-squared units

    for i in range(burnin, n):
        if (i - burnin) % refit_freq == 0:
            training = returns.iloc[:i] * 100
            try:
                model  = arch_model(training, vol="Garch", p=1, q=1,
                                    dist="Normal", rescale=False)
                result = model.fit(disp="off", show_warning=False)
                last_params  = result.params
                forecast     = result.forecast(horizon=1, reindex=False)
                var_forecast = forecast.variance.values[-1, 0]  # %-squared units
                last_raw_var = var_forecast  # FIX: store raw — no round-trip
                vol_daily    = np.sqrt(var_forecast) / 100
                vol_forecasts.iloc[i] = vol_daily * np.sqrt(252)
            except Exception:
                vol_forecasts.iloc[i] = rolling_std.iloc[i]
        else:
            if last_params is not None and last_raw_var is not None:
                try:
                    recent   = returns.iloc[i-1] * 100
                    omega    = last_params["omega"]
                    alpha    = last_params["alpha[1]"]
                    beta     = last_params["beta[1]"]
                    # FIX (Issue #12): use stored raw variance directly.
                    # Old code reconstructed prev_var from annualized vol,
                    # creating compounding approximation error between refits.
                    new_var      = omega + alpha * recent**2 + beta * last_raw_var
                    last_raw_var = new_var  # update for next step
                    vol_forecasts.iloc[i] = np.sqrt(new_var) / 100 * np.sqrt(252)
                except Exception:
                    vol_forecasts.iloc[i] = vol_forecasts.iloc[i-1]
            else:
                vol_forecasts.iloc[i] = rolling_std.iloc[i]

    return vol_forecasts.shift(1)


def garch_risk_alert(garch_vols, rolling_vols, threshold=1.3):
    """
    Compares GARCH vs rolling vol.
    Returns assets where GARCH forecasts significantly more risk
    than rolling vol — potential early warning of vol regime change.

    threshold: GARCH/rolling ratio above which alert fires (default 1.3)
    """
    ratio  = garch_vols / rolling_vols
    alerts = ratio[ratio > threshold].dropna()
    return alerts