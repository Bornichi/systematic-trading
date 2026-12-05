import pandas as pd
import numpy as np

# ============================================================
# SPILLOVER OVERLAY v2.0
# Updated Stage 8 — Added Currency stress signals
#
# Four independent risk channels:
#   1. Bond stress    (TLT) — rate/duration risk
#   2. Oil spike      (USO) — inflation/commodity risk  
#   3. Dollar spike   (UUP) — risk-off capital flows
#   4. Yen strength   (FXY) — carry trade unwind
#
# All four channels have zero overlap with each other
# Parameters selected on IS period (2015-2021).
# True holdout TEST results recorded in Cell 10b.
# ============================================================

# Production parameters — selected on IS period (2015-2021)
# See spillover_expansion.ipynb Cell 10b for TEST holdout results
BOND_MILD_THRESHOLD   = -0.02
BOND_SEVERE_THRESHOLD = -0.05
BOND_MILD_SCALE       =  0.60
BOND_SEVERE_SCALE     =  0.30

OIL_SPIKE_THRESHOLD   =  0.15
OIL_SEVERE_THRESHOLD  =  0.25
OIL_MILD_SCALE        =  0.70
OIL_SEVERE_SCALE      =  0.40

DOLLAR_MILD_THRESHOLD =  0.02
DOLLAR_SEVERE_THRESHOLD= 0.04
DOLLAR_MILD_SCALE     =  0.70
DOLLAR_SEVERE_SCALE   =  0.40

YEN_MILD_THRESHOLD    =  0.02
YEN_SEVERE_THRESHOLD  =  0.04
YEN_MILD_SCALE        =  0.70
YEN_SEVERE_SCALE      =  0.40


def compute_spillover_scale(prices, lookback=20):
    """
    Computes daily position scaling factor based on
    bond, oil, dollar and yen market conditions.

    Parameters:
    -----------
    prices   : pd.DataFrame — must contain TLT, USO, UUP, FXY columns
    lookback : int — return lookback window in days (default 20)

    Returns:
    --------
    pd.Series of daily scale factors
    Shift(1) applied — no lookahead bias

    Four independent channels — zero pairwise overlap observed on VAL period.
    """
    # Bond filter (TLT)
    tlt_ret    = prices["TLT"].pct_change(lookback).shift(1)
    bond_scale = pd.Series(1.0, index=prices.index)
    bond_scale[tlt_ret < BOND_MILD_THRESHOLD]   = BOND_MILD_SCALE
    bond_scale[tlt_ret < BOND_SEVERE_THRESHOLD] = BOND_SEVERE_SCALE

    # Oil filter (USO)
    uso_ret   = prices["USO"].pct_change(lookback).shift(1)
    oil_scale = pd.Series(1.0, index=prices.index)
    oil_scale[uso_ret > OIL_SPIKE_THRESHOLD]   = OIL_MILD_SCALE
    oil_scale[uso_ret > OIL_SEVERE_THRESHOLD]  = OIL_SEVERE_SCALE

    # Dollar filter (UUP)
    uup_ret    = prices["UUP"].pct_change(lookback).shift(1)
    uup_scale  = pd.Series(1.0, index=prices.index)
    uup_scale[uup_ret > DOLLAR_MILD_THRESHOLD]   = DOLLAR_MILD_SCALE
    uup_scale[uup_ret > DOLLAR_SEVERE_THRESHOLD] = DOLLAR_SEVERE_SCALE

    # Yen filter (FXY)
    fxy_ret   = prices["FXY"].pct_change(lookback).shift(1)
    fxy_scale = pd.Series(1.0, index=prices.index)
    fxy_scale[fxy_ret > YEN_MILD_THRESHOLD]   = YEN_MILD_SCALE
    fxy_scale[fxy_ret > YEN_SEVERE_THRESHOLD] = YEN_SEVERE_SCALE

    # Combined — all four channels multiplied
    combined = bond_scale * oil_scale * uup_scale * fxy_scale
    return combined


def spillover_status(prices, lookback=20):
    """
    Returns current spillover status for daily monitoring.
    Shows which channels are active and current scale.
    """
    tlt_ret = prices["TLT"].pct_change(lookback).iloc[-1]
    uso_ret = prices["USO"].pct_change(lookback).iloc[-1]
    uup_ret = prices["UUP"].pct_change(lookback).iloc[-1]
    fxy_ret = prices["FXY"].pct_change(lookback).iloc[-1]
    scale   = compute_spillover_scale(prices).iloc[-1]

    status = {
        "tlt_20d":          round(tlt_ret, 4),
        "uso_20d":          round(uso_ret, 4),
        "uup_20d":          round(uup_ret, 4),
        "fxy_20d":          round(fxy_ret, 4),
        "bond_stress":      tlt_ret < BOND_MILD_THRESHOLD,
        "oil_spike":        uso_ret > OIL_SPIKE_THRESHOLD,
        "dollar_spike":     uup_ret > DOLLAR_MILD_THRESHOLD,
        "yen_strength":     fxy_ret > YEN_MILD_THRESHOLD,
        "combined_scale":   round(scale, 3),
        "at_full_exposure": scale >= 1.0,
        "channels_active":  sum([
            tlt_ret < BOND_MILD_THRESHOLD,
            uso_ret > OIL_SPIKE_THRESHOLD,
            uup_ret > DOLLAR_MILD_THRESHOLD,
            fxy_ret > YEN_MILD_THRESHOLD,
        ])
    }
    return status
