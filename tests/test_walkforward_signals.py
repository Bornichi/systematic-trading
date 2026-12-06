"""The fast walk-forward signals must match the engine exactly."""
import os
import sys

import numpy as np
import pytest

from conftest import make_prices

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "research", "walkforward"))


@pytest.mark.parametrize("ticker,params", [("SPY", (4, 42, 138)), ("GLD", (8, 34, 200)),
                                           ("SOXL", (3, 21, 100))])
def test_fast_signals_match_engine(ticker, params):
    import portfolio_corrected as pc
    from signals import donchian_pyramid, tema_signal

    close = make_prices()["Close"][ticker]
    ref = pc.SystemPortfolio._build_single_signal(None, close, *params)
    fast = tema_signal(close.values.astype(float), *params)
    assert np.array_equal(ref.values, fast)

    class P:
        asset_params = {"_system": {"donchian_pyramid": {"don_period": 20, "max_adds": 2, "add_size": 0.5}}}
    ref_p = pc.SystemPortfolio._build_donchian_pyramid_signal(P, close, ref)
    assert np.array_equal(ref_p.values, donchian_pyramid(close.values.astype(float), fast))
