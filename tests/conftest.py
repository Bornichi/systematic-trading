"""Shared test fixtures: synthetic prices so tests never touch the network.

yfinance.download is replaced with a fake that returns random-walk prices
for every ticker the engine asks for.
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "utils"))

import yfinance as yf  # noqa: E402

TICKERS = ["ASML", "BTC-USD", "COKE", "GLD", "SOXL", "SPY", "TQQQ", "XLF",
           "TLT", "USO", "UUP", "FXY", "BIL"]
INDEX = pd.bdate_range("2015-01-01", "2026-12-04")
CUT = pd.Timestamp("2023-06-30")


def make_prices(scramble_after=None, seed=7):
    """Random-walk OHLC. With scramble_after, every price after that date is changed."""
    rng = np.random.default_rng(seed)
    closes = {}
    for i, t in enumerate(TICKERS):
        vol = 0.04 if t in ("SOXL", "TQQQ", "BTC-USD") else 0.015
        s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, vol, len(INDEX)))), index=INDEX)
        if scramble_after is not None:
            fut = s.index > scramble_after
            noise = np.random.default_rng(99 + i).normal(0, 0.03, fut.sum())
            s[fut] = s[fut] * np.exp(np.cumsum(noise))
        closes[t] = s
    c = pd.DataFrame(closes)
    return pd.concat({"Close": c, "High": c * 1.01, "Low": c * 0.99}, axis=1)


class FakeMarket:
    def __init__(self):
        self.data = make_prices()

    def download(self, tickers, start=None, auto_adjust=True, progress=False, **kw):
        cols = tickers if isinstance(tickers, list) else [tickers]
        return pd.concat({k: self.data[k][cols] for k in ("Close", "High", "Low")}, axis=1)


@pytest.fixture
def market(monkeypatch):
    m = FakeMarket()
    monkeypatch.setattr(yf, "download", m.download)
    import portfolio_corrected as pc
    monkeypatch.setattr(pc.yf, "download", m.download)
    return m


@pytest.fixture
def build(market, capsys):
    """build(mode, **kwargs) -> a SystemPortfolio that has run end to end on fake data."""
    import portfolio_corrected as pc

    def _build(mode, data=None, **kwargs):
        if data is not None:
            market.data = data
        p = pc.SystemPortfolio(sizing_mode=mode, **kwargs).run()
        capsys.readouterr()  # silence the engine's progress prints
        return p

    return _build
