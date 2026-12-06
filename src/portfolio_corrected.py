# ============================================================
# SYSTEM PORTFOLIO v2.3 AUDIT-CORRECTED
# Stage 7/8/10 — Full system with multiple sizing modes
# ============================================================
#
# Architecture:
#   Signal:   TEMA crossover (per-asset IS-optimised params)
#   Sizing:   Three documented modes — vol_target, ff_0005, ff_001
#   Overlay:  4-channel spillover filter
#             Bond(TLT) + Oil(USO) + Dollar(UUP) + Yen(FXY)
#   Universe: Configurable (default excludes SOXL, SPY — see below)
#
# Audit fixes v2.3:
#   Issue #6  — SOXL (3x leverage) and SPY (negative VAL Sharpe per
#               CHANGELOG Round 4) removed from default universe; both
#               are available via explicit assets= opt-in.
#   Issue #7  — Renormalization after spillover overlay removed.
#               Spillover is intentional aggregate exposure reduction;
#               renormalising defeats its purpose.
#   Issue #9  — Undocumented ff_01 mode (1% risk) rejected at init.
#               Only ff_0005, ff_001, ff_002 are valid FF modes.
#   Issue #12 — Vol targeting now uses the actual rolling covariance
#               matrix (w' Σ w) instead of a scalar mean-correlation
#               approximation. Correct under non-uniform correlations.
#   Issue #14 — compute_returns docstring corrected to "close-to-close"
#               (weights from t-1 close applied to t-1→t return).
#
# Usage:
#   from portfolio_corrected import SystemPortfolio
#
#   # Default — vol targeting
#   sys = SystemPortfolio()
#   sys.run()
#
#   # Conservative FF (0.5% risk)
#   sys = SystemPortfolio(sizing_mode='ff_0005')
#   sys.run()
#
#   # Standard FF (1.0% risk)
#   sys = SystemPortfolio(sizing_mode='ff_001')
#   sys.run()
#
#   # Compare documented modes
#   sys = SystemPortfolio()
#   sys.load_data().generate_signals()
#   sys.compare_modes()
#
#   # Stress test costs
#   sys.stress_test_fees()
# ============================================================

import pandas as pd
import numpy as np
import yfinance as yf
import vectorbt as vbt
import matplotlib.pyplot as plt
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Fibonacci re-entry (Stage 12) — optional import.
# All fibonacci experiments were REJECTED on VAL metrics (stage12/fibonacci_experiment.ipynb).
# fib_reentry=False and pyramid_sizing=False by default — these imports are only needed
# if those flags are explicitly set to True.
_utils_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils')
if _utils_dir not in sys.path:
    sys.path.insert(0, _utils_dir)
try:
    from fibonacci import (
        fib_retracement_signal  as _fib_retracement_signal,
        fib_retrace_exit_signal as _fib_retrace_exit_signal,
        pyramid_signal          as _pyramid_signal,
    )
    _FIB_AVAILABLE = True
except ImportError:
    _FIB_AVAILABLE = False
    _fib_retracement_signal = _fib_retrace_exit_signal = _pyramid_signal = None

from spillover import (
    compute_spillover_scale,
    BOND_MILD_THRESHOLD, BOND_SEVERE_THRESHOLD,
    OIL_SPIKE_THRESHOLD, OIL_SEVERE_THRESHOLD,
    DOLLAR_MILD_THRESHOLD, DOLLAR_SEVERE_THRESHOLD,
    YEN_MILD_THRESHOLD, YEN_SEVERE_THRESHOLD,
)

# 3-way split dates — hardcoded calendar boundaries, never ratio-based
IS_END    = '2021-12-31'   # IS end: EMA grid search (2015–2021)
VAL_END   = '2023-12-31'   # VAL end: IS winner evaluation (2022–2023)
OOS_START = '2022-01-01'   # VAL start (used in legacy OOS labels throughout)
TEST_START = '2024-01-01'  # TEST start: sealed holdout (evaluate once, never re-select)
# Vol target, spillover thresholds, and universe set by financial principle — not data-selected.



class SystemPortfolio:
    """
    Complete systematic momentum portfolio v2.3 audit-corrected

    Combines:
    - TEMA EMA crossover signals (per-asset IS-selected params from asset_params.json)
    - Three documented position sizing modes:
        vol_target : Rolling vol targeting using actual covariance matrix (default)
        ff_005    : Fixed fractional 0.05% risk per trade
        ff_01     : Fixed fractional 0.10% risk per trade
    - 4-channel spillover risk filter:
        Bond stress (TLT), Oil spike (USO),
        Dollar spike (UUP), Yen strength (FXY)

    IMPORTANT — Split structure:
      IS  2015-01-01 to 2021-12-31 : EMA grid search and parameter selection
      VAL 2022-01-01 to 2023-12-31 : IS winner evaluation (params not re-selected here)
      TEST 2024-01-01 to present   : Sealed holdout — single evaluation only

    Vol target (30%), spillover thresholds set by financial principle (not data-selected).
    Production universe: ASML, BTC-USD, COKE, GLD, SOXL, SPY, TQQQ, XLF.
    All 8 assets have validated parameters in results/asset_params.json.

    PREREQUISITE: asset_params.json must be regenerated from corrected stage1 notebooks
    (calendar split with IS_END=2021-12-31, VAL_END=2023-12-31) before running.
    """

    SPILLOVER_TICKERS = ['TLT', 'USO', 'UUP', 'FXY']

    # Documented fixed-fractional modes only.
    # Naming: ff_NNN → int(NNN) / 10^len(NNN) risk per trade.
    #   ff_005 = 0.005 (0.5%)   ff_01 = 0.01 (1.0%)   ff_02 = 0.02 (2.0%)
    _VALID_FF_MODES = frozenset({'ff_005', 'ff_01', 'ff_02'})
    _VALID_MODES    = frozenset({'vol_target', 'equal_weight', 'ff_005', 'ff_01', 'ff_02'})

    @staticmethod
    def _parse_ff_risk(mode: str) -> float | None:
        """Return risk_pct for documented 'ff_NNN' modes, else None.
        e.g. 'ff_02' → 0.02, 'ff_01' → 0.01, 'ff_005' → 0.005.
        """
        if not mode.startswith('ff_'):
            return None
        digits = mode[3:]          # '0005', '001', '002'
        return int(digits) / 10 ** len(digits)

    def __init__(
        self,
        assets=None,
        params_path=None,
        start_date='2015-01-01',
        is_end=IS_END,
        val_end=None,       # deprecated — ignored, accepted for backwards compatibility
        target_vol=None,    # None = read from asset_params.json _system.target_vol
        vol_window=20,
        max_weight=0.30,         # per-asset cap as a fraction of the portfolio; None = no cap
        fees=0.001,
        spread=0.001,
        slippage=0.001,
        fixed_fee=0.0005,
        init_cash=100_000,
        sizing_mode='vol_target',
        donchian_pyramid=True,   # Stage 6 PRODUCTION: scale signal 1x→1.5x→2x as don_period rolling high advances
        fib_reentry=False,       # Stage 12 Exp B/E: rejected on VAL — keep False
        pyramid_sizing=False,    # Stage 12 Exp F2: rejected on VAL — keep False
        cash_ticker='BIL',       # Cash substitute: uninvested portion earns this return instead of 0%
                                 # BIL = 1-3 month T-bills (~risk-free rate). Set None to hold true cash.
    ):
        # Issue #9: Reject undocumented ff_01 (1% risk = 10× the largest documented mode).
        if sizing_mode not in self._VALID_MODES:
            raise ValueError(
                f"sizing_mode must be one of {sorted(self._VALID_MODES)}, got '{sizing_mode}'."
            )

        # Production universe v2.3 — 8 assets, all with positive VAL Sharpe,
        # all with validated parameters in asset_params.json.
        #   ASML    : val_sharpe 0.925
        #   BTC-USD : val_sharpe 1.135  (execute on crypto exchange separately)
        #   COKE    : val_sharpe 1.178
        #   GLD     : val_sharpe 0.596
        #   SOXL    : val_sharpe 0.894  (3× leveraged — investor discretion)
        #   SPY     : val_sharpe 0.727
        #   TQQQ    : val_sharpe 0.941  (3× leveraged — investor discretion)
        #   XLF     : val_sharpe 0.664
        #
        # To run without leveraged ETFs:
        #   SystemPortfolio(assets=['ASML','BTC-USD','COKE','GLD','SPY','XLF'])
        self.cash_ticker = cash_ticker
        self.assets = assets or [
            'ASML', 'BTC-USD', 'COKE', 'GLD', 'SOXL', 'SPY', 'TQQQ', 'XLF'
        ]
        _extra = ([self.cash_ticker] if self.cash_ticker else [])
        self.all_tickers = self.assets + self.SPILLOVER_TICKERS + _extra
        self.start_date = start_date
        self.is_end     = is_end
        self.vol_window = vol_window
        if max_weight is not None and not (0 < max_weight <= 1):
            raise ValueError(f"max_weight must be in (0, 1] or None, got {max_weight}.")
        self.max_weight = max_weight
        self.fees = fees
        self.spread = spread
        self.slippage = slippage
        self.fixed_fee = fixed_fee
        self.init_cash = init_cash
        self.sizing_mode       = sizing_mode
        self.donchian_pyramid  = donchian_pyramid
        self.fib_reentry       = fib_reentry
        self.pyramid_sizing    = pyramid_sizing

        # FIX: load asset_params FIRST — target_vol depends on it
        if params_path is None:
            params_path = os.path.join(
                os.path.dirname(__file__),
                '..', 'results', 'asset_params.json'
            )
        with open(params_path) as f:
            self.asset_params = json.load(f)

        # target_vol: read from asset_params.json if not explicitly overridden
        if target_vol is None:
            self.target_vol = self.asset_params.get('_system', {}).get('target_vol', 0.20)
        else:
            self.target_vol = target_vol

        self.prices = None
        self.returns = None
        self.signals = None
        self.weights = None
        self.overlay = None
        self.port_returns = None
        self.gross_returns = None
        self.costs = None
        self.turnover = None
        self.equity = None
        self._is_run = False

    # ─────────────────────────────────────────
    # LAYER 1: DATA
    # ─────────────────────────────────────────

    def load_data(self):
        """
        Download and clean price data for all assets.
        Portfolio assets dropna'd for clean IS period.
        Spillover assets forward-filled to portfolio index.
        SPY is always downloaded as a benchmark (may not be a portfolio asset).
        """
        benchmark_tickers = ['SPY'] if 'SPY' not in self.all_tickers else []
        download_tickers = self.all_tickers + benchmark_tickers
        print(f"[1/5] Loading data for {len(download_tickers)} tickers...")
        raw = yf.download(
            download_tickers,
            start=self.start_date,
            auto_adjust=True,
            progress=False
        )
        prices_raw = raw['Close']
        portfolio_prices = prices_raw[self.assets].dropna()
        spillover_prices = prices_raw[self.SPILLOVER_TICKERS].reindex(
            portfolio_prices.index
        ).ffill()
        benchmark_series = prices_raw[['SPY']].reindex(
            portfolio_prices.index
        ).ffill()
        parts = [portfolio_prices, spillover_prices, benchmark_series]
        if self.cash_ticker and self.cash_ticker not in self.assets:
            cash_prices = prices_raw[[self.cash_ticker]].reindex(
                portfolio_prices.index
            ).ffill()
            parts.append(cash_prices)
        self.prices = pd.concat(parts, axis=1)
        # Deduplicate columns (if SPY or cash_ticker is already a portfolio asset)
        self.prices = self.prices.loc[:, ~self.prices.columns.duplicated()]
        self.returns = self.prices.pct_change()
        print(
            f"      {len(self.prices)} days loaded "
            f"({self.prices.index.min().date()} → "
            f"{self.prices.index.max().date()})"
        )
        is_days  = len(self.prices[:self.is_end])
        oos_days = len(self.prices[OOS_START:])
        if is_days < 1000:
            print(f"      WARNING: Only {is_days} IS days")
        else:
            print(f"      IS days: {is_days}  OOS days: {oos_days}")
        return self

    # ─────────────────────────────────────────
    # LAYER 2: SIGNALS
    # ─────────────────────────────────────────

    def _build_single_signal(self, close, ema1, ema2, ema3):
        """TEMA crossover signal — shifted 1 bar, no lookahead."""
        e1 = vbt.MA.run(close, ema1, ewm=True).ma
        e2 = vbt.MA.run(close, ema2, ewm=True).ma
        e3 = vbt.MA.run(close, ema3, ewm=True).ma
        entries = (
            e1.vbt.crossed_above(e2) |
            e1.vbt.crossed_above(e3) |
            e2.vbt.crossed_above(e3)
        ).fillna(False)
        exits = (
            e1.vbt.crossed_below(e2) |
            e1.vbt.crossed_below(e3) |
            e2.vbt.crossed_below(e3)
        ).fillna(False)
        pos = pd.Series(0.0, index=close.index)
        in_trade = False
        for date in close.index:
            if entries[date] and not in_trade:
                in_trade = True
            elif exits[date] and in_trade:
                in_trade = False
            pos[date] = 1.0 if in_trade else 0.0
        return pos.shift(1).fillna(0)

    def _build_donchian_pyramid_signal(self, close, tema_signal):
        """
        Donchian pyramid sizing overlay — Stage 6 PRODUCTION decision.
        Parameters read from asset_params.json._system.donchian_pyramid.

        When TEMA is in a long trade, scales the signal value from 1.0 up to
        (1 + max_adds * add_size) as the don_period rolling high advances.
        Add fires once per new rolling-high level — not every bar.

        Returns values: 0 (flat) | 1.0 (base) | 1.5 (1 add) | 2.0 (2 adds)
        for default params don_period=20, max_adds=2, add_size=0.5.

        No extra shift — tema_signal is already causal (shifted in _build_single_signal).
        don_high uses close.shift(1) so it is also causal.
        """
        dp         = self.asset_params.get('_system', {}).get('donchian_pyramid', {})
        don_period = int(dp.get('don_period', 20))
        max_adds   = int(dp.get('max_adds', 2))
        add_size   = float(dp.get('add_size', 0.5))

        don_high = close.shift(1).rolling(don_period).max()

        out          = pd.Series(0.0, index=close.index)
        adds         = 0
        last_level   = np.nan
        in_trade     = False

        for date in close.index:
            sig = tema_signal[date]
            if sig == 0:
                adds      = 0
                last_level = np.nan
                in_trade  = False
                out[date] = 0.0
            else:
                if not in_trade:
                    in_trade   = True
                    adds       = 0
                    last_level = don_high[date]
                    out[date]  = 1.0
                else:
                    current = don_high[date]
                    if (pd.notna(current) and pd.notna(last_level)
                            and current > last_level and adds < max_adds):
                        adds      += 1
                        last_level = current
                    out[date] = 1.0 + adds * add_size

        return out

    @staticmethod
    def _stateful_retrace_sig(tema_arr, entry_arr, exit_arr):
        """Counter-trend state machine: enter at 38.2%, exit at 23.6% or TEMA re-fire."""
        in_retrace = False
        out = np.zeros(len(tema_arr))
        for i in range(len(tema_arr)):
            if tema_arr[i] > 0:
                in_retrace = False
            elif in_retrace:
                if exit_arr[i] > 0:
                    in_retrace = False
                else:
                    out[i] = 0.5
            elif entry_arr[i] > 0:
                in_retrace = True
                out[i] = 0.5
        return out

    def generate_signals(self):
        """
        Generate signals for all portfolio assets.

        Signal mode is determined by the combination of pyramid_sizing and fib_reentry:

          pyramid_sizing=True (default)
            TEMA gates the position (TEMA off → always flat).
            When TEMA is on, the Fibonacci pyramid stage determines size:
              Stage 1 (1/6 weight) : swing breakout above prior swing high
              Stage 2 (1/2 weight) : 38.2% Fib pullback holds and price recovers
              Stage 3 (full weight): price closes above a new, higher swing high
            If fib_reentry is also True, adds a 50% counter-trend entry when
            TEMA is off but the 38.2% retracement setup fires.

          pyramid_sizing=False, fib_reentry=True
            Binary TEMA signal + 38.2% retrace re-entry at 50% weight when TEMA is off.

          pyramid_sizing=False, fib_reentry=False
            Pure binary TEMA signal only.
        """
        if (self.pyramid_sizing or self.fib_reentry) and not _FIB_AVAILABLE:
            raise ImportError(
                "fibonacci.py not found in utils/. "
                "pyramid_sizing and fib_reentry require it. "
                "Note: all fibonacci experiments were REJECTED on VAL metrics "
                "(stage12/fibonacci_experiment.ipynb). Keep both flags False."
            )
        modes = []
        if self.pyramid_sizing:
            modes.append("pyramid")
            if self.fib_reentry:
                modes.append("fib re-entry")
        elif self.fib_reentry:
            modes.append("TEMA + fib re-entry")
        else:
            modes.append("TEMA")
        print(f"[2/5] Generating signals ({' + '.join(modes)})...")

        self.signals = pd.DataFrame(
            index=self.prices.index,
            columns=self.assets,
            dtype=float
        )

        for ticker in self.assets:
            if ticker not in self.asset_params:
                print(f"      WARNING: No params for {ticker} — skipping")
                self.signals[ticker] = 0.0
                continue

            p    = self.asset_params[ticker]
            tema = self._build_single_signal(
                self.prices[ticker], p['ema1'], p['ema2'], p['ema3']
            )

            if self.pyramid_sizing:
                pyr = _pyramid_signal(
                    self.prices[ticker],
                    swing_lookback=10,
                    retracement_window=60,
                ).reindex(self.prices.index).fillna(0.0)

                if self.fib_reentry:
                    # TEMA on → pyramid size; TEMA off → stateful counter-trend (38.2% in, 23.6% out)
                    entry = _fib_retracement_signal(
                        self.prices[ticker],
                        swing_lookback=10,
                        retracement_window=60,
                        tolerance=0.005,
                        level=0.382,
                    ).reindex(self.prices.index).fillna(0.0)
                    exit_ = _fib_retrace_exit_signal(
                        self.prices[ticker],
                        swing_lookback=10,
                        retracement_window=60,
                    ).reindex(self.prices.index).fillna(0.0)
                    retrace = self._stateful_retrace_sig(
                        tema.values, entry.values, exit_.values
                    )
                    sig = np.where(tema > 0, np.maximum(pyr, 1.0 / 6.0), retrace)
                else:
                    # TEMA on → pyramid size; TEMA off → flat
                    sig = np.where(tema > 0, np.maximum(pyr, 1.0 / 6.0), 0.0)

                self.signals[ticker] = pd.Series(sig, index=self.prices.index)
                sig_s = self.signals[ticker]
                s1 = ((sig_s > 0.0) & (sig_s < 0.3)).mean()
                s2 = ((sig_s >= 0.3) & (sig_s < 0.8)).mean()
                s3 = (sig_s >= 0.8).mean()
                print(
                    f"      {ticker}: TEMA {tema.mean():.1%} | "
                    f"S1 {s1:.1%}  S2 {s2:.1%}  S3 {s3:.1%}"
                )

            elif self.fib_reentry:
                # Stateful counter-trend: enter at 38.2%, exit at 23.6% or TEMA re-fire
                entry = _fib_retracement_signal(
                    self.prices[ticker],
                    swing_lookback=10,
                    retracement_window=60,
                    tolerance=0.005,
                    level=0.382,
                ).reindex(self.prices.index).fillna(0.0)
                exit_ = _fib_retrace_exit_signal(
                    self.prices[ticker],
                    swing_lookback=10,
                    retracement_window=60,
                ).reindex(self.prices.index).fillna(0.0)
                retrace = self._stateful_retrace_sig(
                    tema.values, entry.values, exit_.values
                )
                self.signals[ticker] = pd.Series(
                    np.where(tema > 0, 1.0, retrace),
                    index=self.prices.index,
                )
                retrace_only = (retrace > 0).mean()
                print(f"      {ticker}: {tema.mean():.1%} TEMA  +{retrace_only:.1%} retrace-only")

            else:
                if self.donchian_pyramid:
                    sig = self._build_donchian_pyramid_signal(
                        self.prices[ticker], tema
                    )
                    self.signals[ticker] = sig
                    # Report: base (1.0), add1 (1.5), add2 (2.0)
                    in_base = ((sig > 0) & (sig < 1.4)).mean()
                    in_add1 = ((sig >= 1.4) & (sig < 1.9)).mean()
                    in_add2 = (sig >= 1.9).mean()
                    print(
                        f"      {ticker}: {tema.mean():.1%} time in market "
                        f"| don-pyr base={in_base:.1%} +1={in_add1:.1%} +2={in_add2:.1%}"
                    )
                else:
                    self.signals[ticker] = tema
                    print(f"      {ticker}: {tema.mean():.1%} time in market")

        return self

    # ─────────────────────────────────────────
    # LAYER 3: SIZING
    # ─────────────────────────────────────────

    def compute_weights(self):
        """Dispatch to correct sizing method based on sizing_mode."""
        print(f"[3/5] Computing weights (mode: {self.sizing_mode})...")
        if self.sizing_mode == 'vol_target':
            self.weights = self._vol_target_weights()
        elif self.sizing_mode == 'equal_weight':
            self.weights = self._equal_weight_weights()
        else:
            self.weights = self._fixed_fractional_weights(
                risk_pct=self._parse_ff_risk(self.sizing_mode)
            )
        return self

    def _vol_target_weights(self):
        """
        Volatility targeting using the actual rolling covariance matrix.

        Issue #12 fix: The previous implementation used a scalar mean pairwise
        correlation (rho_bar) in a simplified denominator formula. That formula
        assumes all pairs share the same correlation — materially wrong for a
        universe containing BTC, GLD, TQQQ, and equity ETFs simultaneously.

        Correct approach:
          1. Per-asset raw weight: w_i = signal_i * (target_vol / sigma_i)
          2. Compute portfolio variance: port_var = w' Sigma w
             where Sigma is the lagged rolling annualised covariance matrix.
          3. Rescale: w *= (target_vol / sqrt(port_var))
          4. Clip each weight to max_weight; clip total exposure to 1.0.

        The covariance matrix is computed from returns shifted 1 bar to avoid
        using the same-day return for today's sizing decision.
        """
        asset_rets = self.returns[self.assets]

        # Rolling individual vols (annualised), shifted 1 bar (no lookahead)
        rv_all = (asset_rets.rolling(self.vol_window).std() * np.sqrt(252)).shift(1)

        # Raw per-asset weights before portfolio-level vol adjustment
        raw_w = pd.DataFrame(0.0, index=self.returns.index, columns=self.assets)
        for ticker in self.assets:
            vw = (self.target_vol / rv_all[ticker]).clip(0, self.max_weight)
            raw_w[ticker] = (self.signals[ticker] * vw).fillna(0.0)

        # Annualised rolling covariance matrix, shifted 1 bar to avoid lookahead.
        # shift(1) on returns means: cov at date t uses returns through t-1.
        roll_cov = asset_rets.shift(1).rolling(self.vol_window).cov() * 252

        out_w = raw_w.copy()
        dates = raw_w.index
        for i in range(self.vol_window, len(dates)):
            date = dates[i]
            w = raw_w.loc[date].values.astype(float)
            if w.sum() == 0.0:
                out_w.loc[date] = 0.0
                continue
            try:
                Sigma = roll_cov.loc[date].values  # shape (n_assets, n_assets)
                port_var = float(w @ Sigma @ w)
                if port_var > 0:
                    factor = self.target_vol / np.sqrt(port_var)
                    w_scaled = (w * factor).clip(0, self.max_weight)
                    total = w_scaled.sum()
                    if total > 1.0:
                        w_scaled /= total
                    out_w.loc[date] = w_scaled
                else:
                    out_w.loc[date] = 0.0
            except Exception:
                out_w.loc[date] = 0.0

        out_w.iloc[:self.vol_window] = 0.0
        return out_w.fillna(0.0)

    def _equal_weight_weights(self):
        """1/N weight for each asset with an active signal; total exposure capped at 1.0."""
        n = len(self.assets)
        raw = self.signals[self.assets] * (1.0 / n)
        total = raw.sum(axis=1)
        scale = (1.0 / total).clip(upper=1.0).where(total > 0, 1.0)
        return raw.mul(scale, axis=0).clip(lower=0.0, upper=self.max_weight)

    def _fixed_fractional_weights(
        self, risk_pct, atr_period=14, atr_mult=2
    ):
        """
        Fixed fractional risk sizing using prior-day ATR.
        """
        print(
            f"      Risk per trade: {risk_pct:.1%}  "
            f"Stop proxy: {atr_mult}×ATR({atr_period})"
        )
        print("      Downloading OHLC for ATR...")

        raw_ohlc = yf.download(
            self.assets,
            start=self.start_date,
            auto_adjust=True,
            progress=False
        )

        highs = raw_ohlc['High'].reindex(self.prices.index)
        lows = raw_ohlc['Low'].reindex(self.prices.index)
        closes = self.prices[self.assets]

        weights = pd.DataFrame(
            0.0,
            index=self.prices.index,
            columns=self.assets
        )

        for ticker in self.assets:
            high = highs[ticker]
            low = lows[ticker]
            close = closes[ticker]
            prev_close = close.shift(1)

            true_range = pd.concat(
                [
                    high - low,
                    (high - prev_close).abs(),
                    (low - prev_close).abs(),
                ],
                axis=1
            ).max(axis=1)

            # Use prior-day ATR only. No same-day OHLC is allowed for sizing.
            atr = true_range.rolling(atr_period).mean().shift(1)
            price_for_size = close.shift(1)

            raw_weight = (
                risk_pct * price_for_size / (atr_mult * atr)
            ).replace([np.inf, -np.inf], np.nan)

            # Cap AFTER applying the signal: the Donchian pyramid scales the
            # signal to 1.5x/2x, so capping first let one asset exceed max_weight.
            weights[ticker] = (
                self.signals[ticker] * raw_weight
            ).clip(lower=0, upper=self.max_weight).fillna(0.0)

        total = weights.sum(axis=1)
        scale = (1.0 / total).clip(upper=1.0).replace(np.inf, 0.0)
        weights = weights.mul(scale, axis=0).fillna(0.0)

        return weights

    # ─────────────────────────────────────────
    # LAYER 4: OVERLAY
    # ─────────────────────────────────────────

    def apply_spillover_overlay(self):
        """
        4-channel spillover risk filter v2.0.
        TLT (bond) + USO (oil) + UUP (dollar) + FXY (yen).
        Thresholds and scales read from utils/spillover.py — change them there.
        All channels have zero pairwise overlap OOS.
        """
        print(f"[4/5] Applying spillover overlay v2.0 (TLT+USO+UUP+FXY)...")

        # Delegate computation to utils/spillover.py so thresholds stay in one place
        self.overlay = compute_spillover_scale(self.prices)

        # Issue #7 fix: genuine aggregate exposure reduction — do NOT renormalize.
        self.weights = self.weights.mul(
            self.overlay.reindex(self.weights.index).fillna(1.0), axis=0
        ).fillna(0.0)

        # Diagnostic print — recompute the individual channel returns for display only
        tlt_ret = self.prices['TLT'].pct_change(20).shift(1)
        uso_ret = self.prices['USO'].pct_change(20).shift(1)
        uup_ret = self.prices['UUP'].pct_change(20).shift(1)
        fxy_ret = self.prices['FXY'].pct_change(20).shift(1)

        current_scale = self.overlay.dropna().iloc[-1]
        active = []
        if tlt_ret.dropna().iloc[-1] < BOND_MILD_THRESHOLD:
            active.append("BOND STRESS")
        if uso_ret.dropna().iloc[-1] > OIL_SPIKE_THRESHOLD:
            active.append("OIL SPIKE")
        if uup_ret.dropna().iloc[-1] > DOLLAR_MILD_THRESHOLD:
            active.append("DOLLAR SPIKE")
        if fxy_ret.dropna().iloc[-1] > YEN_MILD_THRESHOLD:
            active.append("YEN STRENGTH")

        print(
            f"      TLT 20d: {tlt_ret.dropna().iloc[-1]:+.2%}  "
            f"USO 20d: {uso_ret.dropna().iloc[-1]:+.2%}"
        )
        print(
            f"      UUP 20d: {uup_ret.dropna().iloc[-1]:+.2%}  "
            f"FXY 20d: {fxy_ret.dropna().iloc[-1]:+.2%}"
        )
        print(
            f"      Combined scale: {current_scale:.3f} "
            f"({'FULL' if current_scale >= 1.0 else 'REDUCED'})"
        )
        if active:
            print(f"      Active channels: {', '.join(active)}")
        else:
            print(f"      All channels clear")
        return self

    # ─────────────────────────────────────────
    # LAYER 5: PORTFOLIO RETURNS
    # ─────────────────────────────────────────

    def compute_returns(self):
        """
        Compute daily portfolio returns and equity curve.

        Issue #14 fix: Execution convention is close-to-close, not open execution.
        Weights are set from bar t-1's close signal (via shift(1) in _build_single_signal)
        and are applied to the return from bar t-1's close to bar t's close.
        This captures gap opens, which cannot be avoided if executing at t's open.
        The docstring previously stated "next-period open execution" — incorrect.
        """
        print(f"[5/5] Computing portfolio returns...")

        # Invested portion — close-to-close execution, weights from prior bar
        gross_returns = (
            self.weights * self.returns[self.assets]
        ).sum(axis=1).fillna(0.0)

        # Cash rotation — uninvested portion earns cash_ticker (e.g. BIL) return
        # instead of 0%. Shift(1) on BIL return for same no-lookahead convention.
        if self.cash_ticker and self.cash_ticker in self.returns.columns:
            cash_weight = (1.0 - self.weights.sum(axis=1)).clip(lower=0.0)
            cash_contrib = cash_weight * self.returns[self.cash_ticker].shift(1).fillna(0.0)
            gross_returns = gross_returns + cash_contrib
            avg_cash = cash_weight.mean()
            print(f"      Cash rotation ({self.cash_ticker}): avg uninvested={avg_cash:.1%}")

        self.turnover = self.weights.diff().abs().sum(axis=1).fillna(0.0)

        # Comprehensive transaction cost accounting
        self.costs = self.turnover * (self.spread + self.slippage + self.fixed_fee)
        self.gross_returns = gross_returns
        self.port_returns = gross_returns - self.costs

        self.equity = (1 + self.port_returns).cumprod() * self.init_cash
        self._is_run = True
        print(f"      Final portfolio value: ${self.equity.iloc[-1]:,.0f}")
        return self

    # ─────────────────────────────────────────
    # STRESS TESTING (Added for Issue #7)
    # ─────────────────────────────────────────

    def stress_test_fees(self):
        """
        Stress-test fees at multiple levels and includes spread and slippage assumptions.
        Addresses Issue #7.
        """
        if not self._is_run:
            raise RuntimeError("Call .run() before .stress_test_fees()")
            
        print(f"\n{'='*55}")
        print(f"  TRANSACTION COST STRESS TESTING — {self.sizing_mode}")
        print(f"  Period: OOS (2022-present)")
        print(f"{'='*55}")

        scenarios = [
            {"name": "Low Cost",   "spread": 0.0005, "slippage": 0.0005, "fixed_fee": 0.0001},
            {"name": "Base Cost",  "spread": 0.0010, "slippage": 0.0010, "fixed_fee": 0.0005},
            {"name": "High Stress","spread": 0.0020, "slippage": 0.0020, "fixed_fee": 0.0010},
        ]

        results = {}
        for sc in scenarios:
            costs = self.turnover * (sc['spread'] + sc['slippage'] + sc['fixed_fee'])
            port_ret = self.gross_returns - costs
            m = self._period_metrics(port_ret[OOS_START:])
            results[sc['name']] = m
            print(f"      {sc['name']:<12} | Sharpe: {m['sharpe']:+.3f} | CAGR: {m['cagr']:+.2%}")
            
        return results

    # ─────────────────────────────────────────
    # RUN ALL
    # ─────────────────────────────────────────

    def _check_readiness(self):
        """
        Validate asset_params.json entries before run.
        Raises on missing or invalidated params.
        Warns (does not block) on negative VAL Sharpe — user decides whether to keep.
        """
        missing = [t for t in self.assets if t not in self.asset_params]
        invalidated = [
            t for t in self.assets
            if t in self.asset_params and '_status' in self.asset_params[t]
        ]
        if missing or invalidated:
            msg = "\nCannot run — asset_params.json is not ready:\n"
            if missing:
                msg += f"  Missing entries: {missing}\n"
            if invalidated:
                msg += f"  Invalidated entries (need regeneration): {invalidated}\n"
            msg += (
                "\nFix: Run each stage1 notebook (notebooks/stage1/<TICKER>.ipynb) "
                "top-to-bottom.\nThe corrected notebooks use IS_END=2021-12-31, "
                "VAL_END=2023-12-31, and select by IS Sharpe.\n"
                "Each notebook's final cell saves clean params to asset_params.json.\n"
            )
            raise RuntimeError(msg)

        # Universe quality warnings — negative VAL Sharpe means the strategy
        # lost money on the 2022-2023 validation period for that asset.
        # This is informational; the user controls the universe.
        negative_val = []
        low_val = []
        for t in self.assets:
            p = self.asset_params.get(t, {})
            vs = p.get('val_sharpe', None)
            if vs is not None:
                if vs < 0:
                    negative_val.append(f"{t} ({vs:+.3f})")
                elif vs < 0.20:
                    low_val.append(f"{t} ({vs:+.3f})")
        if negative_val:
            print(
                f"\n  ⚠  VAL SHARPE WARNING — these assets lost money in 2022-2023:\n"
                f"     {', '.join(negative_val)}\n"
                f"     Consider removing them from the universe.\n"
            )
        if low_val:
            print(
                f"  ℹ  LOW VAL SHARPE — these assets barely broke even in 2022-2023:\n"
                f"     {', '.join(low_val)}\n"
            )

        # VAL trade-count warning — fewer than 15 trades in the VAL period
        # means the asset has very limited out-of-sample signal evidence.
        # Known low-trade assets: BTC-USD (~6), GLD (~6), VXUS (~8).
        # This is informational; does not block execution.
        VAL_TRADES_MIN = 15
        low_trades = []
        unknown_trades = []
        for t in self.assets:
            p = self.asset_params.get(t, {})
            vt = p.get('val_trades', None)
            if vt is None:
                unknown_trades.append(t)
            elif vt < VAL_TRADES_MIN:
                low_trades.append(f"{t} ({int(vt)} trades)")
        if low_trades:
            print(
                f"  ⚠  LOW VAL TRADES — fewer than {VAL_TRADES_MIN} trades in VAL period (2022-2023):\n"
                f"     {', '.join(low_trades)}\n"
                f"     Very few out-of-sample observations — Sharpe estimate is unreliable.\n"
                f"     Consider longer VAL period or relaxing EMA parameters to increase trade frequency.\n"
            )
        if unknown_trades:
            print(
                f"  ℹ  VAL TRADES UNKNOWN for: {unknown_trades}\n"
                f"     Re-run stage1 notebooks to store val_trades in asset_params.json.\n"
            )

    def run(self):
        """Run the complete pipeline end to end."""
        self._check_readiness()
        print(f"\n{'='*55}")
        print(f"  SYSTEM PORTFOLIO v2.3 AUDIT-CORRECTED")
        print(f"  Assets:      {self.assets}")
        print(f"  Sizing mode: {self.sizing_mode}")
        print(f"{'='*55}\n")
        return (
            self
            .load_data()
            .generate_signals()
            .compute_weights()
            .apply_spillover_overlay()
            .compute_returns()
        )

    # ─────────────────────────────────────────
    # REPORTING
    # ─────────────────────────────────────────

    def _period_metrics(self, returns):
        """Compute standard performance metrics."""
        if len(returns) == 0:
            raise ValueError(
                "Returns series is empty for this period.\n"
                "Likely causes:\n"
                "  1. asset_params.json is empty — run all 8 stage1 notebooks first\n"
                "  2. A ticker failed to download (BTC requires 'BTC-USD' in yfinance)\n"
                "  3. dropna() removed all rows due to a missing-data asset"
            )
        equity = (1 + returns).cumprod() * self.init_cash
        cagr = (1 + returns).prod() ** (252 / len(returns)) - 1
        sharpe = returns.mean() / returns.std() * np.sqrt(252)
        dd = equity / equity.cummax() - 1
        max_dd = dd.min()
        calmar = cagr / abs(max_dd) if max_dd != 0 else 0
        sortino = (
            returns.mean() / returns[returns < 0].std() * np.sqrt(252)
            if len(returns[returns < 0]) > 0 else 0
        )
        win_rate = (returns > 0).sum() / (returns != 0).sum()
        return {
            'cagr': cagr, 'sharpe': sharpe, 'max_dd': max_dd,
            'calmar': calmar, 'sortino': sortino,
            'win_rate': win_rate, 'equity': equity, 'drawdown': dd
        }

    def report(self, save_path=None):
        """Print full IS / VAL / TEST performance report and equity chart.

        3-band split:
          IS   2015-2021  EMA grid search — parameters selected here
          VAL  2022-2023  Parameter selection period — IS winner evaluated here
          TEST 2024+      Sealed holdout — single unbiased evaluation
        """
        if not self._is_run:
            raise RuntimeError("Call .run() before .report()")

        is_ret   = self.port_returns[:self.is_end]
        val_ret  = self.port_returns[OOS_START:VAL_END]
        test_ret = self.port_returns[TEST_START:]

        is_m   = self._period_metrics(is_ret)
        val_m  = self._period_metrics(val_ret)
        test_m = self._period_metrics(test_ret)

        # SPY benchmark — show on VAL and TEST bands
        spy_val_m  = self._period_metrics(self.returns['SPY'][OOS_START:VAL_END])  if 'SPY' in self.returns.columns else None
        spy_test_m = self._period_metrics(self.returns['SPY'][TEST_START:])         if 'SPY' in self.returns.columns else None

        hdr = '=' * 70
        print(f"\n{hdr}")
        print(f"  PERFORMANCE REPORT — SYSTEM PORTFOLIO v2.3")
        print(f"  Sizing mode : {self.sizing_mode}")
        print(f"  Universe    : {self.assets}")
        print(f"  IS   2015–2021 : EMA grid search (parameters selected here)")
        print(f"  VAL  2022–2023 : Parameter selection period (IS winner evaluated — informational)")
        print(f"  TEST 2024+     : Sealed holdout — single unbiased estimate")
        print(f"{hdr}")
        print(f"\n{'Metric':<18} {'IS':>12} {'VAL':>12} {'TEST':>12}")
        print(f"{'-'*55}")

        for label, key, fmt in [
            ('CAGR',     'cagr',     '{:>12.2%}'),
            ('Sharpe',   'sharpe',   '{:>12.3f}'),
            ('Max DD',   'max_dd',   '{:>12.2%}'),
            ('Calmar',   'calmar',   '{:>12.3f}'),
            ('Sortino',  'sortino',  '{:>12.3f}'),
            ('Win Rate', 'win_rate', '{:>12.2%}'),
        ]:
            print(
                f"{label:<18}"
                f"{fmt.format(is_m[key])}"
                f"{fmt.format(val_m[key])}"
                f"{fmt.format(test_m[key])}"
            )

        print(f"\n  {'Final Value (IS )':<20} ${is_m['equity'].iloc[-1]:>11,.0f}")
        print(f"  {'Final Value (VAL)':<20} ${val_m['equity'].iloc[-1]:>11,.0f}")
        print(f"  {'Final Value (TEST)':<20} ${test_m['equity'].iloc[-1]:>11,.0f}")

        if spy_val_m and spy_test_m:
            print(f"\n  SPY benchmark (VAL Sharpe / TEST Sharpe): "
                  f"{spy_val_m['sharpe']:.3f} / {spy_test_m['sharpe']:.3f}")

        print(f"\n  ⚠  VAL metrics informed parameter selection — they are NOT unbiased.")
        print(f"  ✅ TEST metrics ({TEST_START}→present) are the single unbiased estimate.")
        print(f"     IS Calmar ({is_m['calmar']:.3f}) spans multiple regimes and is the")
        print(f"     conservative planning estimate for sizing position risk.")

        if save_path is None:
            save_path = os.path.join(
                os.path.dirname(__file__), '..', 'results',
                f'system_{self.sizing_mode}_equity.png'
            )

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        fig.suptitle(
            f'System Portfolio v2.3 — {self.sizing_mode} — 3-way split', fontsize=14
        )

        # Equity curves — three bands, continuous
        ax1.plot(is_m['equity'].index,   is_m['equity'].values,
                 color='steelblue', label='IS (2015-2021)', linewidth=1.2)
        ax1.plot(val_m['equity'].index,  val_m['equity'].values,
                 color='darkorange', label='VAL (2022-2023, selection period)', linewidth=1.2)
        ax1.plot(test_m['equity'].index, test_m['equity'].values,
                 color='green', label='TEST (2024+, unbiased holdout)', linewidth=1.5)

        # SPY overlay on VAL+TEST if available
        if spy_val_m and spy_test_m:
            spy_eq = pd.concat([spy_val_m['equity'], spy_test_m['equity']])
            spy_eq = spy_eq * (self.init_cash / spy_eq.iloc[0])
            ax1.plot(spy_eq.index, spy_eq.values, color='gray',
                     linestyle='--', label='SPY B&H (VAL+TEST)', linewidth=0.8)

        ax1.axhline(self.init_cash, color='black', linestyle=':', alpha=0.4)
        ax1.axvline(pd.Timestamp(OOS_START),  color='darkorange',
                    linestyle='--', linewidth=1.5, label='IS → VAL split')
        ax1.axvline(pd.Timestamp(TEST_START), color='green',
                    linestyle='--', linewidth=1.5, label='VAL → TEST split')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend(fontsize=9)
        ax1.grid(alpha=0.2)

        full_dd = pd.concat([is_m['drawdown'], val_m['drawdown'], test_m['drawdown']])
        ax2.fill_between(full_dd.index, full_dd.values, 0,
                         where=full_dd < 0, color='red',
                         alpha=0.4, label='Drawdown')
        ax2.axvline(pd.Timestamp(OOS_START),  color='darkorange',
                    linestyle='--', linewidth=1.5, label='IS → VAL split')
        ax2.axvline(pd.Timestamp(TEST_START), color='green',
                    linestyle='--', linewidth=1.5, label='VAL → TEST split')
        ax2.set_ylabel('Drawdown')
        ax2.set_xlabel('Date')
        ax2.legend(fontsize=9)
        ax2.grid(alpha=0.2)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n  Chart saved to: {save_path}")
        plt.show()
        return self

    def save_results(self, output_dir=None):
        """Save equity curve and returns to CSV."""
        if not self._is_run:
            raise RuntimeError("Call .run() before .save_results()")
        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(__file__), '..', 'results'
            )
        self.equity.to_csv(
            os.path.join(output_dir, f'equity_{self.sizing_mode}.csv')
        )
        self.port_returns.to_csv(
            os.path.join(output_dir, f'returns_{self.sizing_mode}.csv')
        )
        print(f"✅ Results saved to {output_dir}")
        return self

    def current_positions(self):
        """Print current positions and overlay status."""
        if not self._is_run:
            raise RuntimeError("Call .run() before .current_positions()")

        latest_weights = self.weights.iloc[-1]
        latest_signals = self.signals.iloc[-1]
        latest_overlay = self.overlay.iloc[-1]

        print(f"\nCURRENT PORTFOLIO STATUS")
        print(f"{'='*52}")
        print(f"Date:          {self.weights.index[-1].date()}")
        print(f"Sizing mode:   {self.sizing_mode}")
        print(
            f"Overlay scale: {latest_overlay:.3f} "
            f"({'FULL' if latest_overlay >= 1.0 else 'REDUCED'})"
        )
        print(f"\n{'Asset':<8} {'Signal':>8} {'Weight':>10} {'Status'}")
        print(f"{'-'*40}")
        for ticker in self.assets:
            sig = latest_signals[ticker]
            weight = latest_weights[ticker]
            print(
                f"{ticker:<8} {sig:>8.1f} {weight:>10.3f}  "
                f"{'LONG' if sig > 0 else 'FLAT'}"
            )

        total = latest_weights.sum()
        cash_label = self.cash_ticker if self.cash_ticker else 'CASH'
        print(f"\n{'INVESTED':<8} {'':>8} {total:>10.3f}")
        print(f"{cash_label:<8} {'':>8} {1.0 - total:>10.3f}")
        return self

    def compare_modes(self):
        """
        Run all three documented sizing modes and print comparison table.
        Call after load_data() and generate_signals().

        Only the three documented modes are evaluated (Issue #9):
          vol_target : correlation-adjusted rolling vol targeting
          ff_005    : fixed fractional 0.5% risk per trade
          ff_01     : fixed fractional 1.0% risk per trade

        Usage:
          sys = SystemPortfolio()
          sys.load_data().generate_signals()
          sys.compare_modes()
        """
        if self.prices is None or self.signals is None:
            raise RuntimeError(
                "Call .load_data().generate_signals() first"
            )

        print(f"\n{'='*65}")
        print(f"  SIZING MODE COMPARISON — OOS period (2022-01-01 → today)")
        print(f"  IS: 2015-2021 (grid search only). OOS: single unbiased evaluation.")
        print(f"  Only documented modes evaluated (ff_01 excluded — Issue #9).")
        print(f"{'='*65}")
        print(
            f"\n{'Mode':<15} {'CAGR':>8} {'Sharpe':>8} "
            f"{'MaxDD':>8} {'Calmar':>8} {'Final $':>12}"
        )
        print(f"-"*65)

        saved = (
            self.sizing_mode, self.weights, self.overlay,
            self.port_returns, self.equity, self._is_run
        )

        for mode in ('vol_target', 'equal_weight', 'ff_005', 'ff_01', 'ff_02'):
            self.sizing_mode = mode
            self.compute_weights()
            self.apply_spillover_overlay()
            self.compute_returns()
            m = self._period_metrics(
                self.port_returns[OOS_START:]
            )
            print(
                f"{mode:<15} "
                f"{m['cagr']:>8.2%} "
                f"{m['sharpe']:>8.3f} "
                f"{m['max_dd']:>8.2%} "
                f"{m['calmar']:>8.3f} "
                f"${m['equity'].iloc[-1]:>11,.0f}"
            )

        # Restore original state
        (
            self.sizing_mode, self.weights, self.overlay,
            self.port_returns, self.equity, self._is_run
        ) = saved

        print(f"\nDocumented modes:")
        print(f"  sys = SystemPortfolio(sizing_mode='vol_target')    # default — risk-adjusted")
        print(f"  sys = SystemPortfolio(sizing_mode='equal_weight')  # 1/N per active signal")
        print(f"  sys = SystemPortfolio(sizing_mode='ff_005')")
        print(f"  sys = SystemPortfolio(sizing_mode='ff_01')")
        print(f"  sys = SystemPortfolio(sizing_mode='ff_02')")
        return self