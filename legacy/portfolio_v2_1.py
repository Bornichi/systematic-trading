# ============================================================
# SYSTEM PORTFOLIO v2.1
# Stage 7/8/10 — Full system with multiple sizing modes
# ============================================================
#
# Architecture:
#   Signal:   TEMA crossover (per-asset OOS-optimised params)
#   Sizing:   Three modes — vol_target, ff_0005, ff_001
#   Overlay:  4-channel spillover filter
#             Bond(TLT) + Oil(USO) + Dollar(UUP) + Yen(FXY)
#   Universe: Configurable (default 7 assets)
#
# Usage:
#   from portfolio import SystemPortfolio
#
#   # Default — vol targeting
#   sys = SystemPortfolio()
#   sys.run()
#
#   # Conservative FF (0.5% risk)
#   sys = SystemPortfolio(sizing_mode='ff_0005')
#   sys.run()
#
#   # Aggressive FF (1.0% risk)
#   sys = SystemPortfolio(sizing_mode='ff_001')
#   sys.run()
#
#   # Compare all modes at once
#   sys = SystemPortfolio()
#   sys.load_data().generate_signals()
#   sys.compare_modes()
# ============================================================

import pandas as pd
import numpy as np
import yfinance as yf
import vectorbt as vbt
import matplotlib.pyplot as plt
import json
import os
import warnings
warnings.filterwarnings('ignore')

# 3-way split dates — must match all notebooks
IS_END  = '2021-12-31'
VAL_END = '2023-12-31'
# TEST = 2024-01-01 → present



class SystemPortfolio:
    """
    Complete systematic momentum portfolio v2.1

    Combines:
    - TEMA EMA crossover signals (per-asset grid search winners)
    - Three position sizing modes:
        vol_target : Rolling vol targeting — target read from asset_params.json._system.target_vol
        ff_0005    : Fixed fractional 0.5% risk per trade
        ff_001     : Fixed fractional 1.0% risk per trade
    - 4-channel spillover risk filter:
        Bond stress (TLT), Oil spike (USO),
        Dollar spike (UUP), Yen strength (FXY)

    NOTE: OOS performance metrics removed — were contaminated by OOS parameter
    selection (Issue #1-3). True holdout metrics stored in asset_params.json
    under _system.test_sharpe after running vol_sizing.ipynb.
    """

    SPILLOVER_TICKERS = ['TLT', 'USO', 'UUP', 'FXY']
    VALID_MODES = ('vol_target', 'ff_0005', 'ff_001')

    def __init__(
        self,
        assets=None,
        params_path=None,
        start_date='2015-01-01',
        is_end=IS_END,
        val_end=VAL_END,
        target_vol=None,  # None = read from asset_params.json _system.target_vol
        vol_window=20,
        max_weight=0.35,
        fees=0.001,
        init_cash=100_000,
        sizing_mode='vol_target'
    ):
        if sizing_mode not in self.VALID_MODES:
            raise ValueError(
                f"sizing_mode must be one of {self.VALID_MODES}, "
                f"got '{sizing_mode}'"
            )

        self.assets = assets or [
            # NOTE (Issue 5.6 / Round 3): SOXL is included here per explicit investor preference.
            # It was EXCLUDED from the systematic universe in universe_expansion.ipynb (FINAL_KEEP)
            # and in CHANGELOG Round 2 — reason: VAL CAGR 54.85% entirely driven by 2023 AI
            # semiconductor boom, not a repeatable systematic edge. 3x leverage tail risk acknowledged.
            # This default is NOT authoritative — it reflects an investor override, not systematic selection.
            # To run without SOXL: SystemPortfolio(assets=['QQQ', 'XLK', 'GLD', 'SLV', 'IWM', 'SPY'])
            'QQQ', 'XLK', 'GLD', 'SLV', 'IWM', 'SPY', 'SOXL'
        ]
        self.all_tickers = self.assets + self.SPILLOVER_TICKERS
        self.start_date = start_date
        self.is_end     = is_end
        self.val_end    = val_end
        self.vol_window = vol_window
        self.max_weight = max_weight
        self.fees = fees
        self.init_cash = init_cash
        self.sizing_mode = sizing_mode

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
        """
        print(f"[1/5] Loading data for {len(self.all_tickers)} tickers...")
        raw = yf.download(
            self.all_tickers,
            start=self.start_date,
            auto_adjust=True,
            progress=False
        )
        prices_raw = raw['Close']
        portfolio_prices = prices_raw[self.assets].dropna()
        spillover_prices = prices_raw[self.SPILLOVER_TICKERS].reindex(
            portfolio_prices.index
        ).fillna(method='ffill')
        self.prices = pd.concat(
            [portfolio_prices, spillover_prices], axis=1
        )
        self.returns = self.prices.pct_change()
        print(
            f"      {len(self.prices)} days loaded "
            f"({self.prices.index.min().date()} → "
            f"{self.prices.index.max().date()})"
        )
        is_days  = len(self.prices[:self.is_end])
        val_days = len(self.prices['2022-01-01':self.val_end])
        tst_days = len(self.prices['2024-01-01':])
        if is_days < 1000:
            print(f"      WARNING: Only {is_days} IS days")
        else:
            print(
                f"      IS days:   {is_days}  "
                f"VAL days: {val_days}  "
                f"TEST days: {tst_days}"
            )
        return self

    # ─────────────────────────────────────────
    # LAYER 2: SIGNALS
    # ─────────────────────────────────────────

    def _build_single_signal(self, close, ema1, ema2, ema3):
        """TEMA crossover signal — shifted 1 bar, no lookahead."""
        e1 = vbt.MA.run(close, ema1, ewm=True).ma
        e2 = vbt.MA.run(close, ema2, ewm=True).ma
        e3 = vbt.MA.run(close, ema3, ewm=True).ma
        # FIX (Issue #9): No shift here — shift applied once at the end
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

    def generate_signals(self):
        """Generate TEMA signals for all portfolio assets."""
        print(f"[2/5] Generating TEMA signals...")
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
            p = self.asset_params[ticker]
            self.signals[ticker] = self._build_single_signal(
                self.prices[ticker], p['ema1'], p['ema2'], p['ema3']
            )
            print(f"      {ticker}: {self.signals[ticker].mean():.1%} time in market")
        return self

    # ─────────────────────────────────────────
    # LAYER 3: SIZING
    # ─────────────────────────────────────────

    def compute_weights(self):
        """Dispatch to correct sizing method based on sizing_mode."""
        print(f"[3/5] Computing weights (mode: {self.sizing_mode})...")
        if self.sizing_mode == 'vol_target':
            self.weights = self._vol_target_weights()
        elif self.sizing_mode == 'ff_0005':
            self.weights = self._fixed_fractional_weights(risk_pct=0.005)
        elif self.sizing_mode == 'ff_001':
            self.weights = self._fixed_fractional_weights(risk_pct=0.010)
        return self

    def _vol_target_weights(self):
        """Rolling volatility targeting — target_vol read from asset_params.json._system.
        FIX (Re-audit 5.6): target_vol now read from asset_params.json._system."""
        n = len(self.assets)
        weights = pd.DataFrame(
            index=self.returns.index,
            columns=self.assets,
            dtype=float
        )
        for ticker in self.assets:
            rv = (
                self.returns[ticker]
                .rolling(self.vol_window).std() * np.sqrt(252)
            )
            vw = (self.target_vol / rv / n).clip(0, self.max_weight)
            weights[ticker] = self.signals[ticker] * vw.shift(1)
        total = weights.sum(axis=1)
        scale = (1.0 / total).clip(0, 1).replace(np.inf, 0)
        return weights.mul(scale, axis=0)

    def _fixed_fractional_weights(
        self, risk_pct, atr_period=14, atr_mult=2
    ):
        """
        Fixed fractional risk sizing — authentic Turtle method.

        Position size = (risk_pct × portfolio_value) / (atr_mult × ATR)
        Portfolio value updates daily (dynamic compounding).

        risk_pct = 0.005 → conservative (ff_0005 mode)
        risk_pct = 0.010 → standard Turtle (ff_001 mode)
        """
        try:
            import talib
        except ImportError:
            raise ImportError(
                "talib required for FF sizing. "
                "Install: pip3 install TA-Lib"
            )

        print(f"      Risk per trade: {risk_pct:.1%}  "
              f"Stop: {atr_mult}×ATR({atr_period})")
        print(f"      Downloading OHLC for ATR...")

        raw_ohlc = yf.download(
            self.assets, start=self.start_date,
            auto_adjust=True, progress=False
        )
        highs = raw_ohlc['High'].reindex(self.prices.index)
        lows = raw_ohlc['Low'].reindex(self.prices.index)

        atrs = {}
        for ticker in self.assets:
            atrs[ticker] = pd.Series(
                talib.ATR(
                    highs[ticker].values,
                    lows[ticker].values,
                    self.prices[ticker].values,
                    timeperiod=atr_period
                ),
                index=self.prices.index
            ).shift(1)

        asset_returns = self.prices[self.assets].pct_change()
        portfolio_value = self.init_cash
        weights_log = pd.DataFrame(
            0.0, index=self.prices.index, columns=self.assets
        )

        for i in range(1, len(self.prices)):
            date = self.prices.index[i]
            day_weights = {}

            for ticker in self.assets:
                if self.signals[ticker].iloc[i] == 0:
                    day_weights[ticker] = 0.0
                    continue
                atr_val = atrs[ticker].iloc[i]
                price = self.prices[ticker].iloc[i - 1]
                if pd.isna(atr_val) or atr_val <= 0 or price <= 0:
                    day_weights[ticker] = 0.0
                    continue
                shares = (risk_pct * portfolio_value) / (atr_mult * atr_val)
                weight = (shares * price) / portfolio_value
                day_weights[ticker] = min(weight, self.max_weight)

            total = sum(day_weights.values())
            if total > 1.0:
                day_weights = {k: v / total for k, v in day_weights.items()}

            for ticker in self.assets:
                weights_log.loc[date, ticker] = day_weights.get(ticker, 0.0)

            day_ret = sum(
                day_weights.get(t, 0.0) * asset_returns[t].iloc[i]
                for t in self.assets
                if not pd.isna(asset_returns[t].iloc[i])
            )
            # FIX (Issue #13): Deduct transaction costs from portfolio value.
            # Estimate cost = fees * sum(|weight_change|) each day a trade occurs.
            prev_weights = {t: weights_log.loc[self.prices.index[i-1], t]
                            for t in self.assets}
            turnover = sum(
                abs(day_weights.get(t, 0.0) - prev_weights.get(t, 0.0))
                for t in self.assets
            )
            cost = self.fees * turnover
            portfolio_value *= (1 + day_ret - cost)

        print(f"      Final simulated value: ${portfolio_value:,.0f}")
        return weights_log

    # ─────────────────────────────────────────
    # LAYER 4: OVERLAY
    # ─────────────────────────────────────────

    def apply_spillover_overlay(self):
        """
        4-channel spillover risk filter v2.0.
        TLT (bond) + USO (oil) + UUP (dollar) + FXY (yen).
        All channels have zero pairwise overlap OOS.
        """
        print(f"[4/5] Applying spillover overlay v2.0 (TLT+USO+UUP+FXY)...")

        tlt_ret = self.prices['TLT'].pct_change(20).shift(1)
        bond_scale = pd.Series(1.0, index=self.prices.index)
        bond_scale[tlt_ret < -0.02] = 0.6
        bond_scale[tlt_ret < -0.05] = 0.3

        uso_ret = self.prices['USO'].pct_change(20).shift(1)
        oil_scale = pd.Series(1.0, index=self.prices.index)
        oil_scale[uso_ret > 0.15] = 0.7
        oil_scale[uso_ret > 0.25] = 0.4

        uup_ret = self.prices['UUP'].pct_change(20).shift(1)
        uup_scale = pd.Series(1.0, index=self.prices.index)
        uup_scale[uup_ret > 0.02] = 0.7
        uup_scale[uup_ret > 0.04] = 0.4

        fxy_ret = self.prices['FXY'].pct_change(20).shift(1)
        fxy_scale = pd.Series(1.0, index=self.prices.index)
        fxy_scale[fxy_ret > 0.02] = 0.7
        fxy_scale[fxy_ret > 0.04] = 0.4

        self.overlay = bond_scale * oil_scale * uup_scale * fxy_scale

        self.weights = self.weights.mul(
            self.overlay.reindex(self.weights.index).fillna(1.0), axis=0
        )
        total = self.weights.sum(axis=1)
        scale = (1.0 / total).clip(0, 1).replace(np.inf, 0)
        self.weights = self.weights.mul(scale, axis=0)
        self.weights = self.weights.mul(total.clip(0, 1.0), axis=0)

        current_scale = self.overlay.dropna().iloc[-1]
        active = []
        if tlt_ret.dropna().iloc[-1] < -0.02:
            active.append("BOND STRESS")
        if uso_ret.dropna().iloc[-1] > 0.15:
            active.append("OIL SPIKE")
        if uup_ret.dropna().iloc[-1] > 0.02:
            active.append("DOLLAR SPIKE")
        if fxy_ret.dropna().iloc[-1] > 0.02:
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
        """Compute daily portfolio returns and equity curve."""
        print(f"[5/5] Computing portfolio returns...")
        # FIX (Issue #9): Removed extra .shift(1) from vol_target path.
        # Weights already incorporate a 1-day lag (yesterday's vol sizes today's pos).
        # Applying a second shift would cause a 2-day lag between signal and return.
        # Both paths now use the same formula — consistent timing convention.
        self.port_returns = (
            self.weights * self.returns[self.assets]
        ).sum(axis=1)
        self.equity = (1 + self.port_returns).cumprod() * self.init_cash
        self._is_run = True
        print(f"      Final portfolio value: ${self.equity.iloc[-1]:,.0f}")
        return self

    # ─────────────────────────────────────────
    # RUN ALL
    # ─────────────────────────────────────────

    def run(self):
        """Run the complete pipeline end to end."""
        print(f"\n{'='*55}")
        print(f"  SYSTEM PORTFOLIO v2.1")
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
        """Print full IS/OOS performance report and equity chart."""
        if not self._is_run:
            raise RuntimeError("Call .run() before .report()")

        is_ret   = self.port_returns[:self.is_end]
        val_ret  = self.port_returns['2022-01-01':self.val_end]
        test_ret = self.port_returns['2024-01-01':]
        is_m     = self._period_metrics(is_ret)
        val_m    = self._period_metrics(val_ret)
        test_m   = self._period_metrics(test_ret)
        spy_m    = self._period_metrics(
            self.returns['SPY']['2024-01-01':]
        )

        print(f"\n{'='*55}")
        print(f"  PERFORMANCE REPORT — SYSTEM PORTFOLIO v2.1")
        print(f"  Sizing mode: {self.sizing_mode}")
        print(f"{'='*55}")
        print(f"\n{'Metric':<18} {'IS':>12} {'VAL':>12} {'TEST':>12} {'SPY TEST':>12}")
        print(f"{'-'*65}")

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
                f"{fmt.format(spy_m[key])}"
            )

        print(
            f"\n{'Final Value':<18} "
            f"${is_m['equity'].iloc[-1]:>11,.0f} "
            f"${val_m['equity'].iloc[-1]:>11,.0f} "
            f"${test_m['equity'].iloc[-1]:>11,.0f}"
        )
        print(f"\n🔒 TEST metrics are the only unbiased estimates. "
             f"VAL was used for parameter selection.")

        if save_path is None:
            save_path = os.path.join(
                os.path.dirname(__file__), '..', 'results',
                f'system_{self.sizing_mode}_equity.png'
            )

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        fig.suptitle(
            f'System Portfolio v2.1 — {self.sizing_mode}', fontsize=14
        )

        spy_eq = spy_m['equity'] * (
            self.init_cash / spy_m['equity'].iloc[0]
        )
        ax1.plot(is_m['equity'].index,   is_m['equity'].values,
                 color='steelblue', label='IS (2015-2021)', linewidth=1.2)
        ax1.plot(val_m['equity'].index,  val_m['equity'].values,
                 color='orange',    label='VAL (2022-2023)', linewidth=1.2)
        ax1.plot(test_m['equity'].index, test_m['equity'].values,
                 color='green',     label='TEST (2024-present) ← holdout', linewidth=1.2)
        ax1.plot(spy_eq.index, spy_eq.values, color='gray',
                 linestyle='--', label='SPY B&H (TEST)', linewidth=0.8)
        ax1.axhline(self.init_cash, color='black', linestyle=':', alpha=0.4)
        ax1.axvline(pd.Timestamp('2022-01-01'), color='orange',
                    linestyle='--', linewidth=1.5, label='IS/VAL split')
        ax1.axvline(pd.Timestamp('2024-01-01'), color='green',
                    linestyle='--', linewidth=1.5, label='VAL/TEST split')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend(fontsize=9)
        ax1.grid(alpha=0.2)

        full_dd = pd.concat([is_m['drawdown'], val_m['drawdown'], test_m['drawdown']])
        ax2.fill_between(full_dd.index, full_dd.values, 0,
                         where=full_dd < 0, color='red',
                         alpha=0.4, label='Drawdown')
        ax2.axvline(pd.Timestamp('2022-01-01'), color='orange',
                    linestyle='--', linewidth=1.5)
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
        print(f"\n{'INVESTED':<8} {'':>8} {total:>10.3f}")
        print(f"{'CASH':<8} {'':>8} {1.0 - total:>10.3f}")
        return self

    def compare_modes(self):
        """
        Run all three sizing modes and print comparison table.
        Call after load_data() and generate_signals().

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
        print(f"  SIZING MODE COMPARISON — TEST period (2024-01-01 → today)")
        print(f"  VAL period (2022-2023) was used for parameter selection.")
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

        for mode in self.VALID_MODES:
            self.sizing_mode = mode
            self.compute_weights()
            self.apply_spillover_overlay()
            self.compute_returns()
            m = self._period_metrics(
                self.port_returns['2024-01-01':]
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

        print(f"\nTo use a specific mode:")
        print(f"  sys = SystemPortfolio(sizing_mode='vol_target')")
        print(f"  sys = SystemPortfolio(sizing_mode='ff_0005')")
        print(f"  sys = SystemPortfolio(sizing_mode='ff_001')")
        return self