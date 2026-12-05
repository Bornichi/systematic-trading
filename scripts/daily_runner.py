#!/usr/bin/env python3
"""
daily_runner.py — Systematic Trading Daily Signal Runner

Run this after market close every trading day.
It downloads today's prices, computes signals, checks the spillover
overlay, detects any changes vs yesterday, and prints exactly what
orders (if any) to place on IBKR tomorrow.

Usage:
    python3 scripts/daily_runner.py
    python3 scripts/daily_runner.py --capital 20000

Output files (auto-created in results/):
    runner_state.json  — today's signals, saved for tomorrow's comparison
    runner_log.json    — full history of every daily run
"""

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results'
PARAMS_PATH = RESULTS_DIR / 'asset_params.json'
STATE_PATH  = RESULTS_DIR / 'runner_state.json'
LOG_PATH    = RESULTS_DIR / 'runner_log.json'

sys.path.insert(0, str(BASE_DIR / 'src'))
sys.path.insert(0, str(BASE_DIR / 'utils'))

# ── Production config ──────────────────────────────────────────────────────────
ASSETS          = ['ASML', 'BTC-USD', 'COKE', 'GLD', 'SOXL', 'SPY', 'TQQQ', 'XLF']
DEFAULT_CAPITAL = 6_700

# Spillover thresholds (must match utils/spillover.py)
BOND_MILD   = -0.02
OIL_MILD    =  0.15
DOLLAR_MILD =  0.02
YEN_MILD    =  0.02


# ── State helpers ──────────────────────────────────────────────────────────────

def load_state():
    """Load signals from the previous run for change detection."""
    try:
        with open(STATE_PATH) as f:
            s = json.load(f)
        return s.get('signals', {}), s.get('date', 'unknown')
    except FileNotFoundError:
        return {}, None


def save_state(date_str, signals, weights, overlay):
    with open(STATE_PATH, 'w') as f:
        json.dump({
            'date':    date_str,
            'signals': signals,
            'weights': weights,
            'overlay': overlay,
        }, f, indent=2)


def append_log(entry):
    try:
        with open(LOG_PATH) as f:
            log = json.load(f)
    except FileNotFoundError:
        log = {'runs': []}
    log['runs'].append(entry)
    with open(LOG_PATH, 'w') as f:
        json.dump(log, f, indent=2)


# ── Main ───────────────────────────────────────────────────────────────────────

def run(capital: float) -> None:
    print()
    print('=' * 62)
    print('  SYSTEMATIC TRADING — DAILY RUNNER')
    print(f'  {datetime.now().strftime("%Y-%m-%d  %H:%M")}')
    print(f'  Capital: ${capital:,.0f}  |  Mode: equal_weight')
    print('=' * 62)

    # ── 1. Run system ──────────────────────────────────────────────────────────
    print('\n[1/4] Running system...')

    from portfolio_corrected import SystemPortfolio

    try:
        port = SystemPortfolio(
            assets      = ASSETS,
            params_path = str(PARAMS_PATH),
            start_date  = '2015-01-01',
            is_end      = '2021-12-31',
            val_end     = '2023-12-31',
            sizing_mode = 'equal_weight',
            cash_ticker = 'BIL',
            init_cash   = capital,
        )
        port.run()
    except Exception as exc:
        print(f'\n  ERROR — system failed to run: {exc}')
        print('  Check your internet connection and try again.')
        sys.exit(1)

    today_str = port.weights.index[-1].strftime('%Y-%m-%d')
    overlay   = float(port.overlay.iloc[-1])
    signals   = {t: float(port.signals[t].iloc[-1])      for t in ASSETS}
    weights   = {t: float(port.weights.iloc[-1][t])      for t in ASSETS}
    prices    = {t: float(port.prices[t].iloc[-1])       for t in ASSETS}

    # shift(1) matches the lagged signal used by the portfolio engine — display
    # shows exactly what drove today's weights, not today's unshifted return.
    tlt_ret = float(port.prices['TLT'].pct_change(20).shift(1).iloc[-1])
    uso_ret = float(port.prices['USO'].pct_change(20).shift(1).iloc[-1])
    uup_ret = float(port.prices['UUP'].pct_change(20).shift(1).iloc[-1])
    fxy_ret = float(port.prices['FXY'].pct_change(20).shift(1).iloc[-1])

    # ── 2. Spillover status ────────────────────────────────────────────────────
    print('\n[2/4] Spillover overlay...')

    channels = []
    if tlt_ret < BOND_MILD:   channels.append(f'BOND STRESS   TLT 20d = {tlt_ret:+.1%}')
    if uso_ret > OIL_MILD:    channels.append(f'OIL SPIKE     USO 20d = {uso_ret:+.1%}')
    if uup_ret > DOLLAR_MILD: channels.append(f'DOLLAR SPIKE  UUP 20d = {uup_ret:+.1%}')
    if fxy_ret > YEN_MILD:    channels.append(f'YEN STRENGTH  FXY 20d = {fxy_ret:+.1%}')

    status_label = 'FULL EXPOSURE' if overlay >= 1.0 else f'REDUCED — {overlay:.0%} of normal size'
    print(f'\n  Overlay : {overlay:.3f}  [{status_label}]')
    if channels:
        print(f'  Alerts  :')
        for ch in channels:
            print(f'    ⚠  {ch}')
    else:
        print(f'  Alerts  : None — all four channels clear')

    # ── 3. Current positions ───────────────────────────────────────────────────
    print('\n[3/4] Current positions...')
    print()
    hdr = f'  {"Asset":<10} {"Signal":>7} {"Weight":>8} {"$ Value":>10} {"Shares":>11} {"Price":>10}  Status'
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))

    total_invested = 0.0
    for t in ASSETS:
        sig    = signals[t]
        w      = weights[t]
        price  = prices[t]
        dollar = w * capital
        shares = dollar / price if price > 0 else 0.0
        status = 'LONG' if sig > 0 else 'FLAT'
        if sig > 0:
            total_invested += dollar
        print(f'  {t:<10} {sig:>7.1f} {w:>8.3f} ${dollar:>9,.2f} '
              f'{shares:>11.4f} ${price:>9.2f}  {status}')

    cash_val = max(0.0, capital - total_invested)
    print()
    print(f'  {"INVESTED":<10} {"":>7} {"":>8} ${total_invested:>9,.2f}')
    print(f'  {"BIL/CASH":<10} {"":>7} {"":>8} ${cash_val:>9,.2f}')
    print(f'  {"TOTAL":<10} {"":>7} {"":>8} ${capital:>9,.2f}')

    # ── 4. Order detection ─────────────────────────────────────────────────────
    print('\n[4/4] Detecting order changes...')
    prev_signals, prev_date = load_state()

    orders = []

    if prev_signals:
        print(f'\n  Comparing to previous run: {prev_date}')
        print()
        print(f'  {"Asset":<10} {"Prev":>7} {"Today":>7}  Action')
        print(f'  ' + '-' * 42)

        for t in ASSETS:
            prev   = prev_signals.get(t, 0.0)
            curr   = signals[t]
            was_in = prev > 0
            is_in  = curr > 0

            if not was_in and is_in:
                action = 'BUY'
                dollar = weights[t] * capital
                shares = dollar / prices[t]
                orders.append({'action': 'BUY', 'ticker': t,
                               'shares': shares, 'price': prices[t], 'dollar': dollar})
            elif was_in and not is_in:
                action = 'SELL'
                orders.append({'action': 'SELL', 'ticker': t,
                               'shares': 0, 'price': prices[t], 'dollar': 0})
            elif was_in and is_in and abs(curr - prev) >= 0.5:
                # Donchian pyramid level changed — position size changes
                dollar = weights[t] * capital
                shares = dollar / prices[t]
                action = f'REBALANCE  (pyramid {prev:.0f} -> {curr:.0f})'
                orders.append({'action': 'REBALANCE', 'ticker': t,
                               'shares': shares, 'price': prices[t], 'dollar': dollar})
            else:
                action = 'HOLD'

            print(f'  {t:<10} {prev:>7.1f} {curr:>7.1f}  {action}')

    else:
        # First ever run — treat all active signals as initial BUY
        print('\n  No previous state found — this is the first run.')
        print('  Treating all active signals as initial deployment orders.')
        print()
        print(f'  {"Asset":<10} {"Signal":>7}  Action')
        print(f'  ' + '-' * 30)
        for t in ASSETS:
            curr = signals[t]
            if curr > 0:
                dollar = weights[t] * capital
                shares = dollar / prices[t]
                orders.append({'action': 'BUY', 'ticker': t,
                               'shares': shares, 'price': prices[t], 'dollar': dollar})
                print(f'  {t:<10} {curr:>7.1f}  BUY')
            else:
                print(f'  {t:<10} {curr:>7.1f}  FLAT — no order')

    # ── Order summary ──────────────────────────────────────────────────────────
    print()
    print('=' * 62)
    actionable = [o for o in orders if o['action'] in ('BUY', 'SELL', 'REBALANCE')]

    if actionable:
        print(f'  ORDERS TO PLACE TOMORROW  ({len(actionable)} order{"s" if len(actionable) > 1 else ""})')
        print('=' * 62)
        print(f'  {"#":<4} {"Action":<12} {"Ticker":<10} {"Shares":>11} {"Est. Price":>12} {"Est. Value":>12}')
        print(f'  ' + '-' * 64)
        for i, o in enumerate(actionable, 1):
            shares_str = f'{o["shares"]:.4f}' if o['shares'] > 0 else 'sell all'
            print(f'  {i:<4} {o["action"]:<12} {o["ticker"]:<10} '
                  f'{shares_str:>11} ${o["price"]:>11.2f} ${o["dollar"]:>11,.2f}')
        print()
        print('  Place as LIMIT orders near mid-price at market open.')
        print('  IBKR supports fractional shares — use exact amounts above.')
    else:
        print('  NO ORDERS TOMORROW — all signals unchanged.')
        print('  Hold existing positions. Run again after close tomorrow.')

    print('=' * 62)

    # ── Persist state and log ──────────────────────────────────────────────────
    save_state(today_str, signals, weights, overlay)
    append_log({
        'date':            today_str,
        'capital':         capital,
        'overlay':         overlay,
        'active_channels': channels,
        'signals':         signals,
        'weights':         weights,
        'orders':          [f'{o["action"]} {o["ticker"]}' for o in actionable],
    })

    print(f'\n  State saved -> results/runner_state.json')
    print(f'  Run log    -> results/runner_log.json')
    print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Systematic Trading Daily Runner — run after market close each day.'
    )
    parser.add_argument(
        '--capital', type=float, default=DEFAULT_CAPITAL,
        help=f'Account capital in dollars (default: {DEFAULT_CAPITAL:,.0f})'
    )
    args = parser.parse_args()
    run(args.capital)
