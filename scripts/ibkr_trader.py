#!/usr/bin/env python3
"""
ibkr_trader.py — Automated IBKR Order Execution

Connects to IB Gateway, reads your current positions and account NAV,
computes today's target weights from the signal system, and submits
the exact orders needed to reach the target portfolio.

BTC-USD is excluded — handled separately via crypto exchange script.

Usage:
    python3 scripts/ibkr_trader.py             # live, uses actual IBKR NAV
    python3 scripts/ibkr_trader.py --dry-run   # preview only, no orders sent

Requirements:
    - IB Gateway running on port 4001 with Read-Only API unchecked
    - Fractional shares enabled on IBKR account
    - pip3 install ib_insync
    - Run after market close (4:10pm ET) for next-day open execution

Order type: LIMIT (not market)
    BUY  limit = last close        — you pay at most yesterday's close;
                                     if it gaps up above your limit, order
                                     expires and you retry next session.
    SELL limit = last close × 0.995 — accepts up to 0.5% slippage on exit
                                     to ensure fills even on small gap-downs.
    For a swing system with infrequent signals, a missed BUY fill is
    acceptable. A missed SELL fill is not — hence the 0.5% floor on exits.
"""

import argparse
import asyncio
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
IBKR_LOG    = RESULTS_DIR / 'ibkr_log.json'

sys.path.insert(0, str(BASE_DIR / 'src'))
sys.path.insert(0, str(BASE_DIR / 'utils'))

# ── Config ─────────────────────────────────────────────────────────────────────
# Full signal universe — used for signal computation
ALL_ASSETS = ['ASML', 'BTC-USD', 'COKE', 'GLD', 'SOXL', 'SPY', 'TQQQ', 'XLF']

# IBKR-tradeable assets only — BTC handled separately via crypto exchange
IBKR_ASSETS = ['ASML', 'COKE', 'GLD', 'SOXL', 'SPY', 'TQQQ', 'XLF']

IBKR_HOST       = '127.0.0.1'
IBKR_PORT       = 4001
CLIENT_ID       = 1

# Ignore rebalances smaller than this — avoids churning tiny positions
MIN_TRADE_VALUE = 25.0


# ── Logging ────────────────────────────────────────────────────────────────────

def append_ibkr_log(entry: dict) -> None:
    try:
        with open(IBKR_LOG) as f:
            log = json.load(f)
    except FileNotFoundError:
        log = {'runs': []}
    log['runs'].append(entry)
    with open(IBKR_LOG, 'w') as f:
        json.dump(log, f, indent=2)


# ── Contracts ──────────────────────────────────────────────────────────────────

def make_contract(ib, ticker: str):
    """Build and qualify the IBKR contract for a stock or ETF."""
    from ib_insync import Stock
    contract = Stock(ticker, 'SMART', 'USD')
    details  = ib.qualifyContracts(contract)
    if not details:
        raise ValueError(f'Could not qualify contract for {ticker} — '
                         f'check ticker is correct and account has permissions.')
    return contract


# ── Signal system ──────────────────────────────────────────────────────────────

def compute_targets(capital: float) -> dict:
    """
    Run the signal system on the full universe (including BTC for signal integrity).
    Returns targets only for IBKR_ASSETS. BTC weight becomes uninvested cash on IBKR.
    """
    from portfolio_corrected import SystemPortfolio

    port = SystemPortfolio(
        assets      = ALL_ASSETS,
        params_path = str(PARAMS_PATH),
        start_date  = '2015-01-01',
        is_end      = '2021-12-31',
        val_end     = '2023-12-31',
        sizing_mode = 'equal_weight',
        cash_ticker = 'BIL',
        init_cash   = capital,
    )
    port.run()

    weights = {t: float(port.weights.iloc[-1][t]) for t in ALL_ASSETS}
    signals = {t: float(port.signals[t].iloc[-1]) for t in ALL_ASSETS}
    overlay = float(port.overlay.iloc[-1])
    prices  = {t: float(port.prices[t].iloc[-1]) for t in ALL_ASSETS}
    date    = port.weights.index[-1].strftime('%Y-%m-%d')

    # IBKR targets: only the 7 non-crypto assets
    ibkr_targets = {t: weights[t] * capital for t in IBKR_ASSETS}

    return {
        'ibkr_targets': ibkr_targets,
        'weights':       weights,
        'signals':       signals,
        'overlay':       overlay,
        'prices':        prices,
        'date':          date,
        'btc_signal':    signals['BTC-USD'],
        'btc_weight':    weights['BTC-USD'],
    }


# ── IBKR account ───────────────────────────────────────────────────────────────

def get_account_nav(ib, account: str) -> float:
    """
    Read Net Liquidation Value from IBKR account.
    Tries USD first, then falls back to account base currency.
    """
    summary = ib.accountSummary(account)
    usd_val  = None
    base_val = None
    for item in summary:
        if item.tag == 'NetLiquidation':
            if item.currency == 'USD':
                usd_val = float(item.value)
            elif item.account == account and base_val is None:
                base_val = float(item.value)
    if usd_val is not None:
        return usd_val
    if base_val is not None:
        return base_val
    raise RuntimeError('Could not read NetLiquidation from IBKR account.')


def get_current_positions(ib, account: str) -> dict:
    """
    Read current positions from IBKR.
    Returns {ticker: market_value_in_dollars} for IBKR_ASSETS only.
    """
    portfolio = ib.portfolio(account)
    positions = {t: 0.0 for t in IBKR_ASSETS}

    for item in portfolio:
        symbol = item.contract.symbol
        if symbol in IBKR_ASSETS:
            positions[symbol] = float(item.marketValue)

    return positions


# ── Order computation ──────────────────────────────────────────────────────────

def compute_orders(targets: dict, positions: dict) -> list:
    """
    Compute delta orders to move from current positions to targets.
    Only generates orders above MIN_TRADE_VALUE threshold.
    """
    orders = []
    for ticker in IBKR_ASSETS:
        target  = targets[ticker]
        current = positions.get(ticker, 0.0)
        delta   = target - current

        if abs(delta) < MIN_TRADE_VALUE:
            continue

        orders.append({
            'ticker':  ticker,
            'action':  'BUY' if delta > 0 else 'SELL',
            'delta':   delta,
            'target':  target,
            'current': current,
        })
    return orders


# ── Order submission ───────────────────────────────────────────────────────────

def submit_orders(ib, orders: list, prices: dict, dry_run: bool) -> list:
    """
    Submit limit orders to IBKR using yfinance last-close prices.
    Fractional shares used for all assets — enable in IBKR account settings.

    BUY  limit = last close        (ceiling — protects against gap-up overpay)
    SELL limit = last close × 0.995 (floor  — ensures fill on small gap-downs)
    Unfilled BUY orders expire at day end; retry next session.
    """
    from ib_insync import LimitOrder

    results = []

    for o in orders:
        ticker = o['ticker']
        action = o['action']
        price  = prices[ticker]

        # BUY: limit at last close. SELL: limit 0.5% below last close.
        limit_price = round(price if action == 'BUY' else price * 0.995, 2)

        print(f'\n  {action} {ticker}')

        try:
            contract = make_contract(ib, ticker)

            # Fractional shares — pass exact decimal, IBKR handles rounding
            shares = round(abs(o['delta']) / price, 4)

            if shares <= 0:
                print(f'    Skipping — computed 0 shares at ${price:.2f}')
                continue

            est_value = shares * limit_price
            print(f'    {shares:.4f} shares  limit ${limit_price:.2f}  (last close ${price:.2f})')
            print(f'    Est. value: ~${est_value:,.2f}')

            if dry_run:
                print(f'    [DRY RUN] Not submitted.')
                results.append({
                    'ticker': ticker, 'action': action,
                    'shares': shares, 'price':  limit_price,
                    'value':  est_value, 'status': 'dry_run',
                })
                continue

            order = LimitOrder(action, shares, limit_price)
            trade = ib.placeOrder(contract, order)
            ib.sleep(2)

            status = trade.orderStatus.status
            results.append({
                'ticker':   ticker, 'action':   action,
                'shares':   shares, 'price':    price,
                'value':    est_value, 'status': status,
                'order_id': trade.order.orderId,
            })
            print(f'    Submitted — status: {status}')

        except Exception as exc:
            print(f'    ERROR: {exc}')
            results.append({'ticker': ticker, 'action': action,
                            'status': f'ERROR: {exc}'})

    return results


# ── Main ───────────────────────────────────────────────────────────────────────

def run(dry_run: bool) -> None:
    asyncio.set_event_loop(asyncio.new_event_loop())
    from ib_insync import IB

    print()
    print('=' * 62)
    print('  SYSTEMATIC TRADING — IBKR AUTO-TRADER')
    print(f'  {datetime.now().strftime("%Y-%m-%d  %H:%M")}')
    print(f'  {"*** DRY RUN — no orders submitted ***" if dry_run else "*** LIVE TRADING ***"}')
    print('=' * 62)

    # ── Step 1: Connect to IBKR and read account NAV ───────────────────────────
    print(f'\n[1/4] Connecting to IB Gateway ({IBKR_HOST}:{IBKR_PORT})...')
    ib = IB()
    try:
        ib.connect(IBKR_HOST, IBKR_PORT, clientId=CLIENT_ID)
    except Exception as exc:
        print(f'\n  ERROR — could not connect: {exc}')
        print('  Is IB Gateway running? Is Read-Only API unchecked?')
        sys.exit(1)

    print(f'  Connected: {ib.isConnected()}')

    # Get account — handles single and multi-account setups
    accounts = ib.managedAccounts()
    account  = accounts[0]
    print(f'  Account:   {account}')

    # Wait for account data to fully load
    ib.sleep(3)

    try:
        capital = get_account_nav(ib, account)
    except RuntimeError as exc:
        print(f'\n  ERROR — {exc}')
        ib.disconnect()
        sys.exit(1)

    print(f'  NAV:       ${capital:,.2f}')

    # ── Step 2: Compute target portfolio ──────────────────────────────────────
    print('\n[2/4] Computing target portfolio...')
    try:
        result = compute_targets(capital)
    except Exception as exc:
        print(f'\n  ERROR — signal system failed: {exc}')
        ib.disconnect()
        sys.exit(1)

    targets    = result['ibkr_targets']
    signals    = result['signals']
    overlay    = result['overlay']
    prices     = result['prices']
    date       = result['date']
    btc_signal = result['btc_signal']
    btc_weight = result['btc_weight']

    print(f'  Date:    {date}')
    print(f'  Overlay: {overlay:.3f}  '
          f'{"[FULL]" if overlay >= 1.0 else f"[REDUCED — {overlay:.0%}]"}')

    # Warn if BTC has an active signal — needs crypto exchange action
    if btc_signal > 0:
        print(f'\n  ⚠  BTC-USD signal is ACTIVE (weight {btc_weight:.1%})')
        print(f'     ${btc_weight * capital:,.2f} should be deployed on crypto exchange.')
        print(f'     Run crypto exchange script separately for BTC.')

    print()
    print(f'  {"Asset":<10} {"Signal":>7} {"Target $":>12}  Note')
    print(f'  ' + '-' * 45)
    for t in IBKR_ASSETS:
        sig  = signals[t]
        tgt  = targets[t]
        note = 'LONG' if sig > 0 else 'FLAT'
        print(f'  {t:<10} {sig:>7.1f} ${tgt:>11,.2f}  {note}')
    print(f'  {"BTC-USD":<10} {btc_signal:>7.1f} {"(crypto exchange)":>12}')

    # ── Step 3: Read current IBKR positions ───────────────────────────────────
    print('\n[3/4] Reading IBKR positions...')
    positions = get_current_positions(ib, account)

    orders    = compute_orders(targets, positions)
    order_map = {o['ticker']: o['action'] for o in orders}

    print()
    print(f'  {"Asset":<10} {"Current $":>12} {"Target $":>12} {"Delta $":>12}  Action')
    print(f'  ' + '-' * 60)
    for t in IBKR_ASSETS:
        curr   = positions[t]
        tgt    = targets[t]
        delta  = tgt - curr
        action = order_map.get(t, 'HOLD')
        print(f'  {t:<10} ${curr:>11,.2f} ${tgt:>11,.2f} ${delta:>+11,.2f}  {action}')

    if not orders:
        print('\n  No orders needed — portfolio already at target.')
        append_ibkr_log({'date': date, 'capital': capital, 'overlay': overlay,
                          'orders': [], 'note': 'No rebalance needed'})
        ib.disconnect()
        print(f'\n  Log saved -> results/ibkr_log.json\n')
        return

    print(f'\n  {len(orders)} order(s) to submit.')

    # ── Step 4: Submit orders ──────────────────────────────────────────────────
    print(f'\n[4/4] Submitting orders{"  (DRY RUN)" if dry_run else ""}...')
    filled = submit_orders(ib, orders, prices, dry_run)

    # ── Summary ────────────────────────────────────────────────────────────────
    print()
    print('=' * 62)
    print('  ORDER SUMMARY')
    print('=' * 62)
    print(f'  {"#":<4} {"Action":<6} {"Ticker":<10} {"Shares":>10} '
          f'{"Price":>10} {"Value":>12}  Status')
    print(f'  ' + '-' * 62)
    for i, r in enumerate(filled, 1):
        print(f'  {i:<4} {r["action"]:<6} {r["ticker"]:<10} '
              f'{r.get("shares", 0):>10.4f} '
              f'${r.get("price", 0):>9.2f} '
              f'${r.get("value", 0):>11,.2f}  {r.get("status", "?")}')
    print('=' * 62)

    if not dry_run:
        print()
        print('  Limit orders submitted (day orders — expire at close if unfilled).')
        print('  BUY limits: last close ceiling. SELL limits: last close -0.5% floor.')
        print('  Check IBKR tomorrow morning to confirm fills. Retry any unfilled BUYs.')

    append_ibkr_log({
        'date':      date,
        'capital':   capital,
        'account':   account,
        'overlay':   overlay,
        'dry_run':   dry_run,
        'targets':   targets,
        'positions': positions,
        'orders':    filled,
    })

    ib.disconnect()
    print(f'\n  Log saved -> results/ibkr_log.json\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Systematic Trading IBKR Auto-Trader'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Preview orders without submitting to IBKR'
    )
    args = parser.parse_args()
    run(args.dry_run)
