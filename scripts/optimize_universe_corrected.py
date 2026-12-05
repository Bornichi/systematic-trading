# ============================================================
# PARALLEL GRID SEARCH — optimize_universe.py
# 2-way split version
#
# Purpose:
#   1) Search EMA parameters on IS only:  2015-01-01 → 2021-12-31
#   2) Select best IS Sharpe candidate (with >= MIN_IS_TRADES trades)
#   3) OOS period (2022-01-01 → present) is never touched for selection.
#      Evaluate OOS performance only via portfolio_corrected.py report().
#
# Usage:
#   python3 scripts/optimize_universe_corrected.py
#
# Notes:
#   - Existing grid-search caches are valid if generated from the same IS_END
#     date and parameter grid. Delete cache files if you change the grid or
#     IS window.
#   - Vol target (20%), spillover thresholds, and universe are fixed by
#     financial principle — this script does not select them.
# ============================================================

from __future__ import annotations

import json
import os
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt
import yfinance as yf


# ── Configuration ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = PROJECT_ROOT / "results" / "asset_params.json"
CACHE_DIR = PROJECT_ROOT / "results" / "grid_search"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2015-01-01"
IS_END     = "2021-12-31"
OOS_START  = "2022-01-01"  # OOS evaluation period — not used for selection

FEES = 0.001
INIT_CASH = 100_000
MIN_IS_TRADES = 20   # Minimum IS trades for statistical meaningfulness

UNIVERSE = [
    "QQQ", "XLK", "GLD", "SLV", "IWM", "SPY", "SOXL",
    "QTUM", "ARKQ", "IGF", "AVUV", "NLR", "ARKX", "IYJ",
]

# EMA parameter ranges
EMA1 = list(range(4, 40, 3))
EMA2 = list(range(80, 200, 3))
EMA3 = list(range(100, 200, 3))

EMA_COMBINATIONS = [
    (e1, e2, e3)
    for e1 in EMA1
    for e2 in EMA2
    for e3 in EMA3
    # e1 must be strictly shorter than both slow EMAs
    # Issue #6 fix: require |ema2 - ema3| >= 20 to prevent degenerate near-identical
    # slow EMA pairs that produce near-identical crossover signals (EMA degeneracy)
    if e1 < e2 and e1 < e3 and abs(e2 - e3) >= 20
]


def _build_entries_exits(close: pd.Series, ema1: int, ema2: int, ema3: int):
    """
    Build shifted TEMA crossover entries/exits.

    The shift(1) means a crossover observed on bar t can only be acted on
    from bar t+1 onward. This avoids same-bar lookahead.
    """
    e1 = vbt.MA.run(close, ema1, ewm=True).ma
    e2 = vbt.MA.run(close, ema2, ewm=True).ma
    e3 = vbt.MA.run(close, ema3, ewm=True).ma

    entries = (
        e1.vbt.crossed_above(e2)
        | e1.vbt.crossed_above(e3)
        | e2.vbt.crossed_above(e3)
    ).shift(1).fillna(False)

    exits = (
        e1.vbt.crossed_below(e2)
        | e1.vbt.crossed_below(e3)
        | e2.vbt.crossed_below(e3)
    ).shift(1).fillna(False)

    return entries, exits


def _run_vectorbt(close: pd.Series, entries: pd.Series, exits: pd.Series):
    return vbt.Portfolio.from_signals(
        close=close.to_numpy(dtype=float),
        entries=entries.to_numpy(dtype=bool),
        exits=exits.to_numpy(dtype=bool),
        init_cash=INIT_CASH,
        fees=FEES,
        freq="D",
    )


# ── Worker function ─────────────────────────────────────────
def optimize_single_asset(args):
    """
    Run full TEMA grid search for one asset on IS period only.
    Designed for multiprocessing — no shared state.
    """
    ticker, prices_dict = args

    try:
        close = pd.Series(
            prices_dict["close"],
            index=pd.to_datetime(prices_dict["index"]),
            name=ticker,
        ).sort_index()

        is_close = close.loc[:IS_END]

        if len(is_close) < 200:
            print(f"  {ticker}: Insufficient IS data — skipping")
            return ticker, []

        unique_periods = sorted({p for combo in EMA_COMBINATIONS for p in combo})
        all_emas = {p: vbt.MA.run(is_close, p, ewm=True).ma for p in unique_periods}

        results = []
        for ema1, ema2, ema3 in EMA_COMBINATIONS:
            try:
                e1 = all_emas[ema1]
                e2 = all_emas[ema2]
                e3 = all_emas[ema3]

                entries = (
                    e1.vbt.crossed_above(e2)
                    | e1.vbt.crossed_above(e3)
                    | e2.vbt.crossed_above(e3)
                ).shift(1).fillna(False)

                exits = (
                    e1.vbt.crossed_below(e2)
                    | e1.vbt.crossed_below(e3)
                    | e2.vbt.crossed_below(e3)
                ).shift(1).fillna(False)

                pf = _run_vectorbt(is_close, entries, exits)
                n_trades = len(pf.trades)

                results.append(
                    {
                        "ema1": ema1,
                        "ema2": ema2,
                        "ema3": ema3,
                        "is_sharpe": pf.sharpe_ratio(),
                        "is_cagr": pf.annualized_return(),
                        "is_dd": pf.max_drawdown(),
                        "is_trades": n_trades,
                        "is_start": START_DATE,
                        "is_end": IS_END,
                    }
                )
            except Exception:
                pass

        return ticker, results

    except Exception as exc:
        print(f"  {ticker}: Error — {exc}")
        return ticker, []


# ── IS-only selection ───────────────────────────────────────
def select_best_is(ticker, results_df):
    """
    Select best EMA params using IS Sharpe only.
    OOS (2022-present) is never touched for selection.
    """
    df = results_df.copy()
    if "is_sharpe" not in df.columns and "sharpe" in df.columns:
        df = df.rename(
            columns={
                "sharpe": "is_sharpe",
                "cagr": "is_cagr",
                "max_dd": "is_dd",
                "trades": "is_trades",
            }
        )

    required = {"ema1", "ema2", "ema3", "is_sharpe", "is_trades"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{ticker}: grid cache missing columns: {sorted(missing)}")

    valid = df[df["is_trades"] >= MIN_IS_TRADES].copy()
    if valid.empty:
        return None

    return valid.sort_values("is_sharpe", ascending=False).iloc[0]


def _as_float_or_none(value):
    if pd.isna(value) or np.isinf(value):
        return None
    return float(value)


def _load_asset_params():
    if PARAMS_PATH.exists():
        with open(PARAMS_PATH) as f:
            return json.load(f)
    return {}


def _save_asset_params(asset_params):
    PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PARAMS_PATH, "w") as f:
        json.dump(asset_params, f, indent=2)


# ── Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    total_start = time.time()

    print(f"\n{'=' * 70}")
    print("  PARALLEL GRID SEARCH — 2-WAY SPLIT")
    print(f"  IS:  {START_DATE} → {IS_END}  (grid search + selection)")
    print(f"  OOS: {OOS_START} → present  (evaluation only — not used here)")
    print(f"  Assets: {len(UNIVERSE)}")
    print(f"  Combinations: {len(EMA_COMBINATIONS):,} per asset")
    print(f"  CPU cores: {cpu_count()}")
    print(f"  Started: {pd.Timestamp.now().strftime('%H:%M:%S')}")
    print(f"{'=' * 70}\n")

    print("Downloading prices...")
    raw = yf.download(UNIVERSE, start=START_DATE, auto_adjust=True, progress=False)
    prices = raw["Close"]
    print(f"✅ {len(prices)} calendar rows loaded\n")

    to_compute = []
    cached = []
    for ticker in UNIVERSE:
        cache_file = CACHE_DIR / f"{ticker}_grid.csv"
        if cache_file.exists():
            cached.append(ticker)
        else:
            to_compute.append(ticker)

    print(f"Cached grid files: {cached}")
    print(f"To compute:        {to_compute}\n")

    args = []
    for ticker in to_compute:
        close = prices[ticker].dropna().sort_index()
        args.append(
            (
                ticker,
                {
                    "close": close.values.tolist(),
                    "index": close.index.strftime("%Y-%m-%d").tolist(),
                },
            )
        )

    if args:
        n_cores = min(cpu_count(), len(args))
        print(f"Running parallel grid search on {len(args)} assets using {n_cores} cores...")
        with Pool(processes=n_cores) as pool:
            results = pool.map(optimize_single_asset, args)

        for ticker, res in results:
            if res:
                df = pd.DataFrame(res).sort_values("is_sharpe", ascending=False)
                df.to_csv(CACHE_DIR / f"{ticker}_grid.csv", index=False)
                print(f"  ✅ {ticker}: {len(df):,} IS results saved")
            else:
                print(f"  ❌ {ticker}: No IS results")
    else:
        print("All assets already cached — skipping IS grid search")

    all_results = {}
    for ticker in UNIVERSE:
        cache_file = CACHE_DIR / f"{ticker}_grid.csv"
        if cache_file.exists():
            all_results[ticker] = pd.read_csv(cache_file)

    print("\nRunning IS-only selection (2-way split — OOS never touched for selection)...")
    asset_params = _load_asset_params()

    print(f"\n{'Asset':<8} {'IS Sharpe':>10} {'IS CAGR':>9} {'IS MaxDD':>9} {'IS Trades':>10}")
    print("-" * 55)

    for ticker in UNIVERSE:
        if ticker not in all_results:
            continue

        winner = select_best_is(ticker, all_results[ticker])

        if winner is None:
            print(f"{ticker:<8} No valid IS strategies (min_trades={MIN_IS_TRADES})")
            continue

        print(
            f"{ticker:<8} {winner.is_sharpe:>10.3f} "
            f"{winner.is_cagr:>9.2%} "
            f"{winner.is_dd:>9.2%} "
            f"{int(winner.is_trades):>10d}"
        )

        existing = asset_params.get(ticker, {})
        asset_params[ticker] = {
            **existing,
            "ema1": int(winner.ema1),
            "ema2": int(winner.ema2),
            "ema3": int(winner.ema3),
            "is_sharpe": round(_as_float_or_none(winner.is_sharpe), 3),
            "is_cagr": round(_as_float_or_none(winner.is_cagr), 4),
            "is_dd": round(_as_float_or_none(winner.is_dd), 4),
            "is_trades": int(winner.is_trades),
            "is_end": IS_END,
            "oos_start": OOS_START,
            "selected_by": "is_sharpe",
            "run_date": str(pd.Timestamp.today().date()),
        }

    _save_asset_params(asset_params)

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 70}")
    print("  COMPLETE — 2-way split. OOS (2022-present) not touched.")
    print(f"  Total time: {total_elapsed / 60:.1f} minutes")
    print(f"  Finished: {pd.Timestamp.now().strftime('%H:%M:%S')}")
    print(f"{'=' * 70}")