"""Download daily price history for the re-validation universe.

Run on your Mac from the repo folder:
    python3 scripts/download_prices.py

Saves one CSV per ticker to data/prices/ (data/ is git-ignored) plus
data/prices/manifest.json listing what was downloaded. Prices are
split- and dividend-adjusted (auto_adjust=True).

The candidate list is deliberately broad: the universe rules are applied
afterwards, so no ticker is picked by looking at its results.
"""
import json
import time
from datetime import date
from pathlib import Path

import yfinance as yf

START = "2005-01-01"
OUT = Path(__file__).resolve().parent.parent / "data" / "prices"

CANDIDATES = {
    # Broad US equity
    "us_equity": ["SPY", "QQQ", "IWM", "DIA", "MDY", "VTI"],
    # International equity
    "intl_equity": ["EFA", "EEM", "VEA", "VWO", "EWC"],
    # US sectors
    "sectors": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB",
                "XLRE", "XLC", "SMH", "SOXX"],
    # Bonds
    "bonds": ["TLT", "IEF", "SHY", "LQD", "HYG", "TIP"],
    # Real assets
    "real_assets": ["GLD", "SLV", "DBC", "USO", "UNG", "VNQ"],
    # Bitcoin ETFs (short history; included for later)
    "crypto_etf": ["IBIT", "BTCC-B.TO"],
    # CAD-listed equivalents (TSX)
    "cad_listed": ["VFV.TO", "XIU.TO", "XQQ.TO", "ZEB.TO", "CGL-C.TO", "XEF.TO"],
    # Overlay inputs and cash
    "overlay_cash": ["UUP", "FXY", "BIL"],
    # Current v2.3 universe, for the "before" baseline
    "baseline_v23": ["ASML", "BTC-USD", "COKE", "SOXL", "TQQQ"],
    # Currency
    "fx": ["USDCAD=X"],
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"downloaded_on": date.today().isoformat(), "start": START, "tickers": {}}
    failed = []
    tickers = [t for group in CANDIDATES.values() for t in group]
    for i, t in enumerate(tickers, 1):
        try:
            df = yf.download(t, start=START, auto_adjust=True, progress=False,
                             multi_level_index=False)
            if df.empty:
                raise ValueError("no rows returned")
            df.to_csv(OUT / f"{t}.csv")
            manifest["tickers"][t] = {
                "rows": len(df),
                "first": df.index[0].date().isoformat(),
                "last": df.index[-1].date().isoformat(),
            }
            print(f"[{i:>2}/{len(tickers)}] {t:<10} {len(df):>5} rows  "
                  f"{manifest['tickers'][t]['first']} -> {manifest['tickers'][t]['last']}")
        except Exception as e:  # keep going; report at the end
            failed.append(t)
            print(f"[{i:>2}/{len(tickers)}] {t:<10} FAILED: {e}")
        time.sleep(0.5)  # be gentle with Yahoo
    manifest["groups"] = CANDIDATES
    manifest["failed"] = failed
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nDone: {len(manifest['tickers'])} saved, {len(failed)} failed -> {OUT}")
    if failed:
        print("Failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
