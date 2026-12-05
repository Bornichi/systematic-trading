UNIVERSE = {
    # US Equity - Broad Market
    "QQQ":  "Nasdaq 100",
    "SPY":  "S&P 500",
    "IWM":  "Russell 2000",

    # US Equity - Sectors
    "XLK":  "Technology",
    "XLE":  "Energy",
    "XLF":  "Financials",

    # Commodities
    "GLD":  "Gold",
    "SLV":  "Silver",

    # Fixed Income
    "TLT":  "20yr US Treasuries",

    # International
    "EFA":  "Developed Markets ex-US",
}

START_DATE = "2015-01-01"   # How far back to download data

# 2-WAY SPLIT DATES
IS_END    = "2021-12-31"   # IS end  — EMA grid search only (2015-01-01 → 2021-12-31)
OOS_START = "2022-01-01"   # OOS start — single unbiased evaluation period (~3.5 years)
# OOS = 2022-01-01 → present — never used for any parameter selection

# Vol target, spillover thresholds, and universe are set by financial principle,
# not by searching any data period.

# DEPRECATED — do not use. Left here to prevent ImportError in old notebooks.
SPLIT_DATE = IS_END
VAL_END    = "2023-12-31"  # Kept for old notebook compatibility only — not a live split
