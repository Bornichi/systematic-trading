# Systematic Trading — TEMA Momentum System

## Overview
A systematic momentum trading research package based on Triple EMA crossover signals, fixed-fractional or volatility-targeted sizing, and a 4-channel spillover risk filter.

This README has been audit-corrected. It separates **research/validation decisions** from **TEST-period audit results** and avoids treating the 2024+ period as a clean production proof if it has already been inspected during development.

## Corrected Production Configuration
- **Signal:** TEMA crossover using per-asset EMA parameters selected from IS/VAL only
- **Default sizing:** Fixed Fractional 1% risk per trade (`ff_001`) or `vol_target` for comparison
- **Risk filter:** 4-channel spillover filter: TLT + USO + UUP + FXY
- **Corrected systematic universe:** QQQ, XLK, GLD, SLV, IWM, SPY
- **Excluded from corrected default:** SOXL

SOXL may still be tested as a discretionary/investor-preference scenario by explicitly passing it into the asset list, but it should not be presented as part of the systematic default universe.

Example:

```python
from portfolio import SystemPortfolio

sys = SystemPortfolio(sizing_mode="ff_001")
sys.run()
sys.report()
```

Discretionary SOXL scenario only:

```python
sys = SystemPortfolio(
    assets=["QQQ", "XLK", "GLD", "SLV", "IWM", "SPY", "SOXL"],
    sizing_mode="ff_001"
)
sys.run()
sys.report()
```

## Data Split
| Period | Dates | Purpose |
|--------|-------|---------|
| IS (In-Sample) | 2015-01-01 → 2021-12-31 | EMA grid search only |
| VAL (Validation) | 2022-01-01 → 2023-12-31 | Parameter, universe, sizing, and overlay selection |
| TEST (Audit/Holdout) | 2024-01-01 → present | Final audit only; not for selection or tuning |

## Important Audit Status
The previous documentation claimed that TEST metrics were “genuinely unseen.” That claim should not be relied on if any 2024+ results were viewed, stored, compared, or used during research iterations.

Correct interpretation:

- IS and VAL can support research selection.
- TEST metrics can be reported as audit evidence only if no further design changes are made after viewing them.
- If TEST results influence later changes, the TEST period becomes contaminated and should be treated as an additional validation sample, not as a clean holdout.

## Performance Reporting Policy
Do **not** store production-selection performance claims inside `asset_params.json`.

Allowed:
- IS/VAL parameter-selection metrics
- audit-only TEST metrics clearly marked as not for selection
- current run outputs from `SystemPortfolio.report()`

Not allowed:
- selecting assets, overlays, sizing, or parameters using 2024+ performance
- presenting TEST Sharpe/CAGR as proof of a validated edge after repeated inspection
- mixing discretionary assets such as SOXL into the systematic default without labeling them separately

## Corrected Project Structure
```text
systematic_trading/
├── notebooks/
│   ├── stage1/     # Per-asset TEMA optimisation + ensemble
│   ├── stage2/     # Regime detection experiments
│   ├── stage3/     # TEMA shadow experiments
│   ├── stage4/     # Factor analysis
│   ├── stage5/     # Volatility sizing
│   ├── stage6/     # Spillover filter + GARCH + HMM experiments
│   ├── stage7/     # Portfolio health check
│   ├── stage8/     # Universe expansion
│   └── stage10/    # Factor overlay experiments
├── src/
│   ├── portfolio.py    # SystemPortfolio class
│   └── universe.py     # Asset universe + split dates, if used
├── utils/
│   ├── sizing.py
│   ├── spillover.py    # Corrected 4-channel spillover logic
│   ├── regime.py
│   ├── hmm.py
│   └── garch.py
└── results/
    ├── asset_params.json
    └── grid_search/
```

## Corrected Execution Order
For a clean rerun, use **Kernel → Restart & Run All** for notebooks.

1. Run per-asset Stage 1 notebooks or the corrected grid-search script.
2. Use IS only for grid search.
3. Use VAL only for selecting EMA parameters, universe candidates, sizing, and overlay settings.
4. Save selected parameters to `results/asset_params.json`.
5. Run `src/portfolio.py` for final portfolio construction.
6. Evaluate TEST only after the configuration is frozen.

## Corrected Script Notes
### `src/portfolio.py`
- Default universe excludes SOXL.
- Transaction costs are applied once after final overlay-adjusted weights are known.
- Reported returns are net of turnover costs.
- Gross returns, turnover, and costs are exposed for auditability.

### `scripts/optimize_universe.py`
- Grid search uses IS only.
- Validation uses only 2022-01-01 to 2023-12-31.
- 2024+ data is not used for asset or parameter selection.
- Project paths are project-relative, not hardcoded to a local desktop path.

### `utils/spillover.py`
- Uses the same 4-channel TLT/USO/UUP/FXY logic as the portfolio engine.
- Applies one-bar shift to avoid same-day lookahead.
- Does not re-normalize reduced exposure back to 100%.

### `results/asset_params.json`
- Contains IS/VAL decision inputs.
- TEST fields, if retained, are audit-only and not for selection.
- Corrected default production universe excludes SOXL.

## Known Limitations
1. The validation window is heavily reused across EMA, universe, sizing, and overlay decisions.
2. Several assets have very low trade counts, so Sharpe estimates may be unstable or meaningless.
3. Universe selection may still contain historical/selection bias unless the universe rules are frozen before testing.
4. Transaction-cost assumptions remain simplified and should be stress-tested.
5. Slippage, bid/ask spread, latency, and open/close execution conventions should be explicitly modeled before production use.
6. SOXL carries leveraged ETF tail risk and should remain a separate discretionary scenario.

## Minimum Standard Before Claiming Production Readiness
Before calling this production-worthy, complete at least the following:

- Freeze universe rules before viewing future TEST results.
- Run walk-forward or rolling-window validation.
- Add slippage/spread assumptions.
- Add minimum trade-count thresholds.
- Report confidence intervals or bootstrap/permutation tests.
- Re-run the full system from a clean clone using project-relative paths only.
- Maintain a sealed final holdout or use paper trading going forward.

## Environment Setup
If using FRED-based notebooks, set the FRED API key before running those experiments:

```bash
export FRED_API_KEY="your_key_here"
```

