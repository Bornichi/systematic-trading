# Systematic Trading: Triple-EMA Momentum Research

A Python research project that builds a triple-EMA trend-following system and then tests it honestly.

**Bottom line:** the original backtests showed a Sharpe ratio above 2. Rebuilt as a walk-forward test with realistic trading costs, the best version earned a Sharpe of **0.65** with a **−13%** max drawdown, against **0.83** and **−27%** for the S&P 500 (VFV, in CAD, 2015–2026). It did not beat the index after costs, so it was paused before any capital was committed.

The interesting part of this repo is how the earlier results were found to be overstated, and what that took to show.

## What the system does

- **Signal:** three exponential moving averages (fast, medium, slow) per asset. The system goes long when they cross upward and steps aside when they cross down.
- **Parameter search:** tests tens of thousands of EMA combinations per asset and scores each by the average Sharpe of its neighbours in the grid, so broad stable areas win over one-off lucky peaks.
- **Portfolio:** ranks the assets and keeps the top 10 that are not too correlated with each other, then holds each with an equal weight. Uninvested cash earns T-bill returns.
- **Risk overlay (tested):** scales exposure down when bonds, oil, the US dollar or the yen show stress.
- **Execution:** `scripts/ibkr_trader.py` turns target weights into orders for Interactive Brokers (IB Gateway, `ib_insync`).

## How it was validated

| Step | What changed | Why |
| --- | --- | --- |
| Original research (`notebooks/`) | In-sample 2015–21, validation 2022–23, test 2024+ | Standard three-way split |
| Diagnostics | Found parameters picked on the validation period, the test period opened before a production decision, and Sharpe annualised with 365 days instead of 252 | These inflated the reported results |
| Walk-forward (`research/walkforward/`) | Settings chosen only on the previous 10 years, then traded for the following year, rolling 2015–2026 | Every traded year is genuinely unseen |
| Costs | IBKR Fixed commissions ($1 minimum) plus 0.20% spread and slippage | Small accounts pay heavily for frequent trading |
| Luck check | Stationary block bootstrap of daily returns against VFV | Separates skill from chance |

Rules for each test were fixed before it ran. All four tests are kept, including the ones that failed.

## Results (2015–2026, CAD, $10k account, after costs)

| Version | CAGR | Sharpe | Max drawdown |
| --- | --- | --- | --- |
| Test 3: notebook search space, exit only when fast < slow (best) | 6.7% | 0.65 | −13.4% |
| Test 4: test 3 plus the overlay as an on/off switch | 4.6% | 0.55 | −11.1% |
| Test 2: ordered EMAs, any downward cross exits | 3.6% | 0.41 | −12.6% |
| VFV (S&P 500, CAD) | 13.2% | 0.83 | −27.4% |

Test 1, an earlier 25-ETF version with the Donchian pyramid and daily rebalancing (2013–2026), made 2.1% with a Sharpe of 0.27. Turnover and $1 commission minimums consumed its edge.

**What the tests showed:**
- The timing signal mostly cuts drawdowns rather than adding return. Optimised signals on all 25 ETFs matched simply holding them on Sharpe, with half the drawdown.
- The best EMA settings for an asset roughly halve in quality the year after they are chosen.
- Ranking assets by their optimised history picked the wrong ones: the top 10 did worse the next year than the 15 rejected.

## Engineering notes

- **Fast optimiser:** `research/walkforward/signals.py` and `run_wf3.py` use numba to compile the EMA and crossover loops. A 69,000-combination search takes about 7 seconds per asset. `verify_vs_notebook.py` reproduces the notebook's 11,352-combination SPY grid exactly (correlation 1.0000, same top 20) in 2 seconds, against about 52 minutes with the original vectorbt approach.
- **Tests:** `pytest` (26 tests) checks the position cap, no leverage, no shorts, no look-ahead (scrambling future prices must not change past decisions), and that the fast signals match the engine bit for bit.

## Layout

```
src/                  engine (portfolio_corrected.py) and universe
utils/                spillover overlay, regime, GARCH, HMM and other research utilities
scripts/              daily runner, IBKR trader, price download, original optimiser
notebooks/            original research, stages 1-13
research/walkforward/ walk-forward tests 1-4 and their results
tests/                pytest suite
legacy/               retired v2.1 engine, kept for the record
docs/                 the original (pre-walk-forward) README, kept for the record
```

## Running it

```bash
pip install -r requirements.txt          # TA-Lib needs `brew install ta-lib` first
python3 scripts/download_prices.py       # daily prices for the candidate universe -> data/prices/
python3 research/walkforward/run_wf3.py  # best walk-forward test (~3 minutes)
python3 -m pytest -q
```

This is research, not investment advice.
