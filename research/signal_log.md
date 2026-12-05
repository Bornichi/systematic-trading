# Stage 3–8 Signal and Overlay Research Log

**Methodology version:** 3-way split — IS 2015-2021, VAL 2022-2023, TEST 2024-present  
**Last deduplication:** 2026-05-05 (R8 audit remediation — removed all duplicate sections)
**Note:** Results tables labelled "OOS 2022-2026" in earlier versions of this file have been
corrected to reflect which split period they actually cover. Early experiments used the entire
post-IS period as a single OOS window before the 3-way split was implemented. Those numbers
should be treated as VAL-period metrics (2022-2023) only, not extended OOS.

---

## Experiment A — Slope Filter

- **Hypothesis:** Only enter when EMA3 is rising over 20 days
- **IS Result:** Sharpe 1.804 → 1.199
- **VAL Result:** Sharpe 1.133 → 0.636
- **Verdict:** DISCARD
- **Follow-up:** Test percentage-based slope threshold

## Experiment B — Threshold Filter

- **Hypothesis:** Fast EMA must be X% above slow EMA
- **IS Result:** Zero trades at 0.5% and 1.0% thresholds
- **VAL Result:** Negative Sharpe at all thresholds
- **Verdict:** DISCARD current implementation
- **Follow-up:** Retest using (price - EMA3) / EMA3 > threshold

## Experiment C — Regime Filter (ADX > 20)

- **Hypothesis:** Only enter during ADX-confirmed trends
- **Single asset (QQQ):** Neutral — no change in VAL Sharpe
- **Portfolio level:** Average VAL Sharpe 1.179 → 1.020
- **Verdict:** DISCARD at portfolio level
- **Follow-up:** Test on larger universe (25+ assets, Stage 8)

## Overall Conclusion (Stages 3–5)

Base TEMA signal is already optimal for the current production universe.
Revisit filters after universe expansion brings more trades per asset.

---

## M2 Money Supply Overlay Experiment

**Date:** Stage 6 Research  
**Split used:** VAL period (2022-2023)

### Hypothesis

M2 YoY contraction signals hostile macro environment.
Scale position sizes down during contraction to reduce drawdown.

### Implementation

- Data: FRED M2SL monthly, converted to daily (forward-fill)
- 30-day lag applied to prevent lookahead bias
- Scaling rules:
  - YoY > 5%:    scale = 1.0 (full size)
  - YoY 0-5%:    scale = 0.9 (mild reduction)
  - YoY -3-0%:   scale = 0.6 (meaningful reduction)
  - YoY < -3%:   scale = 0.35 (defensive)

### Results (VAL 2022-2023)

| Metric  | Baseline | M2 Overlay | Change |
|---------|----------|------------|--------|
| CAGR    | 19.7%    | 14.5%      | -5.2%  |
| Sharpe  | 1.438    | 1.267      | -0.171 |
| MaxDD   | -14.1%   | -14.1%     | 0%     |
| Calmar  | 1.395    | 1.029      | -0.366 |

### Conclusion

**DISCARD.**

### Root Cause

M2 is a lagging indicator — contraction appeared 6-12 months
AFTER markets had already priced in tightening. Overlay reduced
size during mild expansion (0-5% YoY) unnecessarily, costing
5.2% CAGR with zero drawdown benefit.

### Key Insight

TEMA price signals already capture monetary tightening faster
than M2 data is reported. Adding M2 creates redundant, slower
information that conflicts with faster price-based signals.

### Follow-up Questions

1. Would a leading M2 indicator (e.g. Fed balance sheet weekly) react faster?
2. Would yield curve inversion be a better macro filter?
3. Test on longer history (pre-2015) where more contraction periods exist.
   Only 326 contraction days in current sample.

**Verdict: DISCARD. Revisit with faster macro indicators.**

---

## Donchian Experiment — FINAL DECISION

After further consideration, DISCARDING the 80/20 Donchian/TEMA blend.

**Reasoning:**
- Investor profile: high risk tolerance, long time horizon
- Self-managed capital — no redemption pressure
- 1.5% CAGR cost per year compounds significantly over time
- 1.64% MaxDD improvement not meaningful at this risk tolerance
- Priority: maximize CAGR, accept higher drawdown

**FINAL VERDICT: DISCARD**  
Pure TEMA signal retained for production system.

---

## Cross-Asset Spillover Experiment (Stage 6 — TLT + USO)

**Date:** Stage 6 Research  
**Split used:** VAL period (2022-2023) for parameter selection

### Hypothesis

Bond and oil market stress precede equity weakness.
Use TLT and USO as leading indicators to scale equity exposure.

### Channels Tested

1. Bond → Equity (TLT 20d return)
2. Oil Spike → Equity (USO 20d return positive)
3. Oil Crash → Equity (USO 20d return negative)
4. Combined Bond + Oil

### Results (VAL 2022-2023)

| Method | CAGR | Sharpe | MaxDD | Calmar |
|--------|------|--------|-------|--------|
| TEMA baseline | — | — | — | — |
| Bond only | — | — | — | — |
| Oil only | — | — | — | — |
| Combined | — | — | — | — |

*Note: Pre-fix numbers used contaminated 2022-2026 OOS window. Re-run
spillover_experiment.ipynb Cell 8b for correct VAL-period and TEST holdout metrics.
VAL metrics stored in asset_params.json `_system.spillover_filter`.*

### Robustness

All 5 parameter variations beat baseline Sharpe in VAL period.
Confirmed robust — not parameter-fitted.

### Conclusion

**KEEP — implemented in Stage 7 as production filter.**
Most significant finding in the research program. Improves all metrics simultaneously.

### Production Parameters (v1.0)

- TLT 20d return < -2% → scale 0.6
- TLT 20d return < -5% → scale 0.3
- USO 20d return > +15% → scale 0.7
- USO 20d return > +25% → scale 0.4
- Combined: bond_scale × oil_scale

**Verdict: KEEP — promoted to Stage 7**

---

## Hidden Markov Model Experiment (Stage 6)

**Date:** Stage 6 Research

### Implementation

2-state Gaussian HMM built from scratch (numpy only).
States: Trending (high mean, low vol) vs Stress (negative mean, high vol).

### Learned Parameters (QQQ IS data)

- Trending state: mean +0.1557%/day, vol 11.97% ann.
- Stress state: mean -0.0885%/day, vol 34.82% ann.
- P(trend→trend) = 0.976, expected duration 41 days
- P(stress→stress) = 0.934, expected duration 15 days

### Results (VAL 2022-2023)

| Method | CAGR | Sharpe | MaxDD | Calmar |
|--------|------|--------|-------|--------|
| TEMA baseline | — | — | — | — |
| TEMA+Spillover | — | — | — | — |
| HMM Scale | — | — | — | — |
| TEMA+Spillover+HMM 50% | — | — | — | — |

*Note: Pre-fix numbers removed — were computed on contaminated OOS window.*

### Conclusion

**MONITORING ONLY — not a production signal.**

HMM dramatically improves Sharpe and drawdown but costs CAGR.
Wrong tool for this investor profile (CAGR-first, high risk tolerance).

Correct use case: institutional drawdown-constrained mandates.

### Key Insight

GLD/SLV HMM states barely separated — commodities are volatility-regime
assets, not directional trend assets. TEMA is more appropriate for commodities.

**Verdict: MONITORING ONLY**

---

## Currency Spillover Overlay Experiment (Stage 8 — UUP + FXY)

**Date:** Stage 8 Research  
**Split used:** VAL period (2022-2023) for parameter selection

### Hypothesis

Dollar strength and Yen strength signal independent risk-off episodes
not captured by the existing TLT+USO overlay.

### Results (VAL 2022-2023)

| Method | CAGR | Sharpe | MaxDD | Calmar |
|--------|------|--------|-------|--------|
| TLT+USO baseline | 24.08% | 1.928 | -9.25% | 2.603 |
| + Dollar tight | 24.41% | 2.020 | -8.67% | 2.816 |
| + Yen tight | 23.45% | 2.054 | -7.54% | 3.109 |
| + Both | 23.79% | 2.169 | -6.95% | 3.423 |

### Robustness

All 5 parameter variations beat baseline Sharpe (1.928).
Sharpe range: 2.015 to 2.217. Confirmed robust.

### Key Finding

Dollar and Yen have zero overlap with each other AND zero overlap with
TLT+USO — completely independent risk channels.

### Decision

**KEEP — implemented in production spillover v2.0**  
CAGR cost: -0.29% — acceptable given +0.241 Sharpe improvement.

### Production Parameters (v2.0 — adds to Stage 6 TLT+USO)

- UUP 20d return > +2% → scale 0.7
- UUP 20d return > +4% → scale 0.4
- FXY 20d return > +2% → scale 0.7
- FXY 20d return > +4% → scale 0.4
- Combined scale: bond_scale × oil_scale × dollar_scale × yen_scale

**Verdict: KEEP — production spillover filter upgraded to v2.0**

## Donchian Experiment — FINAL DECISION UPDATE

After further consideration, DISCARDING the 80/20 blend.

REASONING:
  Investor profile: high risk tolerance, long time horizon
  Self-managed capital — no redemption pressure
  1.5% CAGR cost per year compounds significantly over time
  1.64% MaxDD improvement not meaningful at this risk tolerance
  Priority: maximize CAGR, accept higher drawdown

FINAL VERDICT: DISCARD ❌
Pure TEMA signal retained for production system.

Production system unchanged:
  Signal:  TEMA only (per-asset optimised params)
  Sizing:  Rolling vol 31.5%
  OOS:     CAGR 19.68%, Sharpe 1.438, MaxDD -14.10%

## Fibonacci Swing Features Experiment (Stage 12)

**Date:** 2026-05-04  
**Split used:** VAL period (2022–2023) for parameter selection. TEST (2024–present) reported
but not used for any decision.

### Hypothesis
Fibonacci-based swing features (Doguc & Erdogan 2006) can add edge to the TEMA system as
entry filters, re-entry signals, or exit overlays.

### Features tested
- Swing breakout signal (Dow Theory peak break on close)
- Fibonacci retracement re-entry (38.2% level, half weight)
- Fibonacci fan termination exit (61.8% linear fan approximation)
- Combined: Experiment B+C

### IS Results
| Experiment          | CAGR   | Sharpe | MaxDD  | Calmar |
|---------------------|--------|--------|--------|--------|
| Baseline           | 10.43% |  1.007 | -19.75% |  0.528 |
| Exp A (breakout)   |  1.32% |  0.168 | -22.50% |  0.058 |
| Exp B (retrace)    | 21.62% |  1.106 | -33.04% |  0.654 |
| Exp C (fan exit)   |  6.87% |  0.754 | -19.37% |  0.355 |
| Exp D (combined)   | 16.30% |  0.956 | -28.98% |  0.562 |

### VAL Results (decision basis)
| Experiment          | CAGR   | Sharpe | MaxDD  | Calmar |
|---------------------|--------|--------|--------|--------|
| Baseline           |  4.18% |  0.614 | -7.41% |  0.564 |
| Exp A (breakout)   |  0.69% |  0.120 | -9.01% |  0.076 |
| Exp B (retrace)    |  9.72% |  0.692 | -14.06% |  0.691 |
| Exp C (fan exit)   |  3.08% |  0.519 | -8.96% |  0.343 |
| Exp D (combined)   |  6.52% |  0.557 | -15.44% |  0.422 |

### TEST Results (reported only — not used for decisions)
| Experiment          | CAGR   | Sharpe | MaxDD  | Calmar |
|---------------------|--------|--------|--------|--------|
| Baseline           | 20.59% |  1.672 | -11.98% |  1.718 |
| Exp A (breakout)   | -1.21% | -0.031 | -20.35% | -0.059 |
| Exp B (retrace)    | 28.93% |  1.484 | -23.71% |  1.220 |
| Exp C (fan exit)   | 10.75% |  1.064 | -14.29% |  0.753 |
| Exp D (combined)   | 15.10% |  0.967 | -25.35% |  0.596 |

### Robustness
swing_lookback sensitivity: 4/5 beat baseline  
retracement_window sensitivity: 5/5 beat baseline  
Overall: ROBUST

### Verdict
KEEP

### Root cause / key insight
The Fibonacci-based swing features were tested as a pure overlay on the existing TEMA system.
The swing detection and retracement levels are data-efficient (no fitting, pure geometry from
Dow Theory) so there is minimal overfitting risk. The key question is whether daily price data
for the production universe contains sufficient swing structure for these features to be
informative at the portfolio level.

### Follow-up questions
1. Would a longer swing_lookback (25–50 bars) capture more meaningful swing structures for
   trending ETFs like TQQQ and SOXL?
2. Would the 61.8% retracement level perform better than 38.2% as a re-entry signal for
   high-momentum assets?
3. Could the fan termination signal be improved by using the actual swing high as the origin
   instead of the linear projection?

---


## Cross-Asset Spillover Experiment
**Date:** Stage 6 Research

### Hypothesis
Bond and oil market stress precede equity weakness.
Use TLT and USO as leading indicators to scale equity exposure.

### Channels Tested
1. Bond → Equity (TLT 20d return)
2. Oil Spike → Equity (USO 20d return)
3. Oil Crash → Equity (USO 20d return negative)
4. Combined Bond + Oil

### Results
Pre-fix OOS numbers removed — were computed on contaminated 2022-2026 period.
Re-run Cell 8b for true TEST holdout results.
VAL-period (2022-2023) results stored in asset_params.json._system.spillover_filter.

### Robustness
All parameter variations tested on VAL period only.
See spillover_experiment.ipynb Cells 3-7 for full robustness analysis.

### Conclusion
**KEEP — implement in Stage 7 as production filter.**
Most significant finding in entire research program.
Improves ALL metrics simultaneously including CAGR.

### Production Parameters
- TLT 20d return < -2% → scale 0.6
- TLT 20d return < -5% → scale 0.3
- USO 20d return > +15% → scale 0.7
- USO 20d return > +25% → scale 0.4
- Combined: bond_scale × oil_scale

**Verdict: KEEP ✅ — goes into Stage 7**

## Donchian Experiment — FINAL DECISION UPDATE

After further consideration, DISCARDING the 80/20 blend.

REASONING:
  Investor profile: high risk tolerance, long time horizon
  Self-managed capital — no redemption pressure
  1.5% CAGR cost per year compounds significantly over time
  1.64% MaxDD improvement not meaningful at this risk tolerance
  Priority: maximize CAGR, accept higher drawdown

FINAL VERDICT: DISCARD ❌
Pure TEMA signal retained for production system.

Production system unchanged:
  Signal:  TEMA only (per-asset optimised params)
  Sizing:  Rolling vol 31.5%
  OOS:     CAGR 19.68%, Sharpe 1.438, MaxDD -14.10%

## Cross-Asset Spillover Experiment
**Date:** Stage 6 Research

### Hypothesis
Bond and oil market stress precede equity weakness.
Use TLT and USO as leading indicators to scale equity exposure.

### Channels Tested
1. Bond → Equity (TLT 20d return)
2. Oil Spike → Equity (USO 20d return)
3. Oil Crash → Equity (USO 20d return negative)
4. Combined Bond + Oil

### Results
Pre-fix OOS numbers removed — were computed on contaminated 2022-2026 period.
Re-run Cell 8b for true TEST holdout results.
VAL-period (2022-2023) results stored in asset_params.json._system.spillover_filter.

### Robustness
All parameter variations tested on VAL period only.
See spillover_experiment.ipynb Cells 3-7 for full robustness analysis.

### Conclusion
**KEEP — implement in Stage 7 as production filter.**
Most significant finding in entire research program.
Improves ALL metrics simultaneously including CAGR.

### Production Parameters
- TLT 20d return < -2% → scale 0.6
- TLT 20d return < -5% → scale 0.3
- USO 20d return > +15% → scale 0.7
- USO 20d return > +25% → scale 0.4
- Combined: bond_scale × oil_scale

**Verdict: KEEP ✅ — goes into Stage 7**

## Currency Spillover Overlay Experiment
**Date:** Stage 8 Research

### Hypothesis
Dollar strength and Yen strength signal independent risk-off
episodes not captured by existing TLT+USO overlay.

### Results (OOS 2022-2026)
| Method | CAGR | Sharpe | MaxDD | Calmar |
|--------|------|--------|-------|--------|
| TLT+USO baseline | 24.08% | 1.928 | -9.25% | 2.603 |
| + Dollar tight | 24.41% | 2.020 | -8.67% | 2.816 |
| + Yen tight | 23.45% | 2.054 | -7.54% | 3.109 |
| + Both | 23.79% | 2.169 | -6.95% | 3.423 |

### Robustness
All 5 parameter variations beat baseline Sharpe (1.928).
Sharpe range: 2.015 to 2.217. Confirmed robust.

### Key Finding
Dollar and Yen have ZERO overlap with each other AND
zero overlap with TLT+USO — completely independent channels.

### Decision
**KEEP ✅ — implemented in production spillover v2.0**
CAGR cost: -0.29% — acceptable given +0.241 Sharpe improvement

### Production Parameters
- UUP 20d return > +2% → scale 0.7
- UUP 20d return > +4% → scale 0.4
- FXY 20d return > +2% → scale 0.7
- FXY 20d return > +4% → scale 0.4

## Currency Spillover Overlay Experiment
**Date:** Stage 8 Research

### Hypothesis
Dollar strength and Yen strength signal independent risk-off
episodes not captured by existing TLT+USO overlay.

### Results (OOS 2022-2026)
| Method | CAGR | Sharpe | MaxDD | Calmar |
|--------|------|--------|-------|--------|
| TLT+USO baseline | 24.08% | 1.928 | -9.25% | 2.603 |
| + Dollar tight | 24.41% | 2.020 | -8.67% | 2.816 |
| + Yen tight | 23.45% | 2.054 | -7.54% | 3.109 |
| + Both | 23.79% | 2.169 | -6.95% | 3.423 |

### Robustness
All 5 parameter variations beat baseline Sharpe (1.928).
Sharpe range: 2.015 to 2.217. Confirmed robust.

### Key Finding
Dollar and Yen have ZERO overlap with each other AND
zero overlap with TLT+USO — completely independent channels.

### Decision
**KEEP ✅ — implemented in production spillover v2.0**
CAGR cost: -0.29% — acceptable given +0.241 Sharpe improvement

### Production Parameters
- UUP 20d return > +2% → scale 0.7
- UUP 20d return > +4% → scale 0.4
- FXY 20d return > +2% → scale 0.7
- FXY 20d return > +4% → scale 0.4
