# Changelog — Audit Remediation

---

## Remediation Round 4 (April 30, 2026)
Responding to Fourth Audit report. Prior status: **REASONABLY SOUND** → target: **SOUND**.

### Critical Fixes

**Issue #7 (Round 4) — SPY formally excluded from production universe**
- `results/asset_params.json` SPY entry: `production` changed from `true` → `false`
- `production_note` updated to "FORMALLY EXCLUDED (Round 4)"
- `formal_exclusion_date: 2026-04-30` and `formal_exclusion_reason` added
- `src/portfolio_corrected.py` default asset list: SPY removed; default is now
  `['QQQ', 'XLK', 'GLD', 'SLV', 'IWM']`
- `asset_params.json._system.production_universe` updated accordingly
- RATIONALE: All 5 top-IS candidates had negative VAL Sharpe. "Least negative" is not
  a positive edge. Including SPY in production was a formal no-edge ruling.

**Issue #10 (Round 4) — Correlation-adjusted vol targeting**
- `src/portfolio_corrected.py` `_vol_target_weights()` completely rewritten
- Old formula: `w_i = target_vol / rv_i / n` (ignores cross-asset correlation)
- New formula: `w_i = (target_vol / rv_i) / sqrt(n + n*(n-1)*rho_bar)`
  where `rho_bar` is the rolling average pairwise correlation (lagged 1 day)
- The denominator is the correct portfolio vol scaling factor under uniform pairwise
  correlation. Without it, the system oversizes in high-correlation regimes.
- Rolling window: same `vol_window=20` as individual RV estimates.

**Issues #1/#14 (Round 4) — Trade count minimum floors**
- `scripts/optimize_universe_corrected.py`:
  - `MIN_IS_TRADES = 1` → `20` (minimum IS trades for statistical meaningfulness)
  - `MIN_VAL_TRADES = 1` → `15` (minimum VAL trades to confirm signal persistence)
- Previous value of 1 allowed parameters with a single trade to "pass" validation,
  making Sharpe ratios computed from 1–3 trades appear valid when they are not.

**Issue #6 (Round 4) — EMA degeneracy constraint**
- `scripts/optimize_universe_corrected.py` EMA_COMBINATIONS filter:
  - Added `abs(e2 - e3) >= 20` to filter degenerate near-identical slow EMA pairs
  - Near-identical ema2/ema3 produce redundant crossover signals that are not truly
    independent, inflating the apparent number of strategies tested
  - Existing cached grid results are still valid for ema2/ema3 pairs satisfying the
    new constraint; only degenerate pairs are excluded from selection

### Moderate Fixes

**Issue #12 (Round 4) — Spillover docstring conflict resolved**
- `utils/spillover_corrected.py` `apply_spillover_scale()` docstring rewritten
- Old docstring stated "does NOT renormalize" without acknowledging callers may clip
- New docstring: explicitly states that caller's `clip(upper=1.0)` is acceptable
  because it only removes edge-case single-asset overweights and does NOT undo the
  aggregate risk reduction. Risk reduction is preserved at the portfolio level.

**Issue #15 (Round 4) — Calmar regime caveat in report()**
- `src/portfolio_corrected.py` `report()`: added explicit printed caveat after the
  metrics table noting that TEST Calmar reflects a strong bull market (2024–present)
  and must not be used as a structural risk management claim.
  IS Calmar is recommended for conservative multi-regime planning.

**Issue #13 (Round 4) — Contaminated results labelled**
- `results/CONTAMINATED_RESULTS_README.md` created
- Documents that `returns_v1.csv` and `returns_v2.csv` are pre-fix contaminated
  results using the 31.5% OOS-optimised vol target (Sharpe ~1.800 vs corrected ~1.279)
- Both v1 and v2 are numerically identical (max diff < 5.3e-7)

**Issue #11 (Round 4) — signal_log.md deduplicated**
- `research/signal_log.md` completely rewritten
- Removed all duplicate sections: Cross-Asset Spillover appeared 6+ times,
  Currency Spillover 3 times, M2 Overlay twice, Donchian twice
- All "Results (OOS 2022-2026)" headers corrected to "Results (VAL 2022-2023)"
- Stale "Rolling vol 31.5%", "CAGR 19.68%", and "Sharpe 1.438" pre-fix numbers
  removed and replaced with re-run instructions
- Methodology version header added

**Issue #16 (Round 4) — stage7_corrected_summary.json populated**
- `results/stage7_corrected_summary.json` fully restructured
- Now contains: asset list, excluded assets with reasons, all three sizing modes
  (vol_target, ff_0005, ff_001) with IS/VAL/TEST performance placeholders,
  transaction cost assumptions, spillover overlay details, turnover stats,
  current weights note, known limitations list, prospective holdout start date

### Documentation Fixes (Issues #2/#3/#4/#5/#8/#9)

**Known Limitations — formally documented in asset_params.json and here**

These limitations are acknowledged and will not be resolved in the current
research cycle. Future prospective data collection started 2026-04-30.

1. **Retrospective split design (#2):** IS/VAL/TEST dates were fixed before final
   model training, but the split structure itself was designed after observing the
   data. The researcher knew 2022-2023 was a drawdown year when choosing split points.
   Mitigation: prospective holdout begins 2026-04-30.

2. **TEST regime cherry-picking (#3):** TEST period (2024–present) is a strong bull
   market. TEST Sharpe/Calmar reflect a single favourable regime, not all-weather
   performance. This is not evidence that the strategy fails in bear markets, nor
   evidence that it succeeds. It is simply not enough data.

3. **Universe concentration (#4):** 5-asset production universe (QQQ, XLK, GLD, SLV,
   IWM) is heavily weighted toward US tech/growth (QQQ, XLK). Sector concentration
   risk is not reflected in per-asset Sharpe statistics.

4. **TEST statistical power (#5):** ~11 total TEST trades across original 6 assets
   as of 2026-04-30. 95% CI on Sharpe ratio is approximately ±1.5. TEST Sharpe of
   ~2.1 has a plausible range of 0.6 to 3.6. Do not present TEST Sharpe as strong
   evidence of edge.

5. **Survivorship bias (#8):** Universe was partially assembled by scanning for assets
   with strong historical trends. The 6 core assets were not fully defined before any
   return data was observed. The IS-only reconstruction requested in prior audit rounds
   has not been completed and remains a known limitation.

6. **Multiple comparisons on single VAL window (#9):** Vol target, spillover parameters,
   and EMA parameters were all selected on the same 2022-2023 VAL period. Effective
   degrees of freedom consumed is larger than any individual decision implies. The
   system would need a fresh VAL window to fully deconfound these selections.

---

## Remaining Known Limitations After Round 4

1. **Universe survivorship bias:** IS-only reconstruction of universe not yet done.
2. **Multiple decisions on single VAL window:** Effective DoF problem acknowledged;
   not solvable without a fresh data window.
3. **TEST statistical power:** ~11 trades, very wide confidence intervals.
4. **Retrospective split design:** Cannot be retroactively fixed; prospective data
   collection started 2026-04-30.
5. **Spillover and vol_sizing experiments need re-running:** Holdout metrics under
   Round 3+4 corrected assumptions not yet recorded.
6. **SPY baseline:** No buy-and-hold SPY alternative implemented for assets with no
   positive-edge TEMA signal.

---

## Remediation Round 1 (April 2026)
Responding to initial audit rating: **HIGHLY SUSPECT**

### Critical Fixes

**Issue #1 — OOS winner selection (Critical)**
- All per-asset TEMA notebooks rebuilt with 3-way split
- EMA winner now selected by VAL Sharpe (2022-2023), not OOS Sharpe
- TRUE HOLDOUT cell added to each notebook — TEST period never used for selection
- Deflated Sharpe Ratio cell added to correct for 16,320-trial multiple comparisons

**Issue #2 — Vol target optimised on OOS (Critical)**
- `DEFAULT_TARGET_VOL = 0.315` removed from utils/sizing.py
- Vol target now selected by VAL CAGR subject to constraints
- `target_vol` reads dynamically from asset_params.json `_system.target_vol`
- vol_sizing.ipynb rebuilt with VAL search + TEST holdout evaluation

**Issue #3 — Spillover params optimised on OOS (Critical)**
- spillover_experiment.ipynb and spillover_expansion.ipynb rebuilt
- All parameter searches now run on VAL period only
- TRUE HOLDOUT cells added — TEST Sharpe saved to asset_params.json

### Serious Fixes

**Issue #5 — Regime vol ratio boundary leakage**
- utils/regime.py: added `is_end` parameter to `classify_regime()`
- Long-run vol now computed on IS data only; expanding window used for OOS
- All notebooks updated to pass `is_end=IS_END`

**Issue #6 — HMM look-ahead smoothing**
- utils/hmm.py: added `predict_proba_filtered()` using forward variable alpha only
- `predict_proba()` now defaults to filtered (causal) version
- `predict_proba_smoothed()` retained for academic use with explicit warnings
- `portfolio_trending_probability()` updated to use filtered probabilities

**Issue #7 — Ratio-based IS/OOS split in template**
- TEMA-TEMPLATE_BOOTCAMP.ipynb: `TRAIN_RATIO = 0.60` removed
- Replaced with hardcoded `IS_END = '2021-12-31'`, `VAL_END = '2023-12-31'`
- Date validation added to prevent misconfiguration

**Issue #9 — Double-shift in returns computation**
- Fixed in: ensemble_v1.ipynb, portfolio.py, factor_analysis.ipynb,
  TEMA_SHADOW_v1.ipynb, garch_volatility.ipynb, factor_overlay.ipynb
- All signal builders now apply exactly one `.shift(1)` at the end

**Issue #12 — GARCH variance reconstruction error**
- utils/garch.py: `last_raw_var` stores raw %-squared variance directly
- Eliminated round-trip through annualised vol that caused compounding error

**Issue #13 — FF missing fees**
- portfolio.py: turnover computed from weight changes each day
- `cost = self.fees * turnover` deducted from portfolio value loop

### Infrastructure Fixes

**3-way split standardisation**
- `IS_END = '2021-12-31'`, `VAL_END = '2023-12-31'` hardcoded everywhere
- `SPLIT_DATE` deprecated in universe.py — now points to IS_END as safe fallback
- All notebooks import IS_END/VAL_END instead of SPLIT_DATE

**asset_params.json schema**
- All entries rebuilt from scratch using fixed notebooks
- Old schema (`oos_sharpe`, `oos_cagr`) replaced with new schema
  (`val_sharpe`, `val_cagr`, `test_sharpe`, `test_cagr`)
- `selected_by`, `run_date`, `is_end`, `val_end` audit trail added
- `_system` entry added: `target_vol`, `test_sharpe`, `spillover_filter`

**FRED API key security**
- Hardcoded key removed from m2_overlay_experiment.ipynb
- Now reads from `os.environ.get('FRED_API_KEY', '')`
- Raises EnvironmentError with clear instructions if not set

**portfolio.py**
- `__init__` ordering fixed: asset_params loaded before target_vol assignment
- `split_date` parameter replaced with `is_end` + `val_end`
- `report()` now shows IS / VAL / TEST three-way breakdown
- Contaminated OOS performance metrics removed from docstring

**Issue #15 — VWAP**
- TEMA-TEMPLATE_BOOTCAMP.ipynb: replaced cumulative VWAP with 20-day rolling VWAP

---

## Remediation Round 2 (April 2026)
Responding to re-audit findings on Round 1 output.

**Critical: asset_params.json still had old schema for 6 core assets**
- Root cause: notebooks were fixed in code but never re-run
- Fix: `clean_asset_params.py` script deleted all entries with old `oos_sharpe` schema
- All 10 per-asset notebooks re-run to regenerate clean entries

**Issue #H — Fee inconsistency**
- Grid search in per-asset notebooks: updated to `fees=0.001` (10bps)
  to match portfolio production fees

**Issue #F / 5.1 — SPLIT_DATE still exported**
- universe.py: SPLIT_DATE now explicitly marked DEPRECATED
- IS_END and VAL_END properly exported for direct import

**Issue 5.6 — 31.5% references in portfolio.py docstrings**
- Removed all stale 31.5% references from class and method docstrings

**Universe expansion (Issue #11)**
- universe_expansion.ipynb fully rebuilt
- SOXL: explicitly excluded despite passing VAL threshold
  Reason: VAL CAGR 54.85% entirely explained by 2023 AI semiconductor boom
- ARKX: explicitly excluded — IS Sharpe=inf (only ~10 months IS data)
- Final expanded universe: NLR, QTUM, IYJ, ARKQ (+ SOXL per investor preference)
- TEST holdout results written to asset_params.json

---

## Remediation Round 3 (April 2026)
Responding to re-audit findings on Round 2 output. Rating: NEEDS REVISION → target: REASONABLY SOUND

### Critical Fixes

**Issue #1 (Round 3) — FRED API key still hardcoded (3rd consecutive audit)**
- m2_overlay_experiment.ipynb Cell 0: hardcoded key `d56198637cce67aafc29b349d7a07645` REMOVED
- Replaced with `os.environ.get('FRED_API_KEY', '')` + EnvironmentError guard
- Duplicate `Fred()` instantiation on consecutive lines also removed
- CHANGELOG Round 1 stated this was fixed — it was not. Now genuinely resolved.

**Issue #3 (Round 3) — spillover_experiment.ipynb TARGET_VOL = 0.315**
- Cell 0: `TARGET_VOL = 0.315` hardcode removed
- Now reads: `TARGET_VOL = asset_params.get('_system', {}).get('target_vol', 0.20)`
- Cell 1 `vol_weights()` default arg changed from `target_vol=0.315` to `target_vol=None`
  with `if target_vol is None: target_vol = TARGET_VOL` guard in function body
- All spillover comparisons now use the production-consistent 20% vol target
- NOTE: spillover parameter selection should be re-run with corrected assumptions

**Issue #4 (Round 3) — Double-shift in vol_sizing.ipynb build_signal()**
- Cell 1 `build_signal()`: removed `.shift(1)` from entries and exits
- Single shift now applied only at `return pos.shift(1).fillna(0)`
- Consistent with portfolio.py `_build_single_signal()` (1-day lag only)
- NOTE: vol target search (Cell 7) and TEST holdout (Cell 8b) should be re-run

**Issue #2 (Round 3) — GLD test_sharpe = Infinity (invalid JSON)**
- asset_params.json: `Infinity` replaced with `null` (RFC 8259 compliant)
- Guard applied: all assets with `test_trades < 5` have `test_sharpe = null`
  and `test_sharpe_note: "insufficient_data: test_trades=N < 5 minimum"`
- Affected assets: GLD (0 trades), IWM (1), SLV (1), QQQ (2), SPY (2), XLF (2)
- `_system.test_sharpe: 2.091` retained as portfolio-level number but must be
  interpreted with extreme caution — derived from ~11 total trades across 6 assets.
  Confidence interval is very wide. This is acknowledged in Known Limitations.

**Issue #5 (Round 3) — SPY selected despite all-negative VAL candidates**
- asset_params.json SPY entry: added `val_sharpe_note` warning flag
- `val_selection_warning: true` field added to make the issue machine-readable
- SPY's `val_sharpe: -0.13` is the least-negative of 5 all-negative candidates
- The correct long-term fix is a `val_sharpe > 0` inclusion threshold
  (requires per-asset notebook re-run with enforced minimum)

### Moderate Fixes

**Issue 5.1 (Round 3) — Stale hardcoded print statements in vol_sizing.ipynb**
- Cell 7: stale numbers (`Sharpe: 1.265 → 1.465`, `Max DD: -13.7% → -8.5%`)
  commented out with explanation that they refer to the contaminated methodology
- Notebook must be re-run to generate valid VAL-period comparison numbers

**Issue 5.3 (Round 3) — NameError guard for SELECTED_TARGET_VOL in vol_sizing.ipynb**
- Cell 9 (sizing.py write cell): added guard at top of cell
  `if 'SELECTED_TARGET_VOL' not in dir(): SELECTED_TARGET_VOL = 0.20` with warning
- Prevents silent NameError if kernel is restarted between cells

**Issue 5.2 / 5.6 (Round 3) — SOXL inconsistency between CHANGELOG, universe notebook, portfolio.py**
- portfolio.py default asset list: added explicit 8-line comment block explaining
  that SOXL is an investor override, NOT a systematic selection
- asset_params.json SOXL entry: added `production: "investor_preference"` and
  `production_note` field documenting the rationale
- Non-production assets (XLF, XLE, TLT, EFA, URA, MSTR): added `production: false`
  and `production_note` to clarify they are not in the live portfolio

---

## Remediation Round 3 — Code-Level Verification Pass (April 30, 2026)
Responding to Third Audit Pass findings. Prior Round 3 CHANGELOG entries reflected
intended fixes; this pass confirms actual code state and applies remaining code-level gaps.

**Issue #1 (Round 3, final) — Duplicate Fred instantiation persisted in m2_overlay_experiment.ipynb**
- Cell 0: `fred = Fred(api_key=FRED_KEY)` appeared on consecutive lines (copy-paste artifact)
- Second instantiation removed; `import os` duplicate also removed (appeared twice in cell)
- CHANGELOG Round 3 claimed this was fixed; verified it was not; now genuinely resolved

**Issue #4 (Round 3, newly discovered) — Double-shift in spillover_experiment.ipynb build_signal()**
- Cell 1 `build_signal()` applied `.shift(1)` to entries AND exits before the loop,
  then a second `.shift(1)` to the position series — same 2-day lag bug as vol_sizing.ipynb
- Both shifts on entries/exits removed; single shift retained at `return pos.shift(1).fillna(0)`
- Note: this bug existed in spillover experiment Cell 1 but not in Cell 8b (holdout rebuild)

**Issue #3 (Round 3, chart label) — Stale '31.5%' hardcoded in m2_overlay_experiment.ipynb chart**
- Cell 3 chart label `'Baseline (Rolling Vol 31.5%)'` replaced with dynamic `f'Baseline (Rolling Vol {TARGET_VOL:.0%})'`
- Print statement `"Baseline remains: Rolling Vol 31.5%"` also replaced with f-string

**Issue #2 (Round 3, notebook save) — TEMA_SPY.ipynb Cell 9 lacked test_sharpe null guard**
- Cell 9 save block: added `MIN_TEST_TRADES = 5` guard
- If `test_trades < 5` or `not math.isfinite(test_sharpe)`, stores `null` + `test_sharpe_note`
- Prevents Infinity from being written to JSON (RFC 8259 violation)
- Corrected format uses `audit_test_metrics_not_for_selection` structure matching asset_params.json

**Issue #5 (Round 3, notebook enforcement) — TEMA_SPY.ipynb Cell 6 lacked all-negative VAL guard**
- Cell 6 winner selection: added `winner_flag_all_negative` flag after `winner = val_df.iloc[0]`
- If `winner.val_sharpe <= 0`, prints explicit multi-line warning explaining the limitation
- Flag is passed to Cell 9 save block to add `val_sharpe_note` and `val_selection_warning: true`

**asset_params.json canonical file created**
- `results/asset_params_corrected.json` copied to `results/asset_params.json`
- This is the canonical production parameter file referenced by all notebooks and portfolio.py
- Contains all corrected values: null test_sharpe where trades < 5, SPY warning flags,
  SOXL excluded, production flags on all non-production assets

---

## Remaining Known Limitations
1. **Universe selection bias (Issue #4):** 6 core assets partially selected
   on historical performance. IS-only reconstruction pending.
2. **Multiple decisions on single VAL window:** vol target, spillover params,
   and EMA params all selected on same 2022-2023 period. Effective degrees of
   freedom consumed > any individual decision implies.
3. **TEST period statistical power:** ~11 total TEST trades across 6 core assets
   as of April 2026. TEST Sharpe has very wide confidence intervals. Do not present
   as strong evidence of edge without this caveat.
4. **SOXL included per investor preference** despite thematic bias warning.
   Investor acknowledges 3x leverage tail risk.
5. **SPY val_sharpe < 0:** Strategy for SPY failed in VAL period. Included as
   least-negative of 5 all-negative candidates. TEMA_SPY.ipynb now warns explicitly.
   Long-term fix: enforce `val_sharpe > 0` minimum and exclude or use buy-and-hold.
6. **Spillover and vol_sizing experiments need re-running** after Round 3 fixes
   to record holdout metrics under corrected assumptions.
