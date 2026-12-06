# Legacy files

Retired code, kept for the record. Nothing in the live system imports these.

| File | What it was | Replaced by |
| --- | --- | --- |
| `portfolio_v2_1.py` | System Portfolio v2.1 (last saved Apr 30, 2026) | `src/portfolio_corrected.py` (v2.3) |

`utils/sizing.py` (Stage 5 standalone sizing) is kept in `utils/` because
`notebooks/stage6/garch_volatility.ipynb` imports it. Its logic now lives
inside `portfolio_corrected.py`. This copy may be one small edit older than
the last version used (2,487 vs 2,517 bytes).
