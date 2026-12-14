# Research workflow

Strategies are promoted to paper trading only when every gate passes. Expect most
hypotheses to fail; a failure report is a useful result.

## 1. Download data (once, then incrementally)

Needs paper keys in `ALPACA_PAPER_API_KEY` / `ALPACA_PAPER_API_SECRET` (see `.env.example`).

```bash
python -m papertrader.research.cli fetch --symbols SPY QQQ IWM AAPL MSFT NVDA \
    --start 2016-01-01 --end 2026-11-30 --data-dir var/data --feed sip
```

Bars are cached as Parquet under `var/data/sip/1Min/<SYMBOL>/<YYYY-MM>.parquet` and the
market calendar in `var/data/calendar.json`. Months already cached are skipped.
Use `--feed iex` for a second cache that matches what the free live feed sees.

## 2. Validate a strategy

```bash
python -m papertrader.research.cli validate --strategy orb --symbols SPY QQQ IWM \
    --start 2016-01-01 --end 2026-11-30 --grid target_r=1,2 --report reports/orb-v1.md
```

This runs, without touching the final 12 months:

| Step | What it checks |
| --- | --- |
| Walk-forward | 252-session train / 63-session test windows; parameters picked on train only |
| Out-of-sample trades | at least 100 |
| Deflated Sharpe ratio | at least 0.95, counting every parameter set ever tried for that strategy |
| Random-entry baseline | same trades, random timing, run window by window like the strategy; p-value below 0.05 from at least 99 samples |
| Cost stress | still profitable at 2x costs (window by window) |
| Parameter robustness | still profitable with each parameter moved 20% either way, kept inside the strategy's bounds |

When all of those pass, run once more with `--open-holdout`. The holdout can be opened
once per strategy version; the registry refuses a second look. Changing the strategy
means bumping its `version`, which resets nothing else: trial counts keep growing.

Every run is recorded in `var/data/experiments.sqlite3` with the git commit, parameters,
data hash, dates, seed and metrics.

## Timing rules in the backtester

- Strategies see closed bars only (read-only arrays).
- Entries fill at the next bar's open plus slippage, never at the signal price.
- If one bar touches both the stop and the target, the stop is assumed first.
- A bar that gaps through a stop fills at its open.
- Everything is closed from 15:55 ET (13:55 on early closes). Nothing is held overnight.

- A signal's `exit_after_min` time stop counts from the fill bar. The live runner stores it on the
  entry order (`exit_by`) and sends one market exit when it is due.

## Strategy hypotheses

| id | Idea | Status |
|----|------|--------|
| `orb`, `intraday_momentum`, `vwap_reversion`, `gap_continuation` (v1) | Generic intraday patterns | Failed 2026-12-14 |
| `intraday_momentum` v2 | Late-day momentum on index ETFs with a volume filter | Failed 2026-12-14 |
| `gap_reversal` v1 | Buy gap-downs in an uptrend, target the prior close | Walk-forward failed; checks pending |
| `orb_inplay` v1 | Opening-range breakout only when opening volume is unusually high (Zarattini, Barbon & Aziz 2024) | Not yet validated |

`orb_inplay` is weak on a 10-symbol list: the published version ranks thousands of stocks
by relative volume each morning. A fair test needs a wider, survivorship-aware universe.

## Known limits

- Survivorship bias: the symbol list is today's. Keep to liquid ETFs and large caps
  and treat single-stock results as optimistic.
- Fee rates in `backtest/costs.py` are defaults; slippage dominates them.
- Speed: about 1 second per symbol-year per run on a laptop, spread over `--workers` processes
  (default up to 4; each holds a copy of the bars in memory). The random-entry baseline
  multiplies that by `--random-samples`; use fewer samples for exploration and 100 or
  more for a promotion decision.
