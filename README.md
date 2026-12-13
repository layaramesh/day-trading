# papertrader

An autonomous, AI-assisted day-trading system for **paper trading only**, designed to be
operated by Herc (an OpenClaw agent) through a JSON command-line tool.

> No real money. The code only knows Alpaca's paper endpoint, refuses to start if the
> environment points anywhere else, and CI fails if the live trading host appears in the repo.

Design and plan: see the project plan doc. Status: **Phase 2 (backtesting and research)**.

## What exists so far

| Module | Purpose |
| --- | --- |
| `papertrader.safety.paper_guard` | Paper-only enforcement: fixed paper URL, environment checks, paper-only key names |
| `papertrader.risk.limits` | Risk limits with hard bounds in code; config can only tighten them |
| `papertrader.risk.engine` | Deterministic pre-trade gate: sizing, stops, windows, duplicates, loss and drawdown limits |
| `papertrader.risk.control` | Kill switch, suspension, pause; only a human at a terminal can release a safety stop |
| `papertrader.journal.db` | SQLite (WAL) journal: orders, fills, decisions, equity, alert outbox, control state |
| `papertrader.data.health` | Market data freshness, gaps, bad bars and cross-source checks with recovery hysteresis |
| `papertrader.execution.ids` | Deterministic client order ids so retries and restarts can't duplicate orders |
| `papertrader.data.bars`, `.calendar`, `.alpaca_source` | Bar validation, Parquet cache, market sessions, Alpaca historical loader (paper keys) |
| `papertrader.backtest` | Event-driven backtester using the same risk gate as live; cost/slippage model; metrics |
| `papertrader.strategies` | Opening-range breakout, intraday momentum, VWAP reversion, gap continuation |
| `papertrader.research` | Walk-forward, one-time holdout, deflated Sharpe, random-entry baseline, cost and parameter stress, experiment registry |

## Risk defaults

See `config/risk.example.toml` for defaults and `src/papertrader/risk/limits.py` for the hard
bounds. Exits that reduce a position are always allowed; entries are refused or sized down.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock && .venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest
.venv/bin/python tools/check_paper_only.py
```

Research workflow: `docs/research.md`.

Dependencies were audited before installation: `docs/dependency-audit.md`.
