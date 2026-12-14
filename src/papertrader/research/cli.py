"""Research command line.

    python -m papertrader.research.cli fetch --symbols SPY QQQ --start 2016-01-01 --end 2026-11-30
    python -m papertrader.research.cli validate --strategy orb --symbols SPY QQQ --start 2016-01-01 --end 2026-11-30 \
        --grid target_r=1,2 --report reports/orb-v1.md

``fetch`` needs paper API keys in ALPACA_PAPER_API_KEY / ALPACA_PAPER_API_SECRET.
``validate`` works offline from the Parquet cache. Output is JSON on stdout.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

import pandas as pd

from ..backtest.metrics import TRADING_DAYS
from ..data.bars import ParquetBarCache, data_hash, load_frames, suspicious_moves
from ..data.calendar import MarketCalendar
from ..risk.limits import load_limits
from ..strategies.registry import STRATEGIES
from ..safety.paper_guard import PaperOnlyViolation
from .registry import HoldoutAlreadyUsed, Registry
from .validation import ValidationConfig, Validator, render_markdown

KNOWN_ETFS = {"SPY", "QQQ", "IWM", "DIA", "XLF", "XLK", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
              "SMH", "TLT", "GLD", "EEM", "EFA", "HYG", "ARKK", "KRE", "XBI"}


def _parse_grid(items: list[str]) -> dict:
    grid = {}
    for item in items or []:
        name, values = item.split("=", 1)
        parsed = []
        for v in values.split(","):
            try:
                parsed.append(int(v))
            except ValueError:
                try:
                    parsed.append(float(v))
                except ValueError:
                    parsed.append(v)
        grid[name] = parsed
    return grid


def cmd_fetch(a) -> dict:
    from ..data.alpaca_source import AlpacaHistorical
    from ..safety.paper_guard import paper_credentials

    src = AlpacaHistorical(paper_credentials(), feed=a.feed)
    cal = src.calendar(a.start, a.end)
    cal.save(Path(a.data_dir) / "calendar.json")
    src.fill_cache(ParquetBarCache(a.data_dir, a.feed), a.symbols, a.start, a.end)
    return {"ok": True, "sessions": len(cal.sessions), "symbols": a.symbols, "feed": a.feed}


def _benchmark(frames, calendar, start, end, symbol="SPY") -> dict | None:
    if symbol not in frames:
        return None
    closes = {}
    for s in calendar.between(start, end):
        df = frames[symbol]
        day = df[(df.index >= s.open) & (df.index < s.close)]
        if len(day):
            closes[s.date] = day["close"].iloc[-1]
    px = pd.Series(closes)
    if len(px) < 3:
        return None
    rets = px.pct_change().dropna()
    return {"symbol": symbol, "total_return": float(px.iloc[-1] / px.iloc[0] - 1),
            "sharpe": float(rets.mean() / rets.std() * math.sqrt(TRADING_DAYS)) if rets.std() > 0 else 0.0}


def cmd_validate(a) -> dict:
    cls = STRATEGIES[a.strategy]
    cal = MarketCalendar.load(Path(a.data_dir) / "calendar.json")
    cache = ParquetBarCache(a.data_dir, a.feed)
    frames = load_frames(cache, sorted(set(a.symbols) | {"SPY"}), pd.Timestamp(a.start, tz="UTC"),
                         pd.Timestamp(a.end + dt.timedelta(days=1), tz="UTC"))
    frames = {k: v for k, v in frames.items() if len(v)}
    reg = Registry(Path(a.data_dir) / "experiments.sqlite3", repo=Path(__file__).resolve().parents[3])
    v = Validator(cls, a.symbols, frames, cal, registry=reg, data_hash=data_hash(frames), limits=load_limits(a.risk_config),
                  asset_classes={s: ("etf" if s in KNOWN_ETFS else "stock") for s in frames},
                  param_grid=_parse_grid(a.grid) or None,
                  config=ValidationConfig(random_samples=a.random_samples, workers=a.workers, wf_train_sessions=a.train_sessions,
                                          wf_test_sessions=a.test_sessions, holdout_months=a.holdout_months),
                  progress=lambda msg: print(msg, file=sys.stderr))
    report = v.run(a.start, a.end, open_holdout=a.open_holdout)
    md = render_markdown(report)
    if report.windows:
        bench = _benchmark(frames, cal, report.windows[0].test[0], report.windows[-1].test[1])
        if bench:
            md += (f"\nBenchmark over the same out-of-sample period: {bench['symbol']} buy-and-hold returned "
                   f"{bench['total_return']:.2%} (Sharpe {bench['sharpe']:.2f}); cash returned 0%.\n")
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(md)
    return {"strategy": report.strategy_id, "version": report.strategy_version, "passed": report.passed,
            "gates": [{"name": g.name, "passed": g.passed, "value": g.value, "threshold": g.threshold} for g in report.gates],
            "oos": report.oos.as_dict(), "report": a.report}


def cmd_check_data(a) -> dict:
    cal = MarketCalendar.load(Path(a.data_dir) / "calendar.json")
    cache = ParquetBarCache(a.data_dir, a.feed)
    sessions = cal.between(a.start, a.end)
    out = {}
    for sym in a.symbols:
        df = cache.read(sym, pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end + dt.timedelta(days=1), tz="UTC"))
        out[sym] = suspicious_moves(df, sessions)
    return {"flags": out, "note": "each flag needs a manual check against an independent source"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="papertrader.research")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "validate", "check-data"):
        s = sub.add_parser(name)
        s.add_argument("--symbols", nargs="+", required=True)
        s.add_argument("--start", type=dt.date.fromisoformat, required=True)
        s.add_argument("--end", type=dt.date.fromisoformat, required=True)
        s.add_argument("--data-dir", default="var/data")
        s.add_argument("--feed", default="sip", choices=["sip", "iex"])
    v = sub.choices["validate"]
    v.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    v.add_argument("--grid", nargs="*", help="param=v1,v2 ...")
    v.add_argument("--risk-config", default=None)
    v.add_argument("--random-samples", type=int, default=100)
    v.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)),
                   help="parallel processes; each holds the bars in memory (default: up to 4)")
    v.add_argument("--train-sessions", type=int, default=252)
    v.add_argument("--test-sessions", type=int, default=63)
    v.add_argument("--holdout-months", type=int, default=12)
    v.add_argument("--open-holdout", action="store_true")
    v.add_argument("--report", default=None)
    a = p.parse_args(argv)
    try:
        out = {"fetch": cmd_fetch, "validate": cmd_validate, "check-data": cmd_check_data}[a.cmd](a)
    except (HoldoutAlreadyUsed, PaperOnlyViolation, FileNotFoundError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
