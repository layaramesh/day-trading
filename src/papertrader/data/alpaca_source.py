"""Alpaca historical data and calendar (read-only, paper keys).

Free-plan notes: historical bars are available back to 2016; the latest 15
minutes are withheld; 200 requests per minute. ``feed="sip"`` gives all
exchanges for history; ``feed="iex"`` matches what the live free feed sees and
is used to measure the backtest-to-live gap.
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Iterable

import pandas as pd

from ..safety.paper_guard import PAPER_TRADING_BASE_URL, PaperCredentials, assert_paper_url
from .bars import COLUMNS, ParquetBarCache, validate_bars
from .calendar import MarketCalendar, make_session

MIN_INTERVAL_S = 0.35  # stay well under 200 requests per minute


class AlpacaHistorical:
    def __init__(self, creds: PaperCredentials, feed: str = "sip"):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        self.feed = feed
        self._data = StockHistoricalDataClient(creds.key_id, creds.secret)
        # Calendar comes from the trading API; pin it to the paper endpoint explicitly.
        assert_paper_url(PAPER_TRADING_BASE_URL)
        self._trading = TradingClient(creds.key_id, creds.secret, paper=True, url_override=PAPER_TRADING_BASE_URL)
        self._last_call = 0.0

    def _throttle(self) -> None:
        wait = MIN_INTERVAL_S - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def calendar(self, start: dt.date, end: dt.date) -> MarketCalendar:
        from alpaca.trading.requests import GetCalendarRequest

        self._throttle()
        days = self._trading.get_calendar(GetCalendarRequest(start=start, end=end))
        return MarketCalendar(make_session(d.date, d.open.time(), d.close.time()) for d in days)

    def minute_bars(self, symbol: str, start: dt.datetime, end: dt.datetime, retries: int = 4) -> pd.DataFrame:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        req = StockBarsRequest(symbol_or_symbols=symbol, start=start, end=end, timeframe=TimeFrame.Minute,
                               adjustment=Adjustment.ALL, feed=DataFeed(self.feed))
        for attempt in range(retries):
            try:
                self._throttle()
                df = self._data.get_stock_bars(req).df
                break
            except Exception:  # network or rate limit: back off and retry
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        if df.empty:
            return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC"))
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        return validate_bars(df, symbol)

    def fill_cache(self, cache: ParquetBarCache, symbols: Iterable[str], start: dt.date, end: dt.date) -> None:
        """Download month by month, skipping months already cached (except the current one)."""
        this_month = dt.date.today().strftime("%Y-%m")
        for sym in symbols:
            have = cache.months_present(sym)
            for month in pd.period_range(start, end, freq="M"):
                key = str(month)
                if key in have and key != this_month:
                    continue
                m_start = max(month.start_time.date(), start)
                m_end = min(month.end_time.date(), end)
                df = self.minute_bars(sym, dt.datetime.combine(m_start, dt.time(0), dt.timezone.utc),
                                      dt.datetime.combine(m_end + dt.timedelta(1), dt.time(0), dt.timezone.utc))
                if not df.empty:
                    cache.write(sym, df)
