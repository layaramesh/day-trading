"""Bar frames, validation and the local Parquet cache.

Convention used everywhere: one ``pandas.DataFrame`` per symbol, indexed by the
bar's START time as a tz-aware UTC ``DatetimeIndex``, sorted, unique, with
float columns ``open high low close volume``. A 1-minute bar stamped 14:30 UTC
covers 14:30:00 to 14:30:59 and is only known after 14:31:00.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


class BarDataError(ValueError):
    pass


def validate_bars(df: pd.DataFrame, symbol: str = "?") -> pd.DataFrame:
    """Return a cleaned copy or raise. Rejects anything a strategy could be fooled by."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise BarDataError(f"{symbol}: missing columns {missing}")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise BarDataError(f"{symbol}: index must be a tz-aware DatetimeIndex")
    out = df[COLUMNS].astype(float).copy()
    out.index = out.index.tz_convert("UTC")
    if out.index.has_duplicates:
        raise BarDataError(f"{symbol}: duplicate timestamps")
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
    vals = out[["open", "high", "low", "close"]].to_numpy()
    if not np.isfinite(vals).all() or (vals <= 0).any():
        raise BarDataError(f"{symbol}: non-finite or non-positive prices")
    if (out["volume"] < 0).any() or not np.isfinite(out["volume"]).all():
        raise BarDataError(f"{symbol}: invalid volume")
    hi_ok = out["high"] >= out[["open", "close"]].max(axis=1) - 1e-9
    lo_ok = out["low"] <= out[["open", "close"]].min(axis=1) + 1e-9
    if not (hi_ok & lo_ok).all():
        bad = out.index[~(hi_ok & lo_ok)][:3].tolist()
        raise BarDataError(f"{symbol}: inconsistent OHLC at {bad}")
    return out


def data_hash(frames: Mapping[str, pd.DataFrame]) -> str:
    """Stable content hash of a set of bar frames, recorded with every experiment."""
    h = hashlib.sha256()
    for sym in sorted(frames):
        df = frames[sym]
        h.update(sym.encode())
        h.update(pd.util.hash_pandas_object(df[COLUMNS], index=True).to_numpy().tobytes())
    return h.hexdigest()[:16]


class ParquetBarCache:
    """data/cache/<feed>/<timeframe>/<SYMBOL>/<YYYY-MM>.parquet"""

    def __init__(self, root: str | Path, feed: str, timeframe: str = "1Min"):
        self.dir = Path(root) / feed / timeframe

    def _path(self, symbol: str, month: pd.Period) -> Path:
        return self.dir / symbol.upper() / f"{month}.parquet"

    def write(self, symbol: str, df: pd.DataFrame) -> None:
        df = validate_bars(df, symbol)
        for month, part in df.groupby(df.index.tz_convert("America/New_York").tz_localize(None).to_period("M")):
            path = self._path(symbol, month)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                old = pd.read_parquet(path)
                part = pd.concat([old[~old.index.isin(part.index)], part]).sort_index()
            tmp = path.with_suffix(".tmp")
            part.to_parquet(tmp)
            tmp.replace(path)

    def months_present(self, symbol: str) -> set[str]:
        d = self.dir / symbol.upper()
        return {p.stem for p in d.glob("*.parquet")} if d.exists() else set()

    def read(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        months = pd.period_range(start.tz_convert("America/New_York").tz_localize(None).to_period("M"),
                                 end.tz_convert("America/New_York").tz_localize(None).to_period("M"), freq="M")
        parts = [pd.read_parquet(p) for m in months if (p := self._path(symbol, m)).exists()]
        if not parts:
            return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC"))
        df = pd.concat(parts).sort_index()
        return df[(df.index >= start) & (df.index < end)]


def load_frames(cache: ParquetBarCache, symbols: Iterable[str], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    return {s: validate_bars(cache.read(s, start, end), s) for s in symbols}
