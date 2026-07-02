"""Load and prepare kline data produced by bybit_loader.py.

Expected layout (from bybit_loader.py):
    <data_dir>/kline/<timeframe>/<SYMBOL>.parquet
with columns: timestamp(utc), open, high, low, close, volume, turnover,
              symbol, timeframe, category
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import GridConfig


def to_ns(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Timestamps -> int64 nanoseconds, independent of the source resolution.

    pandas 3.0 defaults to microsecond resolution, so a bare ``astype('int64')``
    is NOT nanoseconds. Everything downstream assumes ns, so normalise here.
    """
    if isinstance(ts, pd.DatetimeIndex):
        ts = pd.Series(ts)
    return ts.dt.as_unit("ns").astype("int64").to_numpy()


@dataclass
class Klines:
    """Numpy view over an OHLCV frame, ready for the engine's hot loop."""

    ts: np.ndarray        # int64 nanoseconds since epoch (UTC)
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    frame: pd.DataFrame   # original frame (for reports)

    def __len__(self) -> int:
        return len(self.close)

    def slice(self, lo: int, hi: int | None = None) -> "Klines":
        """Sub-view over bars [lo:hi] without reloading from disk."""
        frame = self.frame.iloc[lo:hi].reset_index(drop=True)
        return Klines(ts=self.ts[lo:hi], open=self.open[lo:hi], high=self.high[lo:hi],
                      low=self.low[lo:hi], close=self.close[lo:hi], frame=frame)

    @property
    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(self.ts, utc=True))


def kline_path(cfg: GridConfig) -> Path:
    return cfg.data_dir / "kline" / cfg.timeframe / f"{cfg.symbol}.parquet"


def load_klines(cfg: GridConfig) -> Klines:
    path = kline_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"No kline parquet at {path}. Run bybit_loader.py with "
            f"SYMBOLS={cfg.symbol}, TIMEFRAME={cfg.timeframe}, "
            f"BYBIT_CATEGORY={cfg.category}, DATASETS=kline first."
        )

    frame = pd.read_parquet(path)
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)

    if cfg.start:
        frame = frame[frame["timestamp"] >= pd.Timestamp(cfg.start, tz="UTC")]
    if cfg.end:
        frame = frame[frame["timestamp"] < pd.Timestamp(cfg.end, tz="UTC")]
    frame = frame.reset_index(drop=True)

    if frame.empty:
        raise ValueError(f"No rows for {cfg.symbol} {cfg.timeframe} in the selected date range")

    for col in ("open", "high", "low", "close"):
        if frame[col].isna().any():
            raise ValueError(f"NaNs found in column {col!r}; clean the data first")

    return Klines(
        ts=to_ns(frame["timestamp"]),
        open=frame["open"].to_numpy(dtype=np.float64),
        high=frame["high"].to_numpy(dtype=np.float64),
        low=frame["low"].to_numpy(dtype=np.float64),
        close=frame["close"].to_numpy(dtype=np.float64),
        frame=frame,
    )


def timeframe_seconds(timeframe: str) -> float:
    """Approximate bar length in seconds, for annualising metrics."""
    units = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
    tf = timeframe.strip().lower()
    if tf.endswith("mo"):
        return 30 * 86400.0
    unit = tf[-1]
    if unit not in units:
        raise ValueError(f"cannot parse timeframe {timeframe!r}")
    return int(tf[:-1]) * units[unit]
