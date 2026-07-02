"""Grid trading bot backtester for Bybit spot data.

Modules:
    config   - strategy configuration dataclass + .env loader
    data     - load parquet klines produced by bybit_loader.py
    grid     - build grid levels and per-cell order sizing
    engine   - event-driven backtest with path-based fill simulation
    metrics  - performance metrics from the equity curve and trade log
    report   - text + matplotlib reports
"""

from __future__ import annotations

__all__ = ["config", "data", "grid", "engine", "metrics", "report"]
