"""End-to-end orchestration: config -> data -> grid -> engine -> metrics."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .config import GridConfig, validate_config
from .data import Klines, load_klines
from .engine import BacktestResult, run_backtest
from .grid import Grid, average_true_range, build_grid, resolve_bounds
from .metrics import Metrics, compute_metrics


@dataclass
class RunOutput:
    cfg: GridConfig
    klines: Klines
    grid: Grid
    result: BacktestResult
    metrics: Metrics


def prepare_run(cfg: GridConfig, kl: Klines) -> tuple[Klines, Grid]:
    """Resolve bounds without lookahead and return (tradable klines, grid).

    For ``minmax_warmup`` and ``atr`` the warmup bars are consumed to set the
    bounds and are EXCLUDED from trading: the backtest starts on the first bar
    after the warmup, with the entry price taken from that bar's open. Using
    the same bars for both bounds and trading would be lookahead.
    """
    validate_config(cfg)

    atr = None
    if cfg.bounds_mode in ("minmax_warmup", "atr"):
        warmup = cfg.atr_bars if cfg.bounds_mode == "atr" else max(cfg.warmup_bars, 1)
        if warmup >= len(kl):
            raise ValueError(
                f"warmup={warmup} consumes all {len(kl)} bars; nothing left to trade"
            )
        warmup_low = float(kl.low[:warmup].min())
        warmup_high = float(kl.high[:warmup].max())
        if cfg.bounds_mode == "atr":
            atr = average_true_range(kl.high[:warmup], kl.low[:warmup], kl.close[:warmup])
        trade_kl = kl.slice(warmup)
    else:
        warmup_low = float(kl.low[0])
        warmup_high = float(kl.high[0])
        trade_kl = kl

    entry_price = float(trade_kl.open[0])
    lower, upper = resolve_bounds(cfg, warmup_low, warmup_high, entry_price, atr=atr)
    if lower <= 0:
        raise ValueError(f"resolved lower bound {lower} <= 0; check bounds settings")
    grid_capital = cfg.capital * (1.0 - cfg.core_position_pct)
    grid_cfg = replace(cfg, capital=grid_capital)
    return trade_kl, build_grid(grid_cfg, lower, upper, entry_price)


def run(cfg: GridConfig, kl: Klines | None = None, record_trades: bool = True) -> RunOutput:
    if kl is None:
        kl = load_klines(cfg)
    trade_kl, grid = prepare_run(cfg, kl)
    result = run_backtest(trade_kl, cfg, grid, record_trades=record_trades, history_klines=kl)
    metrics = compute_metrics(result)
    return RunOutput(cfg=cfg, klines=trade_kl, grid=grid, result=result, metrics=metrics)
