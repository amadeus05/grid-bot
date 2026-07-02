"""Grid geometry and per-cell order sizing.

A grid of ``n_levels`` lines defines ``n_levels - 1`` cells. Each cell is one
round-trip unit: buy at its lower line, sell at its upper line.

    line[c]      line[c+1]
      |------cell c------|
     buy               sell

Cell state at start (entry price P0):
  * cell fully above P0  (line[c] >= P0)  -> we pre-buy the base (SELL order active)
  * cell at/below P0                       -> BUY order waiting for a dip

Sizing solves in closed form so that the total capital committed at setup
(reserved quote for buy orders + value of pre-bought base for sell orders)
equals ``cfg.capital``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .config import GridConfig


@dataclass
class Grid:
    lines: np.ndarray        # ascending grid line prices, shape (n_levels,)
    buy_price: np.ndarray    # cell lower line, shape (n_cells,)
    sell_price: np.ndarray   # cell upper line, shape (n_cells,)
    qty: np.ndarray          # base qty traded per cell, shape (n_cells,)
    start_filled: np.ndarray # bool: cell holds base at start (sell order active)
    entry_price: float       # P0 used to classify cells

    @property
    def n_cells(self) -> int:
        return len(self.qty)

    @property
    def lower(self) -> float:
        return float(self.lines[0])

    @property
    def upper(self) -> float:
        return float(self.lines[-1])


def build_lines(lower: float, upper: float, n_levels: int, grid_type: str) -> np.ndarray:
    if grid_type == "geometric":
        return np.geomspace(lower, upper, n_levels)
    if grid_type == "arithmetic":
        return np.linspace(lower, upper, n_levels)
    raise ValueError(f"unknown grid_type {grid_type!r}")


def average_true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    """Classic mean ATR over the provided bars, using high/low/prev close TR."""
    if len(close) == 0:
        raise ValueError("cannot compute ATR from an empty slice")
    prev_close = np.empty_like(close, dtype=np.float64)
    prev_close[0] = close[0]
    prev_close[1:] = close[:-1]
    tr = np.maximum.reduce((high - low, np.abs(high - prev_close), np.abs(low - prev_close)))
    return float(tr.mean())


def resolve_bounds(
    cfg: GridConfig,
    warmup_low: float,
    warmup_high: float,
    start_price: float,
    atr: float | None = None,
) -> tuple[float, float]:
    """Return (lower, upper) according to cfg.bounds_mode. No lookahead."""
    if cfg.bounds_mode == "manual":
        assert cfg.lower is not None and cfg.upper is not None
        return cfg.lower, cfg.upper
    if cfg.bounds_mode == "pct_around_start":
        return start_price * (1 - cfg.range_pct), start_price * (1 + cfg.range_pct)
    if cfg.bounds_mode == "minmax_warmup":
        return warmup_low, warmup_high
    if cfg.bounds_mode == "atr":
        if atr is None:
            raise ValueError("bounds_mode='atr' requires an ATR value")
        return start_price - cfg.atr_mult * atr, start_price + cfg.atr_mult * atr
    raise ValueError(f"unknown bounds_mode {cfg.bounds_mode!r}")


def build_grid(cfg: GridConfig, lower: float, upper: float, entry_price: float) -> Grid:
    n_levels = _resolve_n_levels(cfg, lower, upper)
    lines = build_lines(lower, upper, n_levels, cfg.grid_type)
    buy_price = lines[:-1].copy()
    sell_price = lines[1:].copy()

    # Cell holds base at start (sell order) if its lower line is at/above P0.
    start_filled = buy_price >= entry_price
    empty = ~start_filled

    qty = _solve_sizing(cfg, buy_price, entry_price, start_filled, empty)

    # Economics sanity check: gross profit per cycle ~= relative step; the
    # round trip costs ~2*maker. If fees eat half the step or more, the grid
    # is grinding for the exchange, not for you.
    min_step = float((sell_price / buy_price - 1.0).min())
    round_trip_fee = 2.0 * cfg.maker_fee
    if round_trip_fee > 0 and min_step < 2.0 * round_trip_fee:
        warnings.warn(
            f"grid step {min_step * 100:.3f}% vs round-trip fees {round_trip_fee * 100:.3f}%: "
            f"fees eat >=50% of gross per cycle; widen the step or lower the fees",
            stacklevel=2,
        )

    return Grid(
        lines=lines,
        buy_price=buy_price,
        sell_price=sell_price,
        qty=qty,
        start_filled=start_filled,
        entry_price=entry_price,
    )


def _resolve_n_levels(cfg: GridConfig, lower: float, upper: float) -> int:
    if not cfg.n_levels_auto:
        return cfg.n_levels
    step = cfg.step_fee_mult * 2.0 * cfg.maker_fee
    if step <= 0:
        return 200
    raw = round(np.log(upper / lower) / np.log1p(step)) + 1
    n_levels = int(np.clip(raw, 3, 200))
    while n_levels > 3 and (upper / lower) ** (1.0 / (n_levels - 1)) - 1.0 < step:
        n_levels -= 1
    return n_levels


def _solve_sizing(
    cfg: GridConfig,
    buy_price: np.ndarray,
    entry_price: float,
    start_filled: np.ndarray,
    empty: np.ndarray,
) -> np.ndarray:
    """Per-cell base quantity such that committed capital == cfg.capital.

    committed = sum_empty(buy notional reserved) + sum_filled(base value at P0)
    """
    if cfg.size_mode == "equal_quote":
        # base_qty[c] = v / buy_price[c]; committed scales linearly in v.
        denom = float(empty.sum())
        if start_filled.any():
            denom += entry_price * float(np.sum(1.0 / buy_price[start_filled]))
        if denom <= 0:
            raise ValueError("degenerate grid: cannot size orders")
        v = cfg.capital / denom
        return v / buy_price

    if cfg.size_mode == "equal_base":
        # base_qty[c] = Q constant.
        denom = float(np.sum(buy_price[empty])) + entry_price * int(start_filled.sum())
        if denom <= 0:
            raise ValueError("degenerate grid: cannot size orders")
        q = cfg.capital / denom
        return np.full(buy_price.shape, q, dtype=np.float64)

    raise ValueError(f"unknown size_mode {cfg.size_mode!r}")
