"""Strategy configuration for the grid backtester.

The config is a plain dataclass so it is trivial to build in code (for parameter
sweeps) or load from a .env file (mirroring the style of bybit_loader.py).

Every grid knob is a parameter here - nothing about the grid semantics is
hard-coded in the engine. In particular both grid spacings (geometric /
arithmetic) and both out-of-range behaviours (hold / stop-loss) are selectable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv


GridType = Literal["geometric", "arithmetic"]
SizeMode = Literal["equal_quote", "equal_base"]
BoundsMode = Literal["manual", "pct_around_start", "minmax_warmup", "atr"]
TrendAction = Literal["pause_buys", "exit"]


@dataclass
class GridConfig:
    # --- data selection -----------------------------------------------------
    symbol: str = "BTCUSDT"
    timeframe: str = "1m"                 # fill-simulation timeframe (folder name)
    data_dir: Path = Path("data/raw")
    category: str = "spot"
    start: str | None = None             # ISO date to slice from (inclusive)
    end: str | None = None               # ISO date to slice to (exclusive)

    # --- grid geometry ------------------------------------------------------
    grid_type: GridType = "geometric"
    n_levels: int = 30                   # number of grid *lines* -> n_levels-1 cells
    bounds_mode: BoundsMode = "pct_around_start"
    lower: float | None = None           # used when bounds_mode == "manual"
    upper: float | None = None
    range_pct: float = 0.30              # +/- around start price (pct_around_start)
    warmup_bars: int = 1440             # lookback for minmax_warmup (bars, no lookahead)
    atr_bars: int = 1440                 # lookback bars for ATR bounds (no lookahead)
    atr_mult: float = 3.0                # bounds = entry +/- atr_mult * ATR
    n_levels_auto: bool = False          # derive geometric levels from fee-aware target step
    step_fee_mult: float = 4.0           # target gross step = step_fee_mult * 2 * maker_fee

    # --- capital & sizing ---------------------------------------------------
    capital: float = 10_000.0            # total quote capital deployed into the grid
    size_mode: SizeMode = "equal_quote"
    core_position_pct: float = 0.0       # buy-and-hold base allocation; grid uses the rest

    # --- costs --------------------------------------------------------------
    maker_fee: float = 0.001             # limit (grid) fills
    taker_fee: float = 0.001             # market fills (initial seed + stop-loss)

    # --- fill model ----------------------------------------------------------
    # True: a touch of the level (low <= p / high >= p) counts as a fill
    # (optimistic). False: require the price to trade strictly through the
    # level (low < p / high > p) - conservative, closer to live queue reality.
    fill_on_touch: bool = True

    # --- risk / out-of-range behaviour -------------------------------------
    stop_loss: bool = False              # liquidate & halt when price breaks down
    stop_price: float | None = None      # absolute; None -> use lower bound
    stop_pct_below_lower: float = 0.0    # extra buffer below lower (fraction)
    recenter: bool = False               # rebuild the grid around price after an out-of-band close
    recenter_trigger_pct: float = 0.0    # extra distance beyond bound before recentering
    recenter_cooldown_bars: int = 60     # minimum bars between grid rebuilds
    re_arm_after_stop: bool = False      # rebuild after stop-loss instead of halting forever
    trend_filter: bool = False           # pause risk-on grid logic in strong down-trends
    trend_ema_bars: int = 2880           # EMA/slope window for trend detection
    trend_slope_pct: float = 0.02        # downtrend when EMA slope < -this threshold
    trend_action: TrendAction = "pause_buys"

    # --- misc ---------------------------------------------------------------
    label: str = ""                      # free-form tag for reports / sweeps

    def resolved_label(self) -> str:
        return self.label or f"{self.symbol}-{self.grid_type}-{self.n_levels}L"


def _get(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _get_float(name: str, default: float) -> float:
    raw = _get(name)
    return float(raw) if raw is not None else default


def _get_int(name: str, default: int) -> int:
    raw = _get(name)
    return int(raw) if raw is not None else default


def _get_bool(name: str, default: bool) -> bool:
    raw = _get(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _get_opt_float(name: str) -> float | None:
    raw = _get(name)
    return float(raw) if raw is not None else None


def load_config(env_path: str | Path = ".env") -> GridConfig:
    """Load a GridConfig from a .env file (values default to the dataclass)."""
    load_dotenv(env_path, override=True)
    defaults = GridConfig()
    return GridConfig(
        symbol=(_get("SYMBOL", defaults.symbol) or defaults.symbol).upper(),
        timeframe=_get("TIMEFRAME", defaults.timeframe) or defaults.timeframe,
        data_dir=Path(_get("DATA_DIR", str(defaults.data_dir)) or defaults.data_dir),
        category=_get("CATEGORY", defaults.category) or defaults.category,
        start=_get("START_DATE"),
        end=_get("END_DATE"),
        grid_type=_get("GRID_TYPE", defaults.grid_type) or defaults.grid_type,  # type: ignore[arg-type]
        n_levels=_get_int("N_LEVELS", defaults.n_levels),
        bounds_mode=_get("BOUNDS_MODE", defaults.bounds_mode) or defaults.bounds_mode,  # type: ignore[arg-type]
        lower=_get_opt_float("LOWER"),
        upper=_get_opt_float("UPPER"),
        range_pct=_get_float("RANGE_PCT", defaults.range_pct),
        warmup_bars=_get_int("WARMUP_BARS", defaults.warmup_bars),
        atr_bars=_get_int("ATR_BARS", defaults.atr_bars),
        atr_mult=_get_float("ATR_MULT", defaults.atr_mult),
        n_levels_auto=_get_bool("N_LEVELS_AUTO", defaults.n_levels_auto),
        step_fee_mult=_get_float("STEP_FEE_MULT", defaults.step_fee_mult),
        capital=_get_float("CAPITAL", defaults.capital),
        size_mode=_get("SIZE_MODE", defaults.size_mode) or defaults.size_mode,  # type: ignore[arg-type]
        core_position_pct=_get_float("CORE_POSITION_PCT", defaults.core_position_pct),
        maker_fee=_get_float("MAKER_FEE", defaults.maker_fee),
        taker_fee=_get_float("TAKER_FEE", defaults.taker_fee),
        fill_on_touch=_get_bool("FILL_ON_TOUCH", defaults.fill_on_touch),
        stop_loss=_get_bool("STOP_LOSS", defaults.stop_loss),
        stop_price=_get_opt_float("STOP_PRICE"),
        stop_pct_below_lower=_get_float("STOP_PCT_BELOW_LOWER", defaults.stop_pct_below_lower),
        recenter=_get_bool("RECENTER", defaults.recenter),
        recenter_trigger_pct=_get_float("RECENTER_TRIGGER_PCT", defaults.recenter_trigger_pct),
        recenter_cooldown_bars=_get_int("RECENTER_COOLDOWN_BARS", defaults.recenter_cooldown_bars),
        re_arm_after_stop=_get_bool("RE_ARM_AFTER_STOP", defaults.re_arm_after_stop),
        trend_filter=_get_bool("TREND_FILTER", defaults.trend_filter),
        trend_ema_bars=_get_int("TREND_EMA_BARS", defaults.trend_ema_bars),
        trend_slope_pct=_get_float("TREND_SLOPE_PCT", defaults.trend_slope_pct),
        trend_action=_get("TREND_ACTION", defaults.trend_action) or defaults.trend_action,  # type: ignore[arg-type]
        label=_get("LABEL", defaults.label) or defaults.label,
    )


def validate_config(cfg: GridConfig) -> None:
    if cfg.n_levels < 3:
        raise ValueError("n_levels must be >= 3 (at least 2 grid cells)")
    if cfg.capital <= 0:
        raise ValueError("capital must be > 0")
    if cfg.grid_type not in ("geometric", "arithmetic"):
        raise ValueError(f"unknown grid_type {cfg.grid_type!r}")
    if cfg.size_mode not in ("equal_quote", "equal_base"):
        raise ValueError(f"unknown size_mode {cfg.size_mode!r}")
    if not (0 <= cfg.core_position_pct < 1):
        raise ValueError("core_position_pct must be in [0, 1)")
    if cfg.bounds_mode not in ("manual", "pct_around_start", "minmax_warmup", "atr"):
        raise ValueError(f"unknown bounds_mode {cfg.bounds_mode!r}")
    if cfg.bounds_mode == "manual" and (cfg.lower is None or cfg.upper is None):
        raise ValueError("bounds_mode='manual' requires LOWER and UPPER")
    if cfg.lower is not None and cfg.upper is not None and cfg.lower >= cfg.upper:
        raise ValueError("lower must be < upper")
    if not (0 <= cfg.maker_fee < 0.1) or not (0 <= cfg.taker_fee < 0.1):
        raise ValueError("fees look implausible (expected fraction like 0.001)")
    if cfg.recenter_trigger_pct < 0:
        raise ValueError("recenter_trigger_pct must be >= 0")
    if cfg.recenter_cooldown_bars < 0:
        raise ValueError("recenter_cooldown_bars must be >= 0")
    if (cfg.recenter or cfg.re_arm_after_stop) and not (0 < cfg.range_pct < 1):
        if cfg.bounds_mode != "atr":
            raise ValueError("range_pct must be between 0 and 1 when recentering is enabled")
    if cfg.atr_mult <= 0:
        raise ValueError("atr_mult must be > 0")
    if cfg.atr_bars < 14:
        raise ValueError("atr_bars must be >= 14")
    if cfg.n_levels_auto:
        if cfg.grid_type != "geometric":
            raise ValueError("n_levels_auto works only with grid_type='geometric'")
        if cfg.step_fee_mult <= 0:
            raise ValueError("step_fee_mult must be > 0")
    if cfg.trend_ema_bars < 2:
        raise ValueError("trend_ema_bars must be >= 2")
    if cfg.trend_slope_pct < 0:
        raise ValueError("trend_slope_pct must be >= 0")
    if cfg.trend_action not in ("pause_buys", "exit"):
        raise ValueError("trend_action must be 'pause_buys' or 'exit'")
