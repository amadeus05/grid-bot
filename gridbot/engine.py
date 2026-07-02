"""Event-driven grid backtest with path-based fill simulation.

Fill model (per candle, using OHLC only):
  * A limit BUY at price p fills when ``low <= p``; fill price = min(open, p)
    (you never pay above your limit; a gap-down fills you at the better open).
  * A limit SELL at price p fills when ``high >= p``; fill price = max(open, p).
  * Intrabar path is approximated as open -> low -> high -> close on up-bars
    and open -> high -> low -> close on down-bars. This lets a cell that is
    bought on the down-leg also complete its sell on the up-leg within the same
    candle (a real full-cycle profit), while never conjuring a round trip that
    the candle's range did not actually support.
  * At most one buy and one sell per cell per candle (bounded, realistic).

All grid fills pay the maker fee; the core position, initial inventory seed,
stop-loss, recenter, and trend-exit liquidations pay the taker fee.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .config import GridConfig
from .data import Klines
from .grid import Grid, average_true_range, build_grid


@dataclass
class Trade:
    ts: int          # ns epoch
    side: str        # "buy" | "sell" | "seed" | "core_seed" | "stop" | "recenter" | "trend_exit"
    price: float
    qty: float
    fee: float
    cell: int
    realized: float  # realized pnl booked on this fill (sells/stop/recenter/trend_exit only)


@dataclass
class BacktestResult:
    cfg: GridConfig
    grid: Grid
    ts: np.ndarray             # candle timestamps (ns)
    equity: np.ndarray         # mark-to-market equity per candle
    cash: np.ndarray           # free quote per candle
    base_value: np.ndarray     # base holdings valued at close per candle
    realized: np.ndarray       # cumulative realized pnl per candle
    price: np.ndarray          # close per candle
    buy_hold: np.ndarray       # buy-&-hold equity for the same capital
    trades: list[Trade] = field(default_factory=list)
    fees_paid: float = 0.0
    stop_events: list[int] = field(default_factory=list)
    recenter_events: list[int] = field(default_factory=list)
    n_buys: int = 0
    n_sells: int = 0
    n_recenters: int = 0
    n_stops: int = 0
    bars_paused: int = 0
    n_trend_exits: int = 0

    @property
    def stopped_at(self) -> int | None:
        """First stop timestamp, kept as a compatibility convenience."""
        return self.stop_events[0] if self.stop_events else None

    @property
    def n_cycles(self) -> int:
        return self.n_sells

    @property
    def initial_capital(self) -> float:
        return float(self.cfg.capital)

    @property
    def final_equity(self) -> float:
        return float(self.equity[-1])


def run_backtest(
    kl: Klines,
    cfg: GridConfig,
    grid: Grid,
    record_trades: bool = True,
    history_klines: Klines | None = None,
) -> BacktestResult:
    n = len(kl)
    open_, high, low, close, ts = kl.open, kl.high, kl.low, kl.close, kl.ts

    active_grid = grid
    n_cells = active_grid.n_cells
    buy_price = active_grid.buy_price
    sell_price = active_grid.sell_price
    qty = active_grid.qty

    # Cell state: True = holds base (SELL order active); False = empty (BUY active).
    filled = active_grid.start_filled.copy()
    cost_basis = np.zeros(n_cells, dtype=np.float64)  # quote paid (incl. fee) for held base

    maker = cfg.maker_fee
    taker = cfg.taker_fee
    touch = cfg.fill_on_touch
    downtrend, _uptrend = _trend_state(close, cfg)

    # --- seed initial inventory for cells that start above P0 -------------------
    cash = float(cfg.capital)
    base = 0.0
    fees_paid = 0.0
    realized_cum = 0.0
    trades: list[Trade] = []
    core_base = 0.0

    core_budget = cfg.capital * cfg.core_position_pct
    if core_budget > 0:
        core_notional = core_budget / (1.0 + taker)
        core_fee = core_notional * taker
        core_base = core_notional / active_grid.entry_price
        cash -= core_notional + core_fee
        fees_paid += core_fee
        if record_trades:
            trades.append(Trade(int(ts[0]), "core_seed", active_grid.entry_price,
                                core_base, core_fee, -1, 0.0))

    def seed_initial_inventory(t: int) -> None:
        nonlocal cash, base, fees_paid

        seed_mask = active_grid.start_filled
        if not seed_mask.any():
            return
        seed_qty = qty[seed_mask]
        seed_notional = seed_qty * active_grid.entry_price
        seed_fee = seed_notional * taker
        cost_basis[seed_mask] = seed_notional + seed_fee
        cash -= float((seed_notional + seed_fee).sum())
        base += float(seed_qty.sum())
        fees_paid += float(seed_fee.sum())
        if record_trades:
            for c in np.nonzero(seed_mask)[0]:
                trades.append(Trade(int(t), "seed", active_grid.entry_price, float(qty[c]),
                                    float(qty[c] * active_grid.entry_price * taker), int(c), 0.0))

    seed_initial_inventory(int(ts[0]))

    # stop price
    stop_price = None
    if cfg.stop_loss:
        base_stop = cfg.stop_price if cfg.stop_price is not None else active_grid.lower
        stop_price = base_stop * (1.0 - cfg.stop_pct_below_lower)

    equity = np.empty(n, dtype=np.float64)
    cash_curve = np.empty(n, dtype=np.float64)
    base_val_curve = np.empty(n, dtype=np.float64)
    realized_curve = np.empty(n, dtype=np.float64)

    n_buys = 0
    n_sells = 0
    n_recenters = 0
    n_stops = 0
    bars_paused = 0
    n_trend_exits = 0
    stop_events: list[int] = []
    recenter_events: list[int] = []
    halted_after_stop = False
    last_stop_i: int | None = None
    last_recenter_i: int | None = None
    trend_exit_active = False

    def update_stop_from_grid() -> None:
        nonlocal stop_price
        stop_price = None
        if cfg.stop_loss:
            stop_price = active_grid.lower * (1.0 - cfg.stop_pct_below_lower)

    def rebuild_grid_around_close(i: int, t: int, c_close: float) -> None:
        nonlocal active_grid, n_cells, buy_price, sell_price, qty, filled, cost_basis
        nonlocal n_recenters, last_recenter_i

        if cfg.bounds_mode == "atr":
            atr = recent_atr(i, t)
            lower = c_close - cfg.atr_mult * atr
            upper = c_close + cfg.atr_mult * atr
        else:
            # Recenter uses a percentage band around the current close. This
            # applies to manual and minmax_warmup starts too; their original
            # bounds are only the initial grid, not the rebuild policy.
            lower = c_close * (1.0 - cfg.range_pct)
            upper = c_close * (1.0 + cfg.range_pct)
        if lower <= 0:
            raise ValueError(f"recenter lower bound {lower} <= 0; check bounds settings")

        sizing_cfg = replace(cfg, capital=float(cash))
        active_grid = build_grid(sizing_cfg, lower, upper, c_close)
        n_cells = active_grid.n_cells
        buy_price = active_grid.buy_price
        sell_price = active_grid.sell_price
        qty = active_grid.qty
        filled = active_grid.start_filled.copy()
        cost_basis = np.zeros(n_cells, dtype=np.float64)
        seed_initial_inventory(t)
        update_stop_from_grid()
        n_recenters += 1
        last_recenter_i = i
        recenter_events.append(int(t))

    def liquidate_for_recenter(t: int, c_close: float) -> None:
        nonlocal cash, base, fees_paid, realized_cum

        qty_before = base
        cost_before = float(cost_basis.sum())
        proceeds = qty_before * c_close
        fee = proceeds * taker
        realized = proceeds - fee - cost_before
        cash += proceeds - fee
        realized_cum += realized
        fees_paid += fee
        base = 0.0
        cost_basis[:] = 0.0
        filled[:] = False
        if record_trades:
            trades.append(Trade(int(t), "recenter", c_close, qty_before, fee, -1, realized))

    def liquidate_for_trend_exit(t: int, c_close: float) -> None:
        nonlocal cash, base, fees_paid, realized_cum, n_trend_exits

        qty_before = base
        if qty_before <= 1e-15:
            return
        cost_before = float(cost_basis.sum())
        proceeds = qty_before * c_close
        fee = proceeds * taker
        realized = proceeds - fee - cost_before
        cash += proceeds - fee
        realized_cum += realized
        fees_paid += fee
        base = 0.0
        cost_basis[:] = 0.0
        filled[:] = False
        n_trend_exits += 1
        if record_trades:
            trades.append(Trade(int(t), "trend_exit", c_close, qty_before, fee, -1, realized))

    def recent_atr(i: int, t: int) -> float:
        if history_klines is not None:
            end = int(np.searchsorted(history_klines.ts, t, side="right"))
            start = max(0, end - cfg.atr_bars)
            return average_true_range(
                history_klines.high[start:end],
                history_klines.low[start:end],
                history_klines.close[start:end],
            )

        end = i + 1
        start = max(0, end - cfg.atr_bars)
        return average_true_range(high[start:end], low[start:end], close[start:end])

    for i in range(n):
        o, h, l, c_close, t = open_[i], high[i], low[i], close[i], ts[i]
        trend_paused = bool(cfg.trend_filter and downtrend[i])

        if not trend_paused:
            trend_exit_active = False

        # ---- stop-loss: liquidate everything on the way down, then halt -------
        if not halted_after_stop and stop_price is not None and l <= stop_price and base > 1e-15:
            fill_p = min(o, stop_price)  # gap-down fills at the (worse) open if it opened below
            proceeds = base * fill_p
            fee = proceeds * taker
            realized_on_stop = proceeds - fee - float(cost_basis.sum())
            cash += proceeds - fee
            realized_cum += realized_on_stop
            fees_paid += fee
            if record_trades:
                trades.append(Trade(int(t), "stop", fill_p, base, fee, -1, realized_on_stop))
            base = 0.0
            cost_basis[:] = 0.0
            filled[:] = False
            halted_after_stop = True
            last_stop_i = i
            n_stops += 1
            stop_events.append(int(t))

        if not halted_after_stop:
            if trend_paused:
                bars_paused += 1
                if cfg.trend_action == "exit" and not trend_exit_active:
                    liquidate_for_trend_exit(int(t), float(c_close))
                    trend_exit_active = True

            # Process the two legs in the plausible intrabar order. On up-bars
            # price dips (buys) before it rises (sells); on down-bars, vice versa.
            if c_close >= o:
                legs = []
                if not trend_paused:
                    legs.append(lambda acc: _process_buys(i, o, l, buy_price, qty, filled, cost_basis, maker, trades, record_trades, ts, acc, touch))
                legs.append(lambda acc: _process_sells(i, o, h, sell_price, qty, filled, cost_basis, maker, trades, record_trades, ts, acc, touch))
            else:
                legs = [
                    lambda acc: _process_sells(i, o, h, sell_price, qty, filled, cost_basis, maker, trades, record_trades, ts, acc, touch)
                ]
                if not trend_paused:
                    legs.append(lambda acc: _process_buys(i, o, l, buy_price, qty, filled, cost_basis, maker, trades, record_trades, ts, acc, touch))
            for leg in legs:
                acc = _Acc()
                leg(acc)
                cash += acc.d_cash
                base += acc.d_base
                fees_paid += acc.d_fee
                realized_cum += acc.realized
                n_buys += acc.n_buys
                n_sells += acc.n_sells

        if halted_after_stop:
            if (
                cfg.re_arm_after_stop
                and last_stop_i is not None
                and i - last_stop_i >= cfg.recenter_cooldown_bars
            ):
                rebuild_grid_around_close(i, int(t), float(c_close))
                halted_after_stop = False
                last_stop_i = None
        elif cfg.recenter:
            trigger = cfg.recenter_trigger_pct
            out_above = c_close > active_grid.upper * (1.0 + trigger)
            out_below = c_close < active_grid.lower * (1.0 - trigger)
            cooldown_ok = (
                last_recenter_i is None
                or i - last_recenter_i >= cfg.recenter_cooldown_bars
            )
            if cooldown_ok and (out_above or out_below):
                liquidate_for_recenter(int(t), float(c_close))
                rebuild_grid_around_close(i, int(t), float(c_close))

        base_val = (base + core_base) * c_close
        cash_curve[i] = cash
        base_val_curve[i] = base_val
        equity[i] = cash + base_val
        realized_curve[i] = realized_cum

    # buy & hold for the same capital (bought at first open, taker fee once)
    p0 = grid.entry_price
    bh_units = (cfg.capital * (1 - taker)) / p0
    buy_hold = bh_units * close

    return BacktestResult(
        cfg=cfg, grid=active_grid, ts=ts, equity=equity, cash=cash_curve,
        base_value=base_val_curve, realized=realized_curve, price=close,
        buy_hold=buy_hold, trades=trades, fees_paid=fees_paid,
        stop_events=stop_events, recenter_events=recenter_events,
        n_buys=n_buys, n_sells=n_sells, n_recenters=n_recenters, n_stops=n_stops,
        bars_paused=bars_paused, n_trend_exits=n_trend_exits,
    )


# --- fill helpers -----------------------------------------------------------
class _Acc:
    __slots__ = ("d_cash", "d_base", "d_fee", "realized", "n_buys", "n_sells")

    def __init__(self) -> None:
        self.d_cash = 0.0
        self.d_base = 0.0
        self.d_fee = 0.0
        self.realized = 0.0
        self.n_buys = 0
        self.n_sells = 0


def _process_buys(i, o, l, buy_price, qty, filled, cost_basis, maker, trades, record, ts, acc: _Acc, touch: bool = True) -> None:
    elig = (~filled) & ((l <= buy_price) if touch else (l < buy_price))
    if not elig.any():
        return
    idx = np.nonzero(elig)[0]
    fill_p = np.minimum(o, buy_price[idx])
    q = qty[idx]
    notional = q * fill_p
    fee = notional * maker
    cost_basis[idx] = notional + fee
    filled[idx] = True
    acc.d_cash -= float((notional + fee).sum())
    acc.d_base += float(q.sum())
    acc.d_fee += float(fee.sum())
    acc.n_buys += len(idx)
    if record:
        t = int(ts[i])
        for k, c in enumerate(idx):
            trades.append(Trade(t, "buy", float(fill_p[k]), float(q[k]), float(fee[k]), int(c), 0.0))


def _process_sells(i, o, h, sell_price, qty, filled, cost_basis, maker, trades, record, ts, acc: _Acc, touch: bool = True) -> None:
    elig = filled & ((h >= sell_price) if touch else (h > sell_price))
    if not elig.any():
        return
    idx = np.nonzero(elig)[0]
    fill_p = np.maximum(o, sell_price[idx])
    q = qty[idx]
    proceeds = q * fill_p
    fee = proceeds * maker
    realized = proceeds - fee - cost_basis[idx]
    cost_basis[idx] = 0.0
    filled[idx] = False
    acc.d_cash += float((proceeds - fee).sum())
    acc.d_base -= float(q.sum())
    acc.d_fee += float(fee.sum())
    acc.realized += float(realized.sum())
    acc.n_sells += len(idx)
    if record:
        t = int(ts[i])
        for k, c in enumerate(idx):
            trades.append(Trade(t, "sell", float(fill_p[k]), float(q[k]), float(fee[k]), int(c), float(realized[k])))


def _trend_state(close: np.ndarray, cfg: GridConfig) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    down = np.zeros(n, dtype=bool)
    up = np.zeros(n, dtype=bool)
    if not cfg.trend_filter or n == 0:
        return down, up

    ema = _ema(close, cfg.trend_ema_bars)
    prev_ema = np.empty_like(ema)
    prev_ema[0] = np.nan
    prev_ema[1:] = ema[:-1]

    window = cfg.trend_ema_bars
    if n <= window:
        return down, up

    slope = np.full(n, np.nan, dtype=np.float64)
    denom = prev_ema[:-window]
    valid = np.isfinite(prev_ema[window:]) & np.isfinite(denom) & (denom != 0)
    slope_tail = slope[window:]
    slope_tail[valid] = prev_ema[window:][valid] / denom[valid] - 1.0
    down = slope < -cfg.trend_slope_pct
    up = slope > cfg.trend_slope_pct
    return down, up


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    if len(values) == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out
