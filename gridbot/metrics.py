"""Performance metrics computed from a BacktestResult.

Everything is derived from the mark-to-market equity curve (cash + base valued
at close), NOT from realized pnl alone - so an inventory of "falling knife" base
is never hidden. Returns are reported both in total and normalised to % / month,
which is the number the user cares about.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .data import timeframe_seconds
from .engine import BacktestResult

SECONDS_PER_YEAR = 365.25 * 86400.0
SECONDS_PER_MONTH = 365.25 * 86400.0 / 12.0


@dataclass
class Metrics:
    label: str
    bars: int
    days: float

    # returns
    total_return: float          # fraction, e.g. 0.12 == +12%
    monthly_return: float        # geometric, % per 30.4d as fraction
    annual_return: float
    final_equity: float
    realized_pnl: float
    unrealized_pnl: float
    fees_paid: float

    # risk
    max_drawdown: float          # fraction (positive number)
    max_drawdown_days: float
    volatility_annual: float
    sharpe: float
    sortino: float
    calmar: float

    # activity
    n_buys: int
    n_sells: int
    n_cycles: int
    n_recenters: int
    n_stops: int
    bars_paused: int
    n_trend_exits: int
    core_position_pct: float
    cycles_per_day: float
    avg_profit_per_cycle: float
    win_rate: float              # fraction of cycles with positive net pnl
    turnover: float              # total traded quote / capital
    avg_exposure: float          # mean base_value / equity
    time_in_market: float        # fraction of bars with base_value > 0

    # benchmark
    buy_hold_return: float
    excess_vs_buy_hold: float
    stopped: bool

    def as_dict(self) -> dict:
        return asdict(self)


def _extrapolate(growth: float, exponent: float) -> float:
    """growth**exponent - 1, computed in log space and clipped to avoid overflow.

    Extrapolating a large return from a very short backtest is mathematically
    explosive (and meaningless); clip so it returns a big-but-finite number
    instead of inf/NaN. Over a normal multi-week+ backtest the clip never binds.
    """
    if growth <= 0:
        return -1.0
    log_result = exponent * math.log(growth)
    log_result = max(-700.0, min(700.0, log_result))
    return math.exp(log_result) - 1.0


def _drawdown(equity: np.ndarray) -> tuple[float, int]:
    peak = np.maximum.accumulate(equity)
    dd = 1.0 - equity / peak
    max_dd = float(dd.max()) if len(dd) else 0.0
    # longest stretch below a running peak (in bars), vectorised run-length
    below = np.concatenate(([False], equity < peak, [False]))
    edges = np.diff(below.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    longest = int((ends - starts).max()) if starts.size else 0
    return max_dd, longest


def compute_metrics(res: BacktestResult) -> Metrics:
    cfg = res.cfg
    eq = res.equity
    cap = res.initial_capital
    n = len(eq)

    bar_sec = timeframe_seconds(cfg.timeframe)
    span_sec = max(bar_sec, (res.ts[-1] - res.ts[0]) / 1e9)  # ns -> s
    days = span_sec / 86400.0

    total_return = eq[-1] / cap - 1.0
    growth = eq[-1] / cap
    monthly_return = _extrapolate(growth, SECONDS_PER_MONTH / span_sec)
    annual_return = _extrapolate(growth, SECONDS_PER_YEAR / span_sec)

    # per-bar simple returns for risk stats
    rets = np.diff(eq) / eq[:-1]
    rets = rets[np.isfinite(rets)]
    bars_per_year = SECONDS_PER_YEAR / bar_sec
    if rets.size and rets.std() > 0:
        vol_annual = float(rets.std(ddof=1) * math.sqrt(bars_per_year))
        sharpe = float(rets.mean() / rets.std(ddof=1) * math.sqrt(bars_per_year))
        downside = rets[rets < 0]
        dstd = downside.std(ddof=1) if downside.size > 1 else 0.0
        sortino = float(rets.mean() / dstd * math.sqrt(bars_per_year)) if dstd > 0 else float("inf")
    else:
        vol_annual = sharpe = 0.0
        sortino = 0.0

    max_dd, dd_bars = _drawdown(eq)
    dd_days = dd_bars * bar_sec / 86400.0
    calmar = float(annual_return / max_dd) if max_dd > 0 else float("inf")

    realized = float(res.realized[-1])
    # equity = capital + realized + unrealized, so unrealized falls out directly.
    unrealized = float(eq[-1] - cap - realized)

    # cycle stats from the trade log
    cycle_pnls = np.array([t.realized for t in res.trades if t.side in ("sell", "stop")], dtype=np.float64)
    n_cycles = res.n_sells
    win_rate = float((cycle_pnls > 0).mean()) if cycle_pnls.size else 0.0
    avg_profit = float(cycle_pnls.mean()) if cycle_pnls.size else 0.0

    traded_quote = float(sum(t.price * t.qty for t in res.trades if t.side in ("buy", "sell")))
    turnover = traded_quote / cap if cap else 0.0

    avg_exposure = float(np.mean(res.base_value / eq)) if n else 0.0
    time_in_market = float(np.mean(res.base_value > 1e-9)) if n else 0.0

    bh_return = res.buy_hold[-1] / cap - 1.0

    return Metrics(
        label=cfg.resolved_label(),
        bars=n,
        days=days,
        total_return=total_return,
        monthly_return=monthly_return,
        annual_return=annual_return,
        final_equity=float(eq[-1]),
        realized_pnl=realized,
        unrealized_pnl=unrealized,
        fees_paid=res.fees_paid,
        max_drawdown=max_dd,
        max_drawdown_days=dd_days,
        volatility_annual=vol_annual,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        n_buys=res.n_buys,
        n_sells=res.n_sells,
        n_cycles=n_cycles,
        n_recenters=res.n_recenters,
        n_stops=res.n_stops,
        bars_paused=res.bars_paused,
        n_trend_exits=res.n_trend_exits,
        core_position_pct=cfg.core_position_pct,
        cycles_per_day=n_cycles / days if days > 0 else 0.0,
        avg_profit_per_cycle=avg_profit,
        win_rate=win_rate,
        turnover=turnover,
        avg_exposure=avg_exposure,
        time_in_market=time_in_market,
        buy_hold_return=bh_return,
        excess_vs_buy_hold=total_return - bh_return,
        stopped=res.n_stops > 0,
    )


def metrics_table(m: Metrics) -> str:
    """Human-readable summary block."""
    pct = lambda x: f"{x * 100:+.2f}%"
    rows = [
        ("Label", m.label),
        ("Period", f"{m.bars} bars / {m.days:.1f} days"),
        ("", ""),
        ("Total return", pct(m.total_return)),
        ("Return / month", pct(m.monthly_return)),
        ("Return / year", pct(m.annual_return)),
        ("Final equity", f"{m.final_equity:,.2f}"),
        ("  realized pnl", f"{m.realized_pnl:,.2f}"),
        ("  unrealized pnl", f"{m.unrealized_pnl:,.2f}"),
        ("  fees paid", f"{m.fees_paid:,.2f}"),
        ("", ""),
        ("Max drawdown", f"{m.max_drawdown * 100:.2f}%  ({m.max_drawdown_days:.1f} days)"),
        ("Volatility (ann.)", pct(m.volatility_annual)),
        ("Sharpe", f"{m.sharpe:.2f}"),
        ("Sortino", f"{m.sortino:.2f}"),
        ("Calmar", f"{m.calmar:.2f}"),
        ("", ""),
        ("Grid cycles (sells)", f"{m.n_cycles}  ({m.cycles_per_day:.2f}/day)"),
        ("Buys / Sells", f"{m.n_buys} / {m.n_sells}"),
        ("Recenters / Stops", f"{m.n_recenters} / {m.n_stops}"),
        ("Trend filter", f"paused {m.bars_paused} bars / exits {m.n_trend_exits}"),
        ("Avg profit / cycle", f"{m.avg_profit_per_cycle:,.4f}"),
        ("Win rate", f"{m.win_rate * 100:.1f}%"),
        ("Turnover", f"{m.turnover:.1f}x"),
        ("Avg exposure", f"{m.avg_exposure * 100:.1f}%"),
        ("Time in market", f"{m.time_in_market * 100:.1f}%"),
        ("Core position", f"{m.core_position_pct * 100:.1f}%"),
        ("", ""),
        ("Buy & hold return", pct(m.buy_hold_return)),
        ("Excess vs B&H", pct(m.excess_vs_buy_hold)),
        ("Stop-loss hit", "YES" if m.stopped else "no"),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"{k.ljust(width)}  {v}" if k else "" for k, v in rows)
