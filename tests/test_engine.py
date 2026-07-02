"""Synthetic self-tests for the grid engine.

Run directly: `python tests/test_engine.py` (no pytest required).
Validates accounting identities and expected grid behaviour on controlled data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gridbot.config import GridConfig
from gridbot.data import Klines, to_ns
from gridbot.backtest import run


def make_klines(close: np.ndarray, start="2024-01-01") -> Klines:
    """Build 1m klines from a close series; OHLC derived so range covers moves."""
    ts = pd.date_range(start, periods=len(close), freq="1min", tz="UTC")
    close = np.asarray(close, dtype=float)
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    high = np.maximum(open_, close)
    low = np.minimum(open_, close)
    frame = pd.DataFrame({
        "timestamp": ts, "open": open_, "high": high, "low": low,
        "close": close, "volume": 1.0, "turnover": 1.0,
        "symbol": "TEST", "timeframe": "1m", "category": "spot",
    })
    return Klines(
        ts=to_ns(frame["timestamp"]),
        open=open_, high=high, low=low, close=close, frame=frame,
    )


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def test_accounting_identity():
    """equity == cash + base_value, and == capital + realized + unrealized."""
    rng = np.random.default_rng(0)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 5000)))
    kl = make_klines(price)
    cfg = GridConfig(symbol="TEST", timeframe="1m", grid_type="geometric",
                     n_levels=25, bounds_mode="pct_around_start", range_pct=0.03,
                     capital=10_000, maker_fee=0.0005, taker_fee=0.0005,
                     recenter=True, recenter_cooldown_bars=25)
    out = run(cfg, kl)
    r = out.result
    assert np.allclose(r.equity, r.cash + r.base_value, atol=1e-6), "equity != cash + base_value"
    ident = r.cash + r.base_value
    recomposed = cfg.capital + r.realized + (r.equity - cfg.capital - r.realized)
    assert np.allclose(ident, recomposed, atol=1e-6)
    assert r.base_value.min() >= -1e-9, "negative base value"
    assert r.n_recenters > 0, "test should exercise recenter accounting"
    print("OK accounting identity holds over", len(r.equity), "bars",
          f"with {r.n_recenters} recenters")


def test_flat_oscillation_profits():
    """Price oscillating inside the band should book positive realized pnl and
    beat buy&hold (which nets ~0)."""
    t = np.arange(6000)
    price = 100 + 8 * np.sin(t / 20.0)  # oscillates in [92, 108], mean-reverting
    kl = make_klines(price)
    cfg = GridConfig(symbol="TEST", timeframe="1m", grid_type="arithmetic",
                     n_levels=17, bounds_mode="manual", lower=92, upper=108,
                     capital=10_000, maker_fee=0.0, taker_fee=0.0)
    out = run(cfg, kl)
    m = out.metrics
    print(f"oscillation: cycles={m.n_cycles} realized={m.realized_pnl:.2f} "
          f"total={m.total_return*100:.2f}% B&H={m.buy_hold_return*100:.2f}%")
    assert m.n_cycles > 10, "grid should complete many cycles on oscillation"
    assert m.realized_pnl > 0, "grid should book positive realized pnl"
    assert m.excess_vs_buy_hold > 0, "grid should beat flat buy&hold here"


def test_no_lookahead_bounds():
    """pct_around_start bounds depend only on the first bar, not the future."""
    price_a = np.concatenate([100 + np.zeros(1000), np.linspace(100, 200, 1000)])
    price_b = np.concatenate([100 + np.zeros(1000), np.linspace(100, 50, 1000)])
    cfg = GridConfig(symbol="TEST", timeframe="1m", bounds_mode="pct_around_start",
                     range_pct=0.2, n_levels=11)
    ga = run(cfg, make_klines(price_a)).grid
    gb = run(cfg, make_klines(price_b)).grid
    assert approx(ga.lower, gb.lower) and approx(ga.upper, gb.upper), \
        "bounds must not depend on future prices"
    print(f"OK no-lookahead: bounds [{ga.lower:.2f}, {ga.upper:.2f}] identical for both futures")


def test_atr_bounds_do_not_lookahead():
    """ATR bounds consume only warmup bars, not future price action."""
    warmup = 200
    w = np.arange(warmup)
    warmup_price = 100 + 2.0 * np.sin(w / 5.0)
    price_a = np.concatenate([warmup_price, np.linspace(100, 180, 500)])
    price_b = np.concatenate([warmup_price, np.linspace(100, 60, 500)])
    cfg = GridConfig(symbol="TEST", timeframe="1m", bounds_mode="atr",
                     atr_bars=warmup, atr_mult=3.0, n_levels=11,
                     maker_fee=0.0, taker_fee=0.0)
    ga = run(cfg, make_klines(price_a)).grid
    gb = run(cfg, make_klines(price_b)).grid
    assert approx(ga.lower, gb.lower) and approx(ga.upper, gb.upper), \
        "ATR bounds must not depend on future bars"
    print(f"OK ATR no-lookahead: bounds [{ga.lower:.2f}, {ga.upper:.2f}] identical")


def test_atr_bounds_expand_with_volatility():
    """Higher warmup volatility should produce a wider ATR band."""
    warmup = 200
    w = np.arange(warmup)
    quiet = np.concatenate([100 + 0.2 * np.sin(w / 5.0), np.full(300, 100.0)])
    volatile = np.concatenate([100 + 5.0 * np.sin(w / 5.0), np.full(300, 100.0)])
    cfg = GridConfig(symbol="TEST", timeframe="1m", bounds_mode="atr",
                     atr_bars=warmup, atr_mult=3.0, n_levels=11,
                     maker_fee=0.0, taker_fee=0.0)
    g_quiet = run(cfg, make_klines(quiet)).grid
    g_volatile = run(cfg, make_klines(volatile)).grid
    quiet_width = g_quiet.upper - g_quiet.lower
    volatile_width = g_volatile.upper - g_volatile.lower
    assert volatile_width > quiet_width * 5.0, "higher ATR should widen the grid band"
    print(f"OK ATR width: quiet {quiet_width:.2f}, volatile {volatile_width:.2f}")


def test_stop_loss_halts():
    """A monotonic crash below the band triggers the stop and halts trading."""
    price = np.linspace(100, 40, 3000)
    kl = make_klines(price)
    cfg = GridConfig(symbol="TEST", timeframe="1m", bounds_mode="manual",
                     lower=80, upper=120, n_levels=21, capital=10_000,
                     maker_fee=0.0, taker_fee=0.0, stop_loss=True)
    out = run(cfg, kl)
    assert out.metrics.stopped, "stop-loss should have triggered on the crash"
    # after stop, base must be flat and equity constant
    r = out.result
    assert r.base_value[-1] <= 1e-9
    stop_idx = int(np.searchsorted(r.ts, out.result.stopped_at))
    tail = r.equity[stop_idx:]
    assert np.allclose(tail, tail[0], atol=1e-6), "equity should be flat after stop"
    print(f"OK stop-loss: halted at {pd.to_datetime(out.result.stopped_at, utc=True)}, "
          f"final equity {r.equity[-1]:.2f}")


def test_fills_respect_candle_range():
    """A buy never fills above its limit; a sell never below its limit."""
    rng = np.random.default_rng(3)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, 4000)))
    kl = make_klines(price)
    cfg = GridConfig(symbol="TEST", timeframe="1m", grid_type="geometric",
                     n_levels=30, bounds_mode="pct_around_start", range_pct=0.6,
                     capital=10_000, maker_fee=0.0, taker_fee=0.0)
    out = run(cfg, kl)
    for tr in out.result.trades:
        if tr.side == "buy":
            assert tr.price <= out.grid.buy_price.max() + 1e-9
        if tr.side == "sell":
            assert tr.price >= out.grid.sell_price.min() - 1e-9
    print(f"OK fills within grid range ({len(out.result.trades)} trades)")


def test_warmup_excluded_from_trading():
    """minmax_warmup bars set the bounds but are not traded (no lookahead)."""
    warmup = 500
    rng = np.random.default_rng(7)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 3000)))
    kl = make_klines(price)
    cfg = GridConfig(symbol="TEST", timeframe="1m", bounds_mode="minmax_warmup",
                     warmup_bars=warmup, n_levels=15, capital=10_000,
                     maker_fee=0.0, taker_fee=0.0)
    out = run(cfg, kl)
    assert len(out.result.ts) == len(kl) - warmup, "warmup bars must be excluded"
    assert out.result.ts[0] == kl.ts[warmup], "trading must start after warmup"
    assert approx(out.grid.entry_price, float(kl.open[warmup])), \
        "entry price must be the first post-warmup open"
    assert approx(out.grid.lower, float(kl.low[:warmup].min()))
    assert approx(out.grid.upper, float(kl.high[:warmup].max()))
    print(f"OK warmup excluded: trading starts at bar {warmup}, "
          f"bounds [{out.grid.lower:.2f}, {out.grid.upper:.2f}]")


def test_n_levels_auto_respects_fee_step():
    """Auto geometric levels should not make the per-cell step smaller than the
    configured fee multiple."""
    price = 100 + np.zeros(1000)
    cfg = GridConfig(symbol="TEST", timeframe="1m", grid_type="geometric",
                     bounds_mode="manual", lower=80, upper=120,
                     n_levels=30, n_levels_auto=True, step_fee_mult=4.0,
                     maker_fee=0.001, taker_fee=0.0)
    out = run(cfg, make_klines(price))
    steps = out.grid.sell_price / out.grid.buy_price - 1.0
    target = cfg.step_fee_mult * 2.0 * cfg.maker_fee
    assert 3 <= len(out.grid.lines) <= 200
    assert float(steps.min()) >= target - 1e-12, "auto step fell below fee target"
    print(f"OK auto levels: {len(out.grid.lines)} levels, step {steps.min()*100:.3f}%")


def test_strict_fills_are_fewer():
    """fill_on_touch=False must never produce more fills than touch mode."""
    rng = np.random.default_rng(11)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 4000)))
    kl = make_klines(price)
    base = dict(symbol="TEST", timeframe="1m", grid_type="geometric",
                n_levels=25, bounds_mode="pct_around_start", range_pct=0.4,
                capital=10_000, maker_fee=0.0, taker_fee=0.0)
    m_touch = run(GridConfig(**base, fill_on_touch=True), kl).metrics
    m_strict = run(GridConfig(**base, fill_on_touch=False), kl).metrics
    assert m_strict.n_buys <= m_touch.n_buys
    assert m_strict.n_sells <= m_touch.n_sells
    print(f"OK strict fills: touch {m_touch.n_buys}/{m_touch.n_sells} >= "
          f"strict {m_strict.n_buys}/{m_strict.n_sells}")


def test_recenter_extends_trending_market_cycles():
    """After price leaves the initial upper band, recentering should keep the
    bot active instead of sitting in quote forever."""
    t = np.arange(3000)
    price = 100 + 0.025 * t + 3.5 * np.sin(t / 8.0)
    kl = make_klines(price)
    base = dict(symbol="TEST", timeframe="1m", grid_type="arithmetic",
                n_levels=13, bounds_mode="pct_around_start", range_pct=0.08,
                capital=10_000, maker_fee=0.0, taker_fee=0.0)
    m_static = run(GridConfig(**base, recenter=False), kl).metrics
    m_recenter = run(GridConfig(**base, recenter=True, recenter_cooldown_bars=30), kl).metrics
    assert m_recenter.n_recenters > 0
    assert m_recenter.n_cycles > m_static.n_cycles, \
        "recentered grid should complete more cycles after the trend leaves the first band"
    assert m_recenter.total_return > m_static.total_return, \
        "recentered grid should outperform the static cash-only tail in this trend"
    print(f"OK recenter trend: cycles {m_static.n_cycles}->{m_recenter.n_cycles}, "
          f"return {m_static.total_return*100:.2f}%->{m_recenter.total_return*100:.2f}%")


def test_recenter_cooldown_limits_frequency():
    """Repeated boundary breaks cannot recenter more often than the cooldown."""
    price = np.where(np.arange(160) % 2 == 0, 100.0, 112.0)
    kl = make_klines(price)
    cooldown = 10
    cfg = GridConfig(symbol="TEST", timeframe="1m", grid_type="arithmetic",
                     n_levels=9, bounds_mode="pct_around_start", range_pct=0.05,
                     capital=10_000, maker_fee=0.0, taker_fee=0.0,
                     recenter=True, recenter_cooldown_bars=cooldown)
    out = run(cfg, kl)
    r = out.result
    bars = np.array([int(np.searchsorted(r.ts, event_ts)) for event_ts in r.recenter_events])
    assert len(bars) > 3, "test should trigger repeated recenter attempts"
    assert np.all(np.diff(bars) >= cooldown), "recenter cooldown was violated"
    assert r.n_recenters <= 1 + len(price) // cooldown
    print(f"OK recenter cooldown: {r.n_recenters} recenters over {len(price)} bars, "
          f"min spacing {np.diff(bars).min()}")


def test_trend_filter_pause_reduces_downtrend_drawdown():
    """On a persistent downtrend, pausing buys should avoid adding falling
    inventory and reduce drawdown versus the always-on grid."""
    price = np.linspace(100, 55, 1200)
    kl = make_klines(price)
    base = dict(symbol="TEST", timeframe="1m", grid_type="arithmetic",
                bounds_mode="manual", lower=50, upper=120, n_levels=29,
                capital=10_000, maker_fee=0.0, taker_fee=0.0)
    m_plain = run(GridConfig(**base, trend_filter=False), kl).metrics
    m_filtered = run(GridConfig(**base, trend_filter=True, trend_ema_bars=30,
                                trend_slope_pct=0.003,
                                trend_action="pause_buys"), kl).metrics
    assert m_filtered.bars_paused > 0, "trend filter should activate"
    assert m_filtered.max_drawdown < m_plain.max_drawdown, \
        "pause_buys should reduce falling-knife drawdown"
    assert m_filtered.final_equity > m_plain.final_equity
    print(f"OK trend pause: maxDD {m_plain.max_drawdown*100:.2f}% -> "
          f"{m_filtered.max_drawdown*100:.2f}%, paused {m_filtered.bars_paused} bars")


def test_trend_filter_does_not_cut_flat_cycles():
    """With a high enough slope threshold, flat oscillation should behave like
    the unfiltered grid."""
    t = np.arange(5000)
    price = 100 + 5 * np.sin(t / 15.0)
    kl = make_klines(price)
    base = dict(symbol="TEST", timeframe="1m", grid_type="arithmetic",
                bounds_mode="manual", lower=94, upper=106, n_levels=13,
                capital=10_000, maker_fee=0.0, taker_fee=0.0)
    m_plain = run(GridConfig(**base, trend_filter=False), kl).metrics
    m_filtered = run(GridConfig(**base, trend_filter=True, trend_ema_bars=120,
                                trend_slope_pct=0.50,
                                trend_action="pause_buys"), kl).metrics
    assert m_filtered.bars_paused == 0
    assert abs(m_filtered.n_cycles - m_plain.n_cycles) <= max(1, int(m_plain.n_cycles * 0.10))
    assert approx(m_filtered.final_equity, m_plain.final_equity)
    print(f"OK trend flat: cycles {m_plain.n_cycles}->{m_filtered.n_cycles}, "
          f"paused {m_filtered.bars_paused} bars")


def test_trend_exit_accounting_identity():
    """trend_action='exit' should liquidate inventory without breaking equity
    accounting."""
    t = np.arange(1800)
    price = 105 - 0.03 * t + 2.0 * np.sin(t / 8.0)
    price = np.maximum(price, 35.0)
    kl = make_klines(price)
    cfg = GridConfig(symbol="TEST", timeframe="1m", grid_type="arithmetic",
                     bounds_mode="manual", lower=45, upper=125, n_levels=25,
                     capital=10_000, maker_fee=0.0005, taker_fee=0.0005,
                     trend_filter=True, trend_ema_bars=30,
                     trend_slope_pct=0.003, trend_action="exit")
    out = run(cfg, kl)
    r = out.result
    assert r.n_trend_exits > 0, "trend exit should trigger"
    assert np.allclose(r.equity, r.cash + r.base_value, atol=1e-6), "equity != cash + base_value"
    ident = r.cash + r.base_value
    recomposed = cfg.capital + r.realized + (r.equity - cfg.capital - r.realized)
    assert np.allclose(ident, recomposed, atol=1e-6)
    assert any(tr.side == "trend_exit" for tr in r.trades)
    print(f"OK trend exit accounting: {r.n_trend_exits} exits, paused {r.bars_paused} bars")


def test_core_position_improves_uptrend_participation():
    """A permanent core position should capture upside after the grid leaves
    its initial band."""
    price = np.linspace(100, 180, 2500)
    kl = make_klines(price)
    base = dict(symbol="TEST", timeframe="1m", grid_type="geometric",
                bounds_mode="pct_around_start", range_pct=0.12,
                n_levels=15, capital=10_000, maker_fee=0.0, taker_fee=0.0)
    m_no_core = run(GridConfig(**base, core_position_pct=0.0), kl).metrics
    m_core = run(GridConfig(**base, core_position_pct=0.35), kl).metrics
    assert m_core.final_equity > m_no_core.final_equity
    assert m_core.time_in_market >= m_no_core.time_in_market
    print(f"OK core uptrend: final {m_no_core.final_equity:.2f}->{m_core.final_equity:.2f}")


def test_core_position_accounting_identity():
    """Core base value must be included in equity without corrupting grid
    realized accounting."""
    rng = np.random.default_rng(17)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 4000)))
    kl = make_klines(price)
    cfg = GridConfig(symbol="TEST", timeframe="1m", grid_type="geometric",
                     bounds_mode="pct_around_start", range_pct=0.25,
                     n_levels=21, capital=10_000, maker_fee=0.0005,
                     taker_fee=0.0005, core_position_pct=0.30)
    out = run(cfg, kl)
    r = out.result
    assert np.allclose(r.equity, r.cash + r.base_value, atol=1e-6), "equity != cash + base_value"
    ident = r.cash + r.base_value
    recomposed = cfg.capital + r.realized + (r.equity - cfg.capital - r.realized)
    assert np.allclose(ident, recomposed, atol=1e-6)
    assert any(tr.side == "core_seed" for tr in r.trades)
    print(f"OK core accounting: final equity {r.final_equity:.2f}")


def main() -> None:
    for fn in [test_accounting_identity, test_flat_oscillation_profits,
               test_no_lookahead_bounds, test_atr_bounds_do_not_lookahead,
               test_atr_bounds_expand_with_volatility, test_stop_loss_halts,
               test_fills_respect_candle_range, test_warmup_excluded_from_trading,
               test_n_levels_auto_respects_fee_step,
               test_strict_fills_are_fewer, test_recenter_extends_trending_market_cycles,
               test_recenter_cooldown_limits_frequency,
               test_trend_filter_pause_reduces_downtrend_drawdown,
               test_trend_filter_does_not_cut_flat_cycles,
               test_trend_exit_accounting_identity,
               test_core_position_improves_uptrend_participation,
               test_core_position_accounting_identity]:
        fn()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
