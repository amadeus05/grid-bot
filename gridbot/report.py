"""Text and matplotlib reports for a single backtest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .engine import BacktestResult
from .metrics import Metrics, metrics_table


def trades_dataframe(res: BacktestResult) -> pd.DataFrame:
    if not res.trades:
        return pd.DataFrame(columns=["timestamp", "side", "price", "qty", "fee", "cell", "realized"])
    df = pd.DataFrame([t.__dict__ for t in res.trades])
    df["timestamp"] = pd.to_datetime(df["ts"], utc=True)
    return df[["timestamp", "side", "price", "qty", "fee", "cell", "realized"]]


def save_trades_csv(res: BacktestResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trades_dataframe(res).to_csv(path, index=False)
    return path


def plot_report(res: BacktestResult, m: Metrics, path: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    idx = pd.to_datetime(res.ts, utc=True)
    eq = res.equity
    cap = res.initial_capital

    fig, axes = plt.subplots(4, 1, figsize=(13, 15), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 2, 2]})

    # --- 1. price + grid lines + fills -------------------------------------
    ax = axes[0]
    ax.plot(idx, res.price, color="#222", lw=0.8, label="close")
    for line in res.grid.lines:
        ax.axhline(line, color="#bbb", lw=0.4, zorder=0)
    ax.axhline(res.grid.lower, color="#c0392b", lw=1.0, ls="--", label="lower")
    ax.axhline(res.grid.upper, color="#27ae60", lw=1.0, ls="--", label="upper")

    df = trades_dataframe(res)
    buys = df[df.side == "buy"]
    sells = df[df.side == "sell"]
    ax.scatter(buys.timestamp, buys.price, s=8, marker="^", color="#2980b9", alpha=0.5, label=f"buys ({len(buys)})")
    ax.scatter(sells.timestamp, sells.price, s=8, marker="v", color="#e67e22", alpha=0.5, label=f"sells ({len(sells)})")
    for j, stopped_at in enumerate(res.stop_events):
        ax.axvline(pd.to_datetime(stopped_at, utc=True), color="red", lw=1.2,
                   label="stop-loss" if j == 0 else None)
    for j, recentered_at in enumerate(res.recenter_events):
        ax.axvline(pd.to_datetime(recentered_at, utc=True), color="#16a085", lw=0.9, ls=":",
                   label="recenter" if j == 0 else None)
    ax.set_ylabel("price")
    ax.set_title(f"{m.label}  |  monthly {m.monthly_return*100:+.2f}%  total {m.total_return*100:+.2f}%  "
                 f"maxDD {m.max_drawdown*100:.1f}%  vs B&H {m.excess_vs_buy_hold*100:+.2f}%")
    ax.legend(loc="upper left", fontsize=8, ncol=3)

    # --- 2. equity vs buy & hold -------------------------------------------
    ax = axes[1]
    ax.plot(idx, eq, color="#2c3e50", lw=1.0, label="grid equity")
    ax.plot(idx, res.buy_hold, color="#95a5a6", lw=1.0, ls="--", label="buy & hold")
    ax.axhline(cap, color="#7f8c8d", lw=0.6, ls=":")
    ax.set_ylabel("equity")
    ax.legend(loc="upper left", fontsize=8)

    # --- 3. equity decomposition: cash vs base value -----------------------
    ax = axes[2]
    ax.fill_between(idx, 0, res.cash, color="#27ae60", alpha=0.35, label="cash (quote)")
    ax.fill_between(idx, res.cash, res.cash + res.base_value, color="#2980b9", alpha=0.35, label="base value")
    ax.plot(idx, res.realized + cap, color="#8e44ad", lw=0.9, label="capital + realized pnl")
    ax.set_ylabel("composition")
    ax.legend(loc="upper left", fontsize=8, ncol=3)

    # --- 4. drawdown --------------------------------------------------------
    ax = axes[3]
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1.0) * 100
    ax.fill_between(idx, dd, 0, color="#c0392b", alpha=0.4)
    ax.set_ylabel("drawdown %")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def print_report(res: BacktestResult, m: Metrics) -> None:
    print("=" * 60)
    print(metrics_table(m))
    print("=" * 60)
