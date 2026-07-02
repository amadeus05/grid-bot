"""Parameter sweep: run the grid backtest across a cartesian product of knobs.

Edit the GRID dict below (or pass --quick). Data is loaded once and reused for
every combination, so sweeping is cheap. Results are written to a CSV sorted by
the chosen objective, and the top rows are printed.

Usage:
    python sweep.py --env .env --objective monthly_return --out reports/sweep.csv
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace
from pathlib import Path

import pandas as pd

from gridbot.backtest import prepare_run
from gridbot.config import load_config
from gridbot.data import load_klines
from gridbot.engine import run_backtest
from gridbot.metrics import compute_metrics

# Parameter space to sweep. Each key maps to a list of values to try.
GRID = {
    "grid_type": ["geometric", "arithmetic"],
    "n_levels": [15, 30, 60],
    "range_pct": [0.15, 0.30, 0.50],
    "size_mode": ["equal_quote"],
    "stop_loss": [False, True],
    "recenter": [False, True],
    "trend_filter": [False, True],
    "core_position_pct": [0.0, 0.25],
    # To sweep ATR bounds, enable both lines:
    # "bounds_mode": ["atr"],
    # "atr_mult": [2.0, 3.0, 4.0],
}

QUICK = {
    "grid_type": ["geometric"],
    "n_levels": [20, 40],
    "range_pct": [0.30],
    "stop_loss": [False],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grid bot parameter sweep.")
    p.add_argument("--env", default=".env")
    p.add_argument("--out", default="reports/sweep.csv")
    p.add_argument("--objective", default="monthly_return",
                   help="Metric to sort by (e.g. monthly_return, calmar, sharpe)")
    p.add_argument("--quick", action="store_true", help="Use the small QUICK grid")
    p.add_argument("--top", type=int, default=15)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base = load_config(args.env)
    kl = load_klines(base)  # load once, reuse

    space = QUICK if args.quick else GRID
    keys = list(space.keys())
    combos = list(itertools.product(*(space[k] for k in keys)))
    print(f"Sweeping {len(combos)} combinations over {keys} ...")

    rows: list[dict] = []
    for i, values in enumerate(combos, 1):
        overrides = dict(zip(keys, values))
        cfg = replace(base, **overrides)
        try:
            trade_kl, grid = prepare_run(cfg, kl)
            res = run_backtest(trade_kl, cfg, grid, record_trades=False, history_klines=kl)
            m = compute_metrics(res)
        except Exception as exc:  # keep the sweep going, record the failure
            print(f"[{i}/{len(combos)}] {overrides} -> ERROR {exc}")
            continue
        row = {**overrides, **m.as_dict()}
        rows.append(row)
        print(f"[{i}/{len(combos)}] {overrides} -> "
              f"monthly={m.monthly_return*100:+.2f}% maxDD={m.max_drawdown*100:.1f}% "
              f"calmar={m.calmar:.2f} cycles={m.n_cycles}")

    if not rows:
        print("No successful runs.")
        return

    df = pd.DataFrame(rows)
    if args.objective in df.columns:
        df = df.sort_values(args.objective, ascending=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    cols = keys + ["monthly_return", "total_return", "max_drawdown", "calmar",
                   "sharpe", "n_cycles", "excess_vs_buy_hold", "stopped"]
    cols = [c for c in cols if c in df.columns]
    print(f"\nTop {args.top} by {args.objective}:")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df[cols].head(args.top).to_string(index=False))
    print(f"\nfull results -> {out}")


if __name__ == "__main__":
    main()
