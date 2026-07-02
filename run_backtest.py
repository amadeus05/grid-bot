"""Run a single grid backtest from a .env config and write a report.

Usage:
    python run_backtest.py --env .env --out reports/run

Outputs:
    <out>.png   - price/grid/fills, equity vs buy&hold, composition, drawdown
    <out>.csv   - full trade log
    and a metrics summary printed to stdout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from gridbot.backtest import run
from gridbot.config import load_config
from gridbot.report import plot_report, print_report, save_trades_csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grid bot backtest (Bybit spot).")
    p.add_argument("--env", default=".env", help="Path to .env config")
    p.add_argument("--out", default="reports/run", help="Output path prefix (no extension)")
    p.add_argument("--no-plot", action="store_true", help="Skip the PNG report")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.env)
    out = run(cfg)

    print_report(out.result, out.metrics)
    print(f"grid: {cfg.grid_type} {cfg.n_levels} lines  "
          f"[{out.grid.lower:.6g} .. {out.grid.upper:.6g}]  entry={out.grid.entry_price:.6g}")

    csv_path = save_trades_csv(out.result, f"{args.out}.csv")
    print(f"trades -> {csv_path}")
    if not args.no_plot:
        png_path = plot_report(out.result, out.metrics, f"{args.out}.png")
        print(f"report -> {png_path}")


if __name__ == "__main__":
    main()
