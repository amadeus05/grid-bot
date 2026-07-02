"""Monthly breakdown table from a saved equity curve (walk_forward.py --equity-out
or any CSV with columns: timestamp, equity[, buy_hold]).

Usage:
    python monthly_table.py --equity reports/walk_forward_equity.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Monthly return table from an equity curve.")
    p.add_argument("--equity", default="reports/walk_forward_equity.csv")
    p.add_argument("--out", default="reports/monthly_table.csv")
    return p.parse_args()


def monthly_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()

    month_end = df.resample("ME").last()
    month_start_eq = df.resample("ME").first()["equity"]

    # true start-of-month equity = previous month's close (carries compounding
    # correctly even if a month has no bars at its very first instant)
    prev_close = month_end["equity"].shift(1)
    prev_close.iloc[0] = df["equity"].iloc[0]
    start_eq = prev_close

    # within-month max drawdown, computed on the actual bar path (not month-end only)
    peak_running = df["equity"].cummax()
    dd_running = 1.0 - df["equity"] / peak_running
    monthly_maxdd = dd_running.resample("ME").max()

    out = pd.DataFrame({
        "start_equity": start_eq,
        "end_equity": month_end["equity"],
        "return_pct": (month_end["equity"] / start_eq - 1.0) * 100,
        "max_drawdown_pct": monthly_maxdd * 100,
    })

    if "buy_hold" in df.columns:
        bh_end = month_end["buy_hold"]
        bh_prev = bh_end.shift(1)
        bh_prev.iloc[0] = df["buy_hold"].iloc[0]
        out["buy_hold_pct"] = (bh_end / bh_prev - 1.0) * 100
        out["excess_pp"] = out["return_pct"] - out["buy_hold_pct"]

    out.index = out.index.strftime("%Y-%m")
    out.index.name = "month"
    return out.dropna(how="all", subset=["return_pct"])


def print_table(df: pd.DataFrame) -> None:
    cols = df.columns.tolist()
    header = f"{'month':<9}" + "".join(f"{c:>16}" for c in cols)
    print(header)
    print("-" * len(header))
    for month, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if "pct" in c or "pp" in c:
                cells.append(f"{v:+15.2f}%")
            else:
                cells.append(f"{v:16,.2f}")
        print(f"{month:<9}" + "".join(cells))
    print("-" * len(header))

    n = len(df)
    win = int((df["return_pct"] > 0).sum())
    avg = df["return_pct"].mean()
    med = df["return_pct"].median()
    best = df["return_pct"].max()
    worst = df["return_pct"].min()
    print(f"months: {n}   positive: {win}/{n} ({win/n*100:.0f}%)   "
          f"avg={avg:+.2f}%   median={med:+.2f}%   best={best:+.2f}%   worst={worst:+.2f}%")
    if "excess_pp" in df.columns:
        beat = int((df["excess_pp"] > 0).sum())
        print(f"beat buy&hold: {beat}/{n} months   avg excess={df['excess_pp'].mean():+.2f}pp")


def main() -> None:
    args = parse_args()
    path = Path(args.equity)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run walk_forward.py first (it writes --equity-out), "
            f"or point --equity at any CSV with timestamp,equity[,buy_hold] columns."
        )
    df = pd.read_csv(path)
    table = monthly_breakdown(df)
    print_table(table)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)
    print(f"\nfull table -> {out}")


if __name__ == "__main__":
    main()
