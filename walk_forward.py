"""Walk-forward evaluation: the honest test of a grid parameter search.

Procedure
---------
Roll a train/test window across the whole history:

    |==== train (in-sample) ====|==== test (OOS) ====|
                                 |==== train ========|==== test ====|
                                                      ...

On each *train* window we run the parameter sweep and pick the best config by an
objective (default Calmar). We then apply that frozen config to the *next* test
window - data the optimiser never saw - and stitch those out-of-sample segments
into one continuous equity curve (capital compounds across windows).

The gap between the in-sample score you selected on and the out-of-sample score
you actually got is the "overfitting tax": how much of the backtest was real
edge versus curve-fitting to noise.

Usage:
    python walk_forward.py --env .env --train-days 60 --test-days 30 --objective calmar
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from gridbot.backtest import prepare_run
from gridbot.config import GridConfig, load_config
from gridbot.data import Klines, load_klines, to_ns
from gridbot.engine import run_backtest
from gridbot.metrics import Metrics, compute_metrics

SelectionMode = Literal["best", "rank", "neighbors"]
TrainCandidate = tuple[dict, Metrics]
ParamSpace = dict[str, list]

# Parameter space searched on every train window (geometric only: sweep showed
# spacing type barely matters on BTC). Keep it compact so walk-forward is fast.
PARAM_SPACE = {
    "grid_type": ["geometric"],
    "n_levels": [15, 30, 60],
    "range_pct": [0.15, 0.30, 0.50],
    # "bounds_mode": ["atr"],  # optional ATR bounds experiment; disabled by default
    # "atr_mult": [2.0, 3.0, 4.0],
    "stop_loss": [False, True],
}


def _param_space(args: argparse.Namespace) -> ParamSpace:
    space = {key: list(values) for key, values in PARAM_SPACE.items()}
    if args.sweep_recenter:
        space["recenter"] = [False, True]
    if args.sweep_trend_filter:
        space["trend_filter"] = [False, True]
    if args.sweep_core:
        space["core_position_pct"] = [0.0, 0.25, 0.50]
    return space


def _slice(kl: Klines, start_ns: int, end_ns: int) -> Klines:
    """Sub-view of klines in [start_ns, end_ns) without reloading from disk."""
    lo = int(np.searchsorted(kl.ts, start_ns, "left"))
    hi = int(np.searchsorted(kl.ts, end_ns, "left"))
    return kl.slice(lo, hi)


def _run(cfg: GridConfig, kl: Klines) -> Metrics:
    trade_kl, grid = prepare_run(cfg, kl)
    res = run_backtest(trade_kl, cfg, grid, record_trades=False, history_klines=kl)
    return compute_metrics(res)


def _collect_train_candidates(
    base: GridConfig,
    train: Klines,
    param_space: ParamSpace,
    min_cycles: int,
    max_train_dd: float | None,
) -> list[TrainCandidate]:
    keys = list(param_space.keys())
    candidates: list[TrainCandidate] = []
    for values in itertools.product(*(param_space[k] for k in keys)):
        overrides = dict(zip(keys, values))
        cfg = replace(base, **overrides)
        try:
            m = _run(cfg, train)
        except Exception:
            continue
        if m.stopped or m.n_cycles < min_cycles:
            continue
        if max_train_dd is not None and m.max_drawdown > max_train_dd:
            continue
        candidates.append((overrides, m))
    return candidates


def _select_best(candidates: list[TrainCandidate], objective: str) -> TrainCandidate:
    scored = [(getattr(m, objective), overrides, m) for overrides, m in candidates]
    scored = [(score, overrides, m) for score, overrides, m in scored if np.isfinite(score)]
    if not scored:
        raise RuntimeError("no valid config on train window")
    _, overrides, m = max(scored, key=lambda item: item[0])
    return overrides, m


def _select_rank(candidates: list[TrainCandidate], objective: str) -> TrainCandidate:
    del objective
    rank_metrics = ("calmar", "sharpe", "monthly_return")
    rank_sums = np.zeros(len(candidates), dtype=np.float64)
    for metric_name in rank_metrics:
        order = sorted(
            range(len(candidates)),
            key=lambda idx: getattr(candidates[idx][1], metric_name),
            reverse=True,
        )
        for rank, idx in enumerate(order, start=1):
            rank_sums[idx] += rank
    best_idx = int(np.argmin(rank_sums / len(rank_metrics)))
    return candidates[best_idx]


def _select_neighbors(candidates: list[TrainCandidate], objective: str) -> TrainCandidate:
    numeric_keys = ("n_levels", "range_pct")
    value_steps = {
        key: sorted({overrides[key] for overrides, _ in candidates if key in overrides})
        for key in numeric_keys
    }

    best_score = -np.inf
    best_candidate: TrainCandidate | None = None
    for overrides, m in candidates:
        scores = [getattr(m, objective)]
        for other_overrides, other_m in candidates:
            if other_overrides is overrides:
                continue
            if _is_grid_neighbor(overrides, other_overrides, value_steps):
                scores.append(getattr(other_m, objective))
        finite_scores = [score for score in scores if np.isfinite(score)]
        if not finite_scores:
            continue
        smoothed = float(np.mean(finite_scores))
        if smoothed > best_score:
            best_score = smoothed
            best_candidate = (overrides, m)

    if best_candidate is None:
        raise RuntimeError("no valid config on train window")
    return best_candidate


def _is_grid_neighbor(a: dict, b: dict, value_steps: dict[str, list]) -> bool:
    changed_numeric = 0
    for key in set(a) | set(b):
        if a.get(key) == b.get(key):
            continue
        if key not in value_steps:
            return False
        values = value_steps[key]
        try:
            ia = values.index(a.get(key))
            ib = values.index(b.get(key))
        except ValueError:
            return False
        if abs(ia - ib) != 1:
            return False
        changed_numeric += 1
    return changed_numeric == 1


def _best_on_train(
    base: GridConfig,
    train: Klines,
    param_space: ParamSpace,
    objective: str,
    selection: SelectionMode,
    min_cycles: int,
    max_train_dd: float | None,
) -> tuple[dict, Metrics]:
    candidates = _collect_train_candidates(base, train, param_space, min_cycles, max_train_dd)
    if not candidates:
        raise RuntimeError("no valid config on train window")
    if selection == "best":
        return _select_best(candidates, objective)
    if selection == "rank":
        return _select_rank(candidates, objective)
    if selection == "neighbors":
        return _select_neighbors(candidates, objective)
    raise ValueError(f"unknown selection {selection!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Walk-forward grid evaluation.")
    p.add_argument("--env", default=".env")
    p.add_argument("--symbol", default=None, help="Override SYMBOL from the env file")
    p.add_argument("--train-days", type=int, default=60)
    p.add_argument("--test-days", type=int, default=30)
    p.add_argument("--objective", default="calmar")
    p.add_argument("--selection", choices=["best", "rank", "neighbors"], default="best",
                   help="Train-window selection strategy: single objective, rank average, or smoothed neighbors")
    p.add_argument("--min-cycles", type=int, default=5,
                   help="Exclude train configs with fewer completed cycles")
    p.add_argument("--max-train-dd-pct", type=float, default=None,
                   help="Exclude train configs whose max drawdown exceeds this percent")
    p.add_argument("--sweep-recenter", action="store_true",
                   help="Include recenter=[False, True] in the train parameter space")
    p.add_argument("--sweep-trend-filter", action="store_true",
                   help="Include trend_filter=[False, True] in the train parameter space")
    p.add_argument("--sweep-core", action="store_true",
                   help="Include core_position_pct=[0, 0.25, 0.50] in the train parameter space")
    p.add_argument("--out", default="reports/walk_forward.csv")
    p.add_argument("--equity-out", default="reports/walk_forward_equity.csv",
                   help="Where to dump the stitched OOS equity curve (for monthly_table.py)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base = load_config(args.env)
    # ignore any date slice in .env; walk-forward manages its own windows
    base = replace(base, start=None, end=None)
    if args.symbol:
        base = replace(base, symbol=args.symbol.upper())
    kl = load_klines(base)
    param_space = _param_space(args)

    day_ns = 86_400_000_000_000
    train_ns = args.train_days * day_ns
    test_ns = args.test_days * day_ns
    t0, t_end = int(kl.ts[0]), int(kl.ts[-1])

    print(f"Data {pd.to_datetime(t0, utc=True).date()} .. {pd.to_datetime(t_end, utc=True).date()} "
          f"({len(kl):,} bars)  train={args.train_days}d test={args.test_days}d "
          f"obj={args.objective} selection={args.selection} "
          f"min_cycles={args.min_cycles} max_train_dd={args.max_train_dd_pct}\n")
    print(f"PARAM_SPACE keys={list(param_space)} combinations="
          f"{np.prod([len(v) for v in param_space.values()])}\n")

    rows: list[dict] = []
    oos_equity_segments: list[np.ndarray] = []
    oos_ts_segments: list[np.ndarray] = []
    capital = base.capital

    train_start = t0
    win = 0
    while train_start + train_ns + test_ns <= t_end + day_ns:
        train_end = train_start + train_ns
        test_end = min(train_end + test_ns, t_end + 1)

        train = _slice(kl, train_start, train_end)
        test = _slice(kl, train_end, test_end)
        if len(train) < 100 or len(test) < 100:
            break

        max_train_dd = None if args.max_train_dd_pct is None else args.max_train_dd_pct / 100.0
        overrides, m_is = _best_on_train(
            base, train, param_space, args.objective, args.selection,
            args.min_cycles, max_train_dd,
        )

        # apply the frozen, in-sample-best config to the OOS window with the
        # capital carried over from previous windows (compounding)
        cfg_oos = replace(base, capital=capital, **overrides)
        oos_kl, grid = prepare_run(cfg_oos, test)
        res = run_backtest(oos_kl, cfg_oos, grid, record_trades=False, history_klines=test)
        m_oos = compute_metrics(res)

        oos_equity_segments.append(res.equity)
        oos_ts_segments.append(res.ts)
        capital = float(res.equity[-1])  # compound into next window

        win += 1
        d_is = pd.to_datetime(train_start, utc=True).date()
        d_oos = pd.to_datetime(train_end, utc=True).date()
        print(f"[win {win:>2}] train {d_is} -> pick {overrides}")
        print(f"          IS  {args.objective}={getattr(m_is, args.objective):+.2f} "
              f"monthly={m_is.monthly_return*100:+.2f}%")
        print(f"          OOS {d_oos}  monthly={m_oos.monthly_return*100:+.2f}% "
              f"maxDD={m_oos.max_drawdown*100:.1f}% vsB&H={m_oos.excess_vs_buy_hold*100:+.2f}% "
              f"equity->{capital:,.0f}")

        rows.append({
            "window": win, "selection": args.selection,
            "min_cycles": args.min_cycles,
            "max_train_dd_pct": args.max_train_dd_pct,
            "train_start": d_is, "test_start": d_oos, **overrides,
            "is_objective": getattr(m_is, args.objective),
            "is_monthly": m_is.monthly_return,
            "is_maxdd": m_is.max_drawdown,
            "oos_monthly": m_oos.monthly_return,
            "oos_total": m_oos.total_return,
            "oos_maxdd": m_oos.max_drawdown,
            "oos_vs_bh": m_oos.excess_vs_buy_hold,
            "oos_cycles": m_oos.n_cycles,
            "oos_end_equity": capital,
        })
        train_start = train_end  # step forward by one test window

    if not rows:
        print("Not enough data for a single train+test window.")
        return

    # --- stitched out-of-sample summary ------------------------------------
    eq = np.concatenate(oos_equity_segments)
    ts = np.concatenate(oos_ts_segments)
    total_ret = eq[-1] / base.capital - 1.0
    span_days = (ts[-1] - ts[0]) / 1e9 / 86400.0
    monthly = (eq[-1] / base.capital) ** (30.4375 / span_days) - 1.0 if span_days > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    maxdd = float((1 - eq / peak).max())

    # continuous buy&hold benchmark over the same OOS span, for the monthly table
    bh_slice = _slice(kl, int(ts[0]), int(ts[-1]) + 1)
    bh_units = base.capital / float(bh_slice.open[0])
    bh_curve = bh_units * bh_slice.close

    equity_out = Path(args.equity_out)
    equity_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "timestamp": pd.to_datetime(ts, utc=True),
        "equity": eq,
        "buy_hold": np.interp(ts, bh_slice.ts, bh_curve),
    }).to_csv(equity_out, index=False)

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    is_mean = df["is_monthly"].mean() * 100
    oos_mean = df["oos_monthly"].mean() * 100
    print("\n" + "=" * 64)
    print(f"WALK-FORWARD OUT-OF-SAMPLE (stitched, {win} windows, {span_days:.0f} days)")
    print("=" * 64)
    print(f"  selection              {args.selection}")
    print(f"  train constraints      min_cycles={args.min_cycles}  max_train_dd={args.max_train_dd_pct}")
    print(f"  OOS total return       {total_ret*100:+.2f}%")
    print(f"  OOS return / month     {monthly*100:+.2f}%")
    print(f"  OOS max drawdown       {maxdd*100:.2f}%")
    print(f"  OOS end equity         {eq[-1]:,.2f}  (from {base.capital:,.0f})")
    print(f"  windows OOS-positive   {(df.oos_monthly>0).sum()}/{win}")
    print(f"  windows beat B&H       {(df.oos_vs_bh>0).sum()}/{win}")
    print("-" * 64)
    print(f"  mean IS  monthly       {is_mean:+.2f}%   (what the optimiser promised)")
    print(f"  mean OOS monthly       {oos_mean:+.2f}%   (what you actually got)")
    print(f"  overfitting tax        {is_mean - oos_mean:+.2f} pp  (mean IS - mean OOS)")
    print("-" * 64)
    summary = pd.DataFrame([{
        "selection": args.selection,
        "min_cycles": args.min_cycles,
        "max_train_dd_pct": args.max_train_dd_pct,
        "oos_monthly": monthly,
        "oos_maxdd": maxdd,
        "overfitting_tax_pp": is_mean - oos_mean,
    }])
    with pd.option_context("display.width", 120, "display.max_columns", 10):
        print(summary.to_string(index=False, formatters={
            "oos_monthly": lambda x: f"{x * 100:+.2f}%",
            "oos_maxdd": lambda x: f"{x * 100:.2f}%",
            "overfitting_tax_pp": lambda x: f"{x:+.2f}",
        }))
    print("=" * 64)
    print(f"full results -> {out}")
    print(f"equity curve -> {equity_out}  (feed to monthly_table.py)")


if __name__ == "__main__":
    main()
