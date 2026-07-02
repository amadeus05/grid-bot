# grid-opus — Bybit spot grid-bot backtester

A backtest-only grid trading simulator for Bybit **spot** data, focused on
metrics that explain *what happened and why*. No live trading, no order
placement — just an honest event-driven backtest.

## Pipeline

```
bybit_loader.py  ->  data/raw/kline/<tf>/<SYMBOL>.parquet  ->  gridbot backtest
```

1. **Download data** with your `bybit_loader.py`. For spot, set in its `.env`:
   ```
   SYMBOLS=BTCUSDT
   TIMEFRAME=1m
   BYBIT_CATEGORY=spot        # loader defaults to linear (futures)!
   DATASETS=kline             # funding/OI/premium don't exist for spot
   START_DATE=2024-01-01
   END_DATE=2024-07-01
   ```

2. **Configure** the backtest: `cp .env.example .env` and edit.

3. **Run one backtest:**
   ```
   python run_backtest.py --env .env --out reports/run
   ```
   Prints a metrics table; writes `reports/run.png` (price+grid+fills, equity vs
   buy&hold, cash/base composition, drawdown) and `reports/run.csv` (trade log).

4. **Sweep parameters:**
   ```
   python sweep.py --env .env --objective calmar --out reports/sweep.csv
   ```
   Loads data once, runs the cartesian product in `sweep.py:GRID`, writes a
   sorted CSV. Use `--quick` for a small grid.

## What the engine models

- **Grid geometry:** `geometric` or `arithmetic` spacing, `N_LEVELS` lines →
  `N_LEVELS-1` cells. Bounds from `manual`, `pct_around_start`, or
  `minmax_warmup`. For `minmax_warmup` the warmup bars are used **only** to set
  the bounds and are excluded from trading (entry = first post-warmup open) —
  no lookahead.
- **Sizing:** `equal_quote` or `equal_base`, solved so committed capital ==
  `CAPITAL`. Cells above the entry price are seeded with base at start (taker).
- **Fills (OHLC path model):** a limit buy fills when `low <= price`
  (at `min(open, price)`); a sell when `high >= price` (at `max(open, price)`).
  Intrabar path is `open→low→high→close` on up-bars and `open→high→low→close`
  on down-bars, so a cell can complete a full buy→sell cycle within one candle
  only when the candle's range actually supports it. ≤1 cycle/cell/candle.
  `FILL_ON_TOUCH=false` switches to conservative fills (price must trade
  strictly through the level, not just touch it).
- **Costs:** `MAKER_FEE` on grid limit fills, `TAKER_FEE` on the initial seed
  and the stop-loss liquidation.
- **Out-of-range:** *hold* by default (idle in cash above the band, hold the
  base bag below it). Enable `STOP_LOSS=true` to liquidate and halt on a
  breakdown below the lower bound (or `STOP_PRICE`).

## Metrics

All derived from the **mark-to-market equity curve** (cash + base@close), never
from realized PnL alone — so an unrealized "falling-knife" bag is always
visible. Reported per run:

- returns: total, **% / month**, % / year, final equity, realized vs unrealized
  split, fees paid
- risk: max drawdown (+duration), annual vol, Sharpe, Sortino, Calmar
- activity: grid cycles, cycles/day, avg profit/cycle, win rate, turnover,
  avg exposure, time in market
- benchmark: buy&hold return and excess vs buy&hold

## Reality check

A grid earns on volatility inside its band and **loses in trends** — a
downtrend leaves you holding an ever-larger base bag (unrealized loss) even
while realized PnL looks green. The 0–10%/month target is reachable on
range-bound regimes but is **not** month-in-month-out guaranteed; a trend
against the grid can erase it. Backtest results ≠ future results (fills,
slippage, and regime all differ live). This tool is for research, not a promise.

## Tests

```
python tests/test_engine.py
```
Validates accounting identities (`equity == cash + base_value ==
capital + realized + unrealized`), grid profitability on oscillation,
no-lookahead bounds, stop-loss halting, and fill-price bounds.

## Layout

```
gridbot/
  config.py     GridConfig dataclass + .env loader
  data.py       parquet -> numpy klines (ns-normalised for pandas 3.0)
  grid.py       grid lines + closed-form per-cell sizing
  engine.py     event loop, path-based fills, stop-loss
  metrics.py    equity-curve metrics
  report.py     text table + 4-panel matplotlib report + trade CSV
  backtest.py   config -> data -> grid -> engine -> metrics orchestration
run_backtest.py single run CLI
sweep.py        parameter grid search
tests/          synthetic self-tests
```

Requires: `pandas>=3`, `numpy`, `pyarrow`, `matplotlib`, `python-dotenv`.
