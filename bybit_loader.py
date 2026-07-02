from __future__ import annotations

import argparse
import asyncio
import math
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from dotenv import load_dotenv


BYBIT_BASE_URL = "https://api.bybit.com"
KLINE_ENDPOINT = "/v5/market/kline"
PREMIUM_INDEX_ENDPOINT = "/v5/market/premium-index-price-kline"
OPEN_INTEREST_ENDPOINT = "/v5/market/open-interest"
FUNDING_HISTORY_ENDPOINT = "/v5/market/funding/history"
INSTRUMENTS_INFO_ENDPOINT = "/v5/market/instruments-info"
MAX_KLINES_PER_REQUEST = 1000
MAX_OPEN_INTEREST_PER_REQUEST = 200
MAX_FUNDING_PER_REQUEST = 200
FUNDING_INTERVAL_MS = 8 * 60 * 60 * 1000
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RESET = "\033[0m"
DEFAULT_DATASETS = ["kline", "premium_index", "open_interest", "funding"]
OPEN_INTEREST_INTERVALS = {
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}

INTERVAL_ALIASES = {
    "1": ("1", "1m", 60_000),
    "1m": ("1", "1m", 60_000),
    "3": ("3", "3m", 180_000),
    "3m": ("3", "3m", 180_000),
    "5": ("5", "5m", 300_000),
    "5m": ("5", "5m", 300_000),
    "15": ("15", "15m", 900_000),
    "15m": ("15", "15m", 900_000),
    "30": ("30", "30m", 1_800_000),
    "30m": ("30", "30m", 1_800_000),
    "60": ("60", "1h", 3_600_000),
    "1h": ("60", "1h", 3_600_000),
    "120": ("120", "2h", 7_200_000),
    "2h": ("120", "2h", 7_200_000),
    "240": ("240", "4h", 14_400_000),
    "4h": ("240", "4h", 14_400_000),
    "360": ("360", "6h", 21_600_000),
    "6h": ("360", "6h", 21_600_000),
    "720": ("720", "12h", 43_200_000),
    "12h": ("720", "12h", 43_200_000),
    "d": ("D", "1d", 86_400_000),
    "1d": ("D", "1d", 86_400_000),
    "w": ("W", "1w", 604_800_000),
    "1w": ("W", "1w", 604_800_000),
    "m": ("M", "1M", 2_592_000_000),
    "1mo": ("M", "1M", 2_592_000_000),
    "1M": ("M", "1M", 2_592_000_000),
}


@dataclass(frozen=True)
class Interval:
    bybit: str
    folder: str
    millis: int


@dataclass(frozen=True)
class Config:
    symbols: list[str]
    intervals: list[Interval]
    datasets: list[str]
    start_ms: int
    end_ms: int
    category: str
    output_dir: Path
    concurrency: int
    requests_per_second: float
    retries: int
    timeout_seconds: float


@dataclass(frozen=True)
class Chunk:
    dataset: str
    endpoint: str
    symbol: str
    interval: Interval | None
    start_ms: int
    end_ms: int
    cursor: str | None = None


class AsyncRateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self._min_interval = 1.0 / requests_per_second if requests_per_second > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next_at = 0.0

    async def wait(self) -> None:
        if self._min_interval <= 0:
            return

        async with self._lock:
            now = time.monotonic()
            if now < self._next_at:
                await asyncio.sleep(self._next_at - now)
                now = time.monotonic()
            self._next_at = now + self._min_interval


class ProgressLogger:
    def __init__(self, total: int) -> None:
        self.total = total
        self.started_at = time.monotonic()

    def log_done(self, done: int, chunk: Chunk, rows_count: int) -> None:
        elapsed = max(0.001, time.monotonic() - self.started_at)
        jobs_per_second = done / elapsed
        remaining = max(0, self.total - done)
        eta_seconds = remaining / jobs_per_second if jobs_per_second > 0 else 0.0
        percent = (done / self.total * 100) if self.total else 100.0
        print(
            f"[{done:>5}/{self.total:<5} {percent:6.2f}%] "
            f"{chunk_label(chunk):<34} rows={rows_count:<5} "
            f"range={format_date_ms(chunk.start_ms)}..{format_date_ms(chunk.end_ms)} "
            f"speed={jobs_per_second:5.2f} job/s eta={format_duration(eta_seconds)}",
            flush=True,
        )


def chunk_label(chunk: Chunk) -> str:
    timeframe = chunk.interval.folder if chunk.interval else "funding"
    return f"{chunk.dataset}/{chunk.symbol}/{timeframe}"


def format_date_ms(value: int) -> str:
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def parse_datetime_ms(value: str | None, default_now: bool = False) -> int:
    if not value or not value.strip():
        if default_now:
            return int(datetime.now(tz=timezone.utc).timestamp() * 1000)
        raise ValueError("Date value is empty")

    cleaned = value.strip().replace("T", " ")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"

    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def parse_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def env_bool(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def parse_interval(value: str) -> Interval:
    key = value.strip()
    alias = INTERVAL_ALIASES.get(key) or INTERVAL_ALIASES.get(key.lower())
    if not alias:
        supported = ", ".join(sorted({item[1] for item in INTERVAL_ALIASES.values()}))
        raise ValueError(f"Unsupported timeframe '{value}'. Supported: {supported}")
    bybit, folder, millis = alias
    return Interval(bybit=bybit, folder=folder, millis=millis)


def unique_intervals(values: list[str]) -> list[Interval]:
    result: list[Interval] = []
    seen: set[str] = set()
    for value in values:
        interval = parse_interval(value)
        if interval.folder not in seen:
            seen.add(interval.folder)
            result.append(interval)
    return result


def parse_datasets(value: str | None) -> list[str]:
    aliases = {
        "kline": "kline",
        "klines": "kline",
        "candles": "kline",
        "premium": "premium_index",
        "premium-index": "premium_index",
        "premium_index": "premium_index",
        "open-interest": "open_interest",
        "open_interest": "open_interest",
        "oi": "open_interest",
        "funding-rate": "funding",
        "funding_rate": "funding",
        "funding": "funding",
        "all": "all",
    }
    raw_items = parse_list(value) or DEFAULT_DATASETS
    datasets: list[str] = []
    seen: set[str] = set()

    for item in raw_items:
        key = aliases.get(item.strip().lower())
        if not key:
            supported = ", ".join(DEFAULT_DATASETS)
            raise ValueError(f"Unsupported DATASETS value '{item}'. Supported: all, {supported}")
        if key == "all":
            for dataset in DEFAULT_DATASETS:
                if dataset not in seen:
                    seen.add(dataset)
                    datasets.append(dataset)
            continue
        if key not in seen:
            seen.add(key)
            datasets.append(key)

    return datasets


def filter_datasets_by_env(datasets: list[str]) -> list[str]:
    disabled_by_env = {
        "premium_index": not env_bool("LOAD_PREMIUM_INDEX", True),
        "open_interest": not env_bool("LOAD_OPEN_INTEREST", True),
        "funding": not env_bool("LOAD_FUNDING", True),
    }
    return [dataset for dataset in datasets if not disabled_by_env.get(dataset, False)]


def load_config(env_path: Path) -> Config:
    load_dotenv(env_path)

    symbols = [symbol.upper() for symbol in parse_list(os.getenv("SYMBOLS"))]
    if not symbols:
        raise ValueError("SYMBOLS must contain at least one Bybit symbol")

    timeframe_values = parse_list(os.getenv("TIMEFRAMES"))
    timeframe_values.extend(parse_list(os.getenv("TIMEFRAME")))
    timeframe_values.extend(parse_list(os.getenv("HTF")))
    intervals = unique_intervals(timeframe_values)
    if not intervals:
        raise ValueError("Set TIMEFRAME, TIMEFRAMES or HTF in .env")

    start_ms = parse_datetime_ms(os.getenv("START_DATE"))
    end_ms = parse_datetime_ms(os.getenv("END_DATE"), default_now=True)
    if end_ms <= start_ms:
        raise ValueError("END_DATE must be later than START_DATE")

    return Config(
        symbols=symbols,
        intervals=intervals,
        datasets=filter_datasets_by_env(parse_datasets(os.getenv("DATASETS"))),
        start_ms=start_ms,
        end_ms=end_ms,
        category=os.getenv("BYBIT_CATEGORY", "linear").strip(),
        output_dir=Path(os.getenv("OUTPUT_DIR", "data/raw")),
        concurrency=max(1, int(os.getenv("BYBIT_CONCURRENCY", "8"))),
        requests_per_second=max(0.1, float(os.getenv("BYBIT_RPS", "8"))),
        retries=max(1, int(os.getenv("BYBIT_RETRIES", "8"))),
        timeout_seconds=max(1.0, float(os.getenv("BYBIT_TIMEOUT", "20"))),
    )


def build_chunks(config: Config) -> list[Chunk]:
    chunks: list[Chunk] = []
    for dataset in config.datasets:
        if dataset in {"kline", "premium_index"}:
            endpoint = KLINE_ENDPOINT if dataset == "kline" else PREMIUM_INDEX_ENDPOINT
            for interval in config.intervals:
                step_ms = interval.millis * MAX_KLINES_PER_REQUEST
                for symbol in config.symbols:
                    start_ms = config.start_ms
                    while start_ms < config.end_ms:
                        end_ms = min(config.end_ms - 1, start_ms + step_ms - 1)
                        chunks.append(
                            Chunk(
                                dataset=dataset,
                                endpoint=endpoint,
                                symbol=symbol,
                                interval=interval,
                                start_ms=start_ms,
                                end_ms=end_ms,
                            )
                        )
                        start_ms = end_ms + 1

        if dataset == "open_interest":
            for interval in config.intervals:
                if interval.folder not in OPEN_INTEREST_INTERVALS:
                    print(f"Skipping open_interest for unsupported interval {interval.folder}")
                    continue
                step_ms = interval.millis * MAX_OPEN_INTEREST_PER_REQUEST
                for symbol in config.symbols:
                    start_ms = config.start_ms
                    while start_ms < config.end_ms:
                        end_ms = min(config.end_ms - 1, start_ms + step_ms - 1)
                        chunks.append(
                            Chunk(
                                dataset=dataset,
                                endpoint=OPEN_INTEREST_ENDPOINT,
                                symbol=symbol,
                                interval=interval,
                                start_ms=start_ms,
                                end_ms=end_ms,
                            )
                        )
                        start_ms = end_ms + 1

        if dataset == "funding":
            for symbol in config.symbols:
                chunks.append(
                    Chunk(
                        dataset=dataset,
                        endpoint=FUNDING_HISTORY_ENDPOINT,
                        symbol=symbol,
                        interval=None,
                        start_ms=config.start_ms,
                        end_ms=config.end_ms - 1,
                    )
                )
    return chunks


def chunk_group_key(chunk: Chunk) -> tuple[str, str, str]:
    folder = chunk.interval.folder if chunk.interval else ""
    return chunk.dataset, chunk.symbol, folder


def timestamp_ms_values(frame: pd.DataFrame) -> set[int]:
    if frame.empty or "timestamp" not in frame.columns:
        return set()
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce").dropna()
    values = timestamps.astype("int64")
    if "ns" in str(timestamps.dtype):
        values = values // 1_000_000
    return set(values.astype("int64").tolist())


def read_existing_frame(output_path: Path) -> pd.DataFrame:
    if not output_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(output_path)
    except Exception as exc:
        print(f"{YELLOW}WARNING could not read existing data {output_path}: {exc}{RESET}", flush=True)
        return pd.DataFrame()


def existing_frame_in_range(frame: pd.DataFrame, start_ms: int, end_ms: int) -> pd.DataFrame:
    if frame.empty or "timestamp" not in frame.columns:
        return pd.DataFrame()
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    start_ts = pd.to_datetime(start_ms, unit="ms", utc=True)
    end_ts = pd.to_datetime(end_ms, unit="ms", utc=True)
    return frame[timestamps.ge(start_ts) & timestamps.lt(end_ts)]


def log_existing_data(config: Config, chunks: list[Chunk], existing_frames: dict[Path, pd.DataFrame]) -> None:
    seen_paths: set[Path] = set()
    for chunk in chunks:
        output_path = output_path_for(config, chunk.dataset, chunk.symbol, chunk.interval)
        if output_path in seen_paths:
            continue
        seen_paths.add(output_path)

        frame = existing_frame_in_range(existing_frames[output_path], config.start_ms, config.end_ms)
        label = chunk.interval.folder if chunk.interval else "funding"
        if frame.empty:
            print(f"{YELLOW}No existing data: {chunk.dataset}/{chunk.symbol}/{label}{RESET}", flush=True)
            continue

        timestamps = pd.to_datetime(frame["timestamp"], utc=True)
        print(
            f"{GREEN}Existing data: {chunk.dataset}/{chunk.symbol}/{label} "
            f"rows={len(frame)} range={timestamps.min()}..{timestamps.max()}{RESET}",
            flush=True,
        )


def missing_chunks(config: Config, chunks: list[Chunk]) -> list[Chunk]:
    existing_frames: dict[Path, pd.DataFrame] = {}
    existing_timestamps: dict[Path, set[int]] = {}
    for chunk in chunks:
        output_path = output_path_for(config, chunk.dataset, chunk.symbol, chunk.interval)
        if output_path not in existing_frames:
            existing_frames[output_path] = read_existing_frame(output_path)
            existing_timestamps[output_path] = timestamp_ms_values(
                existing_frame_in_range(existing_frames[output_path], config.start_ms, config.end_ms)
            )

    log_existing_data(config, chunks, existing_frames)

    result: list[Chunk] = []
    skipped = 0
    for chunk in chunks:
        output_path = output_path_for(config, chunk.dataset, chunk.symbol, chunk.interval)
        missing = missing_chunks_for_existing_timestamps(chunk, existing_timestamps[output_path])
        if not missing:
            skipped += 1
            continue
        result.extend(missing)

    if skipped:
        print(f"{GREEN}Skipped {skipped} fully existing jobs.{RESET}", flush=True)
    if result:
        print(f"{YELLOW}Need to load {len(result)} missing jobs.{RESET}", flush=True)
    return result


def missing_chunks_for_existing_timestamps(chunk: Chunk, existing_timestamps: set[int]) -> list[Chunk]:
    if not existing_timestamps:
        return [chunk]

    interval_ms = FUNDING_INTERVAL_MS if chunk.dataset == "funding" else chunk.interval.millis if chunk.interval else None
    if interval_ms is None:
        return [chunk]

    expected_timestamps = range(chunk.start_ms, chunk.end_ms + 1, interval_ms)
    missing_timestamps = [timestamp for timestamp in expected_timestamps if timestamp not in existing_timestamps]
    if not missing_timestamps:
        return []

    missing: list[Chunk] = []
    range_start = missing_timestamps[0]
    previous = missing_timestamps[0]
    for timestamp in missing_timestamps[1:]:
        if timestamp != previous + interval_ms:
            missing.append(chunk_for_missing_range(chunk, range_start, previous, interval_ms))
            range_start = timestamp
        previous = timestamp
    missing.append(chunk_for_missing_range(chunk, range_start, previous, interval_ms))
    return missing


def chunk_for_missing_range(chunk: Chunk, start_ms: int, last_timestamp_ms: int, interval_ms: int) -> Chunk:
    return Chunk(
        dataset=chunk.dataset,
        endpoint=chunk.endpoint,
        symbol=chunk.symbol,
        interval=chunk.interval,
        start_ms=start_ms,
        end_ms=min(chunk.end_ms, last_timestamp_ms + interval_ms - 1),
        cursor=chunk.cursor,
    )


async def fetch_chunk(
    client: httpx.AsyncClient,
    limiter: AsyncRateLimiter,
    semaphore: asyncio.Semaphore,
    config: Config,
    chunk: Chunk,
) -> tuple[Chunk, list[Any]]:
    if chunk.dataset == "funding":
        return chunk, await fetch_funding_history(client, limiter, semaphore, config, chunk)

    params = build_params(config, chunk)

    for attempt in range(config.retries):
        try:
            async with semaphore:
                await limiter.wait()
                response = await client.get(chunk.endpoint, params=params)

            if response.status_code == 429:
                await sleep_for_retry(response, attempt)
                continue

            response.raise_for_status()
            payload = response.json()
            ret_code = payload.get("retCode")
            if ret_code == 0:
                return chunk, payload.get("result", {}).get("list", [])

            if ret_code in {10006, 10016, 10000}:
                await sleep_for_retry(response, attempt)
                continue

            raise RuntimeError(f"Bybit error for {chunk.dataset} {chunk.symbol}: {payload}")
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt == config.retries - 1:
                raise RuntimeError(f"Network error for {chunk.dataset} {chunk.symbol}: {exc}") from exc
            await sleep_for_retry(None, attempt)

    raise RuntimeError(f"Retries exhausted for {chunk.dataset} {chunk.symbol}")


async def request_json(
    client: httpx.AsyncClient,
    limiter: AsyncRateLimiter,
    semaphore: asyncio.Semaphore,
    config: Config,
    endpoint: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    for attempt in range(config.retries):
        try:
            async with semaphore:
                await limiter.wait()
                response = await client.get(endpoint, params=params)

            if response.status_code == 429:
                await sleep_for_retry(response, attempt)
                continue

            response.raise_for_status()
            payload = response.json()
            ret_code = payload.get("retCode")
            if ret_code == 0:
                return payload

            if ret_code in {10006, 10016, 10000}:
                await sleep_for_retry(response, attempt)
                continue

            raise RuntimeError(f"Bybit error for {endpoint}: {payload}")
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt == config.retries - 1:
                raise RuntimeError(f"Network error for {endpoint}: {exc}") from exc
            await sleep_for_retry(None, attempt)

    raise RuntimeError(f"Retries exhausted for {endpoint}")


async def fetch_funding_history(
    client: httpx.AsyncClient,
    limiter: AsyncRateLimiter,
    semaphore: asyncio.Semaphore,
    config: Config,
    chunk: Chunk,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    end_ms = chunk.end_ms

    while end_ms > chunk.start_ms:
        payload = await request_json(
            client,
            limiter,
            semaphore,
            config,
            FUNDING_HISTORY_ENDPOINT,
            {
                "category": config.category,
                "symbol": chunk.symbol,
                "startTime": chunk.start_ms,
                "endTime": end_ms,
                "limit": MAX_FUNDING_PER_REQUEST,
            },
        )
        page = payload.get("result", {}).get("list", [])
        if not page:
            break

        rows.extend(page)
        oldest_ms = min(int(item["fundingRateTimestamp"]) for item in page)
        if oldest_ms <= chunk.start_ms or len(page) < MAX_FUNDING_PER_REQUEST:
            break
        end_ms = oldest_ms - 1

    return rows


def build_params(config: Config, chunk: Chunk) -> dict[str, Any]:
    if chunk.dataset in {"kline", "premium_index"}:
        if not chunk.interval:
            raise ValueError("Kline dataset requires interval")
        return {
            "category": config.category,
            "symbol": chunk.symbol,
            "interval": chunk.interval.bybit,
            "start": chunk.start_ms,
            "end": chunk.end_ms,
            "limit": MAX_KLINES_PER_REQUEST,
        }

    if chunk.dataset == "open_interest":
        if not chunk.interval:
            raise ValueError("Open interest dataset requires interval")
        params: dict[str, Any] = {
            "category": config.category,
            "symbol": chunk.symbol,
            "intervalTime": OPEN_INTEREST_INTERVALS[chunk.interval.folder],
            "startTime": chunk.start_ms,
            "endTime": chunk.end_ms,
            "limit": MAX_OPEN_INTEREST_PER_REQUEST,
        }
        if chunk.cursor:
            params["cursor"] = chunk.cursor
        return params

    if chunk.dataset == "funding":
        return {
            "category": config.category,
            "symbol": chunk.symbol,
            "startTime": chunk.start_ms,
            "endTime": chunk.end_ms,
            "limit": MAX_FUNDING_PER_REQUEST,
        }

    raise ValueError(f"Unsupported dataset {chunk.dataset}")


async def sleep_for_retry(response: httpx.Response | None, attempt: int) -> None:
    reset_header = response.headers.get("X-Bapi-Limit-Reset-Timestamp") if response else None
    if reset_header and reset_header.isdigit():
        reset_ms = int(reset_header)
        now_ms = int(time.time() * 1000)
        delay = max(0.2, (reset_ms - now_ms) / 1000)
    else:
        delay = min(30.0, 0.5 * math.pow(2, attempt))

    await asyncio.sleep(delay + random.uniform(0.0, 0.25))


def kline_rows_to_frame(rows: list[list[str]], symbol: str, interval: Interval, category: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "turnover",
                "symbol",
                "timeframe",
                "category",
            ]
        )

    frame = pd.DataFrame(
        rows,
        columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"],
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"].astype("int64"), unit="ms", utc=True)
    for column in ["open", "high", "low", "close", "volume", "turnover"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["symbol"] = symbol
    frame["timeframe"] = interval.folder
    frame["category"] = category
    return frame


def premium_rows_to_frame(rows: list[list[str]], symbol: str, interval: Interval, category: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "symbol", "timeframe", "category"]
        )

    frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"].astype("int64"), unit="ms", utc=True)
    for column in ["open", "high", "low", "close"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["symbol"] = symbol
    frame["timeframe"] = interval.folder
    frame["category"] = category
    return frame


def open_interest_rows_to_frame(
    rows: list[dict[str, Any]],
    symbol: str,
    interval: Interval,
    category: str,
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["timestamp", "open_interest", "symbol", "timeframe", "category"])

    frame = pd.DataFrame(rows)
    frame = frame.rename(columns={"openInterest": "open_interest"})
    frame["timestamp"] = pd.to_datetime(frame["timestamp"].astype("int64"), unit="ms", utc=True)
    frame["open_interest"] = pd.to_numeric(frame["open_interest"], errors="coerce")
    frame["symbol"] = symbol
    frame["timeframe"] = interval.folder
    frame["category"] = category
    return frame[["timestamp", "open_interest", "symbol", "timeframe", "category"]]


def funding_rows_to_frame(rows: list[dict[str, Any]], symbol: str, category: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["timestamp", "funding_rate", "symbol", "category"])

    frame = pd.DataFrame(rows)
    frame = frame.rename(columns={"fundingRateTimestamp": "timestamp", "fundingRate": "funding_rate"})
    frame["timestamp"] = pd.to_datetime(frame["timestamp"].astype("int64"), unit="ms", utc=True)
    frame["funding_rate"] = pd.to_numeric(frame["funding_rate"], errors="coerce")
    frame["symbol"] = symbol
    frame["category"] = category
    return frame[["timestamp", "funding_rate", "symbol", "category"]]


def normalized_frame(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    if frame.empty:
        return frame

    frame = (
        frame.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    start_ts = pd.to_datetime(config.start_ms, unit="ms", utc=True)
    end_ts = pd.to_datetime(config.end_ms, unit="ms", utc=True)
    return frame[(frame["timestamp"] >= start_ts) & (frame["timestamp"] < end_ts)]


def merged_with_existing(output_path: Path, new_frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    existing_frame = read_existing_frame(output_path)
    if existing_frame.empty:
        return normalized_frame(new_frame, config)
    if new_frame.empty:
        return normalized_frame(existing_frame, config)
    return normalized_frame(pd.concat([existing_frame, new_frame], ignore_index=True), config)


def validate_frame(
    frame: pd.DataFrame,
    dataset: str,
    symbol: str,
    interval: Interval | None,
    output_path: Path,
) -> None:
    if frame.empty:
        print(f"{YELLOW}WARNING empty data: {output_path}{RESET}", flush=True)
        return

    timestamps = frame["timestamp"]
    duplicate_count = int(timestamps.duplicated().sum())
    diffs = timestamps.diff().dropna()
    non_increasing = int((diffs <= pd.Timedelta(0)).sum())
    problems: list[str] = []

    if duplicate_count:
        problems.append(f"duplicates={duplicate_count}")
    if non_increasing:
        problems.append(f"non_chronological_steps={non_increasing}")

    expected_step = expected_step_for(dataset, interval, diffs)
    if expected_step is not None and not diffs.empty:
        gap_mask = diffs != expected_step
        gap_count = int(gap_mask.sum())
        if gap_count:
            examples = format_gap_examples(timestamps, diffs, gap_mask, expected_step)
            problems.append(f"wrong_interval_or_gaps={gap_count}; examples: {examples}")

    if problems:
        print(f"{RED}DATA GAP/CHECK FAILED {output_path}: {'; '.join(problems)}{RESET}", flush=True)
    else:
        label = interval.folder if interval else "funding"
        print(
            f"{GREEN}OK chronological {dataset}/{symbol}/{label}: "
            f"{len(frame)} rows, {timestamps.iloc[0]} -> {timestamps.iloc[-1]}{RESET}",
            flush=True,
        )


def expected_step_for(dataset: str, interval: Interval | None, diffs: pd.Series) -> pd.Timedelta | None:
    if dataset in {"kline", "premium_index", "open_interest"}:
        if not interval:
            return None
        return pd.Timedelta(milliseconds=interval.millis)

    if dataset == "funding":
        return infer_regular_step(diffs)

    return None


def infer_regular_step(diffs: pd.Series) -> pd.Timedelta | None:
    if diffs.empty:
        return None

    counts = diffs.value_counts()
    if counts.empty:
        return None
    return counts.index[0]


def format_gap_examples(
    timestamps: pd.Series,
    diffs: pd.Series,
    gap_mask: pd.Series,
    expected_step: pd.Timedelta,
    limit: int = 5,
) -> str:
    examples: list[str] = []
    timestamp_values = timestamps.reset_index(drop=True)
    diff_values = diffs.reset_index(drop=True)
    gap_values = gap_mask.reset_index(drop=True)

    for position, actual_step in diff_values[gap_values].head(limit).items():
        previous_timestamp = timestamp_values.iloc[position]
        current_timestamp = timestamp_values.iloc[position + 1]
        missing_count = max(0, int(actual_step / expected_step) - 1) if expected_step > pd.Timedelta(0) else 0
        examples.append(
            f"{previous_timestamp} -> {current_timestamp} "
            f"actual={actual_step} expected={expected_step} missing~{missing_count}"
        )
    return " | ".join(examples)


def output_path_for(config: Config, dataset: str, symbol: str, interval: Interval | None) -> Path:
    if dataset == "kline":
        if not interval:
            raise ValueError("Kline output requires interval")
        return config.output_dir / dataset / interval.folder / f"{symbol}.parquet"
    if dataset in {"premium_index", "open_interest"}:
        if not interval:
            raise ValueError(f"{dataset} output requires interval")
        return config.output_dir / dataset / interval.folder / f"{symbol}.parquet"
    if dataset == "funding":
        return config.output_dir / dataset / f"{symbol}.parquet"
    raise ValueError(f"Unsupported dataset {dataset}")


def rows_to_frame(config: Config, dataset: str, symbol: str, interval: Interval | None, rows: list[Any]) -> pd.DataFrame:
    if dataset == "kline":
        if not interval:
            raise ValueError("Kline rows require interval")
        return kline_rows_to_frame(rows, symbol=symbol, interval=interval, category=config.category)
    if dataset == "premium_index":
        if not interval:
            raise ValueError("Premium index rows require interval")
        return premium_rows_to_frame(rows, symbol=symbol, interval=interval, category=config.category)
    if dataset == "open_interest":
        if not interval:
            raise ValueError("Open interest rows require interval")
        return open_interest_rows_to_frame(rows, symbol=symbol, interval=interval, category=config.category)
    if dataset == "funding":
        return funding_rows_to_frame(rows, symbol=symbol, category=config.category)
    raise ValueError(f"Unsupported dataset {dataset}")


def write_parquet(config: Config, dataset: str, symbol: str, interval: Interval | None, rows: list[Any]) -> Path:
    output_path = output_path_for(config, dataset, symbol, interval)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    new_frame = rows_to_frame(config, dataset, symbol, interval, rows)
    frame = merged_with_existing(output_path, new_frame, config)
    frame.to_parquet(output_path, index=False)
    validate_frame(frame, dataset, symbol, interval, output_path)
    return output_path


async def download(config: Config) -> None:
    chunks = missing_chunks(config, build_chunks(config))
    grouped_rows: dict[tuple[str, str, str], list[Any]] = {}
    grouped_intervals: dict[tuple[str, str, str], Interval | None] = {}
    for chunk in chunks:
        key = chunk_group_key(chunk)
        grouped_rows.setdefault(key, [])
        grouped_intervals[key] = chunk.interval

    limiter = AsyncRateLimiter(config.requests_per_second)
    semaphore = asyncio.Semaphore(config.concurrency)
    limits = httpx.Limits(max_connections=config.concurrency, max_keepalive_connections=config.concurrency)

    print(
        f"Loading {', '.join(config.datasets)} for {len(config.symbols)} symbols, "
        f"{len(config.intervals)} timeframes, {len(chunks)} jobs at <= {config.requests_per_second:g} rps..."
    )
    if not chunks:
        print(f"{GREEN}All requested data already exists locally. Nothing to download.{RESET}", flush=True)
        return

    async with httpx.AsyncClient(base_url=BYBIT_BASE_URL, timeout=config.timeout_seconds, limits=limits) as client:
        progress = ProgressLogger(len(chunks))
        tasks = [fetch_chunk(client, limiter, semaphore, config, chunk) for chunk in chunks]
        for index, task in enumerate(asyncio.as_completed(tasks), start=1):
            chunk, rows = await task
            grouped_rows[chunk_group_key(chunk)].extend(rows)
            progress.log_done(index, chunk, len(rows))

    print("Writing parquet files...")
    for (dataset, symbol, folder), rows in grouped_rows.items():
        path = write_parquet(config, dataset, symbol, grouped_intervals[(dataset, symbol, folder)], rows)
        print(f"Wrote {len(rows):>6} raw rows -> {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast Bybit V5 kline downloader to parquet files.")
    parser.add_argument("--env", default=".env", help="Path to .env config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.env))
    asyncio.run(download(config))


if __name__ == "__main__":
    main()
