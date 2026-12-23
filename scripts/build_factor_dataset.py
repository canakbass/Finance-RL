"""Build a cross-sectional factor dataset for multiple tickers.

This script loads the preprocessed CSV files under ``data/stocks`` (or a custom
path), computes a collection of momentum/volatility/liquidity features plus
forward returns, and saves the result as a Parquet (and optional CSV) file.

Usage (from repo root):
    python scripts/build_factor_dataset.py --tickers AAPL,MSFT,NVDA,TSLA

The output file (default: ``data/factors.parquet``) contains the columns::

    date, ticker, feature_1, feature_2, ..., forward_return_[horizon]

These factors are later consumed by ``train_ranker.py`` to train a
supervised model that predicts next-day returns.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

# Allow importing project config defaults when script runs as standalone
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

try:
    from src.config_prediction import STOCKS as DEFAULT_STOCKS, DATA_DIR as DEFAULT_DATA_DIR
except Exception:  # pragma: no cover - fallback when config is missing
    DEFAULT_STOCKS = []
    DEFAULT_DATA_DIR = "data/stocks"


@dataclass(frozen=True)
class FactorConfig:
    tickers: Sequence[str]
    data_dir: Path
    horizons: Sequence[int]
    output_path: Path
    csv_path: Path | None
    min_history: int = 90  # drop periods with limited history for stable stats


MANDATORY_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _load_price_frame(symbol: str, data_dir: Path) -> pd.DataFrame:
    file_path = data_dir / f"{symbol}.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Data file for {symbol} not found: {file_path}. Run download_data.py first."
        )

    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    # yfinance tarihleri yaz/kış saatine göre farklı ofset taşır; tek biçime getir
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None).normalize()
    df.columns = [col.capitalize() for col in df.columns]
    missing = [col for col in MANDATORY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{symbol} is missing required columns: {missing}")

    df.sort_index(inplace=True)
    return df


def _compute_single_symbol_features(df: pd.DataFrame, horizons: Sequence[int]) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)

    close = df["Close"]
    volume = df["Volume"]

    feats["return_1d"] = close.pct_change(1)
    feats["return_5d"] = close.pct_change(5)
    feats["return_21d"] = close.pct_change(21)

    feats["volatility_5d"] = close.pct_change().rolling(5).std() * np.sqrt(252)
    feats["volatility_21d"] = close.pct_change().rolling(21).std() * np.sqrt(252)

    feats["volume_zscore_21"] = (volume - volume.rolling(21).mean()) / (volume.rolling(21).std() + 1e-9)

    momentum_window = 21
    feats["momentum_zscore_21"] = (
        close.pct_change(momentum_window) - close.pct_change(momentum_window).rolling(63).mean()
    ) / (close.pct_change(momentum_window).rolling(63).std() + 1e-9)

    feats["drawdown_63d"] = (close / close.rolling(63).max()) - 1.0

    feats["trend_strength_21"] = close.rolling(21).apply(_calc_trend_strength, raw=True)

    # Forward returns for supervised target(s)
    for h in horizons:
        feats[f"forward_return_{h}d"] = close.shift(-h) / close - 1.0

    feats = feats.dropna()
    return feats


def _calc_trend_strength(values: np.ndarray) -> float:
    if len(values) < 5:
        return 0.0
    x = np.arange(len(values))
    slope, _ = np.polyfit(x, values, 1)
    return float(slope / (values[0] + 1e-9))


def build_factor_frame(cfg: FactorConfig) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []

    for symbol in cfg.tickers:
        df = _load_price_frame(symbol, cfg.data_dir)
        if len(df) < cfg.min_history:
            print(f"⚠️  Skipping {symbol}: only {len(df)} rows (need ≥{cfg.min_history})")
            continue

        feats = _compute_single_symbol_features(df, cfg.horizons)
        feats = feats.assign(ticker=symbol).reset_index(names="date")
        rows.append(feats)

    if not rows:
        raise RuntimeError("No data frames were generated; check tickers and data availability.")

    factors = pd.concat(rows, ignore_index=True)
    factors.sort_values(["date", "ticker"], inplace=True)
    factors.reset_index(drop=True, inplace=True)
    return factors


def save_outputs(factors: pd.DataFrame, cfg: FactorConfig) -> None:
    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        factors.to_parquet(cfg.output_path, index=False)
        print(f"✅ Saved factors to {cfg.output_path}")
    except ImportError as err:
        fallback = cfg.output_path.with_suffix('.csv')
        factors.to_csv(fallback, index=False)
        print(
            "⚠️  pyarrow/fastparquet bulunamadı, CSV'ye düştüm: "
            f"{fallback} (detay: {err})"
        )

    if cfg.csv_path:
        cfg.csv_path.parent.mkdir(parents=True, exist_ok=True)
        factors.to_csv(cfg.csv_path, index=False)
        print(f"✅ Saved CSV snapshot to {cfg.csv_path}")

    summary = {
        "tickers": sorted(factors["ticker"].unique().tolist()),
        "rows": len(factors),
        "start": str(factors["date"].min().date()),
        "end": str(factors["date"].max().date()),
    }
    print("📊 Summary:", json.dumps(summary, indent=2))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build factor dataset for the ranker model.")
    parser.add_argument(
        "--tickers",
        type=str,
        default=",".join(DEFAULT_STOCKS) if DEFAULT_STOCKS else "",
        help="Comma-separated tickers. Defaults to STOCKS in config_prediction.py",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(REPO_ROOT / DEFAULT_DATA_DIR) if DEFAULT_DATA_DIR else str(REPO_ROOT / "data/stocks"),
        help="Directory containing per-ticker CSV files",
    )
    parser.add_argument(
        "--horizons",
        type=str,
        default="1,5,21",
        help="Comma-separated forward-return horizons (in trading days)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "data/factors.parquet"),
        help="Path to save the Parquet output",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Optional CSV output path for inspection",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        raise SystemExit("No tickers provided. Use --tickers or set STOCKS in config_prediction.py")

    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    if not horizons:
        raise SystemExit("At least one horizon is required")

    cfg = FactorConfig(
        tickers=tickers,
        data_dir=Path(args.data_dir),
        horizons=horizons,
        output_path=Path(args.output),
        csv_path=Path(args.csv) if args.csv else None,
    )

    print(f"🧱 Building factor dataset for {len(cfg.tickers)} tickers from {cfg.data_dir}...")
    factors = build_factor_frame(cfg)
    save_outputs(factors, cfg)


if __name__ == "__main__":
    main()
