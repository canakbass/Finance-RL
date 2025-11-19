"""Dataset utilities dedicated to the single-stock RL pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .config_prediction_single import SingleStockConfig, CONFIG
from .single_stock_features import build_feature_frame


@dataclass
class DatasetSplit:
    """Container object that feeds directly into the gym environment."""

    features: np.ndarray
    targets: np.ndarray
    closes: np.ndarray
    dates: np.ndarray

    @property
    def length(self) -> int:
        return len(self.targets)

    @property
    def feature_dim(self) -> int:
        return self.features.shape[1]


class SingleStockDataset:
    """Loads CSV data, engineers features, and returns standardized splits."""

    def __init__(self, config: SingleStockConfig = CONFIG):
        self.config = config
        self._feature_cols = list(config.feature_columns)
        self._data: pd.DataFrame | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def load(self) -> pd.DataFrame:
        path = Path(self.config.data_path)
        if not path.exists():
            raise FileNotFoundError(f"Stock data not found at {path}")

        raw = pd.read_csv(path, index_col=0, parse_dates=True)
        raw.columns = [self._normalize_column(col) for col in raw.columns]
        raw.index = pd.to_datetime(raw.index, utc=True)
        raw.index = raw.index.tz_convert(None)
        raw.sort_index(inplace=True)
        start = pd.Timestamp(self.config.start_date)
        end = pd.Timestamp(self.config.end_date)
        if start < raw.index[0]:
            start = raw.index[0]
        if end > raw.index[-1]:
            end = raw.index[-1]
        sliced = raw.loc[start:end]
        if sliced.empty:
            raise ValueError("Selected date range produced an empty dataframe")

        feature_frame = build_feature_frame(sliced)
        missing_cols = set(self._feature_cols) - set(feature_frame.columns)
        if missing_cols:
            raise ValueError(f"Feature builder missing columns: {sorted(missing_cols)}")

        if len(feature_frame) <= self.config.lookback_window + 10:
            raise ValueError("Not enough rows after feature engineering. Reduce lookback.")

        self._data = feature_frame
        return self._data

    def train_test_split(self) -> Tuple[DatasetSplit, DatasetSplit]:
        if self._data is None:
            self.load()
        assert self._data is not None

        total_rows = len(self._data)
        split_idx = int(total_rows * self.config.train_ratio)
        split_idx = max(split_idx, self.config.lookback_window + 10)
        if total_rows - split_idx <= self.config.lookback_window + 5:
            split_idx = total_rows - (self.config.lookback_window + 5)
        if split_idx <= self.config.lookback_window:
            raise ValueError("Train split too small for the configured lookback window")

        train_df = self._data.iloc[:split_idx].copy()
        test_df = self._data.iloc[split_idx:].copy()

        train_split = self._build_split(train_df, fit_scaler=True)
        test_split = self._build_split(test_df, fit_scaler=False)
        return train_split, test_split

    @staticmethod
    def _normalize_column(name: str) -> str:
        """Rename common OHLCV headers while leaving other columns intact."""

        cleaned = name.strip()
        mapped = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
        lower = cleaned.lower()
        if lower in mapped:
            return mapped[lower]
        return cleaned.title() if cleaned.islower() else cleaned

    def _build_split(self, df: pd.DataFrame, *, fit_scaler: bool) -> DatasetSplit:
        feats = df[self._feature_cols].values.astype(np.float32)
        if fit_scaler or self._mean is None or self._std is None:
            self._mean = feats.mean(axis=0)
            self._std = feats.std(axis=0)
            self._std[self._std == 0] = 1.0
        assert self._mean is not None and self._std is not None

        feats = (feats - self._mean) / self._std
        targets = df["target"].values.astype(np.float32)
        closes = df["close"].values.astype(np.float32)
        dates = df.index.to_numpy()
        return DatasetSplit(features=feats, targets=targets, closes=closes, dates=dates)
