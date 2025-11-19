"""Feature engineering helpers for the single-stock pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD
from ta.volatility import AverageTrueRange, BollingerBands


REQUIRED_COLUMNS = {"Open", "High", "Low", "Close", "Volume"}


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature DataFrame with a `target` (next-day pct change)."""

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"].astype(float)

    feat = pd.DataFrame(index=df.index.copy())

    feat["return_1d"] = close.pct_change()
    feat["return_5d"] = close.pct_change(periods=5)
    feat["return_10d"] = close.pct_change(periods=10)
    feat["log_return_1d"] = np.log(close).diff()
    feat["volatility_10d"] = feat["return_1d"].rolling(window=10).std()

    rsi = RSIIndicator(close=close, window=14)
    feat["rsi_14"] = rsi.rsi() / 100.0

    macd = MACD(close=close)
    feat["macd"] = macd.macd()
    feat["macd_signal"] = macd.macd_signal()

    stoch = StochasticOscillator(high=high, low=low, close=close, window=14, smooth_window=3)
    feat["stoch_k"] = stoch.stoch() / 100.0
    feat["stoch_d"] = stoch.stoch_signal() / 100.0

    atr = AverageTrueRange(high=high, low=low, close=close, window=14)
    feat["atr_norm"] = atr.average_true_range() / close

    boll = BollingerBands(close=close, window=20, window_dev=2)
    feat["bollinger_width"] = (
        (boll.bollinger_hband() - boll.bollinger_lband()) / close
    )

    vol_mean = volume.rolling(window=20).mean()
    vol_std = volume.rolling(window=20).std()
    feat["volume_zscore"] = (volume - vol_mean) / (vol_std + 1e-8)

    feat["target"] = close.pct_change().shift(-1)
    feat["close"] = close

    feat = feat.replace([np.inf, -np.inf], np.nan).dropna()
    return feat
