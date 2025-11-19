"""Gymnasium environment that turns NVDA data into an RL prediction task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .config_prediction_single import SingleStockConfig, CONFIG
from .single_stock_dataset import DatasetSplit


@dataclass
class EnvStats:
    mae: float
    directional_accuracy: float


class SingleStockPredictionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        split: DatasetSplit,
        config: SingleStockConfig = CONFIG,
        *,
        random_reset: bool | None = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.split = split
        self.config = config
        self.lookback = config.lookback_window
        self.max_pct = config.max_prediction_pct
        self.reward_weights = config.reward_weights
        self.episode_length = min(config.episode_length, split.length - self.lookback - 1)
        self.random_reset = config.random_reset if random_reset is None else random_reset
        self.rng = np.random.default_rng(seed or config.seed)

        feature_dim = split.feature_dim
        self.obs_shape = (1, feature_dim, self.lookback)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=self.obs_shape,
            dtype=np.float32,
        )

        self._max_index = split.length - 1
        if self._max_index <= self.lookback + 2:
            raise ValueError("Dataset split is too short for the configured lookback window")

        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self.ptr = self.lookback
        self.steps = 0
        self.pred_history: list[float] = []
        self.actual_history: list[float] = []
        self.mae_history: list[float] = []
        self.dir_history: list[float] = []

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._reset_buffers()
        if self.random_reset:
            max_start = max(self.lookback + 1, self._max_index - self.episode_length)
            if max_start <= self.lookback:
                max_start = self._max_index - 1
            self.ptr = int(self.rng.integers(self.lookback, max_start))
        obs = self._get_observation()
        info = self._build_info(prediction=None, actual=None, error=None)
        return obs, info

    def step(self, action):
        raw_action = float(np.clip(action[0], -1.0, 1.0))
        prediction = raw_action * self.max_pct
        current_idx = self.ptr
        actual = float(self.split.targets[current_idx])
        error = abs(prediction - actual)

        norm_error = min(error / self.max_pct, 1.5)
        accuracy_reward = (1 - norm_error) * self.reward_weights["mae"]
        direction_reward = self.reward_weights["direction"] if np.sign(prediction) == np.sign(actual) else -self.reward_weights["direction"]
        magnitude_reward = np.clip(abs(actual) - error, -self.max_pct, self.max_pct) * self.reward_weights["magnitude"]
        trading_reward = (prediction * actual) * self.reward_weights["trading"]
        reward = accuracy_reward + direction_reward + magnitude_reward + trading_reward

        self.pred_history.append(prediction)
        self.actual_history.append(actual)
        self.mae_history.append(error)
        self.dir_history.append(float(np.sign(prediction) == np.sign(actual)))

        self.ptr += 1
        self.steps += 1

        terminated = self.ptr >= self._max_index
        truncated = self.steps >= self.episode_length and not terminated

        obs = self._get_observation()
        info = self._build_info(
            prediction=prediction,
            actual=actual,
            error=error,
            date_override=self.split.dates[current_idx],
            close_override=float(self.split.closes[current_idx]),
        )
        return obs, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        start = self.ptr - self.lookback
        end = self.ptr
        window = self.split.features[start:end]
        tensor = np.asarray(window.T, dtype=np.float32)
        tensor = tensor.reshape(self.obs_shape)
        return tensor

    def _build_info(
        self,
        *,
        prediction: Optional[float],
        actual: Optional[float],
        error: Optional[float],
        date_override: Optional[np.datetime64] = None,
        close_override: Optional[float] = None,
    ) -> Dict:
        mae = float(np.mean(self.mae_history[-128:])) if self.mae_history else None
        dir_acc = float(np.mean(self.dir_history[-128:])) if self.dir_history else None
        date = date_override
        close = close_override
        if date is None or close is None:
            if self.ptr < len(self.split.dates):
                date = self.split.dates[self.ptr]
                close = float(self.split.closes[self.ptr])
        return {
            "mae": mae,
            "directional_accuracy": dir_acc,
            "prediction": prediction,
            "actual": actual,
            "error": error,
            "date": date,
            "close": close,
            "max_prediction_pct": self.max_pct,
        }

    @classmethod
    def from_split(
        cls,
        split: DatasetSplit,
        config: SingleStockConfig = CONFIG,
        *,
        random_reset: bool | None = None,
        seed: Optional[int] = None,
    ) -> "SingleStockPredictionEnv":
        return cls(split=split, config=config, random_reset=random_reset, seed=seed)
