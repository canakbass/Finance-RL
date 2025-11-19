"""Declarative config for the refreshed single-stock prediction stack."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class SingleStockConfig:
    """Holds every tunable knob for the single-stock RL pipeline."""

    symbol: str = "NVDA"
    data_path: str = "data/stocks/NVDA.csv"
    start_date: str = "2014-01-01"
    end_date: str = "2024-12-31"

    lookback_window: int = 64
    episode_length: int = 256
    random_reset: bool = True
    train_ratio: float = 0.82

    max_prediction_pct: float = 0.25  # Allow +/-25% moves during training
    reward_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "mae": 28.0,
            "direction": 6.0,
            "magnitude": 3.0,
            "trading": 2.0,
        }
    )

    feature_columns: Tuple[str, ...] = (
        "return_1d",
        "return_5d",
        "return_10d",
        "log_return_1d",
        "volatility_10d",
        "rsi_14",
        "macd",
        "macd_signal",
        "stoch_k",
        "stoch_d",
        "atr_norm",
        "bollinger_width",
        "volume_zscore",
    )

    total_timesteps: int = 600_000
    learning_rate: float = 1.5e-4
    batch_size: int = 512
    n_steps: int = 2048
    n_epochs: int = 15
    gamma: float = 0.995
    gae_lambda: float = 0.92
    clip_range: float = 0.2
    ent_coef: float = 0.004
    vf_coef: float = 0.55
    max_grad_norm: float = 0.5

    num_envs: int = 4
    device: str = "cuda"
    cnn_feature_dim: int = 256

    model_name: str = "single_stock_rl"
    model_dir: str = "models"
    log_dir: str = "logs/tensorboard_single_stock"
    plot_dir: str = "logs/plots_single_stock"

    seed: int = 42
    eval_freq: int = 10_000
    eval_history: int = 128
    patience_checks: int = 5
    patience_delta: float = 0.0005
    min_directional_acc: float = 0.5


CONFIG = SingleStockConfig()
