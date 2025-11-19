"""Backtest for the refreshed single-stock PPO model."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.config_prediction_single import CONFIG, SingleStockConfig
from src.single_stock_dataset import SingleStockDataset, DatasetSplit
from src.single_stock_env import SingleStockPredictionEnv


PREDICTION_LOG_DIR = Path("logs/predictions_single")


@dataclass
class BacktestResult:
    dates: List[pd.Timestamp]
    predictions: List[float]
    actuals: List[float]
    rewards: List[float]


def run_rollout(model: PPO, split: DatasetSplit, config: SingleStockConfig) -> BacktestResult:
    env = SingleStockPredictionEnv.from_split(split, config=config, random_reset=False)
    obs, _ = env.reset(seed=config.seed)

    done = False
    dates: List[pd.Timestamp] = []
    preds: List[float] = []
    actuals: List[float] = []
    rewards: List[float] = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if info["prediction"] is None:
            continue
        dates.append(pd.Timestamp(info["date"]))
        preds.append(float(info["prediction"]))
        actuals.append(float(info["actual"]))
        rewards.append(float(reward))

    return BacktestResult(dates=dates, predictions=preds, actuals=actuals, rewards=rewards)


def compute_metrics(result: BacktestResult) -> Dict[str, float]:
    preds = np.array(result.predictions)
    acts = np.array(result.actuals)
    mae = np.mean(np.abs(preds - acts))
    rmse = np.sqrt(np.mean((preds - acts) ** 2))
    dir_acc = np.mean(np.sign(preds) == np.sign(acts))
    avg_magnitude = np.mean(np.abs(preds))
    reward_mean = np.mean(result.rewards)
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "directional_accuracy": float(dir_acc),
        "avg_prediction_magnitude": float(avg_magnitude),
        "mean_reward": float(reward_mean),
    }


def synthetic_portfolio_curve(result: BacktestResult, config: SingleStockConfig) -> np.ndarray:
    preds = np.array(result.predictions)
    acts = np.array(result.actuals)
    weights = np.clip(preds / config.max_prediction_pct, -1.0, 1.0)
    daily_returns = weights * acts
    curve = np.cumprod(1 + daily_returns)
    return curve


def plot_backtest(result: BacktestResult, metrics: Dict[str, float], config: SingleStockConfig) -> None:
    dates = result.dates
    preds = np.array(result.predictions) * 100
    acts = np.array(result.actuals) * 100
    curve = synthetic_portfolio_curve(result, config)

    fig, axes = plt.subplots(3, 1, figsize=(16, 18))

    axes[0].plot(dates, curve, label="RL synthetic equity", color="#06D6A0", linewidth=2)
    axes[0].set_title("Synthetically Allocated Equity Curve")
    axes[0].set_ylabel("Growth (x)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(dates, preds, label="Prediction (%)", color="#118AB2")
    axes[1].plot(dates, acts, label="Actual (%)", color="#EF476F", alpha=0.7)
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    axes[1].set_title("Next-day % Change (prediction vs truth)")
    axes[1].set_ylabel("Percent")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(acts, preds, alpha=0.4)
    axes[2].plot([-0.2, 0.2], [-0.2, 0.2], "r--", label="Ideal")
    axes[2].set_xlim(-0.2, 0.2)
    axes[2].set_ylim(-0.2, 0.2)
    axes[2].set_xlabel("Actual (%)")
    axes[2].set_ylabel("Prediction (%)")
    axes[2].set_title(
        f"Scatter | MAE={metrics['mae']:.4f} | DirAcc={metrics['directional_accuracy']:.1%}"
    )
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    Path(config.plot_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(config.plot_dir) / f"single_stock_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"✅ Plot saved to {save_path}")


def export_predictions(result: BacktestResult, config: SingleStockConfig) -> Path:
    PREDICTION_LOG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "date": result.dates,
            "prediction_pct": np.array(result.predictions) * 100,
            "actual_pct": np.array(result.actuals) * 100,
        }
    )
    out_path = PREDICTION_LOG_DIR / f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(out_path, index=False)
    return out_path


def main(config: SingleStockConfig = CONFIG) -> None:
    print("\n" + "=" * 80)
    print("🧪 Single-stock PPO backtest")
    print("=" * 80 + "\n")

    model_path = Path(config.model_dir) / f"{config.model_name}.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}")

    dataset = SingleStockDataset(config)
    dataset.load()
    _, test_split = dataset.train_test_split()

    model = PPO.load(model_path, device=config.device)
    result = run_rollout(model, test_split, config)
    metrics = compute_metrics(result)

    print(f"MAE: {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"Directional Accuracy: {metrics['directional_accuracy']:.2%}")
    print(f"Avg prediction magnitude: {metrics['avg_prediction_magnitude']:.4f}")
    print(f"Mean reward: {metrics['mean_reward']:.4f}")

    csv_path = export_predictions(result, config)
    print(f"Predictions exported to {csv_path}")
    plot_backtest(result, metrics, config)


if __name__ == "__main__":
    main()
