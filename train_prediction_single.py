"""Entrypoint for the refreshed single-stock PPO training pipeline."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import numpy as np

from src.config_prediction_single import CONFIG, SingleStockConfig
from src.single_stock_dataset import SingleStockDataset
from src.single_stock_env import SingleStockPredictionEnv


class MetricLoggerCallback(BaseCallback):
    """Prints rolling metrics & applies a lightweight patience strategy."""

    def __init__(self, cfg: SingleStockConfig, total_timesteps: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.total_timesteps = total_timesteps
        self.start_time = time.time()
        self.best_mae = float("inf")
        self.checkpoints_without_gain = 0

    def _on_step(self) -> bool:
        if self.n_calls % self.cfg.eval_freq != 0:
            return True

        elapsed = time.time() - self.start_time
        steps_per_sec = self.n_calls / elapsed if elapsed else 0
        eta = (self.total_timesteps - self.n_calls) / steps_per_sec if steps_per_sec else float("inf")

        maes, dirs = [], []
        for env in self.training_env.envs:
            maes.extend(env.mae_history[-self.cfg.eval_history:])
            dirs.extend(env.dir_history[-self.cfg.eval_history:])

        avg_mae = float(np.mean(maes)) if maes else float("nan")
        avg_dir = float(np.mean(dirs)) if dirs else float("nan")

        pct = self.n_calls / self.total_timesteps * 100
        print("\n" + "=" * 80)
        print(f"🧠 Single-stock PPO {self.n_calls:,}/{self.total_timesteps:,} ({pct:.1f}%)")
        print(f"⏱️ {elapsed/60:.1f} dk | ETA {eta/60:.1f} dk | {steps_per_sec:.0f} step/sn")
        print(f"MAE: {avg_mae:.4f} | DirAcc: {avg_dir:.2%}")
        print("=" * 80)

        if avg_mae + self.cfg.patience_delta < self.best_mae:
            self.best_mae = avg_mae
            self.checkpoints_without_gain = 0
        else:
            self.checkpoints_without_gain += 1

        should_stop = (
            self.checkpoints_without_gain >= self.cfg.patience_checks
            or avg_dir < self.cfg.min_directional_acc
        )
        return not should_stop


def _make_env(split, *, seed_offset: int = 0, config: SingleStockConfig = CONFIG):
    def _factory():
        return SingleStockPredictionEnv.from_split(
            split,
            config=config,
            seed=config.seed + seed_offset,
        )

    return _factory


def main(config: SingleStockConfig = CONFIG) -> None:
    print("\n" + "=" * 80)
    print(f"🚀 SINGLE-STOCK PPO TRAINER | Symbol: {config.symbol}")
    print("=" * 80 + "\n")

    dataset = SingleStockDataset(config)
    dataset.load()
    train_split, test_split = dataset.train_test_split()
    print(f"✅ Train rows: {train_split.length} | Test rows: {test_split.length}")

    env_fns = [_make_env(train_split, seed_offset=i) for i in range(config.num_envs)]
    train_env = DummyVecEnv(env_fns)

    model_dir = Path(config.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{config.model_name}.zip"

    if model_path.exists():
        print(f"📦 Previous checkpoint found → {model_path}")
        model = PPO.load(model_path, env=train_env, device=config.device)
    else:
        print("🆕 Initializing fresh PPO policy")
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=config.learning_rate,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            n_epochs=config.n_epochs,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            clip_range=config.clip_range,
            ent_coef=config.ent_coef,
            vf_coef=config.vf_coef,
            max_grad_norm=config.max_grad_norm,
            device=config.device,
            tensorboard_log=config.log_dir,
            verbose=1,
            seed=config.seed,
        )

    total_timesteps = int(os.environ.get("TRAIN_TOTAL_TIMESTEPS", config.total_timesteps))
    callback = MetricLoggerCallback(config, total_timesteps)

    try:
        model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")

    model.save(model_dir / config.model_name)
    print(f"✅ Model saved to {(model_dir / config.model_name).with_suffix('.zip')}")
    print("Test with: py run_backtest_prediction_single.py\n")


if __name__ == "__main__":
    main()
