"""V2 Training with Parallel Environments and Directional Penalty"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# --- V2 IMPORTS ---
from src.config_prediction_v2 import *
from src.environment_prediction_v2 import StockPredictionEnv
# --- END V2 IMPORTS ---

from src.data_fetcher_multistock import MultiStockDataFetcher
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import time
from typing import Optional, Dict, Any


class FastProgressCallback(BaseCallback):
    """Fast callback with prediction metrics + opsiyonel erken durdurma."""

    def __init__(
        self,
        check_freq: int = 10000,
        total_timesteps: int = TOTAL_TIMESTEPS,
        early_stop_cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.check_freq = check_freq
        self.total_timesteps = total_timesteps
        self.start_time = time.time()
        self.best_mae = float('inf')
        self.best_dir_acc = 0.0
        self.eval_count = 0
        self.no_improve_checks = 0
        self.stop_reason = ""

        cfg = early_stop_cfg or {}
        self.early_stop_enabled = cfg.get('enabled', False)
        self.early_stop_warmup = cfg.get('warmup_checks', 0)
        self.early_stop_patience = cfg.get('patience', 0)
        self.early_stop_min_delta = cfg.get('min_delta', 0.0)
        self.early_stop_target_mae = cfg.get('target_mae', 0.0)
        self.early_stop_min_dir = cfg.get('min_dir_acc', 0.0)

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            self.eval_count += 1
            elapsed = time.time() - self.start_time
            steps_per_sec = self.n_calls / elapsed if elapsed > 0 else 0
            remaining_steps = max(self.total_timesteps - self.n_calls, 0)
            eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0

            # Collect metrics from all environments
            mae_vals = []
            dir_acc_vals = []
            portfolio_vals = []

            try:
                for env in self.training_env.envs:
                    if hasattr(env, 'mae_history') and len(env.mae_history) > 0:
                        mae_vals.extend(env.mae_history[-50:])
                    if hasattr(env, 'directional_accuracy_history') and len(env.directional_accuracy_history) > 0:
                        dir_acc_vals.extend(env.directional_accuracy_history[-50:])
                    if hasattr(env, 'portfolio_value'):
                        portfolio_vals.append(env.portfolio_value)
            except:
                pass

            print(f"\n{'='*80}")
            percent = (self.n_calls / self.total_timesteps * 100) if self.total_timesteps else 0
            print(f"📊 V2 MODEL: {self.n_calls:,} / {self.total_timesteps:,} ({percent:.1f}%)")
            print(f"⏱️  {elapsed/60:.1f}m | ETA: {eta_seconds/60:.1f}m | {steps_per_sec:.0f} steps/sec")

            if mae_vals:
                avg_mae = np.mean(mae_vals)
                avg_dir = np.mean(dir_acc_vals) if dir_acc_vals else 0
                avg_port = np.mean(portfolio_vals) if portfolio_vals else INITIAL_BALANCE

                print(f"🎯 MAE: {avg_mae:.4f} (Best: {self.best_mae:.4f})")
                print(f"🎯 Dir Acc: {avg_dir*100:.1f}% (Best: {self.best_dir_acc*100:.1f}%)")
                print(f"💰 Portfolio: ${avg_port:,.2f} ({(avg_port/INITIAL_BALANCE-1)*100:+.1f}%)")

                if avg_mae < self.best_mae:
                    self.best_mae = avg_mae
                if avg_dir > self.best_dir_acc:
                    self.best_dir_acc = avg_dir

            if self.early_stop_enabled:
                should_stop = self._maybe_trigger_early_stop(avg_mae if mae_vals else None,
                                                            avg_dir if dir_acc_vals else None)
                if should_stop:
                    print(f"⛔ Erken durdurma tetiklendi: {self.stop_reason}\n{'='*80}\n")
                    return False

            print(f"{'='*80}\n")

        return True

    def _maybe_trigger_early_stop(self, avg_mae: Optional[float], avg_dir: Optional[float]) -> bool:
        """Check configured kriterlere göre eğitimi sonlandır."""
        reasons = []

        if avg_mae is not None and self.early_stop_target_mae > 0:
            if avg_mae <= self.early_stop_target_mae:
                reasons.append(f"MAE hedefe ulaştı ({avg_mae:.4f} <= {self.early_stop_target_mae:.4f})")

        if self.eval_count > self.early_stop_warmup and avg_mae is not None:
            if avg_mae < (self.best_mae - self.early_stop_min_delta):
                self.no_improve_checks = 0
            else:
                self.no_improve_checks += 1
                if self.no_improve_checks >= self.early_stop_patience > 0:
                    reasons.append("MAE iyileşmesi durdu")

        if self.eval_count > self.early_stop_warmup and avg_dir is not None and self.early_stop_min_dir > 0:
            if avg_dir < self.early_stop_min_dir:
                reasons.append(f"Yönsel doğruluk kritik seviyenin altında ({avg_dir*100:.1f}%)")

        if reasons:
            self.stop_reason = " | ".join(reasons)
            return True

        return False


def make_env(train_data):
    """Create environment factory"""
    def _init():
        env = StockPredictionEnv(
            stock_data=train_data,
            initial_balance=INITIAL_BALANCE,
            lookback_window=LOOKBACK_WINDOW,
            transaction_fee=TRANSACTION_FEE,
            prediction_weight=PREDICTION_WEIGHT,
            inflation_rate=INFLATION_RATE,
        )
        return env
    return _init


def main():
    print("\n" + "="*80)
    print("🚀 V2 - FAST PREDICTION TRAINING (PARALLEL + DIRECTIONAL PENALTY)")
    print("="*80 + "\n")

    # Load data
    print("📂 Loading data...")
    fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    train_data, test_data = fetcher.get_train_test_split(
        train_ratio=TRAIN_RATIO,
        test_days=TEST_DAYS,
    )

    print(f"✅ Train: {len(list(train_data.values())[0])} days")
    print(f"✅ Test: {len(list(test_data.values())[0])} days")

    # Create parallel environments
    print(f"\n🚀 Creating {N_ENVS} parallel environments...")
    env_fns = [make_env(train_data) for _ in range(N_ENVS)]
    train_env = DummyVecEnv(env_fns)
    print(f"✅ Using DummyVecEnv ({N_ENVS} environments)")

    # Create model
    print(f"\n🤖 Creating PPO model (V2)...")
    model_path = f"models/{MODEL_NAME}.zip"

    if os.path.exists(model_path):
        print(f"📦 Loading existing V2 model: {model_path}")
        model = PPO.load(model_path, env=train_env, device=DEVICE)
    else:
        print(f"🆕 Creating new V2 model...")
        model = PPO("MlpPolicy", train_env, verbose=1, device=DEVICE, **PPO_PARAMS)

    print(f"✅ Model ready on {model.device}")

    # Train
    total_timesteps = int(os.environ.get("TRAIN_TOTAL_TIMESTEPS", TOTAL_TIMESTEPS))
    print(f"\n🎓 Training V2 model for {total_timesteps:,} timesteps...")
    early_stop_cfg = {
        'enabled': EARLY_STOP_ENABLED,
        'warmup_checks': EARLY_STOP_WARMUP_CHECKS,
        'patience': EARLY_STOP_PATIENCE,
        'min_delta': EARLY_STOP_MIN_DELTA,
        'target_mae': EARLY_STOP_TARGET_MAE,
        'min_dir_acc': EARLY_STOP_MIN_DIRECTIONAL_ACC,
    }
    callback = FastProgressCallback(
        check_freq=EARLY_STOP_CHECK_FREQ,
        total_timesteps=total_timesteps,
        early_stop_cfg=early_stop_cfg,
    )

    try:
        model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted!")

    # Save
    print(f"\n💾 Saving V2 model...")
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{MODEL_NAME}")
    print(f"✅ Saved to: models/{MODEL_NAME}.zip")

    print(f"\n✅ DONE! Run backtest for V2 model.\n")


if __name__ == "__main__":
    # PPO_PARAMS dictionary for cleaner model creation
    PPO_PARAMS = {
        "learning_rate": LEARNING_RATE,
        "n_steps": N_STEPS,
        "batch_size": BATCH_SIZE,
        "n_epochs": N_EPOCHS,
        "gamma": GAMMA,
        "gae_lambda": GAE_LAMBDA,
        "clip_range": CLIP_RANGE,
        "ent_coef": ENT_COEF,
        "vf_coef": VF_COEF,
        "max_grad_norm": MAX_GRAD_NORM,
        "tensorboard_log": "logs/tensorboard_prediction_v2",
    }
    main()