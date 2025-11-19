"""FAST Training with Parallel Environments"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config_prediction import *
from src.data_fetcher_multistock import MultiStockDataFetcher
from src.environment_prediction import StockPredictionEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import time


class FastProgressCallback(BaseCallback):
    """Fast callback with prediction metrics"""
    
    def __init__(self, check_freq: int = 10000, total_timesteps: int = TOTAL_TIMESTEPS):
        super().__init__()
        self.check_freq = check_freq
        self.total_timesteps = total_timesteps
        self.start_time = time.time()
        self.best_mae = float('inf')
        self.best_dir_acc = 0.0
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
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
            print(f"📊 {self.n_calls:,} / {self.total_timesteps:,} ({percent:.1f}%)")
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
            
            print(f"{'='*80}\n")
        
        return True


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
    print("🚀 FAST PREDICTION TRAINING (PARALLEL)")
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
    
    # Use DummyVecEnv (Windows compatible)
    train_env = DummyVecEnv(env_fns)
    print(f"✅ Using DummyVecEnv ({N_ENVS} environments)")
    
    # Create model
    print(f"\n🤖 Creating PPO model...")
    model_path = f"models/{MODEL_NAME}.zip"
    
    if os.path.exists(model_path):
        print(f"📦 Loading existing model: {model_path}")
        model = PPO.load(model_path, env=train_env, device=DEVICE)
    else:
        print(f"🆕 Creating new model...")
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=LEARNING_RATE,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=N_EPOCHS,
            gamma=GAMMA,
            gae_lambda=GAE_LAMBDA,
            clip_range=CLIP_RANGE,
            ent_coef=ENT_COEF,
            vf_coef=VF_COEF,
            max_grad_norm=MAX_GRAD_NORM,
            verbose=1,
            device=DEVICE,
            tensorboard_log="logs/tensorboard_prediction",
        )
    
    print(f"✅ Model ready on {model.device}")
    
    # Train
    total_timesteps = int(os.environ.get("TRAIN_TOTAL_TIMESTEPS", TOTAL_TIMESTEPS))

    print(f"\n🎓 Training for {total_timesteps:,} timesteps...")
    print(f"   With {N_ENVS} envs = {total_timesteps * N_ENVS:,} total experience!")
    print(f"   Expected: ~30-60 minutes\n")
    
    callback = FastProgressCallback(check_freq=10000, total_timesteps=total_timesteps)
    
    start_time = time.time()
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted!")
    
    training_time = time.time() - start_time
    
    # Save
    print(f"\n💾 Saving model...")
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{MODEL_NAME}")
    print(f"✅ Saved to: models/{MODEL_NAME}.zip")
    
    print(f"\n⏱️ Training time: {training_time/60:.1f} minutes")
    print(f"🚀 Speed: {total_timesteps/training_time:.0f} steps/sec")
    
    print(f"\n✅ DONE! Run: python run_backtest_prediction.py\n")


if __name__ == "__main__":
    main()
