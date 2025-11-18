"""Training script for Multi-Stock Portfolio RL Agent"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config_multistock import *
from src.data_fetcher_multistock import MultiStockDataFetcher
from src.environment_multistock import MultiStockTradingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
import numpy as np
import time


class ProgressCallback(BaseCallback):
    """
    Custom callback for logging training progress
    """
    def __init__(self, check_freq: int = 10000, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.start_time = time.time()
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            elapsed = time.time() - self.start_time
            steps_per_sec = self.n_calls / elapsed
            remaining_steps = TOTAL_TIMESTEPS - self.n_calls
            eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
            
            print(f"\n{'='*70}")
            print(f"📊 Progress: {self.n_calls:,} / {TOTAL_TIMESTEPS:,} steps ({self.n_calls/TOTAL_TIMESTEPS*100:.1f}%)")
            print(f"⏱️  Elapsed: {elapsed/60:.1f}m | ETA: {eta_seconds/60:.1f}m")
            print(f"🚀 Speed: {steps_per_sec:.1f} steps/sec")
            
            # Get portfolio value from last episode
            try:
                if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
                    # ep_info_buffer is a deque, convert to list first
                    recent_episodes = list(self.model.ep_info_buffer)[-10:]
                    if recent_episodes:
                        recent_rewards = [ep_info['r'] for ep_info in recent_episodes]
                        avg_reward = np.mean(recent_rewards)
                        print(f"💰 Avg Episode Reward (last 10): {avg_reward:.4f}")
            except Exception as e:
                pass  # Skip if buffer access fails
            
            print(f"{'='*70}\n")
        
        return True


def create_environment(stock_data, is_training=True):
    """Create trading environment"""
    reward_config = {
        'profit_weight': REWARD_PROFIT_WEIGHT,
        'holding_bonus': REWARD_HOLDING_BONUS,
        'trading_penalty': REWARD_TRADING_PENALTY,
        'sharpe_weight': REWARD_SHARPE_WEIGHT,
        'diversification_bonus': REWARD_DIVERSIFICATION_BONUS,
    }
    
    env = MultiStockTradingEnv(
        stock_data=stock_data,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
        max_position_size=MAX_POSITION_SIZE,
        min_cash_ratio=MIN_CASH_RATIO,
        reward_config=reward_config,
    )
    
    return env


def main():
    print("\n" + "="*70)
    print("🚀 MULTI-STOCK PORTFOLIO RL TRAINING")
    print("="*70 + "\n")
    
    # Step 1: Load data
    print("Step 1: Loading multi-stock data...")
    fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    
    if not fetcher.validate_data():
        print("❌ Data validation failed!")
        return
    
    fetcher.print_summary()
    
    # Step 2: Split data
    print("Step 2: Splitting train/test data...")
    train_data, test_data = fetcher.get_train_test_split(train_ratio=TRAIN_RATIO)
    
    # Step 3: Create training environment
    print("\nStep 3: Creating training environment...")
    train_env = create_environment(train_data, is_training=True)
    
    print(f"\n📋 Environment Info:")
    print(f"   Stocks: {', '.join(STOCKS)}")
    print(f"   Action Space: {train_env.action_space}")
    print(f"   Observation Space: {train_env.observation_space.shape}")
    print(f"   Initial Balance: ${INITIAL_BALANCE:,}")
    print(f"   Lookback Window: {LOOKBACK_WINDOW} days")
    print(f"   Max Steps: {train_env.max_steps:,}")
    
    # Step 4: Create PPO agent
    print("\nStep 4: Initializing PPO agent...")
    
    # Check for existing model
    model_path = f"{MODEL_PATH}.zip"
    if os.path.exists(model_path):
        print(f"   📦 Found existing model: {model_path}")
        print(f"   Loading and continuing training...")
        model = PPO.load(model_path, env=train_env, device=DEVICE)
    else:
        print(f"   Creating new PPO model...")
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=LEARNING_RATE,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=N_EPOCHS,
            verbose=1,
            device=DEVICE,
            tensorboard_log="logs/tensorboard_multistock"
        )
    
    print(f"   ✅ Model initialized on device: {model.device}")
    
    # Step 5: Setup callbacks
    print("\nStep 5: Setting up callbacks...")
    
    # Progress callback
    progress_callback = ProgressCallback(check_freq=10000)
    
    # Checkpoint callback (save every 100K steps)
    os.makedirs("models/checkpoints", exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=SAVE_FREQ,
        save_path="models/checkpoints",
        name_prefix="ppo_multistock"
    )
    
    callbacks = [progress_callback, checkpoint_callback]
    
    # Step 6: Train
    print("\n" + "="*70)
    print("🎓 STARTING TRAINING")
    print("="*70)
    print(f"   Total Timesteps: {TOTAL_TIMESTEPS:,}")
    print(f"   Learning Rate: {LEARNING_RATE}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   Device: {DEVICE}")
    print("="*70 + "\n")
    
    start_time = time.time()
    
    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=callbacks,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user!")
    
    training_time = time.time() - start_time
    
    # Step 7: Save model
    print("\n" + "="*70)
    print("💾 SAVING MODEL")
    print("="*70)
    
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"✅ Model saved to: {MODEL_PATH}.zip")
    
    # Step 8: Quick evaluation on test data
    print("\n" + "="*70)
    print("📊 QUICK EVALUATION ON TEST DATA")
    print("="*70 + "\n")
    
    test_env = create_environment(test_data, is_training=False)
    
    obs, info = test_env.reset()
    portfolio_values = [INITIAL_BALANCE]
    actions_taken = []
    
    done = False
    step = 0
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        
        portfolio_values.append(info['portfolio_value'])
        actions_taken.append(action)
        step += 1
    
    # Calculate metrics
    final_value = portfolio_values[-1]
    total_return = (final_value - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    
    # Calculate buy & hold baseline for each stock
    buy_hold_values = []
    for symbol in STOCKS:
        initial_price = test_data[symbol].iloc[LOOKBACK_WINDOW]['Close']
        final_price = test_data[symbol].iloc[-1]['Close']
        buy_hold_return = (final_price / initial_price - 1) * 100
        buy_hold_values.append(buy_hold_return)
    
    avg_buy_hold = np.mean(buy_hold_values)
    
    print(f"📈 Test Results:")
    print(f"   Initial Balance: ${INITIAL_BALANCE:,}")
    print(f"   Final Portfolio Value: ${final_value:,.2f}")
    print(f"   Total Return: {total_return:+.2f}%")
    print(f"\n📊 Buy & Hold Baseline (equal-weighted):")
    for symbol, bh_return in zip(STOCKS, buy_hold_values):
        print(f"   {symbol}: {bh_return:+.2f}%")
    print(f"   Average: {avg_buy_hold:+.2f}%")
    
    diff = total_return - avg_buy_hold
    if diff > 0:
        print(f"\n✅ Model BEAT buy-hold by {diff:+.2f}%! 🎉")
    else:
        print(f"\n⚠️  Model underperformed buy-hold by {abs(diff):.2f}%")
    
    print(f"\n⏱️  Total Training Time: {training_time/60:.1f} minutes")
    print(f"🎯 Steps per second: {TOTAL_TIMESTEPS/training_time:.1f}")
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    print(f"\nNext steps:")
    print(f"   1. Run detailed backtest: python run_backtest_multistock.py")
    print(f"   2. View TensorBoard: tensorboard --logdir logs/tensorboard_multistock")
    print(f"   3. Visualize results: python visualize_results_multistock.py")
    print()


if __name__ == "__main__":
    main()
