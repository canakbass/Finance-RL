"""Training script for Regression-based Stock Prediction RL Agent"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config_prediction import *
from src.data_fetcher_multistock import MultiStockDataFetcher
from src.environment_prediction import StockPredictionEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
import numpy as np
import time


class PredictionProgressCallback(BaseCallback):
    """Custom callback for logging training progress with prediction metrics"""

    def __init__(self, check_freq: int = 10000, total_timesteps: int = TOTAL_TIMESTEPS, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.total_timesteps = total_timesteps
        self.start_time = time.time()
        self.best_mae = float('inf')
        self.best_directional_acc = 0.0
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            elapsed = time.time() - self.start_time
            steps_per_sec = self.n_calls / elapsed if elapsed > 0 else 0
            remaining_steps = max(self.total_timesteps - self.n_calls, 0)
            eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
            
            print(f"\n{'='*80}")
            percent = (self.n_calls / self.total_timesteps * 100) if self.total_timesteps else 0
            print(f"📊 Progress: {self.n_calls:,} / {self.total_timesteps:,} steps ({percent:.1f}%)")
            print(f"⏱️  Elapsed: {elapsed/60:.1f}m | ETA: {eta_seconds/60:.1f}m | Speed: {steps_per_sec:.1f} steps/sec")
            
            # Get prediction metrics from environment
            try:
                if hasattr(self.training_env, 'get_attr'):
                    envs = self.training_env.get_attr('unwrapped')
                    if envs:
                        env = envs[0]
                        info = env._get_info()
                        
                        mae = info.get('overall_mae', 0)
                        dir_acc = info.get('overall_directional_accuracy', 0)
                        portfolio_val = info.get('portfolio_value', INITIAL_BALANCE)
                        
                        # Track best metrics
                        if mae < self.best_mae and mae > 0:
                            self.best_mae = mae
                        if dir_acc > self.best_directional_acc:
                            self.best_directional_acc = dir_acc
                        
                        print(f"🎯 PREDICTION METRICS:")
                        print(f"   MAE: {mae:.4f} (Best: {self.best_mae:.4f})")
                        print(f"   Directional Accuracy: {dir_acc:.2%} (Best: {self.best_directional_acc:.2%})")
                        print(f"💰 Portfolio Value: ${portfolio_val:,.2f} ({(portfolio_val/INITIAL_BALANCE-1)*100:+.2f}%)")
            except Exception as e:
                pass
            
            # Get episode rewards from buffer
            try:
                if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
                    recent_episodes = list(self.model.ep_info_buffer)[-10:]
                    if recent_episodes:
                        recent_rewards = [ep_info['r'] for ep_info in recent_episodes]
                        avg_reward = np.mean(recent_rewards)
                        print(f"💎 Avg Episode Reward (last 10): {avg_reward:.2f}")
            except Exception as e:
                pass
            
            print(f"{'='*80}\n")
        
        return True


def create_environment(stock_data, is_training=True):
    """Create stock prediction environment"""
    env = StockPredictionEnv(
        stock_data=stock_data,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
        prediction_weight=PREDICTION_WEIGHT,
        inflation_rate=INFLATION_RATE,
        relative_reward_weight=RELATIVE_REWARD_WEIGHT,
        relative_reward_clip=RELATIVE_REWARD_CLIP,
        max_allocation_per_stock=MAX_ALLOCATION_PER_STOCK,
        market_regime_window=MARKET_REGIME_WINDOW,
    )
    
    return env


def main():
    print("\n" + "="*80)
    print("🚀 REGRESSION-BASED STOCK PREDICTION RL TRAINING")
    print("="*80)
    print("📖 Philosophy: Model learns to PREDICT returns, not just trade")
    print("   - Continuous action space: [-1, 1] per stock (predicted returns)")
    print("   - Reward: Prediction accuracy + Profit + Risk management")
    print("   - Inflation-adjusted returns (real profits matter!)")
    print("   - Bear market data included (2020 crash, 2022 selloff)")
    print("="*80 + "\n")
    
    # Step 1: Load data
    print("Step 1: Loading multi-stock data...")
    fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    
    if not fetcher.validate_data():
        print("❌ Data validation failed!")
        return
    
    fetcher.print_summary()
    
    # Step 2: Split data
    print("\nStep 2: Splitting train/test data...")
    train_data, test_data = fetcher.get_train_test_split(
        train_ratio=TRAIN_RATIO,
        test_days=TEST_DAYS,
    )
    
    # Check for bear market periods in training data
    print("\n🐻 Checking for bear market periods in training data...")
    sample_stock = STOCKS[0]
    train_df = train_data[sample_stock]
    
    # Check 2020 COVID crash
    covid_period = train_df.loc['2020-02-01':'2020-04-01'] if '2020-02-01' in train_df.index else None
    if covid_period is not None and len(covid_period) > 0:
        covid_return = (covid_period.iloc[-1]['Close'] / covid_period.iloc[0]['Close'] - 1) * 100
        print(f"   ✅ 2020 COVID crash included: {covid_return:+.1f}%")
    else:
        print(f"   ⚠️  2020 COVID crash NOT in training data (consider extending START_DATE)")
    
    # Check 2022 tech selloff
    selloff_period = train_df.loc['2022-01-01':'2022-06-30'] if '2022-01-01' in train_df.index else None
    if selloff_period is not None and len(selloff_period) > 0:
        selloff_return = (selloff_period.iloc[-1]['Close'] / selloff_period.iloc[0]['Close'] - 1) * 100
        print(f"   ✅ 2022 tech selloff included: {selloff_return:+.1f}%")
    else:
        print(f"   ⚠️  2022 tech selloff NOT in training data")
    
    # Step 3: Create training environment
    print("\nStep 3: Creating training environment...")
    train_env = create_environment(train_data, is_training=True)
    
    print(f"\n📋 Environment Info:")
    print(f"   Stocks: {', '.join(STOCKS)}")
    print(f"   Action Space: {train_env.action_space} (Continuous predictions!)")
    print(f"   Observation Space: {train_env.observation_space.shape}")
    print(f"   Initial Balance: ${INITIAL_BALANCE:,}")
    print(f"   Lookback Window: {LOOKBACK_WINDOW} days")
    print(f"   Max Steps: {train_env.max_steps:,}")
    print(f"   Prediction Weight: {PREDICTION_WEIGHT:.1%} accuracy, {1-PREDICTION_WEIGHT:.1%} profit")
    print(f"   Inflation Rate: {INFLATION_RATE:.1%} annual")
    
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
            tensorboard_log="logs/tensorboard_prediction",
            # Continuous action space benefits from these
            clip_range=0.2,
            ent_coef=0.01,  # Encourage exploration
        )
    
    print(f"   ✅ Model initialized on device: {model.device}")
    
    total_timesteps = int(os.environ.get("TRAIN_TOTAL_TIMESTEPS", TOTAL_TIMESTEPS))

    # Step 5: Setup callbacks
    print("\nStep 5: Setting up callbacks...")
    
    # Progress callback
    progress_callback = PredictionProgressCallback(check_freq=10000, total_timesteps=total_timesteps)
    
    # Checkpoint callback (save every 100K steps)
    os.makedirs("models/checkpoints", exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=SAVE_FREQ,
        save_path="models/checkpoints",
        name_prefix="ppo_prediction"
    )
    
    callbacks = [progress_callback, checkpoint_callback]
    
    # Step 6: Train
    print("\n" + "="*80)
    print("🎓 STARTING TRAINING")
    print("="*80)
    print(f"   Total Timesteps: {total_timesteps:,}")
    print(f"   Learning Rate: {LEARNING_RATE}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   Device: {DEVICE}")
    print(f"   Goal: Learn to PREDICT returns accurately!")
    print("="*80 + "\n")
    
    start_time = time.time()
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user!")
    
    training_time = time.time() - start_time
    
    # Step 7: Save model
    print("\n" + "="*80)
    print("💾 SAVING MODEL")
    print("="*80)
    
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"✅ Model saved to: {MODEL_PATH}.zip")
    
    # Step 8: Quick evaluation on test data
    print("\n" + "="*80)
    print("📊 QUICK EVALUATION ON TEST DATA")
    print("="*80 + "\n")
    
    test_env = create_environment(test_data, is_training=False)
    
    obs, info = test_env.reset()
    portfolio_values = [INITIAL_BALANCE]
    all_predictions = []
    all_actuals = []
    
    done = False
    step = 0
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        
        portfolio_values.append(info['portfolio_value'])
        if 'predictions' in info and 'actual_returns' in info:
            all_predictions.append(info['predictions'])
            all_actuals.append(info['actual_returns'])
        
        step += 1
    
    # Calculate metrics
    final_value = portfolio_values[-1]
    total_return = (final_value - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    
    # Prediction metrics
    if all_predictions and all_actuals:
        all_preds = np.array(all_predictions)
        all_acts = np.array(all_actuals)
        
        mae = np.abs(all_preds - all_acts).mean()
        directional_acc = np.mean(np.sign(all_preds) == np.sign(all_acts))
    else:
        mae = 0
        directional_acc = 0
    
    # Calculate buy & hold baseline
    buy_hold_values = []
    for symbol in STOCKS:
        initial_price = test_data[symbol].iloc[LOOKBACK_WINDOW]['Close']
        final_price = test_data[symbol].iloc[-1]['Close']
        bh_return = (final_price / initial_price - 1) * 100
        buy_hold_values.append(bh_return)
    
    avg_buy_hold = np.mean(buy_hold_values)
    
    print(f"🎯 PREDICTION PERFORMANCE:")
    print(f"   Mean Absolute Error: {mae:.4f}")
    print(f"   Directional Accuracy: {directional_acc:.2%}")
    
    print(f"\n📈 Test Results:")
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
        print(f"   (But check prediction metrics - high accuracy with low profit means conservative strategy)")
    
    print(f"\n⏱️  Total Training Time: {training_time/60:.1f} minutes")
    print(f"🎯 Steps per second: {total_timesteps/training_time:.1f}")
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"\nNext steps:")
    print(f"   1. Run detailed backtest: python run_backtest_prediction.py")
    print(f"   2. View TensorBoard: tensorboard --logdir logs/tensorboard_prediction")
    print(f"   3. Compare with old model: python compare_models.py")
    print(f"\n💡 Key Metrics to Watch:")
    print(f"   - Directional Accuracy >60% = Strong prediction ability")
    print(f"   - MAE <0.02 = Excellent return prediction")
    print(f"   - Sharpe Ratio >2.0 = Superior risk-adjusted returns")
    print()


if __name__ == "__main__":
    main()
