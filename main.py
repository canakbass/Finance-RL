"""Main training script for the RL trading agent"""

import os
import sys
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config import *
from src.data_fetcher import DataFetcher
from src.environment import TradingEnv
from src.agent import TradingAgent, TradingCallback
from src.utils import calculate_metrics, print_metrics


def main():
    """Main training pipeline"""
    
    print("\n" + "="*60)
    print("🤖 FINANCE-RL: REINFORCEMENT LEARNING TRADING SYSTEM")
    print("="*60 + "\n")
    
    # Step 1: Data Preparation
    print("📊 STEP 1: DATA PREPARATION")
    print("-" * 60)
    
    # Önce indirilen veriyi kullanmayı dene
    fetcher = DataFetcher(TICKER_SYMBOL, START_DATE, END_DATE)
    
    try:
        print(f"📂 Trying to load pre-downloaded data for {TICKER_SYMBOL}...")
        df = fetcher.load_preprocessed_data(TICKER_SYMBOL, data_dir="data/stocks")
    except FileNotFoundError:
        print(f"⚠️  Pre-downloaded data not found!")
        print(f"💡 TIP: Run 'python download_data.py' to download 100 stocks at once")
        print(f"🌐 Falling back to live download...")
        df = fetcher.prepare_data(DATA_PATH)
    
    # Split data
    train_df, test_df = fetcher.get_train_test_split(train_ratio=0.8)
    
    print(f"\n✅ Data prepared successfully!")
    print(f"   Training set: {len(train_df)} days")
    print(f"   Test set: {len(test_df)} days")
    print(f"   Features: {len(df.columns)} columns")
    
    # Step 2: Environment Setup
    print("\n" + "="*60)
    print("🎮 STEP 2: ENVIRONMENT SETUP")
    print("-" * 60)
    
    train_env = TradingEnv(
        df=train_df,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE
    )
    
    print(f"\n✅ Training environment created!")
    print(f"   Initial Balance: ${INITIAL_BALANCE:,}")
    print(f"   Lookback Window: {LOOKBACK_WINDOW} days")
    print(f"   Transaction Fee: {TRANSACTION_FEE*100}%")
    print(f"   State Space: {train_env.observation_space.shape}")
    print(f"   Action Space: {train_env.action_space.n} actions [SELL, HOLD, BUY]")
    
    # Step 3: Agent Training
    print("\n" + "="*60)
    print("🚀 STEP 3: AGENT TRAINING")
    print("-" * 60)
    
    agent = TradingAgent(
        env=train_env,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        verbose=1,
        device=DEVICE
    )
    
    # Create callback for monitoring
    callback = TradingCallback(check_freq=1000, verbose=1)
    
    # Train the agent
    print(f"\n🎯 Training with PPO algorithm...")
    print(f"   Total Timesteps: {TOTAL_TIMESTEPS:,}")
    print(f"   Learning Rate: {LEARNING_RATE}")
    print(f"   Batch Size: {BATCH_SIZE}")
    
    agent.train(total_timesteps=TOTAL_TIMESTEPS, callback=callback)
    
    # Save the trained model
    model_save_path = f"{MODEL_PATH}.zip"
    agent.save(model_save_path)
    
    print("\n" + "="*60)
    print("📈 STEP 4: BACKTESTING ON TEST SET")
    print("-" * 60)
    
    test_env = TradingEnv(
        df=test_df,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
        feature_means=train_env.feature_means,  # test istatistiği kullanma (sızıntı)
        feature_stds=train_env.feature_stds
    )
    
    # Load the model directly for backtest
    from stable_baselines3 import PPO
    print(f"\n🤖 Loading trained model for backtest...")
    trained_model = PPO.load(f"{MODEL_PATH}.zip")
    
    # Run backtest
    obs, _ = test_env.reset()
    done = False
    actions = []
    
    print("\n🔄 Running backtest...")
    
    try:
        while not done:
            action, _states = trained_model.predict(obs, deterministic=True)
            
            # Handle both scalar and array actions
            if isinstance(action, np.ndarray):
                if action.ndim == 0:  # 0-dimensional array
                    action_int = int(action.item())
                else:  # 1D array
                    action_int = int(action[0])
            else:
                action_int = int(action)
            
            actions.append(action_int)
            obs, reward, terminated, truncated, info = test_env.step(action_int)
            done = terminated or truncated
    except Exception as e:
        print(f"\n⚠️  Backtest encountered an error: {e}")
        print("Model training completed successfully, but backtest failed.")
        print(f"Model saved at: {MODEL_PATH}.zip")
        print("\nYou can try running backtest separately later with Python 3.11 or lower.")
        return
    
    # Get results
    portfolio_values = test_env.get_portfolio_history()
    
    # Calculate metrics
    metrics = calculate_metrics(portfolio_values, INITIAL_BALANCE)
    
    # Print results
    print("\n" + "="*60)
    print("🎯 BACKTEST RESULTS")
    print("="*60)
    print_metrics(metrics)
    
    # Compare with Buy-and-Hold
    print("📊 COMPARISON WITH BUY-AND-HOLD")
    print("-" * 60)
    
    initial_price = test_df['close'].iloc[LOOKBACK_WINDOW]
    final_price = test_df['close'].iloc[-1]
    shares_if_bought = INITIAL_BALANCE / initial_price
    buy_hold_value = shares_if_bought * final_price
    buy_hold_return = (buy_hold_value - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    
    print(f"\n📈 Buy-and-Hold Strategy:")
    print(f"   Initial Price: ${initial_price:.2f}")
    print(f"   Final Price: ${final_price:.2f}")
    print(f"   Shares Bought: {shares_if_bought:.2f}")
    print(f"   Final Value: ${buy_hold_value:,.2f}")
    print(f"   Total Return: {buy_hold_return:+.2f}%")
    
    print(f"\n🤖 RL Agent:")
    print(f"   Final Value: ${metrics['final_value']:,.2f}")
    print(f"   Total Return: {metrics['total_return_pct']:+.2f}%")
    
    difference = metrics['final_value'] - buy_hold_value
    if difference > 0:
        print(f"\n✅ RL Agent BEAT Buy-and-Hold by ${difference:,.2f} ({difference/INITIAL_BALANCE*100:.2f}%)")
    else:
        print(f"\n❌ RL Agent UNDERPERFORMED Buy-and-Hold by ${-difference:,.2f} ({-difference/INITIAL_BALANCE*100:.2f}%)")
    
    # Action distribution
    print(f"\n📊 Action Distribution:")
    action_names = ['SELL', 'HOLD', 'BUY']
    for i, name in enumerate(action_names):
        count = actions.count(i)
        pct = count / len(actions) * 100
        print(f"   {name}: {count} ({pct:.1f}%)")
    
    # Save results
    print("\n" + "="*60)
    print("💾 SAVING RESULTS")
    print("-" * 60)
    
    # Save portfolio history
    results_path = "logs/backtest_results.npz"
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    np.savez(
        results_path,
        portfolio_values=portfolio_values,
        actions=actions,
        test_prices=test_df['close'].values[LOOKBACK_WINDOW:],
        metrics=metrics
    )
    
    print(f"\n✅ Results saved to {results_path}")
    print(f"✅ Model saved to {model_save_path}")
    
    print("\n" + "="*60)
    print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\nNext steps:")
    print(f"  1. Run 'python visualize_results.py' to see detailed plots")
    print(f"  2. Check logs/ folder for TensorBoard logs")
    print(f"  3. Modify config.py to try different stocks or parameters")
    print("\n")


if __name__ == "__main__":
    main()
