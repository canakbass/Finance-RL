"""Quick backtest script for already trained model"""

import os
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config import *
from src.data_fetcher import DataFetcher
from src.environment import TradingEnv
from src.agent import TradingAgent
from src.utils import calculate_metrics, print_metrics


def run_backtest():
    """Run backtest on trained model"""
    
    print("\n" + "="*60)
    print("📈 BACKTESTING TRAINED MODEL")
    print("="*60 + "\n")
    
    # Check if model exists
    model_path = f"{MODEL_PATH}.zip"
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please run 'python main.py' first to train the model.")
        return
    
    # Load data
    print("📂 Loading data...")
    fetcher = DataFetcher(TICKER_SYMBOL, START_DATE, END_DATE)
    
    try:
        df = fetcher.load_preprocessed_data(TICKER_SYMBOL, data_dir="data/stocks")
    except FileNotFoundError:
        print("❌ Data not found! Run 'python download_data.py' first.")
        return
    
    # Split data
    train_df, test_df = fetcher.get_train_test_split(train_ratio=0.8)
    
    # Normalizasyon istatistikleri eğitim bölümünden gelir (test verisi sızmasın)
    train_env = TradingEnv(
        df=train_df,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE
    )
    
    # Create test environment
    test_env = TradingEnv(
        df=test_df,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
        feature_means=train_env.feature_means,  # test istatistiği kullanma (sızıntı)
        feature_stds=train_env.feature_stds
    )
    
    # Load trained model directly
    from stable_baselines3 import PPO
    print(f"🤖 Loading trained model from {model_path}...")
    
    try:
        model = PPO.load(model_path)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Run backtest
    obs, _ = test_env.reset()
    done = False
    actions = []
    
    print("\n🔄 Running backtest...")
    
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        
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
        pct = count / len(actions) * 100 if actions else 0
        print(f"   {name}: {count} ({pct:.1f}%)")
    
    # Save results
    results_path = "logs/backtest_results.npz"
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    np.savez(
        results_path,
        portfolio_values=portfolio_values,
        actions=actions,
        test_prices=test_df['close'].values[LOOKBACK_WINDOW:],
        metrics=metrics
    )
    
    print(f"\n💾 Results saved to {results_path}")
    print("\n" + "="*60)
    print("✅ BACKTEST COMPLETED!")
    print("="*60)
    print("\nNext: Run 'python visualize_results.py' to see detailed plots\n")


if __name__ == "__main__":
    run_backtest()
