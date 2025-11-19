"""Test trained model on completely unseen stocks WITH CONTINUED LEARNING"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_fetcher_multistock import MultiStockDataFetcher
from src.environment_multistock import MultiStockTradingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import shutil

# NEW UNSEEN STOCKS (model has never seen these)
NEW_STOCKS = ['TSLA', 'GOOGL', 'META', 'AMZN', 'NFLX']

# Config (copied from original)
DATA_DIR = "data/stocks"
INITIAL_BALANCE = 10_000
LOOKBACK_WINDOW = 30
TRANSACTION_FEE = 0.001
TRAIN_RATIO = 0.8
DEVICE = 'cuda'

# Training config for CONTINUED LEARNING
CONTINUE_LEARNING_STEPS = 100_000  # 100K steps on new stocks (quick test)
LEARNING_RATE = 0.0003
BATCH_SIZE = 128

# Original model path
ORIGINAL_MODEL = "models/ppo_multistock_enhanced_v2.zip"
# Backup path (keep original safe!)
BACKUP_MODEL = "models/ppo_multistock_enhanced_v2_BACKUP.zip"
# New model name for continued learning
ADAPTED_MODEL = "models/ppo_multistock_adapted_unseen"


def backup_original_model():
    """Safely backup the original model"""
    print("\n" + "="*80)
    print("🔒 BACKING UP ORIGINAL MODEL (SAFETY FIRST!)")
    print("="*80 + "\n")
    
    if os.path.exists(ORIGINAL_MODEL):
        if not os.path.exists(BACKUP_MODEL):
            shutil.copy(ORIGINAL_MODEL, BACKUP_MODEL)
            print(f"✅ Original model backed up to: {BACKUP_MODEL}")
        else:
            print(f"✅ Backup already exists: {BACKUP_MODEL}")
    else:
        print(f"❌ Original model not found: {ORIGINAL_MODEL}")
        return False
    
    return True


class ProgressCallback(BaseCallback):
    """Callback for tracking training progress"""
    
    def __init__(self, check_freq: int, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf
    
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Get episode rewards from buffer
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep_info['r'] for ep_info in self.model.ep_info_buffer])
                mean_length = np.mean([ep_info['l'] for ep_info in self.model.ep_info_buffer])
                
                print(f"\n📊 Step {self.num_timesteps}/{CONTINUE_LEARNING_STEPS}")
                print(f"   Mean Reward: {mean_reward:.2f}")
                print(f"   Mean Episode Length: {mean_length:.0f}")
                
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    print(f"   🎉 New best mean reward: {self.best_mean_reward:.2f}")
        
        return True


def test_before_learning(model, test_data):
    """Test model BEFORE learning on new stocks"""
    
    print("\n" + "="*80)
    print("🧪 PHASE 1: TESTING BEFORE LEARNING (Baseline)")
    print("="*80 + "\n")
    
    test_env = MultiStockTradingEnv(
        stock_data=test_data,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
    )
    
    obs, info = test_env.reset()
    done = False
    portfolio_values = [INITIAL_BALANCE]
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        portfolio_values.append(info['portfolio_value'])
    
    portfolio_values = np.array(portfolio_values)
    total_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0] * 100
    
    print(f"✅ Before Learning: {total_return:+.2f}% return")
    
    return total_return, portfolio_values


def continue_learning(model, train_data):
    """Continue learning on NEW unseen stocks"""
    
    print("\n" + "="*80)
    print("🎓 PHASE 2: CONTINUED LEARNING ON NEW STOCKS")
    print(f"📚 Training for {CONTINUE_LEARNING_STEPS:,} steps")
    print("="*80 + "\n")
    
    # Create training environment
    train_env = MultiStockTradingEnv(
        stock_data=train_data,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
    )
    
    # Set environment for learning
    model.set_env(train_env)
    
    # Create callback
    callback = ProgressCallback(check_freq=25000)  # Update every 25K steps
    
    # CONTINUE LEARNING
    print("🚀 Starting continued learning...")
    model.learn(
        total_timesteps=CONTINUE_LEARNING_STEPS,
        callback=callback,
        progress_bar=True,
        reset_num_timesteps=False,  # Don't reset timestep counter
    )
    
    print(f"\n✅ Learning complete!")
    
    # Save adapted model
    model.save(ADAPTED_MODEL)
    print(f"💾 Adapted model saved to: {ADAPTED_MODEL}.zip")
    
    return model


def test_after_learning(model, test_data):
    """Test model AFTER learning on new stocks"""
    
    print("\n" + "="*80)
    print("🧪 PHASE 3: TESTING AFTER LEARNING")
    print("="*80 + "\n")
    
    test_env = MultiStockTradingEnv(
        stock_data=test_data,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
    )
    
    obs, info = test_env.reset()
    done = False
    portfolio_values = [INITIAL_BALANCE]
    actions_history = []
    
    sample_symbol = NEW_STOCKS[0]
    test_dates = test_data[sample_symbol].index[LOOKBACK_WINDOW:]
    dates = []
    
    step = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        portfolio_values.append(info['portfolio_value'])
        actions_history.append(action)
        dates.append(test_dates[step])
        step += 1
    
    portfolio_values = np.array(portfolio_values)
    total_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0] * 100
    
    print(f"✅ After Learning: {total_return:+.2f}% return")
    
    return total_return, portfolio_values, actions_history, dates


def test_on_unseen_stocks():
    """Test model on completely new stocks WITH CONTINUED LEARNING"""
    
    print("\n" + "="*80)
    print("🧪 UNSEEN STOCK TEST WITH CONTINUED LEARNING")
    print(f"📊 New Stocks: {NEW_STOCKS}")
    print("="*80 + "\n")
    
    # Load original model
    print(f"📦 Loading ORIGINAL model from: {ORIGINAL_MODEL}")
    model = PPO.load(ORIGINAL_MODEL, device=DEVICE)
    print(f"✅ Model loaded (trained on AAPL, MSFT, NVDA, JPM, JNJ)")
    
    # Load NEW unseen data
    print(f"\n📂 Loading UNSEEN stock data: {NEW_STOCKS}")
    fetcher = MultiStockDataFetcher(NEW_STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    train_data, test_data = fetcher.get_train_test_split(train_ratio=TRAIN_RATIO)
    print(f"✅ Data loaded: {len(list(train_data.values())[0])} train days, {len(list(test_data.values())[0])} test days")
    
    # PHASE 1: Test BEFORE learning
    return_before, portfolio_before = test_before_learning(model, test_data)
    
    # PHASE 2: CONTINUE LEARNING on new stocks
    model = continue_learning(model, train_data)
    
    # PHASE 3: Test AFTER learning
    return_after, portfolio_after, actions_history, dates = test_after_learning(model, test_data)
    
    # Calculate buy & hold
    buy_hold_returns = {}
    for symbol in NEW_STOCKS:
        initial_price = test_data[symbol].iloc[LOOKBACK_WINDOW]['Close']
        final_price = test_data[symbol].iloc[-1]['Close']
        bh_return = (final_price / initial_price - 1) * 100
        buy_hold_returns[symbol] = bh_return
    
    avg_buy_hold = np.mean(list(buy_hold_returns.values()))
    best_stock = max(buy_hold_returns.items(), key=lambda x: x[1])
    worst_stock = min(buy_hold_returns.items(), key=lambda x: x[1])
    
    # Calculate improvement
    improvement = return_after - return_before
    
    # Results
    print("\n" + "="*80)
    print("📊 FINAL RESULTS: BEFORE vs AFTER LEARNING")
    print("="*80 + "\n")
    
    print("🤖 RL MODEL PERFORMANCE:")
    print(f"   BEFORE Learning: {return_before:+.2f}%")
    print(f"   AFTER Learning:  {return_after:+.2f}%")
    print(f"   Improvement: {improvement:+.2f}% {'✅' if improvement > 0 else '⚠️'}")
    
    print(f"\n💼 BUY & HOLD (New Stocks):")
    for symbol, ret in buy_hold_returns.items():
        print(f"   {symbol}: {ret:+.2f}%")
    print(f"   Average: {avg_buy_hold:+.2f}%")
    print(f"   Best: {best_stock[0]} ({best_stock[1]:+.2f}%)")
    print(f"   Worst: {worst_stock[0]} ({worst_stock[1]:+.2f}%)")
    
    print(f"\n📈 COMPARISON:")
    diff_after = return_after - avg_buy_hold
    if diff_after > 0:
        print(f"   ✅ Model BEAT buy-hold by {diff_after:+.2f}% after learning! 🎉")
        print(f"   💡 Adaptation: SUCCESSFUL")
    else:
        print(f"   ⚠️  Model underperformed by {abs(diff_after):.2f}%")
        if improvement > 0:
            print(f"   💡 But model improved {improvement:+.2f}% from learning!")
        else:
            print(f"   💡 Adaptation: Needs more training")
    
    print("\n" + "="*80 + "\n")
    
    # Visualization
    visualize_learning_comparison(portfolio_before, portfolio_after, buy_hold_returns, dates, 
                                   return_before, return_after, avg_buy_hold, improvement,
                                   best_stock, worst_stock, actions_history)
    
    return {
        'before': return_before,
        'after': return_after,
        'improvement': improvement,
        'buy_hold_avg': avg_buy_hold,
    }


def visualize_learning_comparison(portfolio_before, portfolio_after, buy_hold_returns, dates, 
                                   return_before, return_after, bh_avg, improvement,
                                   best_stock, worst_stock, actions_history):
    """Visualize before/after learning comparison"""
    
    print("📊 Creating visualization...")
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    # 1. Portfolio Value Comparison: Before vs After
    ax1 = fig.add_subplot(gs[0:2, :])
    ax1.plot(dates, portfolio_before[1:], label=f'Before Learning ({return_before:+.2f}%)', 
             linewidth=3, color='#FF6B35', linestyle='--', alpha=0.7)
    ax1.plot(dates, portfolio_after[1:], label=f'After Learning ({return_after:+.2f}%)', 
             linewidth=3, color='#06D6A0')
    
    # Add buy-hold lines
    bh_final = INITIAL_BALANCE * (1 + bh_avg/100)
    best_final = INITIAL_BALANCE * (1 + best_stock[1]/100)
    worst_final = INITIAL_BALANCE * (1 + worst_stock[1]/100)
    
    ax1.axhline(y=INITIAL_BALANCE, color='gray', linestyle=':', alpha=0.5, linewidth=2, label='Initial')
    ax1.axhline(y=bh_final, color='orange', linestyle='--', alpha=0.7, linewidth=2,
                label=f'Buy & Hold Avg ({bh_avg:+.2f}%)')
    ax1.axhline(y=best_final, color='gold', linestyle='-.', alpha=0.5, linewidth=1.5,
                label=f'Best Stock: {best_stock[0]} ({best_stock[1]:+.2f}%)')
    ax1.axhline(y=worst_final, color='red', linestyle='-.', alpha=0.5, linewidth=1.5,
                label=f'Worst Stock: {worst_stock[0]} ({worst_stock[1]:+.2f}%)')
    
    # Highlight improvement area
    if improvement > 0:
        ax1.fill_between(dates, portfolio_before[1:], portfolio_after[1:], 
                         where=(portfolio_after[1:] >= portfolio_before[1:]), 
                         alpha=0.2, color='green', label=f'Learning Gain (+{improvement:.2f}%)')
    
    ax1.set_title(f'🎓 LEARNING IMPACT: Before vs After on UNSEEN Stocks ({", ".join(NEW_STOCKS)})', 
                  fontsize=16, fontweight='bold', pad=15)
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax1.legend(loc='best', fontsize=9, ncol=3)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Add result box
    if return_after > bh_avg:
        result_text = f"✅ BEAT Buy & Hold!\n+{return_after - bh_avg:.2f}%"
        box_color = 'lightgreen'
    else:
        result_text = f"Still learning...\n{return_after - bh_avg:.2f}%"
        box_color = 'lightyellow'
    
    result_text += f"\n\nImprovement from\nContinued Learning:\n+{improvement:.2f}%"
    
    ax1.text(0.02, 0.98, result_text, transform=ax1.transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))
    
    # 2. Performance Comparison Bar Chart
    ax2 = fig.add_subplot(gs[2, 0])
    categories = ['Before\nLearning', 'After\nLearning', 'Buy & Hold\nAvg']
    values = [return_before, return_after, bh_avg]
    colors_bar = ['#FF6B35', '#06D6A0', 'orange']
    
    bars = ax2.bar(categories, values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
    
    ax2.set_title('📊 Performance Comparison', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Return (%)', fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:+.1f}%', ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=11, fontweight='bold')
    
    # 3. Individual Stock Returns
    ax3 = fig.add_subplot(gs[2, 1])
    stocks = list(buy_hold_returns.keys())
    returns = list(buy_hold_returns.values())
    colors_stocks = ['gold' if s == best_stock[0] else 'red' if s == worst_stock[0] else 'steelblue' 
                     for s in stocks]
    
    bars = ax3.bar(stocks, returns, color=colors_stocks, alpha=0.7, edgecolor='black')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax3.axhline(y=bh_avg, color='orange', linestyle='--', linewidth=2, alpha=0.7)
    ax3.axhline(y=return_after, color='green', linestyle='--', linewidth=2, alpha=0.7)
    
    ax3.set_title('📈 Individual Stock Returns', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Return (%)', fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:+.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=9)
    
    # 4. Strategy Usage (After Learning)
    ax4 = fig.add_subplot(gs[2, 2])
    strategy_names = ['EQUAL', 'TECH', 'CONSV', 'MOM', 'CASH', 'AGG']
    strategy_counts = [np.sum(actions_history == i) for i in range(len(strategy_names))]
    
    colors_pie = ['#E63946', '#F1FAEE', '#A8DADC', '#457B9D', '#1D3557', '#FFB703']
    wedges, texts, autotexts = ax4.pie(strategy_counts, labels=strategy_names, autopct='%1.1f%%',
                                        colors=colors_pie, startangle=90)
    ax4.set_title('🎯 Strategy Usage\n(After Learning)', fontsize=12, fontweight='bold')
    
    # Main title
    plt.suptitle(f'🎓 CONTINUED LEARNING TEST: {CONTINUE_LEARNING_STEPS:,} steps on UNSEEN stocks', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    # Save
    os.makedirs("logs/plots_multistock", exist_ok=True)
    save_path = f"logs/plots_multistock/continued_learning_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Visualization saved: {save_path}")
    
    plt.show()


def main():
    print("\n" + "="*80)
    print("🎓 CONTINUED LEARNING ON UNSEEN STOCKS")
    print("="*80)
    print("\n⚠️  EXPERIMENT DESIGN:")
    print("   1. Backup original model (safety)")
    print("   2. Test on UNSEEN stocks BEFORE learning (baseline)")
    print(f"   3. Continue learning for {CONTINUE_LEARNING_STEPS:,} steps")
    print("   4. Test on same stocks AFTER learning (improvement)")
    print("   5. Compare: Before vs After vs Buy & Hold\n")
    
    # Backup original model
    if not backup_original_model():
        print("❌ Cannot proceed without backup")
        return
    
    # Test with continued learning
    results = test_on_unseen_stocks()
    
    print("\n✅ Experiment complete!")
    print(f"\n💡 Original model is safe at: {BACKUP_MODEL}")
    print(f"📊 Adapted model saved at: {ADAPTED_MODEL}.zip")
    print(f"🎓 Learning improved performance by: {results['improvement']:+.2f}%\n")


if __name__ == "__main__":
    main()
