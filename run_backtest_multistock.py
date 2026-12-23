"""Backtest and Visualization for Multi-Stock Portfolio"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config_multistock import *
from src.data_fetcher_multistock import MultiStockDataFetcher
from src.environment_multistock import MultiStockTradingEnv
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime


def run_backtest(model, test_data):
    """Run backtest on test data"""
    
    print("\n" + "="*80)
    print("🧪 RUNNING BACKTEST ON TEST DATA")
    print("="*80 + "\n")
    
    # Create test environment
    test_env = MultiStockTradingEnv(
        stock_data=test_data,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
    )
    
    # Run episode
    obs, info = test_env.reset()
    done = False
    
    # Track metrics
    portfolio_values = [INITIAL_BALANCE]
    cash_values = [INITIAL_BALANCE]
    allocations_history = []
    actions_history = []
    dates = []
    
    # Get dates from test data
    sample_symbol = STOCKS[0]
    test_dates = test_data[sample_symbol].index[LOOKBACK_WINDOW:]
    
    step = 0
    while not done:
        # Predict action
        action, _ = model.predict(obs, deterministic=True)
        
        # Take step
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        
        # Record metrics
        portfolio_values.append(info['portfolio_value'])
        cash_values.append(info['cash'])
        allocations_history.append(info['allocations'])
        actions_history.append(action)
        dates.append(test_dates[step])
        
        step += 1
    
    print(f"✅ Backtest complete: {len(portfolio_values)} steps")
    
    return {
        'portfolio_values': np.array(portfolio_values),
        'cash_values': np.array(cash_values),
        'allocations_history': allocations_history,
        'actions_history': np.array(actions_history),
        'dates': dates,
    }


def calculate_metrics(results, test_data):
    """Calculate performance metrics"""
    
    portfolio_values = results['portfolio_values']
    
    # RL Model metrics
    initial_value = portfolio_values[0]
    final_value = portfolio_values[-1]
    total_return = (final_value - initial_value) / initial_value * 100
    
    # Daily returns
    daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]
    avg_daily_return = daily_returns.mean() * 100
    volatility = daily_returns.std() * 100
    sharpe_ratio = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)) if daily_returns.std() > 0 else 0
    
    # Max drawdown
    cummax = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - cummax) / cummax
    max_drawdown = drawdown.min() * 100
    
    # Buy & Hold baseline for each stock
    buy_hold_returns = {}
    for symbol in STOCKS:
        initial_price = test_data[symbol].iloc[LOOKBACK_WINDOW]['Close']
        final_price = test_data[symbol].iloc[-1]['Close']
        bh_return = (final_price / initial_price - 1) * 100
        buy_hold_returns[symbol] = bh_return
    
    # Equal-weighted buy & hold
    avg_buy_hold = np.mean(list(buy_hold_returns.values()))
    
    # Calculate equal-weighted buy & hold portfolio value over time
    buy_hold_portfolio = np.zeros(len(portfolio_values) - 1)  # -1 because we skip initial
    shares_per_stock = (initial_value / len(STOCKS))  # Equal allocation
    
    for i in range(len(buy_hold_portfolio)):
        value = 0
        for symbol in STOCKS:
            price_idx = LOOKBACK_WINDOW + i
            current_price = test_data[symbol].iloc[price_idx]['Close']
            initial_price = test_data[symbol].iloc[LOOKBACK_WINDOW]['Close']
            shares = shares_per_stock / initial_price
            value += shares * current_price
        buy_hold_portfolio[i] = value
    
    buy_hold_portfolio = np.concatenate([[initial_value], buy_hold_portfolio])
    
    # Allocation analysis
    allocations_array = np.array([list(a.values()) for a in results['allocations_history']])
    avg_allocations = allocations_array.mean(axis=0)
    
    metrics = {
        'model': {
            'initial_value': initial_value,
            'final_value': final_value,
            'total_return': total_return,
            'avg_daily_return': avg_daily_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
        },
        'buy_hold': {
            'individual_returns': buy_hold_returns,
            'avg_return': avg_buy_hold,
            'portfolio_values': buy_hold_portfolio,
        },
        'allocations': {
            'average': {symbol: avg_allocations[i] for i, symbol in enumerate(sorted(STOCKS))},
            'cash_avg': 1.0 - avg_allocations.sum(),
        }
    }
    
    return metrics


def print_results(metrics):
    """Print backtest results"""
    
    print("\n" + "="*80)
    print("📊 BACKTEST RESULTS")
    print("="*80 + "\n")
    
    model_metrics = metrics['model']
    buy_hold_metrics = metrics['buy_hold']
    
    print("🤖 RL MODEL PERFORMANCE:")
    print(f"   Initial Value: ${model_metrics['initial_value']:,.2f}")
    print(f"   Final Value: ${model_metrics['final_value']:,.2f}")
    print(f"   Total Return: {model_metrics['total_return']:+.2f}%")
    print(f"   Avg Daily Return: {model_metrics['avg_daily_return']:+.3f}%")
    print(f"   Volatility: {model_metrics['volatility']:.3f}%")
    print(f"   Sharpe Ratio: {model_metrics['sharpe_ratio']:.3f}")
    print(f"   Max Drawdown: {model_metrics['max_drawdown']:.2f}%")
    
    print(f"\n💼 BUY & HOLD BASELINE (Equal-Weighted):")
    for symbol, bh_return in buy_hold_metrics['individual_returns'].items():
        print(f"   {symbol}: {bh_return:+.2f}%")
    print(f"   Average: {buy_hold_metrics['avg_return']:+.2f}%")
    
    diff = model_metrics['total_return'] - buy_hold_metrics['avg_return']
    print(f"\n📈 COMPARISON:")
    if diff > 0:
        print(f"   ✅ Model BEAT buy-hold by {diff:+.2f}%! 🎉")
        print(f"   💰 Extra profit: ${(model_metrics['final_value'] - buy_hold_metrics['portfolio_values'][-1]):,.2f}")
    else:
        print(f"   ⚠️  Model underperformed buy-hold by {abs(diff):.2f}%")
        print(f"   💸 Missed profit: ${(buy_hold_metrics['portfolio_values'][-1] - model_metrics['final_value']):,.2f}")
    
    print(f"\n🎯 PORTFOLIO ALLOCATIONS (Average):")
    for symbol, alloc in metrics['allocations']['average'].items():
        print(f"   {symbol}: {alloc*100:.1f}%")
    print(f"   Cash: {metrics['allocations']['cash_avg']*100:.1f}%")
    
    print("\n" + "="*80 + "\n")


def visualize_results(results, metrics, test_data):
    """Create visualization plots"""
    
    print("📊 Creating visualizations...")
    
    portfolio_values = results['portfolio_values']
    buy_hold_values = metrics['buy_hold']['portfolio_values']
    dates = results['dates']
    allocations_history = results['allocations_history']
    actions_history = results['actions_history']
    
    # Create figure
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(5, 3, hspace=0.35, wspace=0.3)
    
    # 1. Portfolio Value Comparison (Large top panel) - ENHANCED WITH BUY/SELL SIGNALS
    ax1 = fig.add_subplot(gs[0:2, :])
    ax1.plot(dates, portfolio_values[1:], label=f'RL Model ({metrics["model"]["total_return"]:+.2f}%)', 
             linewidth=2.5, color='#06D6A0')
    
    # Add min/max buy-hold
    best_stock = max(metrics['buy_hold']['individual_returns'].items(), key=lambda x: x[1])
    worst_stock = min(metrics['buy_hold']['individual_returns'].items(), key=lambda x: x[1])
    
    # Calculate best and worst stock portfolios
    best_portfolio = [INITIAL_BALANCE]
    worst_portfolio = [INITIAL_BALANCE]
    for i in range(len(dates)):
        price_idx = LOOKBACK_WINDOW + i
        # Best stock
        initial_price_best = test_data[best_stock[0]].iloc[LOOKBACK_WINDOW]['Close']
        current_price_best = test_data[best_stock[0]].iloc[price_idx]['Close']
        best_portfolio.append(INITIAL_BALANCE * (current_price_best / initial_price_best))
        # Worst stock
        initial_price_worst = test_data[worst_stock[0]].iloc[LOOKBACK_WINDOW]['Close']
        current_price_worst = test_data[worst_stock[0]].iloc[price_idx]['Close']
        worst_portfolio.append(INITIAL_BALANCE * (current_price_worst / initial_price_worst))
    
    ax1.plot(dates, buy_hold_values[1:], label=f'Buy & Hold Avg ({metrics["buy_hold"]["avg_return"]:+.2f}%)', 
             linewidth=2.5, color='#FF6B35', linestyle='--')
    ax1.plot(dates, best_portfolio[1:], label=f'Best Stock ({best_stock[0]}: {best_stock[1]:+.2f}%)', 
             linewidth=2, color='gold', linestyle='-.', alpha=0.8)
    ax1.plot(dates, worst_portfolio[1:], label=f'Worst Stock ({worst_stock[0]}: {worst_stock[1]:+.2f}%)', 
             linewidth=2, color='red', linestyle='-.', alpha=0.8)
    ax1.axhline(y=INITIAL_BALANCE, color='gray', linestyle=':', alpha=0.5, linewidth=2)
    
    # Add buy/sell signals based on action changes
    strategy_names = ['EQUAL', 'TECH', 'CONSV', 'MOM', 'CASH', 'AGG']
    action_changes = []
    for i in range(1, len(actions_history)):
        if actions_history[i] != actions_history[i-1]:
            action_changes.append((i, actions_history[i]))
    
    # Mark strategy changes as buy/sell signals
    for change_idx, new_action in action_changes:
        if change_idx < len(dates):
            # Buy signal (going more aggressive: TECH, MOM, AGG)
            if new_action in [1, 3, 5]:  # TECH_HEAVY, MOMENTUM_TOP2, AGGRESSIVE_WINNER
                ax1.scatter(dates[change_idx], portfolio_values[change_idx+1], 
                           marker='^', color='green', s=100, alpha=0.6, zorder=5)
            # Sell signal (going defensive: CONSV, CASH)
            elif new_action in [2, 4]:  # CONSERVATIVE, CASH_HEAVY
                ax1.scatter(dates[change_idx], portfolio_values[change_idx+1], 
                           marker='v', color='red', s=100, alpha=0.6, zorder=5)
    
    # Add legend for buy/sell signals
    ax1.scatter([], [], marker='^', color='green', s=100, alpha=0.6, label='Buy Signal (Aggressive)')
    ax1.scatter([], [], marker='v', color='red', s=100, alpha=0.6, label='Sell Signal (Defensive)')
    
    ax1.set_title('💰 Portfolio Performance: RL vs Buy & Hold (Min/Max/Avg) + Buy/Sell Signals', fontsize=16, fontweight='bold', pad=15)
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax1.legend(loc='best', fontsize=9, ncol=3)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Allocation Over Time (Stacked Area)
    ax2 = fig.add_subplot(gs[2, :])
    allocations_array = np.array([[a[symbol] for symbol in STOCKS] for a in allocations_history])
    cash_array = np.array([a.get('cash', 0) for a in allocations_history])
    
    colors = ['#E63946', '#F1FAEE', '#A8DADC', '#457B9D', '#1D3557', '#FFB703']
    ax2.stackplot(dates, allocations_array.T, labels=STOCKS, colors=colors[:len(STOCKS)], alpha=0.7)
    ax2.plot(dates, cash_array, label='Cash', color='black', linewidth=2, linestyle='--')
    
    ax2.set_title('🎯 Portfolio Allocation Over Time', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Allocation', fontsize=12)
    ax2.legend(loc='upper left', fontsize=9, ncol=3)
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Strategy Usage Over Time
    ax3 = fig.add_subplot(gs[3, :])
    strategy_names = ['EQUAL', 'TECH', 'CONSV', 'MOM', 'CASH', 'AGG']
    strategy_colors = ['#E63946', '#F1FAEE', '#A8DADC', '#457B9D', '#1D3557', '#FFB703']
    
    # Count strategy usage
    for i, strategy_name in enumerate(strategy_names):
        strategy_mask = (actions_history == i).astype(int)
        ax3.fill_between(range(len(strategy_mask)), i, i+1, where=strategy_mask, 
                        alpha=0.7, color=strategy_colors[i], step='mid', label=strategy_name)
    
    ax3.set_title('🎯 Strategy Selection Over Time (Buy/Sell Decisions)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Trading Days', fontsize=12)
    ax3.set_ylabel('Active Strategy', fontsize=12)
    ax3.set_yticks(range(len(strategy_names)))
    ax3.set_yticklabels(strategy_names)
    ax3.legend(loc='upper right', fontsize=9, ncol=6)
    ax3.grid(True, alpha=0.3, axis='x')
    
    # 4. Returns Distribution
    ax4 = fig.add_subplot(gs[4, 0])
    daily_returns = np.diff(portfolio_values) / portfolio_values[:-1] * 100
    ax4.hist(daily_returns, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax4.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax4.axvline(daily_returns.mean(), color='green', linestyle='--', linewidth=2, 
                label=f'Mean: {daily_returns.mean():.3f}%')
    ax4.set_title('📊 Daily Returns Distribution', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Return (%)', fontsize=10)
    ax4.set_ylabel('Frequency', fontsize=10)
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # 5. Average Allocation Pie Chart
    ax5 = fig.add_subplot(gs[4, 1])
    avg_allocs = [metrics['allocations']['average'][s] for s in STOCKS]
    avg_allocs.append(metrics['allocations']['cash_avg'])
    labels = STOCKS + ['Cash']
    
    wedges, texts, autotexts = ax5.pie(avg_allocs, labels=labels, autopct='%1.1f%%',
                                        colors=colors, startangle=90)
    ax5.set_title('🎯 Average Allocation', fontsize=12, fontweight='bold')
    
    # 6. Drawdown
    ax6 = fig.add_subplot(gs[4, 2])
    cummax = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - cummax) / cummax * 100
    ax6.fill_between(range(len(drawdown)), 0, drawdown, alpha=0.5, color='red')
    ax6.plot(drawdown, color='darkred', linewidth=2)
    ax6.set_title(f'📉 Drawdown (Max: {drawdown.min():.2f}%)', fontsize=12, fontweight='bold')
    ax6.set_xlabel('Days', fontsize=10)
    ax6.set_ylabel('Drawdown (%)', fontsize=10)
    ax6.grid(True, alpha=0.3)
    
    # Main title
    plt.suptitle(f'🤖 Multi-Stock RL Portfolio Analysis | {len(STOCKS)} Stocks | {len(dates)} Days', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    # Save
    os.makedirs(PLOT_DIR, exist_ok=True)
    save_path = f"{PLOT_DIR}/multistock_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Visualization saved to: {save_path}")
    
    plt.show()


def main():
    print("\n" + "="*80)
    print("🧪 MULTI-STOCK PORTFOLIO BACKTEST & VISUALIZATION")
    print("="*80 + "\n")
    
    # Check if model exists
    model_path = f"{MODEL_PATH}.zip"
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print(f"Please train the model first: python train_multistock.py")
        return
    
    # Load model
    print(f"📦 Loading model from: {model_path}")
    model = PPO.load(model_path, device=DEVICE)
    print(f"✅ Model loaded")
    
    # Load data
    print(f"\n📂 Loading test data...")
    fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    _, test_data = fetcher.get_train_test_split(train_ratio=TRAIN_RATIO)
    print(f"✅ Test data loaded: {len(list(test_data.values())[0])} days")
    
    # Run backtest
    results = run_backtest(model, test_data)
    
    # Calculate metrics
    metrics = calculate_metrics(results, test_data)
    
    # Print results
    print_results(metrics)
    
    # Visualize
    visualize_results(results, metrics, test_data)
    
    print("\n✅ Backtest complete!\n")


if __name__ == "__main__":
    main()
