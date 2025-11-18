"""Advanced visualization with buy/sell signals and price overlay"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config import *
from src.data_fetcher import DataFetcher


def plot_detailed_trading_activity():
    """Plot detailed trading activity with buy/sell signals on price chart"""
    
    results_path = "logs/backtest_results.npz"
    
    if not os.path.exists(results_path):
        print("❌ No backtest results found!")
        print("Please run 'python main.py' first.")
        return
    
    print("\n" + "="*60)
    print("📊 DETAILED TRADING ANALYSIS")
    print("="*60 + "\n")
    
    # Load results
    data = np.load(results_path, allow_pickle=True)
    portfolio_values = data['portfolio_values']
    actions = data['actions']
    test_prices = data['test_prices']
    
    # Calculate Buy & Hold baseline
    initial_balance = INITIAL_BALANCE
    shares_if_bought = initial_balance / test_prices[0]
    buy_hold_values = shares_if_bought * test_prices
    
    print(f"\n📌 TEST PERIOD SUMMARY:")
    print(f"   First Price: ${test_prices[0]:.2f}")
    print(f"   Last Price: ${test_prices[-1]:.2f}")
    print(f"   Price Change: {((test_prices[-1] - test_prices[0]) / test_prices[0] * 100):+.2f}%")
    print(f"   Total Days: {len(test_prices)}")
    
    buy_hold_return = (buy_hold_values[-1] - initial_balance) / initial_balance * 100
    print(f"\n💼 BUY & HOLD STRATEGY:")
    print(f"   If you bought {shares_if_bought:.2f} shares on day 1:")
    print(f"   Initial: ${initial_balance:,.2f}")
    print(f"   Final: ${buy_hold_values[-1]:,.2f}")
    print(f"   Return: {buy_hold_return:+.2f}%")
    
    model_return = (portfolio_values[-1] - initial_balance) / initial_balance * 100
    print(f"\n🤖 RL MODEL PERFORMANCE:")
    print(f"   Initial: ${initial_balance:,.2f}")
    print(f"   Final: ${portfolio_values[-1]:,.2f}")
    print(f"   Return: {model_return:+.2f}%")
    
    diff = model_return - buy_hold_return
    if diff > 0:
        print(f"\n✅ Model BEAT buy-hold by {diff:+.2f}%!")
    else:
        print(f"\n⚠️ Model UNDERPERFORMED buy-hold by {abs(diff):.2f}%")
        print(f"   (Buy-hold would give you ${buy_hold_values[-1] - portfolio_values[-1]:,.2f} more)")
    
    # Load test data for dates
    fetcher = DataFetcher(TICKER_SYMBOL, START_DATE, END_DATE)
    try:
        df = fetcher.load_preprocessed_data(TICKER_SYMBOL, data_dir="data/stocks")
    except:
        print("⚠️ Could not load data for dates, using indices instead")
        df = None
    
    _, test_df = fetcher.get_train_test_split(train_ratio=0.8)
    test_dates = test_df.index[LOOKBACK_WINDOW:LOOKBACK_WINDOW+len(actions)]
    
    # Calculate portfolio metrics
    shares_held = []
    balance = INITIAL_BALANCE
    shares = 0
    
    for i, action in enumerate(actions):
        price = test_prices[i]
        
        if action == 0:  # SELL
            if shares > 0:
                balance += shares * price
                shares = 0
        elif action == 2:  # BUY
            if balance > 0:
                shares = balance / price
                balance = 0
        
        shares_held.append(shares)
    
    # Find buy and sell points
    buy_points = []
    sell_points = []
    
    for i, action in enumerate(actions):
        if action == 2:  # BUY
            buy_points.append(i)
        elif action == 0:  # SELL
            sell_points.append(i)
    
    # Create detailed figure
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(4, 2, hspace=0.3, wspace=0.3)
    
    # 1. Stock Price with Buy/Sell Signals
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(test_prices, linewidth=2, color='#2E86AB', label='Stock Price', alpha=0.7)
    
    # Mark buy points
    if buy_points:
        ax1.scatter(buy_points, test_prices[buy_points], 
                   color='green', marker='^', s=100, 
                   label=f'BUY ({len(buy_points)})', zorder=5, alpha=0.8)
    
    # Mark sell points
    if sell_points:
        ax1.scatter(sell_points, test_prices[sell_points], 
                   color='red', marker='v', s=100, 
                   label=f'SELL ({len(sell_points)})', zorder=5, alpha=0.8)
    
    ax1.set_title('📈 Stock Price with Trading Signals', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price ($)', fontsize=12)
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Portfolio Value vs Buy & Hold
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(portfolio_values, linewidth=2.5, color='#06D6A0', label=f'RL Model (${portfolio_values[-1]:,.0f}, {model_return:+.2f}%)')
    ax2.plot(buy_hold_values, linewidth=2.5, color='#FF6B35', linestyle='--', label=f'Buy & Hold (${buy_hold_values[-1]:,.0f}, {buy_hold_return:+.2f}%)')
    ax2.axhline(y=INITIAL_BALANCE, color='gray', linestyle=':', alpha=0.5, linewidth=2, label='Initial Balance')
    
    # Highlight the better performer
    if model_return > buy_hold_return:
        ax2.fill_between(range(len(portfolio_values)), buy_hold_values, portfolio_values, 
                         where=(np.array(portfolio_values) >= buy_hold_values), 
                         alpha=0.2, color='green', label='RL Advantage')
    else:
        ax2.fill_between(range(len(portfolio_values)), portfolio_values, buy_hold_values, 
                         where=(np.array(buy_hold_values) >= portfolio_values), 
                         alpha=0.2, color='red', label='Buy-Hold Advantage')
    
    ax2.set_title('💰 Portfolio Comparison: RL Model vs Buy & Hold', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Value ($)', fontsize=12)
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Shares Held
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.fill_between(range(len(shares_held)), shares_held, alpha=0.5, color='#A23B72')
    ax3.plot(shares_held, linewidth=2, color='#A23B72')
    ax3.set_title('📦 Shares Held', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Shares', fontsize=12)
    ax3.set_xlabel('Trading Days', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    # 4. Returns Distribution
    ax4 = fig.add_subplot(gs[2, 1])
    returns = np.diff(portfolio_values) / portfolio_values[:-1] * 100
    ax4.hist(returns, bins=30, alpha=0.7, color='#F18F01', edgecolor='black')
    ax4.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax4.set_title('📊 Daily Returns Distribution', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Return (%)', fontsize=12)
    ax4.set_ylabel('Frequency', fontsize=12)
    ax4.grid(True, alpha=0.3)
    
    # 5. Action Timeline
    ax5 = fig.add_subplot(gs[3, :])
    colors = ['red' if a == 0 else 'gray' if a == 1 else 'green' for a in actions]
    ax5.scatter(range(len(actions)), actions, c=colors, alpha=0.6, s=20)
    ax5.set_yticks([0, 1, 2])
    ax5.set_yticklabels(['SELL', 'HOLD', 'BUY'])
    ax5.set_title('🎯 Trading Actions Timeline', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Trading Days', fontsize=12)
    ax5.grid(True, alpha=0.3)
    
    # Add overall stats
    final_value = portfolio_values[-1]
    total_return = (final_value - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    num_trades = len(buy_points) + len(sell_points)
    
    stats_text = f"""TEST PERIOD:
    First Price: ${test_prices[0]:.2f}
    Last Price: ${test_prices[-1]:.2f}
    Price Change: {((test_prices[-1]-test_prices[0])/test_prices[0]*100):+.2f}%
    
    BUY & HOLD:
    Final: ${buy_hold_values[-1]:,.2f}
    Return: {buy_hold_return:+.2f}%
    
    RL MODEL:
    Final: ${final_value:,.2f}
    Return: {total_return:+.2f}%
    
    DIFFERENCE: {total_return - buy_hold_return:+.2f}%
    
    TRADES:
    Buy: {len(buy_points)} | Sell: {len(sell_points)}
    Hold: {actions.tolist().count(1)} | Total: {num_trades}
    """
    
    fig.text(0.02, 0.98, stats_text, transform=fig.transFigure, 
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'🤖 RL Trading Agent - Detailed Analysis ({TICKER_SYMBOL})', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # Save
    os.makedirs(PLOT_DIR, exist_ok=True)
    save_path = f"{PLOT_DIR}/detailed_trading_analysis.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Detailed analysis saved to: {save_path}")
    
    plt.show()
    
    # Print trading insights
    print("\n" + "="*60)
    print("🔍 TRADING INSIGHTS")
    print("="*60)
    
    # Analyze consecutive actions
    consecutive_holds = 0
    max_consecutive_holds = 0
    for action in actions:
        if action == 1:
            consecutive_holds += 1
            max_consecutive_holds = max(max_consecutive_holds, consecutive_holds)
        else:
            consecutive_holds = 0
    
    print(f"\n📊 Trading Behavior:")
    print(f"   Average holding period: {max_consecutive_holds} days")
    print(f"   Trading frequency: {num_trades / len(actions) * 100:.1f}% of days")
    print(f"   Buy/Sell ratio: {len(buy_points) / len(sell_points):.2f}" if sell_points else "N/A")
    
    # Price vs Action analysis
    avg_buy_price = np.mean(test_prices[buy_points]) if buy_points else 0
    avg_sell_price = np.mean(test_prices[sell_points]) if sell_points else 0
    
    print(f"\n💡 Price Analysis:")
    print(f"   Average buy price: ${avg_buy_price:.2f}")
    print(f"   Average sell price: ${avg_sell_price:.2f}")
    if avg_sell_price > avg_buy_price:
        print(f"   ✅ Agent selling higher than buying on average!")
    else:
        print(f"   ⚠️ Agent selling lower than buying on average")
    
    print("\n" + "="*60 + "\n")


if __name__ == "__main__":# Simplified action space:
Actions: [CASH, INVESTED]  # Sadece 2 seçenek!

# INVESTED → Tüm parayı hisseye yatır
# CASH → Tüm hisseyi sat, nakit tut
    plot_detailed_trading_activity()
