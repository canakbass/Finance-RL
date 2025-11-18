"""Visualize backtest results"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config import *
from src.utils import (
    plot_portfolio_performance,
    plot_actions_distribution,
    compare_strategies,
    calculate_metrics
)


def main():
    """Load and visualize backtest results"""
    
    results_path = "logs/backtest_results.npz"
    
    if not os.path.exists(results_path):
        print("❌ No backtest results found!")
        print("Please run 'python main.py' first to train the model and generate results.")
        return
    
    print("\n" + "="*60)
    print("📊 VISUALIZING BACKTEST RESULTS")
    print("="*60 + "\n")
    
    # Load results
    print("📂 Loading results...")
    data = np.load(results_path, allow_pickle=True)
    
    portfolio_values = data['portfolio_values']
    actions = data['actions'].tolist()
    test_prices = data['test_prices']
    
    print(f"✅ Loaded {len(portfolio_values)} days of data")
    
    # Create plots directory
    os.makedirs(PLOT_DIR, exist_ok=True)
    
    # Plot 1: Portfolio Performance
    print("\n📈 Generating portfolio performance plot...")
    plot_portfolio_performance(
        portfolio_values=portfolio_values,
        stock_prices=test_prices,
        initial_balance=INITIAL_BALANCE,
        save_path=f"{PLOT_DIR}/portfolio_performance.png"
    )
    
    # Plot 2: Actions Distribution
    print("\n📊 Generating actions distribution plot...")
    plot_actions_distribution(
        actions=actions,
        save_path=f"{PLOT_DIR}/actions_distribution.png"
    )
    
    # Plot 3: Comparison Table
    print("\n📋 Generating comparison table...")
    
    # Calculate buy-and-hold values
    initial_price = test_prices[0]
    shares_if_bought = INITIAL_BALANCE / initial_price
    buy_hold_values = shares_if_bought * test_prices
    
    comparison_df = compare_strategies(
        rl_values=portfolio_values,
        bh_values=buy_hold_values,
        initial_balance=INITIAL_BALANCE
    )
    
    print("\n" + "="*60)
    print("📊 STRATEGY COMPARISON")
    print("="*60)
    print(comparison_df.to_string())
    print("="*60 + "\n")
    
    # Save comparison table
    comparison_df.to_csv(f"{PLOT_DIR}/strategy_comparison.csv")
    print(f"✅ Comparison table saved to {PLOT_DIR}/strategy_comparison.csv")
    
    print("\n" + "="*60)
    print("🎉 VISUALIZATION COMPLETED!")
    print("="*60)
    print(f"\nAll plots saved to: {PLOT_DIR}/")
    print(f"  - portfolio_performance.png")
    print(f"  - actions_distribution.png")
    print(f"  - strategy_comparison.csv")
    print("\n")


if __name__ == "__main__":
    main()
