"""Utility functions for the trading system"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple
import os


def calculate_metrics(portfolio_values: np.ndarray, initial_balance: float) -> dict:
    """
    Calculate trading performance metrics
    
    Args:
        portfolio_values: Array of portfolio values over time
        initial_balance: Initial investment amount
        
    Returns:
        Dictionary of performance metrics
    """
    returns = np.diff(portfolio_values) / portfolio_values[:-1]
    
    total_return = (portfolio_values[-1] - initial_balance) / initial_balance
    total_return_pct = total_return * 100
    
    # Annualized metrics (assuming 252 trading days per year)
    num_days = len(portfolio_values)
    annualized_return = (1 + total_return) ** (252 / num_days) - 1
    
    # Volatility
    volatility = np.std(returns) * np.sqrt(252)
    
    # Sharpe Ratio (assuming risk-free rate = 0)
    sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
    
    # Maximum Drawdown
    cumulative_max = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - cumulative_max) / cumulative_max
    max_drawdown = np.min(drawdown)
    
    # Win rate
    positive_returns = returns > 0
    win_rate = np.sum(positive_returns) / len(returns) if len(returns) > 0 else 0
    
    return {
        'total_return': total_return,
        'total_return_pct': total_return_pct,
        'annualized_return': annualized_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'final_value': portfolio_values[-1],
        'num_days': num_days
    }


def print_metrics(metrics: dict):
    """
    Pretty print performance metrics
    
    Args:
        metrics: Dictionary of performance metrics
    """
    print("\n" + "="*60)
    print("📊 PERFORMANCE METRICS")
    print("="*60)
    print(f"💰 Final Portfolio Value:  ${metrics['final_value']:,.2f}")
    print(f"📈 Total Return:           {metrics['total_return_pct']:+.2f}%")
    print(f"📅 Annualized Return:      {metrics['annualized_return']*100:+.2f}%")
    print(f"📉 Volatility:             {metrics['volatility']*100:.2f}%")
    print(f"⚡ Sharpe Ratio:           {metrics['sharpe_ratio']:.2f}")
    print(f"🔻 Maximum Drawdown:       {metrics['max_drawdown']*100:.2f}%")
    print(f"✅ Win Rate:               {metrics['win_rate']*100:.2f}%")
    print(f"📆 Trading Days:           {metrics['num_days']}")
    print("="*60 + "\n")


def plot_portfolio_performance(
    portfolio_values: np.ndarray,
    stock_prices: np.ndarray,
    initial_balance: float,
    save_path: str = None
):
    """
    Plot portfolio performance vs buy-and-hold strategy
    
    Args:
        portfolio_values: Array of portfolio values over time
        stock_prices: Array of stock prices over time
        initial_balance: Initial investment amount
        save_path: Optional path to save the plot
    """
    # Calculate buy-and-hold strategy
    initial_price = stock_prices[0]
    shares_if_bought = initial_balance / initial_price
    buy_hold_values = shares_if_bought * stock_prices
    
    # Create figure
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Plot 1: Portfolio Value Comparison
    ax1 = axes[0]
    ax1.plot(portfolio_values, label='RL Agent', linewidth=2, color='#2E86AB')
    ax1.plot(buy_hold_values, label='Buy & Hold', linewidth=2, color='#A23B72', alpha=0.7)
    ax1.axhline(y=initial_balance, color='gray', linestyle='--', alpha=0.5, label='Initial Balance')
    ax1.set_title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Returns Comparison
    ax2 = axes[1]
    rl_returns = (portfolio_values - initial_balance) / initial_balance * 100
    bh_returns = (buy_hold_values - initial_balance) / initial_balance * 100
    ax2.plot(rl_returns, label='RL Agent Returns', linewidth=2, color='#2E86AB')
    ax2.plot(bh_returns, label='Buy & Hold Returns', linewidth=2, color='#A23B72', alpha=0.7)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_title('Cumulative Returns (%)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Returns (%)', fontsize=12)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Drawdown
    ax3 = axes[2]
    cumulative_max = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - cumulative_max) / cumulative_max * 100
    ax3.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
    ax3.plot(drawdown, linewidth=2, color='darkred')
    ax3.set_title('Drawdown (%)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Trading Days', fontsize=12)
    ax3.set_ylabel('Drawdown (%)', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Plot saved to {save_path}")
    
    plt.show()


def plot_actions_distribution(actions: List[int], save_path: str = None):
    """
    Plot distribution of actions taken by the agent
    
    Args:
        actions: List of actions (0=SELL, 1=HOLD, 2=BUY)
        save_path: Optional path to save the plot
    """
    action_names = ['SELL', 'HOLD', 'BUY']
    action_counts = [actions.count(i) for i in range(3)]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#E63946', '#F1FAEE', '#06D6A0']
    bars = ax.bar(action_names, action_counts, color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)} ({height/len(actions)*100:.1f}%)',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_title('Distribution of Trading Actions', fontsize=14, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12)
    ax.set_xlabel('Action', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Actions plot saved to {save_path}")
    
    plt.show()


def compare_strategies(
    rl_values: np.ndarray,
    bh_values: np.ndarray,
    initial_balance: float
) -> pd.DataFrame:
    """
    Compare RL agent vs Buy-and-Hold strategy
    
    Args:
        rl_values: RL agent portfolio values
        bh_values: Buy-and-hold portfolio values
        initial_balance: Initial investment
        
    Returns:
        DataFrame with comparison metrics
    """
    rl_metrics = calculate_metrics(rl_values, initial_balance)
    bh_metrics = calculate_metrics(bh_values, initial_balance)
    
    comparison = pd.DataFrame({
        'RL Agent': [
            f"${rl_metrics['final_value']:,.2f}",
            f"{rl_metrics['total_return_pct']:+.2f}%",
            f"{rl_metrics['annualized_return']*100:+.2f}%",
            f"{rl_metrics['sharpe_ratio']:.2f}",
            f"{rl_metrics['max_drawdown']*100:.2f}%",
            f"{rl_metrics['win_rate']*100:.2f}%"
        ],
        'Buy & Hold': [
            f"${bh_metrics['final_value']:,.2f}",
            f"{bh_metrics['total_return_pct']:+.2f}%",
            f"{bh_metrics['annualized_return']*100:+.2f}%",
            f"{bh_metrics['sharpe_ratio']:.2f}",
            f"{bh_metrics['max_drawdown']*100:.2f}%",
            f"{bh_metrics['win_rate']*100:.2f}%"
        ]
    }, index=[
        'Final Value',
        'Total Return',
        'Annualized Return',
        'Sharpe Ratio',
        'Max Drawdown',
        'Win Rate'
    ])
    
    return comparison


if __name__ == "__main__":
    # Test utility functions
    np.random.seed(42)
    portfolio_values = 10000 * (1 + np.random.randn(252).cumsum() * 0.01)
    stock_prices = 100 * (1 + np.random.randn(252).cumsum() * 0.01)
    
    metrics = calculate_metrics(portfolio_values, 10000)
    print_metrics(metrics)
    
    # plot_portfolio_performance(portfolio_values, stock_prices, 10000)
