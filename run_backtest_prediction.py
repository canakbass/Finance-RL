"""Backtest and Visualization for Regression-based Stock Prediction Model"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config_prediction import *
from src.data_fetcher_multistock import MultiStockDataFetcher
from src.environment_prediction import StockPredictionEnv
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

TRADE_LOG_DIR = Path("logs/predictions")


def save_trade_log(trade_log):
    """Persist trade log to CSV for deeper analysis."""

    if not trade_log:
        return None

    TRADE_LOG_DIR.mkdir(parents=True, exist_ok=True)
    save_path = TRADE_LOG_DIR / f"trade_log_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    trade_df = pd.DataFrame(trade_log)
    trade_df.to_csv(save_path, index=False)
    return save_path


def run_backtest(model, test_data):
    """Run backtest on test data with prediction tracking"""
    
    print("\n" + "="*80)
    print("🧪 RUNNING BACKTEST ON TEST DATA")
    print("="*80 + "\n")
    
    # Create test environment
    test_env = StockPredictionEnv(
        stock_data=test_data,
        initial_balance=INITIAL_BALANCE,
        lookback_window=LOOKBACK_WINDOW,
        transaction_fee=TRANSACTION_FEE,
        prediction_weight=PREDICTION_WEIGHT,
        inflation_rate=INFLATION_RATE,
    )
    
    # Run episode
    obs, info = test_env.reset()
    done = False
    
    # Track metrics
    portfolio_values = [INITIAL_BALANCE]
    cash_values = [INITIAL_BALANCE]
    allocations_history = []
    predictions_history = []
    actual_returns_history = []
    dates = []
    
    # Get dates from test data
    sample_symbol = STOCKS[0]
    test_dates = test_data[sample_symbol].index[LOOKBACK_WINDOW:]
    trade_log = []
    prev_shares = {symbol: 0.0 for symbol in STOCKS}
    
    step = 0
    while not done:
        # Predict action (expected returns)
        action, _ = model.predict(obs, deterministic=True)
        
        # Take step
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated
        
        # Record metrics
        portfolio_values.append(info['portfolio_value'])
        cash_values.append(info['cash'])
        allocations_history.append(info['allocations'])
        
        if 'predictions' in info and 'actual_returns' in info:
            predictions_history.append(info['predictions'])
            actual_returns_history.append(info['actual_returns'])
        
        current_date = test_dates[step]
        dates.append(current_date)
        trade_date = pd.Timestamp(current_date).to_pydatetime().replace(tzinfo=None)

        # Track buy/sell actions per stock for transparency
        shares_snapshot = info.get('shares', {})
        price_idx = LOOKBACK_WINDOW + step
        trade_prices = {
            symbol: test_data[symbol].iloc[price_idx]['Close']
            for symbol in STOCKS
        }

        for symbol in STOCKS:
            previous = prev_shares.get(symbol, 0.0)
            current = shares_snapshot.get(symbol, 0.0)
            delta_shares = current - previous
            if abs(delta_shares) > 1e-6:
                price = trade_prices[symbol]
                trade_log.append({
                    'date': trade_date,
                    'symbol': symbol,
                    'action': 'BUY' if delta_shares > 0 else 'SELL',
                    'shares': abs(delta_shares),
                    'price': price,
                    'trade_value': abs(delta_shares) * price,
                    'cash_after': info['cash'],
                    'portfolio_value': info['portfolio_value'],
                })

        prev_shares = shares_snapshot.copy()
        step += 1
    
    print(f"✅ Backtest complete: {len(portfolio_values)} steps")
    
    return {
        'portfolio_values': np.array(portfolio_values),
        'cash_values': np.array(cash_values),
        'allocations_history': allocations_history,
        'predictions_history': np.array(predictions_history) if predictions_history else np.array([]),
        'actual_returns_history': np.array(actual_returns_history) if actual_returns_history else np.array([]),
        'dates': dates,
        'trade_log': trade_log,
    }


def calculate_metrics(results, test_data):
    """Calculate performance metrics including prediction accuracy"""
    
    portfolio_values = results['portfolio_values']
    predictions = results['predictions_history']
    actuals = results['actual_returns_history']
    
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
    
    # Prediction metrics
    if len(predictions) > 0 and len(actuals) > 0:
        mae = np.abs(predictions - actuals).mean()
        
        # Directional accuracy
        directional_acc = np.mean(np.sign(predictions) == np.sign(actuals))
        
        # Per-stock MAE
        per_stock_mae = np.abs(predictions - actuals).mean(axis=0)
        
        # Crash detection performance
        crash_days = actuals < -0.05  # Days with >5% drop in any stock
        if crash_days.any():
            crash_predictions = predictions[crash_days]
            crash_detected = (crash_predictions < 0).mean()  # How often we predicted negative
        else:
            crash_detected = 0
    else:
        mae = 0
        directional_acc = 0
        per_stock_mae = np.zeros(len(STOCKS))
        crash_detected = 0
    
    # Buy & Hold baseline
    buy_hold_returns = {}
    sample_symbol = STOCKS[0]
    start_date = test_data[sample_symbol].index[LOOKBACK_WINDOW]
    end_date = test_data[sample_symbol].index[-1]
    for symbol in STOCKS:
        initial_price = test_data[symbol].iloc[LOOKBACK_WINDOW]['Close']
        final_price = test_data[symbol].iloc[-1]['Close']
        bh_return = (final_price / initial_price - 1) * 100
        buy_hold_returns[symbol] = bh_return

    best_symbol = max(buy_hold_returns, key=buy_hold_returns.get)
    worst_symbol = min(buy_hold_returns, key=buy_hold_returns.get)

    buy_hold_best = {
        'symbol': best_symbol,
        'return_pct': buy_hold_returns[best_symbol],
        'start_price': test_data[best_symbol].iloc[LOOKBACK_WINDOW]['Close'],
        'end_price': test_data[best_symbol].iloc[-1]['Close'],
    }
    buy_hold_worst = {
        'symbol': worst_symbol,
        'return_pct': buy_hold_returns[worst_symbol],
        'start_price': test_data[worst_symbol].iloc[LOOKBACK_WINDOW]['Close'],
        'end_price': test_data[worst_symbol].iloc[-1]['Close'],
    }
    
    avg_buy_hold = np.mean(list(buy_hold_returns.values()))
    
    # Equal-weighted buy & hold portfolio over time
    buy_hold_portfolio = np.zeros(len(portfolio_values) - 1)
    shares_per_stock = (initial_value / len(STOCKS))
    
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
        'predictions': {
            'mae': mae,
            'directional_accuracy': directional_acc,
            'per_stock_mae': {symbol: per_stock_mae[i] for i, symbol in enumerate(sorted(STOCKS))},
            'crash_detection_rate': crash_detected,
        },
        'buy_hold': {
            'individual_returns': buy_hold_returns,
            'avg_return': avg_buy_hold,
            'portfolio_values': buy_hold_portfolio,
            'best_performer': buy_hold_best,
            'worst_performer': buy_hold_worst,
            'start_date': start_date,
            'end_date': end_date,
        },
        'allocations': {
            'average': {symbol: avg_allocations[i] for i, symbol in enumerate(sorted(STOCKS))},
            'cash_avg': 1.0 - avg_allocations.sum(),
        }
    }
    
    return metrics


def print_results(metrics, trade_log=None, trade_log_path=None):
    """Print backtest results with prediction metrics"""
    
    print("\n" + "="*80)
    print("📊 BACKTEST RESULTS - REGRESSION-BASED PREDICTION MODEL")
    print("="*80 + "\n")
    
    model_metrics = metrics['model']
    pred_metrics = metrics['predictions']
    buy_hold_metrics = metrics['buy_hold']
    
    print("🎯 PREDICTION PERFORMANCE:")
    print(f"   Mean Absolute Error: {pred_metrics['mae']:.4f}")
    print(f"   Directional Accuracy: {pred_metrics['directional_accuracy']:.2%}")
    print(f"   Crash Detection Rate: {pred_metrics['crash_detection_rate']:.2%}")
    print(f"\n   Per-Stock MAE:")
    for symbol, mae in pred_metrics['per_stock_mae'].items():
        print(f"      {symbol}: {mae:.4f}")
    
    print(f"\n🤖 PORTFOLIO PERFORMANCE:")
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

    best = buy_hold_metrics.get('best_performer')
    worst = buy_hold_metrics.get('worst_performer')
    if best and worst:
        print(f"\n🏛 BUY & HOLD LEADERBOARD:")
        table_rows = [
            {
                'Segment': '🚀 Highest Growth',
                'Symbol': best['symbol'],
                'Start Price': f"${best['start_price']:,.2f}",
                'End Price': f"${best['end_price']:,.2f}",
                'Return %': f"{best['return_pct']:+.2f}%",
            },
            {
                'Segment': '🛑 Lowest Growth',
                'Symbol': worst['symbol'],
                'Start Price': f"${worst['start_price']:,.2f}",
                'End Price': f"${worst['end_price']:,.2f}",
                'Return %': f"{worst['return_pct']:+.2f}%",
            },
        ]
        leaderboard_df = pd.DataFrame(table_rows)
        print(leaderboard_df.to_string(index=False))
        start_date = pd.Timestamp(buy_hold_metrics['start_date']).date()
        end_date = pd.Timestamp(buy_hold_metrics['end_date']).date()
        print(f"   Period: {start_date} → {end_date}")
    
    diff = model_metrics['total_return'] - buy_hold_metrics['avg_return']
    print(f"\n📈 COMPARISON:")
    if diff > 0:
        print(f"   ✅ Model BEAT buy-hold by {diff:+.2f}%! 🎉")
        extra_profit = model_metrics['final_value'] - buy_hold_metrics['portfolio_values'][-1]
        print(f"   💰 Extra profit: ${extra_profit:,.2f}")
    else:
        print(f"   ⚠️  Model underperformed buy-hold by {abs(diff):.2f}%")
        missed_profit = buy_hold_metrics['portfolio_values'][-1] - model_metrics['final_value']
        print(f"   💸 Missed profit: ${missed_profit:,.2f}")
        print(f"\n   📊 However, prediction metrics show:")
        if pred_metrics['directional_accuracy'] > 0.6:
            print(f"      ✅ Strong directional accuracy ({pred_metrics['directional_accuracy']:.1%})")
        if model_metrics['sharpe_ratio'] > 2.0:
            print(f"      ✅ Superior risk-adjusted returns (Sharpe: {model_metrics['sharpe_ratio']:.2f})")
        if abs(model_metrics['max_drawdown']) < abs(buy_hold_metrics['portfolio_values'].min() / buy_hold_metrics['portfolio_values'].max() - 1) * 100:
            print(f"      ✅ Better downside protection")
    
    print(f"\n🎯 PORTFOLIO ALLOCATIONS (Average):")
    for symbol, alloc in metrics['allocations']['average'].items():
        print(f"   {symbol}: {alloc*100:.1f}%")
    print(f"   Cash: {metrics['allocations']['cash_avg']*100:.1f}%")
    
    if trade_log:
        trades_df = pd.DataFrame(trade_log)
        trades_df['date'] = pd.to_datetime(trades_df['date']).dt.strftime('%Y-%m-%d')
        trades_df['shares'] = trades_df['shares'].map(lambda x: f"{x:.4f}")
        trades_df['price'] = trades_df['price'].map(lambda x: f"${x:,.2f}")
        trades_df['trade_value'] = trades_df['trade_value'].map(lambda x: f"${x:,.2f}")
        trades_df['cash_after'] = trades_df['cash_after'].map(lambda x: f"${x:,.2f}")
        trades_df['portfolio_value'] = trades_df['portfolio_value'].map(lambda x: f"${x:,.2f}")

        max_rows = 40
        print(f"\n📝 TRADE LOG (Buy/Sell Actions, first {min(max_rows, len(trades_df))} rows):")
        print(trades_df.head(max_rows)[['date', 'symbol', 'action', 'shares', 'price', 'trade_value', 'cash_after', 'portfolio_value']].to_string(index=False))
        if len(trades_df) > max_rows:
            print(f"   ... {len(trades_df) - max_rows} more trades available in CSV")
        if trade_log_path:
            print(f"   Full trade log saved to: {trade_log_path}")

    print("\n" + "="*80 + "\n")


def visualize_results(results, metrics, test_data, trade_log=None):
    """Create enhanced visualization plots with prediction analysis."""
    
    print("📊 Creating visualizations...")
    
    portfolio_values = results['portfolio_values']
    buy_hold_values = metrics['buy_hold']['portfolio_values']
    dates = results['dates']
    allocations_history = results['allocations_history']
    predictions = results['predictions_history']
    actuals = results['actual_returns_history']
    trade_df = pd.DataFrame(trade_log) if trade_log else None
    
    # Create figure
    fig = plt.figure(figsize=(24, 18))
    gs = fig.add_gridspec(6, 3, hspace=0.4, wspace=0.3)
    
    # 1. Portfolio Value Comparison
    ax1 = fig.add_subplot(gs[0:2, :])
    ax1.plot(dates, portfolio_values[1:], label=f'RL Prediction Model ({metrics["model"]["total_return"]:+.2f}%)', 
             linewidth=2.5, color='#06D6A0')
    ax1.plot(dates, buy_hold_values[1:], label=f'Buy & Hold ({metrics["buy_hold"]["avg_return"]:+.2f}%)', 
             linewidth=2.5, color='#FF6B35', linestyle='--')
    ax1.axhline(y=INITIAL_BALANCE, color='gray', linestyle=':', alpha=0.5, linewidth=2)

    # Annotate buy-hold leader and laggard directly on the chart for quick reference.
    best = metrics['buy_hold'].get('best_performer')
    worst = metrics['buy_hold'].get('worst_performer')
    if best and worst:
        leaderboard_text = (
            f"🚀 {best['symbol']} best: {best['return_pct']:+.1f}%\n"
            f"🛑 {worst['symbol']} worst: {worst['return_pct']:+.1f}%"
        )
        ax1.text(
            0.015,
            0.98,
            leaderboard_text,
            transform=ax1.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

    # Overlay trade markers to show where the policy was buying/selling.
    if trade_df is not None and not trade_df.empty:
        trade_df['date'] = pd.to_datetime(trade_df['date']).dt.normalize()
        trade_df['trade_value'] = trade_df['trade_value'].astype(float)
        grouped = trade_df.groupby(['date', 'action'])['trade_value'].sum().reset_index()
        date_lookup = {pd.Timestamp(d).normalize(): i for i, d in enumerate(dates)}
        max_trade_value = grouped['trade_value'].max()
        buy_handle = sell_handle = None
        for _, row in grouped.iterrows():
            idx = date_lookup.get(row['date'])
            if idx is None or idx >= len(portfolio_values) - 1:
                continue
            x = dates[idx]
            y = portfolio_values[idx + 1]
            size = 40 + (row['trade_value'] / max_trade_value) * 160 if max_trade_value > 0 else 60
            action = str(row['action']).upper()
            if action == 'BUY':
                buy_handle = ax1.scatter(
                    x,
                    y,
                    marker='^',
                    color='#1ABC9C',
                    s=size,
                    alpha=0.8,
                    edgecolors='#0B5345',
                    linewidths=0.8,
                    zorder=6,
                )
            else:
                sell_handle = ax1.scatter(
                    x,
                    y,
                    marker='v',
                    color='#C0392B',
                    s=size,
                    alpha=0.8,
                    edgecolors='#641E16',
                    linewidths=0.8,
                    zorder=6,
                )
        # Add legend entries for buy/sell markers without duplicating existing labels.
        custom_handles = []
        custom_labels = []
        if buy_handle is not None:
            custom_handles.append(buy_handle)
            custom_labels.append('Policy BUY (size ∝ $)')
        if sell_handle is not None:
            custom_handles.append(sell_handle)
            custom_labels.append('Policy SELL (size ∝ $)')

        base_handles, base_labels = ax1.get_legend_handles_labels()
        if custom_handles:
            ax1.legend(base_handles + custom_handles, base_labels + custom_labels,
                       loc='best', fontsize=10)
        else:
            ax1.legend(loc='best', fontsize=10)
    else:
        ax1.legend(loc='best', fontsize=10)
    
    # Highlight crash periods
    if len(predictions) > 0:
        crash_mask = actuals.min(axis=1) < -0.05  # Days where any stock crashed >5%
        if crash_mask.any():
            crash_dates = np.array(dates)[crash_mask]
            crash_values = portfolio_values[1:][crash_mask]
            ax1.scatter(crash_dates, crash_values, marker='v', color='red', s=100, 
                       alpha=0.6, label='Crash Days (>5% drop)', zorder=5)
    
    ax1.set_title('💰 Portfolio Performance: Prediction-based RL vs Buy & Hold', 
                  fontsize=16, fontweight='bold', pad=15)
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Prediction Accuracy Over Time
    ax2 = fig.add_subplot(gs[2, :])
    if len(predictions) > 0:
        # Rolling MAE
        window = 20
        rolling_mae = pd.Series([np.abs(predictions[max(0,i-window):i] - 
                                        actuals[max(0,i-window):i]).mean() 
                                for i in range(1, len(predictions))])
        ax2.plot(dates[1:], rolling_mae, color='blue', linewidth=2, label='Rolling MAE (20-day)')
        ax2.axhline(y=metrics['predictions']['mae'], color='red', linestyle='--', 
                   linewidth=2, label=f'Average MAE: {metrics["predictions"]["mae"]:.4f}')
        ax2.fill_between(dates[1:], 0, rolling_mae, alpha=0.3, color='blue')
    ax2.set_title('🎯 Prediction Accuracy Over Time (Lower = Better)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Mean Absolute Error', fontsize=12)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Directional Accuracy Over Time
    ax3 = fig.add_subplot(gs[3, :])
    if len(predictions) > 0:
        # Rolling directional accuracy
        window = 20
        rolling_dir_acc = pd.Series([np.mean(np.sign(predictions[max(0,i-window):i]) == 
                                             np.sign(actuals[max(0,i-window):i])) 
                                     for i in range(1, len(predictions))])
        ax3.plot(dates[1:], rolling_dir_acc * 100, color='green', linewidth=2, 
                label='Rolling Directional Accuracy (20-day)')
        ax3.axhline(y=metrics['predictions']['directional_accuracy'] * 100, 
                   color='red', linestyle='--', linewidth=2, 
                   label=f'Average: {metrics["predictions"]["directional_accuracy"]:.1%}')
        ax3.axhline(y=50, color='gray', linestyle=':', alpha=0.5, linewidth=2, label='Random (50%)')
        ax3.fill_between(dates[1:], 50, rolling_dir_acc * 100, 
                        where=(rolling_dir_acc * 100 >= 50), alpha=0.3, color='green', 
                        interpolate=True)
        ax3.fill_between(dates[1:], 50, rolling_dir_acc * 100, 
                        where=(rolling_dir_acc * 100 < 50), alpha=0.3, color='red', 
                        interpolate=True)
    ax3.set_title('📊 Directional Prediction Accuracy (% Correct Sign)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Date', fontsize=12)
    ax3.set_ylabel('Accuracy (%)', fontsize=12)
    ax3.legend(loc='lower right', fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    ax3.set_ylim([0, 100])
    
    # 4. Allocation Over Time
    ax4 = fig.add_subplot(gs[4, :])
    allocations_array = np.array([[a[symbol] for symbol in STOCKS] for a in allocations_history])
    cash_array = np.array([a.get('cash', 0) for a in allocations_history])
    
    colors = ['#E63946', '#F1FAEE', '#A8DADC', '#457B9D', '#1D3557', '#FFB703']
    ax4.stackplot(dates, allocations_array.T, labels=STOCKS, colors=colors[:len(STOCKS)], alpha=0.7)
    ax4.plot(dates, cash_array, label='Cash', color='black', linewidth=2, linestyle='--')
    
    ax4.set_title('🎯 Dynamic Portfolio Allocation (Based on Predictions)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Date', fontsize=12)
    ax4.set_ylabel('Allocation', fontsize=12)
    ax4.legend(loc='upper left', fontsize=9, ncol=3)
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    # 5. Prediction vs Actual (Scatter) - Per Stock
    for i, symbol in enumerate(sorted(STOCKS)[:3]):  # Show first 3 stocks
        ax = fig.add_subplot(gs[5, i])
        if len(predictions) > 0:
            stock_preds = predictions[:, i] * 100  # Convert to %
            stock_actuals = actuals[:, i] * 100
            
            ax.scatter(stock_actuals, stock_preds, alpha=0.4, s=20, color=colors[i])
            
            # Perfect prediction line
            min_val = min(stock_actuals.min(), stock_preds.min())
            max_val = max(stock_actuals.max(), stock_preds.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
            
            # MAE for this stock
            stock_mae = metrics['predictions']['per_stock_mae'][symbol]
            ax.text(0.05, 0.95, f'MAE: {stock_mae:.4f}', transform=ax.transAxes, 
                   fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', 
                   facecolor='wheat', alpha=0.5))
        
        ax.set_title(f'{symbol} Predictions', fontsize=12, fontweight='bold')
        ax.set_xlabel('Actual Return (%)', fontsize=10)
        ax.set_ylabel('Predicted Return (%)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    # Main title
    plt.suptitle(f'🤖 Regression-Based Stock Prediction Analysis | {len(STOCKS)} Stocks | {len(dates)} Days\n' +
                 f'MAE: {metrics["predictions"]["mae"]:.4f} | Dir Acc: {metrics["predictions"]["directional_accuracy"]:.1%} | ' +
                 f'Sharpe: {metrics["model"]["sharpe_ratio"]:.2f}', 
                 fontsize=18, fontweight='bold', y=0.998)
    
    # Save
    os.makedirs(PLOT_DIR, exist_ok=True)
    save_path = f"{PLOT_DIR}/prediction_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Visualization saved to: {save_path}")
    
    plt.show()


def main():
    print("\n" + "="*80)
    print("🧪 REGRESSION-BASED PREDICTION MODEL BACKTEST & VISUALIZATION")
    print("="*80 + "\n")
    
    # Check if model exists
    model_path = f"{MODEL_PATH}.zip"
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print(f"Please train the model first: python train_prediction.py")
        return
    
    # Load model
    print(f"📦 Loading model from: {model_path}")
    model = PPO.load(model_path, device=DEVICE)
    print(f"✅ Model loaded")
    
    # Load data
    print(f"\n📂 Loading test data...")
    fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    _, test_data = fetcher.get_train_test_split(train_ratio=TRAIN_RATIO, test_days=TEST_DAYS)
    print(f"✅ Test data loaded: {len(list(test_data.values())[0])} days")
    
    # Run backtest
    results = run_backtest(model, test_data)
    
    # Calculate metrics
    metrics = calculate_metrics(results, test_data)
    
    # Save and print results
    trade_log_path = save_trade_log(results['trade_log'])
    print_results(metrics, trade_log=results['trade_log'], trade_log_path=trade_log_path)
    
    # Visualize
    visualize_results(results, metrics, test_data, trade_log=results['trade_log'])
    
    print("\n✅ Backtest complete!\n")


if __name__ == "__main__":
    main()
