"""Test Supervised Model ve Portfolio Simulation"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.config_prediction import *
from src.data_fetcher_multistock import MultiStockDataFetcher
from train_supervised_prediction import PredictionNetwork, StockDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HIDDEN_SIZE = 512  # Same as training (updated!)

def test_supervised_model():
    """Test supervised model and simulate trading"""
    
    print("\n" + "="*80)
    print("🧪 TESTING SUPERVISED MODEL")
    print("="*80 + "\n")
    
    # Load model
    checkpoint = torch.load('models/supervised_prediction_best.pth', map_location=DEVICE, weights_only=False)
    
    # Load data to get input dimensions
    fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    train_data, test_data = fetcher.get_train_test_split(
        train_ratio=TRAIN_RATIO,
        test_days=TEST_DAYS,
    )
    
    # Create test dataset to get input dimensions
    test_dataset = StockDataset(test_data, lookback=LOOKBACK_WINDOW)
    input_dim = test_dataset.samples.shape[1]
    
    # Recreate model
    model = PredictionNetwork(input_dim, HIDDEN_SIZE).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    scaler = checkpoint['scaler']
    target_scaler = checkpoint['target_scaler']  # CRITICAL: Load target scaler!
    
    print(f"✅ Model loaded (Best MAE: {checkpoint['best_mae']:.4f})")
    
    # Test on individual stocks
    print("\n📊 Testing prediction accuracy per stock:")
    print("="*60)
    
    all_predictions = []
    all_actuals = []
    
    for symbol in STOCKS:
        stock_df = test_data[symbol].copy()
        
        # Calculate features (same as training)
        stock_df['return_1d'] = stock_df['Close'].pct_change()
        stock_df['return_7d'] = stock_df['Close'].pct_change(periods=7)
        stock_df['return_30d'] = stock_df['Close'].pct_change(periods=30)
        stock_df['volatility'] = stock_df['return_1d'].rolling(window=20).std()
        
        delta = stock_df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        stock_df['rsi'] = 100 - (100 / (1 + rs))
        
        stock_df['volume_change'] = stock_df['Volume'].pct_change()
        stock_df = stock_df.fillna(0)
        
        predictions = []
        actuals = []
        
        for i in range(LOOKBACK_WINDOW, len(stock_df) - 1):
            window = stock_df.iloc[i-LOOKBACK_WINDOW:i]
            
            features = np.array([
                window['return_1d'].mean(),
                window['return_1d'].std(),
                window['return_7d'].iloc[-1],
                window['return_30d'].iloc[-1],
                window['volatility'].mean(),
                window['rsi'].iloc[-1],
                window['volume_change'].mean(),
                # Removed: window['Close'].iloc[-1] / window['Close'].iloc[0] - 1 (redundant)
            ], dtype=np.float32)
            
            # Normalize
            features = scaler.transform([features])[0]
            
            # Predict
            with torch.no_grad():
                X = torch.FloatTensor(features).unsqueeze(0).to(DEVICE)
                pred_scaled = model(X).cpu().numpy()[0, 0]
                
                # CRITICAL: Denormalize prediction back to real scale!
                pred = target_scaler.inverse_transform([[pred_scaled]])[0, 0]
            
            actual = stock_df.iloc[i+1]['return_1d']
            
            predictions.append(pred)
            actuals.append(actual)
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        # Metrics
        mae = np.abs(predictions - actuals).mean()
        directional_acc = ((predictions > 0) == (actuals > 0)).mean() * 100
        
        all_predictions.extend(predictions)
        all_actuals.extend(actuals)
        
        print(f"{symbol:6s} | MAE: {mae:.4f} | Dir Acc: {directional_acc:5.1f}%")
    
    # Overall metrics
    all_predictions = np.array(all_predictions)
    all_actuals = np.array(all_actuals)
    
    overall_mae = np.abs(all_predictions - all_actuals).mean()
    overall_dir_acc = ((all_predictions > 0) == (all_actuals > 0)).mean() * 100
    
    print("="*60)
    print(f"OVERALL | MAE: {overall_mae:.4f} | Dir Acc: {overall_dir_acc:5.1f}%")
    print("="*60)
    
    # Portfolio simulation
    print("\n💰 PORTFOLIO SIMULATION")
    print("="*60)
    
    portfolio_value = INITIAL_BALANCE
    portfolio_history = [portfolio_value]
    cash = INITIAL_BALANCE
    positions = {symbol: 0.0 for symbol in STOCKS}
    
    # Get dates
    sample_symbol = STOCKS[0]
    test_dates = test_data[sample_symbol].index[LOOKBACK_WINDOW+1:]
    
    for day_idx in range(len(test_dates) - 1):
        # Get predictions for all stocks
        day_predictions = {}
        current_prices = {}
        
        for symbol in STOCKS:
            stock_df = test_data[symbol].copy()
            stock_df['return_1d'] = stock_df['Close'].pct_change()
            stock_df['return_7d'] = stock_df['Close'].pct_change(periods=7)
            stock_df['return_30d'] = stock_df['Close'].pct_change(periods=30)
            stock_df['volatility'] = stock_df['return_1d'].rolling(window=20).std()
            
            delta = stock_df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / (loss + 1e-10)
            stock_df['rsi'] = 100 - (100 / (1 + rs))
            
            stock_df['volume_change'] = stock_df['Volume'].pct_change()
            stock_df = stock_df.fillna(0)
            
            i = LOOKBACK_WINDOW + day_idx
            window = stock_df.iloc[i-LOOKBACK_WINDOW:i]
            
            features = np.array([
                window['return_1d'].mean(),
                window['return_1d'].std(),
                window['return_7d'].iloc[-1],
                window['return_30d'].iloc[-1],
                window['volatility'].mean(),
                window['rsi'].iloc[-1],
                window['volume_change'].mean(),
                # Removed: window['Close'].iloc[-1] / window['Close'].iloc[0] - 1 (redundant)
            ], dtype=np.float32)
            
            features = scaler.transform([features])[0]
            
            with torch.no_grad():
                X = torch.FloatTensor(features).unsqueeze(0).to(DEVICE)
                pred_scaled = model(X).cpu().numpy()[0, 0]
                # CRITICAL: Denormalize prediction back to real scale!
                pred = target_scaler.inverse_transform([[pred_scaled]])[0, 0]
            
            day_predictions[symbol] = pred
            current_prices[symbol] = stock_df.iloc[i]['Close']
        
        # Allocate based on predictions
        positive_preds = {s: p for s, p in day_predictions.items() if p > 0}
        
        if positive_preds:
            # Calculate current portfolio value
            portfolio_value = cash + sum(positions[s] * current_prices[s] for s in STOCKS)
            
            # Sell all current positions
            for symbol in STOCKS:
                cash += positions[symbol] * current_prices[symbol]
                positions[symbol] = 0
            
            # Buy new positions (equal weight among positive predictions)
            allocation_per_stock = portfolio_value / len(positive_preds)
            
            for symbol in positive_preds:
                shares = allocation_per_stock / current_prices[symbol]
                positions[symbol] = shares
                cash -= allocation_per_stock
        
        # Update portfolio value
        next_prices = {s: test_data[s].iloc[LOOKBACK_WINDOW + day_idx + 1]['Close'] for s in STOCKS}
        portfolio_value = cash + sum(positions[s] * next_prices[s] for s in STOCKS)
        portfolio_history.append(portfolio_value)
    
    # Calculate returns
    final_value = portfolio_history[-1]
    total_return = (final_value - INITIAL_BALANCE) / INITIAL_BALANCE * 100
    
    # Buy & hold comparison
    buy_hold_returns = []
    for symbol in STOCKS:
        initial_price = test_data[symbol].iloc[LOOKBACK_WINDOW]['Close']
        final_price = test_data[symbol].iloc[-1]['Close']
        bh_return = (final_price / initial_price - 1) * 100
        buy_hold_returns.append(bh_return)
        print(f"{symbol} Buy & Hold: {bh_return:+.2f}%")
    
    avg_buy_hold = np.mean(buy_hold_returns)
    
    print("="*60)
    print(f"\n📊 RESULTS:")
    print(f"   Supervised Model: {total_return:+.2f}%")
    print(f"   Buy & Hold Avg:   {avg_buy_hold:+.2f}%")
    print(f"   Difference:       {total_return - avg_buy_hold:+.2f}%")
    
    if total_return > avg_buy_hold:
        print(f"\n✅ Model BEAT buy & hold! 🎉")
    else:
        print(f"\n⚠️  Model underperformed buy & hold")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Portfolio performance
    axes[0].plot(portfolio_history, label=f'Supervised Model ({total_return:+.2f}%)', linewidth=2.5, color='#06D6A0')
    axes[0].axhline(y=INITIAL_BALANCE * (1 + avg_buy_hold/100), color='orange', linestyle='--', linewidth=2, label=f'Buy & Hold Avg ({avg_buy_hold:+.2f}%)')
    axes[0].axhline(y=INITIAL_BALANCE, color='gray', linestyle=':', linewidth=1)
    axes[0].set_title('Portfolio Performance', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Trading Days')
    axes[0].set_ylabel('Portfolio Value ($)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Prediction scatter (sample)
    sample_size = min(1000, len(all_predictions))
    axes[1].scatter(all_actuals[:sample_size] * 100, all_predictions[:sample_size] * 100, alpha=0.3, s=10)
    
    min_val = min(all_actuals.min(), all_predictions.min()) * 100
    max_val = max(all_actuals.max(), all_predictions.max()) * 100
    axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    axes[1].set_title(f'Predictions vs Actual\nMAE: {overall_mae:.4f} | Dir Acc: {overall_dir_acc:.1f}%', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Actual Return (%)')
    axes[1].set_ylabel('Predicted Return (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Supervised Learning - Stock Prediction Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    save_path = 'logs/supervised_test_results.png'
    os.makedirs('logs', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Results saved: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    test_supervised_model()
