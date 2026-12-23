"""
BASİT TEST: Model sadece tahmin yapıyor, o kadar!
Her gün: En yüksek tahmini seç → O hisseye %100 yatır
"""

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
HIDDEN_SIZE = 512  # Updated to match training!

def simple_prediction_test():
    """Basit test: Tahminlere göre trade yap!"""
    
    print("\n" + "="*80)
    print("🎯 SIMPLE PREDICTION TEST")
    print("="*80 + "\n")
    
    # Load model
    checkpoint = torch.load('models/supervised_prediction_best.pth', map_location=DEVICE, weights_only=False)
    
    # Load data
    fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    train_data, test_data = fetcher.get_train_test_split(
        train_ratio=TRAIN_RATIO,
        test_days=TEST_DAYS,
    )
    
    # Create model
    test_dataset = StockDataset(test_data, lookback=LOOKBACK_WINDOW)
    input_dim = test_dataset.samples.shape[1]
    
    model = PredictionNetwork(input_dim, HIDDEN_SIZE).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    scaler = checkpoint['scaler']
    target_scaler = checkpoint['target_scaler']
    
    print(f"✅ Model loaded (Best MAE: {checkpoint['best_mae']:.4f})")
    print(f"\n💡 Strategy: Her gün en yüksek tahmine %100 yatır!\n")
    
    # Prepare data for each stock
    stock_features = {}
    for symbol in STOCKS:
        df = test_data[symbol].copy()
        
        # Calculate features
        df['return_1d'] = df['Close'].pct_change()
        df['return_7d'] = df['Close'].pct_change(periods=7)
        df['return_30d'] = df['Close'].pct_change(periods=30)
        df['volatility'] = df['return_1d'].rolling(window=20).std()
        
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        df['volume_change'] = df['Volume'].pct_change()
        df = df.fillna(0)
        
        stock_features[symbol] = df
    
    # Trading simulation
    initial_cash = 10000
    cash = initial_cash
    shares = 0
    current_stock = None
    
    trade_history = []
    portfolio_values = []
    
    # Get test period length
    test_length = len(test_data[STOCKS[0]]) - LOOKBACK_WINDOW - 1
    
    print("📈 Starting trading simulation...")
    print("="*80)
    
    for day in range(test_length):
        # Get predictions for all stocks
        predictions = {}
        actual_returns = {}
        
        for symbol in STOCKS:
            df = stock_features[symbol]
            i = LOOKBACK_WINDOW + day
            
            if i >= len(df) - 1:
                continue
            
            window = df.iloc[i-LOOKBACK_WINDOW:i]
            
            features = np.array([
                window['return_1d'].mean(),
                window['return_1d'].std(),
                window['return_7d'].iloc[-1],
                window['return_30d'].iloc[-1],
                window['volatility'].mean(),
                window['rsi'].iloc[-1],
                window['volume_change'].mean(),
            ], dtype=np.float32)
            
            features = scaler.transform([features])[0]
            
            with torch.no_grad():
                X = torch.FloatTensor(features).unsqueeze(0).to(DEVICE)
                pred_scaled = model(X).cpu().numpy()[0, 0]
                pred = target_scaler.inverse_transform([[pred_scaled]])[0, 0]
            
            predictions[symbol] = pred
            actual_returns[symbol] = df.iloc[i+1]['return_1d']
        
        if not predictions:
            break
        
        # Find stock with highest predicted return
        best_stock = max(predictions, key=predictions.get)
        best_pred = predictions[best_stock]
        actual_return = actual_returns[best_stock]
        
        # Get current price
        current_price = stock_features[best_stock].iloc[LOOKBACK_WINDOW + day]['Close']
        next_price = stock_features[best_stock].iloc[LOOKBACK_WINDOW + day + 1]['Close']
        
        # Trading logic: Always go 100% into best predicted stock
        if current_stock != best_stock:
            # Sell current holdings
            if current_stock is not None and shares > 0:
                cash = shares * current_price
                shares = 0
            
            # Buy new stock
            shares = cash / current_price
            cash = 0
            current_stock = best_stock
        
        # Calculate portfolio value after market close
        portfolio_value = shares * next_price + cash
        portfolio_values.append(portfolio_value)
        
        # Record trade
        trade_history.append({
            'day': day,
            'stock': best_stock,
            'prediction': best_pred,
            'actual': actual_return,
            'correct_direction': (best_pred * actual_return) > 0,
            'portfolio_value': portfolio_value
        })
        
        if day % 50 == 0:
            print(f"Day {day:3d} | Best: {best_stock} (pred={best_pred:+.2%}) | "
                  f"Actual={actual_return:+.2%} | Portfolio=${portfolio_value:,.0f}")
    
    # Final results
    final_value = portfolio_values[-1]
    total_return = (final_value / initial_cash - 1) * 100
    
    # Calculate buy & hold for comparison
    buy_hold_values = {}
    for symbol in STOCKS:
        df = test_data[symbol]
        start_price = df.iloc[LOOKBACK_WINDOW]['Close']
        end_price = df.iloc[LOOKBACK_WINDOW + test_length]['Close']
        buy_hold_return = (end_price / start_price - 1) * 100
        buy_hold_values[symbol] = buy_hold_return
    
    avg_buy_hold = np.mean(list(buy_hold_values.values()))
    
    print("\n" + "="*80)
    print("📊 RESULTS")
    print("="*80)
    print(f"\n💰 MODEL STRATEGY (Daily Best Pick):")
    print(f"   Initial: ${initial_cash:,.0f}")
    print(f"   Final:   ${final_value:,.0f}")
    print(f"   Return:  {total_return:+.2f}%")
    
    print(f"\n📈 BUY & HOLD COMPARISON:")
    for symbol, ret in sorted(buy_hold_values.items(), key=lambda x: x[1], reverse=True):
        print(f"   {symbol}: {ret:+.2f}%")
    print(f"   Average: {avg_buy_hold:+.2f}%")
    
    print(f"\n🎯 PERFORMANCE:")
    if total_return > avg_buy_hold:
        print(f"   ✅ Model BEAT buy & hold by {total_return - avg_buy_hold:+.2f}%!")
    else:
        print(f"   ❌ Model underperformed by {total_return - avg_buy_hold:+.2f}%")
    
    # Calculate directional accuracy
    correct_directions = sum(1 for t in trade_history if t['correct_direction'])
    dir_accuracy = (correct_directions / len(trade_history)) * 100
    print(f"\n📍 Directional Accuracy: {dir_accuracy:.1f}%")
    
    # Plot results
    plt.figure(figsize=(14, 8))
    
    # Portfolio value over time
    plt.subplot(2, 1, 1)
    plt.plot(portfolio_values, label='Model Strategy', linewidth=2)
    
    # Add buy & hold lines
    for symbol in STOCKS:
        df = test_data[symbol]
        prices = df.iloc[LOOKBACK_WINDOW:LOOKBACK_WINDOW + len(portfolio_values)]['Close'].values
        buy_hold_vals = (prices / prices[0]) * initial_cash
        plt.plot(buy_hold_vals, label=f'{symbol} Buy & Hold', alpha=0.5, linestyle='--')
    
    plt.title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
    plt.ylabel('Portfolio Value ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Stock selection over time
    plt.subplot(2, 1, 2)
    stock_indices = {s: i for i, s in enumerate(STOCKS)}
    selections = [stock_indices[t['stock']] for t in trade_history]
    plt.scatter(range(len(selections)), selections, c=selections, cmap='tab10', alpha=0.6, s=10)
    plt.yticks(range(len(STOCKS)), STOCKS)
    plt.title('Stock Selection Over Time', fontsize=14, fontweight='bold')
    plt.xlabel('Day')
    plt.ylabel('Selected Stock')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs('logs', exist_ok=True)
    plt.savefig('logs/simple_prediction_test.png', dpi=150, bbox_inches='tight')
    print(f"\n💾 Results saved: logs/simple_prediction_test.png")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    simple_prediction_test()
