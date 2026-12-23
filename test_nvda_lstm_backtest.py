"""NVDA LSTM Backtest - Gerçekte ne kadar kazandırıyor?"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Import model from train script
from train_single_stock_lstm import LSTMPredictor, SingleStockDataset

STOCK = 'NVDA'
START_DATE = "2019-01-01"
END_DATE = "2024-12-31"
TRAIN_RATIO = 0.8
LOOKBACK_WINDOW = 30
HIDDEN_SIZE = 128
NUM_LAYERS = 2

print("\n" + "="*80)
print(f"💰 NVDA LSTM BACKTEST - GERÇEK PARA KAZANIYOR MU?")
print("="*80 + "\n")

# Download data
print(f"📂 Downloading {STOCK} data...")
df = yf.download(STOCK, start=START_DATE, end=END_DATE, progress=False)
if isinstance(df.columns, pd.MultiIndex):  # yeni yfinance çok katmanlı sütun döndürüyor
    df.columns = df.columns.get_level_values(0)

# Split
split_idx = int(len(df) * TRAIN_RATIO)
test_df = df.iloc[split_idx:]

print(f"✅ Test period: {len(test_df)} days ({test_df.index[0].date()} to {test_df.index[-1].date()})")

# Load best model
checkpoint = torch.load('models/nvda_lstm_best.pth', map_location=DEVICE, weights_only=False)
model = LSTMPredictor(input_dim=7, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

target_scaler = checkpoint['target_scaler']

print(f"✅ Model loaded (Best MAE: {checkpoint['best_mae']:.4f})")

# Prepare test data
test_data_full = df.copy()
test_data_full['return_1d'] = test_data_full['Close'].pct_change()
test_data_full['return_5d'] = test_data_full['Close'].pct_change(periods=5)
test_data_full['volume_change'] = test_data_full['Volume'].pct_change()
test_data_full['high_low_spread'] = (test_data_full['High'] - test_data_full['Low']) / test_data_full['Close']
test_data_full['volatility'] = test_data_full['return_1d'].rolling(window=10).std()

delta = test_data_full['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / (loss + 1e-10)
test_data_full['rsi'] = 100 - (100 / (1 + rs))

exp1 = test_data_full['Close'].ewm(span=12, adjust=False).mean()
exp2 = test_data_full['Close'].ewm(span=26, adjust=False).mean()
test_data_full['macd'] = exp1 - exp2

test_data_full = test_data_full.fillna(0)

# Trading simulation
print("\n💹 Starting trading simulation...")
print("="*80)

initial_cash = 10000
cash = initial_cash
shares = 0
portfolio_values = []
buy_hold_values = []

# Al-tut, modelin ilk işlem yapabildiği günden başlar (aynı dönem kıyaslansın)
buy_hold_shares = initial_cash / float(test_data_full.iloc[split_idx + LOOKBACK_WINDOW]['Close'])

trades = []
correct_predictions = 0
total_predictions = 0

for i in range(split_idx + LOOKBACK_WINDOW, len(test_data_full) - 1):
    # Get 30-day sequence
    sequence = []
    for j in range(i - LOOKBACK_WINDOW, i):
        day_features = [
            float(test_data_full.iloc[j]['return_1d']),
            float(test_data_full.iloc[j]['return_5d']),
            float(test_data_full.iloc[j]['volume_change']),
            float(test_data_full.iloc[j]['high_low_spread']),
            float(test_data_full.iloc[j]['volatility']),
            float(test_data_full.iloc[j]['rsi'] / 100.0),
            float(test_data_full.iloc[j]['macd']),
        ]
        sequence.append(day_features)
    
    sequence = np.array(sequence, dtype=np.float32)
    
    # Predict
    with torch.no_grad():
        X = torch.FloatTensor(sequence).unsqueeze(0).to(DEVICE)
        pred_scaled = model(X).cpu().numpy()[0, 0]
        pred = target_scaler.inverse_transform([[pred_scaled]])[0, 0]
    
    # Get actual return
    actual_return = float(test_data_full.iloc[i+1]['return_1d'])
    
    # Check direction
    if (pred > 0 and actual_return > 0) or (pred < 0 and actual_return < 0):
        correct_predictions += 1
    total_predictions += 1
    
    # Current price
    current_price = float(test_data_full.iloc[i]['Close'])
    next_price = float(test_data_full.iloc[i+1]['Close'])
    
    # Debug: print first 50 predictions
    if i < 50:
        print(f"Day {i}: pred={pred:.4f}, actual={actual_return:.4f}, close=${current_price:.2f}")
    
    # Trading decision: BUY if pred > 0, SELL if pred < 0
    if pred > 0.001:  # Threshold: only buy if expecting >0.1% gain (REDUCED!)
        if shares == 0 and cash > 0:
            # BUY
            shares = cash / current_price
            cash = 0
            trades.append(('BUY', test_data_full.index[i], current_price, pred, actual_return))
    elif pred < -0.001:  # Sell if expecting >0.1% loss (REDUCED!)
        if shares > 0:
            # SELL
            cash = shares * current_price
            shares = 0
            trades.append(('SELL', test_data_full.index[i], current_price, pred, actual_return))
    
    # Portfolio value
    portfolio_value = cash + shares * next_price
    portfolio_values.append(portfolio_value)
    
    # Buy & hold value
    buy_hold_value = buy_hold_shares * next_price
    buy_hold_values.append(buy_hold_value)

# Final results
final_price = float(test_data_full.iloc[-1]['Close'])
final_portfolio_value = float(cash + shares * final_price)
final_buy_hold = float(buy_hold_shares * final_price)

model_return = (final_portfolio_value / initial_cash - 1) * 100
buy_hold_return = (final_buy_hold / initial_cash - 1) * 100
directional_acc = (correct_predictions / total_predictions) * 100

print("="*80)
print("\n📊 RESULTS:")
print("="*80)
print(f"\n💰 MODEL STRATEGY:")
print(f"   Initial:  ${initial_cash:,.0f}")
print(f"   Final:    ${final_portfolio_value:,.0f}")
print(f"   Return:   {model_return:+.2f}%")
print(f"   Trades:   {len(trades)}")

print(f"\n📈 BUY & HOLD:")
print(f"   Initial:  ${initial_cash:,.0f}")
print(f"   Final:    ${final_buy_hold:,.0f}")
print(f"   Return:   {buy_hold_return:+.2f}%")

print(f"\n🎯 PERFORMANCE:")
print(f"   Directional Accuracy: {directional_acc:.1f}%")
print(f"   Model vs Buy-Hold:    {model_return - buy_hold_return:+.2f}%")

if model_return > buy_hold_return:
    print(f"\n   ✅ MODEL WON! +{model_return - buy_hold_return:.2f}% better!")
else:
    print(f"\n   ❌ Buy-Hold won by {buy_hold_return - model_return:.2f}%")

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# Portfolio values
ax1.plot(portfolio_values, label='LSTM Model', linewidth=2, color='blue')
ax1.plot(buy_hold_values, label='Buy & Hold', linewidth=2, color='orange', linestyle='--')
ax1.axhline(y=initial_cash, color='gray', linestyle=':', alpha=0.5, label='Initial')
ax1.set_title(f'{STOCK} LSTM Trading Strategy vs Buy & Hold', fontsize=14, fontweight='bold')
ax1.set_xlabel('Days')
ax1.set_ylabel('Portfolio Value ($)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Price with buy/sell signals
ax2.plot(test_data_full.iloc[split_idx + LOOKBACK_WINDOW:-1]['Close'].values, 
         label='NVDA Price', linewidth=1.5, color='black', alpha=0.7)

# Mark trades
buy_days = []
buy_prices = []
sell_days = []
sell_prices = []

for action, date, price, pred, actual in trades:
    day_idx = (test_data_full.index.get_loc(date) - split_idx - LOOKBACK_WINDOW)
    if action == 'BUY':
        buy_days.append(day_idx)
        buy_prices.append(price)
    else:
        sell_days.append(day_idx)
        sell_prices.append(price)

ax2.scatter(buy_days, buy_prices, color='green', marker='^', s=100, label='Buy', zorder=5)
ax2.scatter(sell_days, sell_prices, color='red', marker='v', s=100, label='Sell', zorder=5)
ax2.set_title(f'{STOCK} Price with Trading Signals', fontsize=14, fontweight='bold')
ax2.set_xlabel('Days')
ax2.set_ylabel('Price ($)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
os.makedirs('logs', exist_ok=True)
plt.savefig('logs/nvda_lstm_backtest.png', dpi=150, bbox_inches='tight')
print(f"\n💾 Chart saved: logs/nvda_lstm_backtest.png")

print("\n" + "="*80)
