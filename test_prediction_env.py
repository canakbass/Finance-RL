"""Quick test of the prediction environment"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config_prediction import *
from src.data_fetcher_multistock import MultiStockDataFetcher
from src.environment_prediction import StockPredictionEnv
import numpy as np

print("\n" + "="*70)
print("🧪 TESTING PREDICTION ENVIRONMENT")
print("="*70 + "\n")

# Load data
print("1. Loading data...")
fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
stock_data = fetcher.load_all_stocks()
train_data, test_data = fetcher.get_train_test_split(
    train_ratio=TRAIN_RATIO,
    test_days=TEST_DAYS,
)
print(f"✅ Data loaded: {len(list(train_data.values())[0])} train days")

# Create environment
print("\n2. Creating environment...")
env = StockPredictionEnv(
    stock_data=train_data,
    initial_balance=INITIAL_BALANCE,
    lookback_window=LOOKBACK_WINDOW,
    transaction_fee=TRANSACTION_FEE,
    prediction_weight=PREDICTION_WEIGHT,
    inflation_rate=INFLATION_RATE,
)
print(f"✅ Environment created")
print(f"   Action space: {env.action_space}")
print(f"   Observation space: {env.observation_space.shape}")

# Test reset
print("\n3. Testing reset...")
obs, info = env.reset()
print(f"✅ Reset successful")
print(f"   Observation shape: {obs.shape}")
print(f"   Portfolio value: ${info['portfolio_value']:,.2f}")

# Test step with random action
print("\n4. Testing step...")
action = env.action_space.sample()
print(f"   Random action (predictions): {action}")
obs, reward, terminated, truncated, info = env.step(action)
print(f"✅ Step successful")
print(f"   Reward: {reward:.2f}")
print(f"   Portfolio value: ${info['portfolio_value']:,.2f}")
if 'predictions' in info:
    print(f"   Predictions: {info['predictions']}")
if 'actual_returns' in info:
    print(f"   Actual returns: {info['actual_returns']}")
if 'mae' in info:
    print(f"   MAE: {info['mae']:.4f}")
if 'directional_accuracy' in info:
    print(f"   Directional accuracy: {info['directional_accuracy']:.2%}")

# Test 10 steps
print("\n5. Testing 10 steps...")
for i in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
print(f"✅ 10 steps completed")
print(f"   Final portfolio: ${info['portfolio_value']:,.2f}")
print(f"   Overall MAE: {info.get('overall_mae', 0):.4f}")
print(f"   Overall directional accuracy: {info.get('overall_directional_accuracy', 0):.2%}")

print("\n" + "="*70)
print("✅ ALL TESTS PASSED!")
print("="*70)
print("\nReady to train! Run: python train_prediction.py")
print()
