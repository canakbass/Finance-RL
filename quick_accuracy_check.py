"""Hızlı Test: Şu anki modelin gerçek accuracy'sini kontrol et"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config_prediction import *
from src.data_fetcher_multistock import MultiStockDataFetcher
from src.environment_prediction import StockPredictionEnv
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt

print("\n" + "="*80)
print("🔍 QUICK ACCURACY CHECK - Şu Anki Model")
print("="*80 + "\n")

# Load model
model_path = "models/ppo_prediction_v1.zip"
if not os.path.exists(model_path):
    print(f"❌ Model henüz kaydedilmemiş: {model_path}")
    print("   Eğitim devam ediyor, bitince test edebiliriz!")
    exit(0)

print(f"📦 Loading model: {model_path}")
model = PPO.load(model_path, device='cuda')
print("✅ Model loaded")

# Load test data
print(f"\n📂 Loading test data...")
fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
stock_data = fetcher.load_all_stocks()
_, test_data = fetcher.get_train_test_split(
    train_ratio=TRAIN_RATIO,
    test_days=TEST_DAYS,
)
print(f"✅ Test data loaded: {len(list(test_data.values())[0])} days")

# Create test environment
test_env = StockPredictionEnv(
    stock_data=test_data,
    initial_balance=INITIAL_BALANCE,
    lookback_window=LOOKBACK_WINDOW,
    transaction_fee=TRANSACTION_FEE,
    prediction_weight=PREDICTION_WEIGHT,
    inflation_rate=INFLATION_RATE,
)

print("\n🧪 Running quick test (100 steps)...")

obs, info = test_env.reset()
predictions_all = []
actuals_all = []
portfolio_values = [INITIAL_BALANCE]

for step in range(100):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    
    if 'predictions' in info and 'actual_returns' in info:
        predictions_all.append(info['predictions'])
        actuals_all.append(info['actual_returns'])
    
    portfolio_values.append(info['portfolio_value'])
    
    if terminated or truncated:
        break

# Calculate metrics
predictions_all = np.array(predictions_all)
actuals_all = np.array(actuals_all)

mae = np.abs(predictions_all - actuals_all).mean()
directional_correct = (np.sign(predictions_all) == np.sign(actuals_all)).mean() * 100

portfolio_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0] * 100

print("\n" + "="*80)
print("📊 QUICK TEST RESULTS (100 steps)")
print("="*80 + "\n")

print(f"🎯 PREDICTION ACCURACY:")
print(f"   MAE: {mae:.4f}")
print(f"   Directional Accuracy: {directional_correct:.1f}%")

print(f"\n💰 PORTFOLIO:")
print(f"   Start: ${portfolio_values[0]:,.2f}")
print(f"   End: ${portfolio_values[-1]:,.2f}")
print(f"   Return: {portfolio_return:+.2f}%")

print("\n📈 ANALYSIS:")
if mae < 0.03:
    print("   ✅ MAE excellent (<0.03)")
elif mae < 0.05:
    print("   ⚠️  MAE good (0.03-0.05)")
else:
    print(f"   ❌ MAE too high (>{mae:.4f})")

if directional_correct > 60:
    print("   ✅ Directional accuracy excellent (>60%)")
elif directional_correct > 50:
    print("   ⚠️  Directional accuracy OK (>50%)")
else:
    print(f"   ❌ Directional accuracy poor ({directional_correct:.1f}% - worse than random!)")

print("\n" + "="*80 + "\n")

# Scatter plot - Predictions vs Actual
fig, axes = plt.subplots(1, len(STOCKS), figsize=(20, 4))

for i, symbol in enumerate(sorted(STOCKS)):  # ortam hisseleri alfabetik sıralar
    ax = axes[i]
    
    stock_preds = predictions_all[:, i] * 100
    stock_actuals = actuals_all[:, i] * 100
    
    ax.scatter(stock_actuals, stock_preds, alpha=0.5, s=30)
    
    # Perfect prediction line
    min_val = min(stock_actuals.min(), stock_preds.min())
    max_val = max(stock_actuals.max(), stock_preds.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
    
    ax.set_title(f'{symbol}\nMAE: {np.abs(stock_preds - stock_actuals).mean():.4f}')
    ax.set_xlabel('Actual Return (%)')
    ax.set_ylabel('Predicted Return (%)')
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.suptitle(f'Predictions vs Actual Returns\nOverall MAE: {mae:.4f} | Dir Acc: {directional_correct:.1f}%', 
             fontsize=14, fontweight='bold')
plt.tight_layout()

save_path = "logs/quick_accuracy_check.png"
os.makedirs("logs", exist_ok=True)
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"📊 Scatter plot saved: {save_path}")

plt.show()
