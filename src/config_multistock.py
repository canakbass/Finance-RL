"""Configuration for Multi-Stock Portfolio RL System"""

# Portfolio Settings
STOCKS = [
    'AAPL',   # Tech - Apple
    'MSFT',   # Tech - Microsoft
    'NVDA',   # Tech/AI - Nvidia
    'JPM',    # Finance - JP Morgan
    'JNJ',    # Healthcare - Johnson & Johnson
]

# Data Settings
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
DATA_DIR = "data/stocks"

# Environment Settings
INITIAL_BALANCE = 10000  # $10,000 başlangıç
LOOKBACK_WINDOW = 30  # 30 günlük geçmiş
TRANSACTION_FEE = 0.001  # %0.1 işlem komisyonu (gerçekçi)

# Action Space: Continuous [0-1] for each stock + cash
# Example: [0.3, 0.2, 0.1, 0.0, 0.2, 0.2] 
# → 30% AAPL, 20% MSFT, 10% NVDA, 0% JPM, 20% JNJ, 20% cash

# RL Training Settings
TOTAL_TIMESTEPS = 1_000_000  # 1M timesteps
LEARNING_RATE = 0.0003
BATCH_SIZE = 256  # Daha büyük batch (GPU için)
N_STEPS = 2048
N_EPOCHS = 10

# Device Settings
DEVICE = 'auto'  # GPU kullan

# Reward Function Weights
REWARD_PROFIT_WEIGHT = 1.0          # Ana getiri
REWARD_HOLDING_BONUS = 0.02         # Profitable pozisyon tutma bonusu
REWARD_TRADING_PENALTY = 0.05       # Aşırı işlem cezası
REWARD_SHARPE_WEIGHT = 0.1          # Risk-adjusted return ödülü
REWARD_DIVERSIFICATION_BONUS = 0.03 # Diversification ödülü

# Risk Management
MAX_POSITION_SIZE = 0.4  # Tek hissede max %40
MIN_CASH_RATIO = 0.05    # Min %5 nakit

# Model Settings
MODEL_NAME = "ppo_multistock_portfolio"
MODEL_PATH = f"models/{MODEL_NAME}"

# Visualization
PLOT_DIR = "logs/plots_multistock"

# Training Settings
TRAIN_RATIO = 0.8  # %80 train, %20 test
VALIDATION_FREQ = 50000  # Her 50K stepte validation
SAVE_FREQ = 100000  # Her 100K stepte model kaydet
