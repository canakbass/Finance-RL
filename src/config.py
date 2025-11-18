"""Configuration settings for the trading system"""

# Data Settings
TICKER_SYMBOL = "AAPL"  # Apple hissesi (değiştirilebilir)
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
DATA_PATH = "data/stock_data.csv"

# Environment Settings
INITIAL_BALANCE = 10000  # $10,000 başlangıç sermayesi
LOOKBACK_WINDOW = 30  # Kaç günlük geçmiş verilere bakılacak
TRANSACTION_FEE = 0.000  # %0.1 işlem komisyonu oalcak şu anda 0 midas muhabbeti

# RL Training Settings
TOTAL_TIMESTEPS = 500000  # Toplam eğitim adımı (500K for better learning)
LEARNING_RATE = 0.0003
BATCH_SIZE = 128  # Increased for GPU efficiency
N_STEPS = 2048

# Device Settings
DEVICE = 'auto'  # 'auto' will use GPU if available, else CPU

# Model Settings
MODEL_NAME = "ppo_trading_model"
MODEL_PATH = f"models/{MODEL_NAME}"

# Visualization Settings
PLOT_DIR = "logs/plots"
