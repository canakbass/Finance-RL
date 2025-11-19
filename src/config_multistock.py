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

# Discrete Action Space: 6 pre-defined strategies
# Model bu stratejilerden birini seçer her adımda

# RL Training Settings  
TOTAL_TIMESTEPS = 5_000_000  # 5M timesteps (optimal for overnight)
LEARNING_RATE = 0.0003
BATCH_SIZE = 128  # Discrete için daha küçük yeterli
N_STEPS = 2048
N_EPOCHS = 10

# Device Settings
DEVICE = 'auto'  # GPU kullan

# Model Settings
MODEL_NAME = "ppo_multistock_enhanced_v2"  # Yeni gelişmiş model (43-dim state)
MODEL_PATH = f"models/{MODEL_NAME}"

# Visualization
PLOT_DIR = "logs/plots_multistock"

# Training Settings
TRAIN_RATIO = 0.8  # %80 train, %20 test
VALIDATION_FREQ = 50000  # Her 50K stepte validation
SAVE_FREQ = 100000  # Her 100K stepte model kaydet
