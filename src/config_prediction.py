"""Configuration for Regression-based Stock Prediction RL System"""

# Portfolio Settings - EXPANDED to include volatility periods
STOCKS = [
    'AAPL',   # Tech - Apple
    'MSFT',   # Tech - Microsoft
    'NVDA',   # Tech/AI - Nvidia (high volatility)
    'JPM',    # Finance - JP Morgan
    'JNJ',    # Healthcare - Johnson & Johnson (defensive)
]

# CRITICAL: Extended date range to include BEAR MARKETS
# 2020 March: COVID crash (-35%)
# 2022: Tech selloff (-30%)
# This teaches model that stocks CAN go down!
START_DATE = "2018-01-01"  # Extended back to capture more cycles
END_DATE = "2024-12-31"
DATA_DIR = "data/stocks"
FACTOR_DATA_PATH = "data/factors.parquet"
RANKER_MODEL_PATH = "models/ranker_topk.pkl"
RANKER_PRED_PATH = "logs/predictions/ranker_scores.parquet"

# Environment Settings
INITIAL_BALANCE = 10000  # $10,000 starting capital
LOOKBACK_WINDOW = 30  # 30-day lookback for pattern recognition
TRANSACTION_FEE = 0.001  # 0.1% fee (realistic)

# NEW: Prediction-focused parameters
PREDICTION_WEIGHT = 0.5  # 50% weight on accuracy, 50% on profit
INFLATION_RATE = 0.03  # 3% annual inflation (real returns matter!)
RELATIVE_REWARD_WEIGHT = 0.3  # Incentivize beating the best-performing stock of the day
RELATIVE_REWARD_CLIP = 2.0  # Cap contribution (in reward units) to avoid explosions
MAX_ALLOCATION_PER_STOCK = 0.45  # Hard cap when converting predictions into allocations
MARKET_REGIME_WINDOW = 63  # Days for bull/bear detection
BEHAVIOR_CLONE_STEPS = 0  # Set >0 to enable imitation warm-up once hooked in

# Continuous Action Space: [-1, 1] per stock
# Model predicts expected return for each stock
# -1 = Expect -100% (max bearish)
#  0 = Neutral
# +1 = Expect +100% (max bullish)

# RL Training Settings  
TOTAL_TIMESTEPS = 1_000_000  # Target 1M timesteps per training run
LEARNING_RATE = 0.0003
BATCH_SIZE = 256
N_STEPS = 2048
N_EPOCHS = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5

# Parallel environments for SPEED
N_ENVS = 4  # 4 parallel environments = 4x faster!

# Device Settings
DEVICE = 'auto'  # GPU if available

# Model Settings
MODEL_NAME = "ppo_prediction_v1"  # New prediction-based model
MODEL_PATH = f"models/{MODEL_NAME}"

# Visualization
PLOT_DIR = "logs/plots_prediction"

# Training Settings
TRAIN_RATIO = 0.8  # 80% train, 20% test (used when TEST_DAYS is None)
TEST_DAYS = 252    # Reserve last ~1y of trading days for testing/backtest
VALIDATION_FREQ = 50000  # Validate every 50K steps
SAVE_FREQ = 100000  # Save every 100K steps

# Performance Metrics to Track
METRICS = {
    'mae': 'Mean Absolute Error (prediction accuracy)',
    'directional_accuracy': 'Percentage of correct directional predictions',
    'real_return': 'Inflation-adjusted portfolio return',
    'sharpe_ratio': 'Risk-adjusted return',
    'max_drawdown': 'Maximum portfolio decline',
    'crash_avoidance': 'Performance during >5% down days',
}
