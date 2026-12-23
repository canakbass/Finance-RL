"""Custom Gym Environment for Stock Trading"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any


class TradingEnv(gym.Env):
    """
    Custom Trading Environment that follows gym interface.
    
    State Space:
        - Normalized price and volume data (lookback window)
        - Technical indicators
        - Current portfolio state (balance, shares held, portfolio value)
    
    Action Space:
        - 0: SELL (sell all shares)
        - 1: HOLD (do nothing)
        - 2: BUY (buy as many shares as possible)
    
    Reward:
        - Change in portfolio value
    """
    
    metadata = {'render.modes': ['human']}
    
    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000,
        lookback_window: int = 30,
        transaction_fee: float = 0.001,
        feature_means: pd.Series = None,
        feature_stds: pd.Series = None
    ):
        """
        Initialize Trading Environment
        
        Args:
            df: DataFrame with stock data and technical indicators
            initial_balance: Starting cash balance
            lookback_window: Number of previous days to include in state
            transaction_fee: Transaction fee as percentage (0.001 = 0.1%)
            feature_means, feature_stds: Normalization statistics. For a test
                environment pass the ones of the training environment; otherwise
                they are computed from ``df`` itself, which leaks future data.
        """
        super(TradingEnv, self).__init__()
        
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.lookback_window = lookback_window
        self.transaction_fee = transaction_fee
        
        # Select relevant features for state
        self.feature_columns = [
            'open', 'high', 'low', 'close', 'volume',
            'returns', 'volatility_30'
        ]
        
        # Add technical indicators if available
        ta_features = [col for col in df.columns if any(
            indicator in col for indicator in [
                'rsi', 'macd', 'bb', 'sma', 'ema',
                'momentum', 'trend', 'volume_', 'volatility_'
            ]
        )]
        
        self.feature_columns.extend(ta_features[:20])  # Limit to prevent explosion
        self.feature_columns = [col for col in self.feature_columns if col in df.columns]
        
        print(f"🎯 Using {len(self.feature_columns)} features for state space")
        
        # Normalize features
        if feature_means is None or feature_stds is None:
            feature_means = self.df[self.feature_columns].mean()
            feature_stds = self.df[self.feature_columns].std()
        self.feature_means = feature_means
        self.feature_stds = feature_stds
        
        # Action space: 0=SELL, 1=HOLD, 2=BUY
        self.action_space = spaces.Discrete(3)
        
        # Observation space: normalized features + portfolio state
        # State: [lookback_window * features + 3 portfolio features]
        state_size = lookback_window * len(self.feature_columns) + 3
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_size,),
            dtype=np.float32
        )
        
        # Episode variables
        self.current_step = 0
        self.balance = initial_balance
        self.shares_held = 0
        self.total_shares_bought = 0
        self.total_shares_sold = 0
        self.portfolio_values = []
        
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial state
        
        Returns:
            Initial observation and info dict
        """
        super().reset(seed=seed)
        
        # Start after lookback window
        self.current_step = self.lookback_window
        self.balance = self.initial_balance
        self.shares_held = 0
        self.total_shares_bought = 0
        self.total_shares_sold = 0
        self.portfolio_values = [self.initial_balance]
        
        return self._get_observation(), {}
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current state observation
        
        Returns:
            Normalized state vector
        """
        # Get lookback window of features
        start_idx = self.current_step - self.lookback_window
        end_idx = self.current_step
        
        window_data = self.df[self.feature_columns].iloc[start_idx:end_idx].values
        
        # Normalize features
        normalized_data = (window_data - self.feature_means.values) / (self.feature_stds.values + 1e-8)
        
        # Flatten the window
        flattened_data = normalized_data.flatten()
        
        # Current portfolio state
        current_price = self.df['close'].iloc[self.current_step]
        portfolio_value = self.balance + self.shares_held * current_price
        
        portfolio_state = np.array([
            self.balance / self.initial_balance,  # Normalized balance
            self.shares_held * current_price / self.initial_balance,  # Normalized shares value
            portfolio_value / self.initial_balance  # Normalized total value
        ])
        
        # Combine everything
        observation = np.concatenate([flattened_data, portfolio_state])
        
        return observation.astype(np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one time step within the environment
        
        Args:
            action: 0=SELL, 1=HOLD, 2=BUY
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Get current price
        current_price = self.df['close'].iloc[self.current_step]
        prev_portfolio_value = self.balance + self.shares_held * current_price
        
        # Execute action
        if action == 0:  # SELL
            if self.shares_held > 0:
                # Sell all shares
                sell_amount = self.shares_held * current_price
                fee = sell_amount * self.transaction_fee
                self.balance += sell_amount - fee
                self.total_shares_sold += self.shares_held
                self.shares_held = 0
                
        elif action == 2:  # BUY
            if self.balance > 0:
                # Buy as many shares as possible
                max_shares = self.balance / (current_price * (1 + self.transaction_fee))
                buy_amount = max_shares * current_price
                fee = buy_amount * self.transaction_fee
                
                if buy_amount + fee <= self.balance:
                    self.shares_held += max_shares
                    self.balance -= (buy_amount + fee)
                    self.total_shares_bought += max_shares
        
        # HOLD (action == 1): do nothing
        
        # Move to next step
        self.current_step += 1
        
        # Calculate new portfolio value
        if self.current_step < len(self.df):
            new_price = self.df['close'].iloc[self.current_step]
            new_portfolio_value = self.balance + self.shares_held * new_price
        else:
            new_portfolio_value = prev_portfolio_value
        
        # Reward is the change in portfolio value
        reward = new_portfolio_value - prev_portfolio_value
        
        # Normalize reward
        reward = reward / self.initial_balance
        
        self.portfolio_values.append(new_portfolio_value)
        
        # Check if episode is done
        terminated = self.current_step >= len(self.df) - 1
        truncated = False
        
        # Info dictionary
        info = {
            'portfolio_value': new_portfolio_value,
            'balance': self.balance,
            'shares_held': self.shares_held,
            'total_profit': new_portfolio_value - self.initial_balance
        }
        
        # Get next observation
        if not terminated:
            observation = self._get_observation()
        else:
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)
        
        return observation, reward, terminated, truncated, info
    
    def render(self, mode='human'):
        """Render the environment"""
        current_price = self.df['close'].iloc[self.current_step]
        portfolio_value = self.balance + self.shares_held * current_price
        profit = portfolio_value - self.initial_balance
        profit_pct = (profit / self.initial_balance) * 100
        
        print(f"\n{'='*50}")
        print(f"Step: {self.current_step}")
        print(f"Date: {self.df.index[self.current_step] if hasattr(self.df.index, 'date') else self.current_step}")
        print(f"Price: ${current_price:.2f}")
        print(f"Balance: ${self.balance:.2f}")
        print(f"Shares: {self.shares_held:.2f}")
        print(f"Portfolio Value: ${portfolio_value:.2f}")
        print(f"Profit: ${profit:.2f} ({profit_pct:+.2f}%)")
        print(f"{'='*50}\n")
    
    def get_portfolio_history(self) -> np.ndarray:
        """Get the history of portfolio values"""
        return np.array(self.portfolio_values)


if __name__ == "__main__":
    # Test environment
    import pandas as pd
    
    # Create dummy data
    dates = pd.date_range('2020-01-01', periods=200, freq='D')
    df = pd.DataFrame({
        'open': np.random.randn(200).cumsum() + 100,
        'high': np.random.randn(200).cumsum() + 102,
        'low': np.random.randn(200).cumsum() + 98,
        'close': np.random.randn(200).cumsum() + 100,
        'volume': np.random.randint(1000000, 10000000, 200),
        'returns': np.random.randn(200) * 0.02,
        'volatility_30': np.random.rand(200) * 0.1
    }, index=dates)
    
    # Create environment
    env = TradingEnv(df, initial_balance=10000, lookback_window=30)
    
    # Test reset
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    
    # Test a few steps
    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        
        if terminated:
            break
