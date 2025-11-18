"""Multi-Stock Portfolio Trading Environment with Continuous Action Space"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


class MultiStockTradingEnv(gym.Env):
    """
    Multi-stock portfolio management environment
    
    Action Space: Continuous Box [0, 1] for each stock + cash
        - Values represent allocation percentages (will be normalized to sum=1)
        - Example: [0.3, 0.2, 0.1, 0.0, 0.2, 0.2] for 5 stocks + cash
    
    State Space: 
        - Price history for each stock (lookback_window × n_stocks × n_features)
        - Current portfolio allocation (n_stocks + 1 for cash)
        - Portfolio metrics (total_value, returns, sharpe, etc.)
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        stock_data: Dict[str, pd.DataFrame],
        initial_balance: float = 10000,
        lookback_window: int = 30,
        transaction_fee: float = 0.001,
        max_position_size: float = 0.4,
        min_cash_ratio: float = 0.05,
        reward_config: Dict = None,
    ):
        super().__init__()
        
        self.stock_data = stock_data
        self.stock_symbols = sorted(stock_data.keys())
        self.n_stocks = len(self.stock_symbols)
        self.initial_balance = initial_balance
        self.lookback_window = lookback_window
        self.transaction_fee = transaction_fee
        self.max_position_size = max_position_size
        self.min_cash_ratio = min_cash_ratio
        
        # Reward configuration
        self.reward_config = reward_config or {
            'profit_weight': 1.0,
            'holding_bonus': 0.02,
            'trading_penalty': 0.05,
            'sharpe_weight': 0.1,
            'diversification_bonus': 0.03,
        }
        
        # Get data dimensions
        sample_stock = self.stock_symbols[0]
        self.n_features = stock_data[sample_stock].shape[1]
        self.max_steps = len(stock_data[sample_stock]) - lookback_window
        
        # Action space: allocation for each stock + cash (continuous [0, 1])
        self.action_space = spaces.Box(
            low=0.0, 
            high=1.0, 
            shape=(self.n_stocks + 1,),  # +1 for cash
            dtype=np.float32
        )
        
        # State space: market features + portfolio state
        market_state_dim = lookback_window * self.n_stocks * self.n_features
        portfolio_state_dim = self.n_stocks + 1  # Current allocations
        metrics_dim = 5  # total_value, cash_ratio, n_positions, returns, sharpe
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(market_state_dim + portfolio_state_dim + metrics_dim,),
            dtype=np.float32
        )
        
        # Initialize state
        self.current_step = 0
        self.portfolio_value = initial_balance
        self.cash = initial_balance
        self.shares = {symbol: 0.0 for symbol in self.stock_symbols}
        self.portfolio_history = []
        self.returns_history = []
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.portfolio_value = self.initial_balance
        self.cash = self.initial_balance
        self.shares = {symbol: 0.0 for symbol in self.stock_symbols}
        self.portfolio_history = [self.initial_balance]
        self.returns_history = []
        self.prev_allocations = np.zeros(self.n_stocks + 1)
        self.prev_allocations[-1] = 1.0  # Start with 100% cash
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        # Normalize action to sum to 1 (allocation percentages)
        action = np.array(action)
        action = np.clip(action, 0, 1)
        action = action / (action.sum() + 1e-8)  # Normalize
        
        # Enforce constraints
        action = self._apply_constraints(action)
        
        # Get current prices
        current_prices = self._get_current_prices()
        
        # Calculate current portfolio value
        portfolio_value_before = self._calculate_portfolio_value(current_prices)
        
        # Rebalance portfolio according to action
        transaction_cost = self._rebalance_portfolio(action, current_prices)
        
        # Move to next step
        self.current_step += 1
        
        # Get new prices
        new_prices = self._get_current_prices()
        
        # Calculate new portfolio value
        portfolio_value_after = self._calculate_portfolio_value(new_prices)
        
        # Update portfolio history
        self.portfolio_value = portfolio_value_after
        self.portfolio_history.append(portfolio_value_after)
        
        # Calculate returns
        returns = (portfolio_value_after - portfolio_value_before) / portfolio_value_before
        self.returns_history.append(returns)
        
        # Calculate reward
        reward = self._calculate_reward(
            returns, 
            transaction_cost, 
            action, 
            portfolio_value_after
        )
        
        # Check if done
        terminated = self.current_step >= self.max_steps - 1
        truncated = False
        
        # Get observation and info
        observation = self._get_observation()
        info = self._get_info()
        
        # Store previous allocations
        self.prev_allocations = action
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self):
        """Construct observation from market data and portfolio state"""
        # Market features (lookback window for all stocks)
        market_features = []
        for symbol in self.stock_symbols:
            stock_df = self.stock_data[symbol]
            start_idx = self.current_step
            end_idx = self.current_step + self.lookback_window
            window_data = stock_df.iloc[start_idx:end_idx].values
            market_features.append(window_data.flatten())
        
        market_features = np.concatenate(market_features)
        
        # Portfolio state (current allocations)
        current_prices = self._get_current_prices()
        portfolio_value = self._calculate_portfolio_value(current_prices)
        
        allocations = []
        for symbol in self.stock_symbols:
            if portfolio_value > 0:
                allocation = (self.shares[symbol] * current_prices[symbol]) / portfolio_value
            else:
                allocation = 0.0
            allocations.append(allocation)
        
        cash_ratio = self.cash / portfolio_value if portfolio_value > 0 else 1.0
        allocations.append(cash_ratio)
        
        # Portfolio metrics
        n_positions = sum(1 for s in self.shares.values() if s > 0)
        recent_returns = self.returns_history[-20:] if len(self.returns_history) >= 20 else self.returns_history
        avg_returns = np.mean(recent_returns) if recent_returns else 0.0
        sharpe = self._calculate_sharpe(recent_returns) if len(recent_returns) >= 2 else 0.0
        
        metrics = np.array([
            portfolio_value / self.initial_balance,  # Normalized portfolio value
            cash_ratio,
            n_positions / self.n_stocks,  # Normalized number of positions
            avg_returns,
            sharpe
        ], dtype=np.float32)
        
        # Combine all features
        observation = np.concatenate([
            market_features,
            np.array(allocations, dtype=np.float32),
            metrics
        ])
        
        return observation
    
    def _get_current_prices(self) -> Dict[str, float]:
        """Get current closing prices for all stocks"""
        prices = {}
        idx = self.current_step + self.lookback_window
        
        for symbol in self.stock_symbols:
            prices[symbol] = self.stock_data[symbol].iloc[idx]['Close']
        
        return prices
    
    def _calculate_portfolio_value(self, prices: Dict[str, float]) -> float:
        """Calculate total portfolio value"""
        stocks_value = sum(self.shares[symbol] * prices[symbol] 
                          for symbol in self.stock_symbols)
        return self.cash + stocks_value
    
    def _rebalance_portfolio(self, target_allocations: np.ndarray, prices: Dict[str, float]) -> float:
        """
        Rebalance portfolio to match target allocations
        Returns total transaction cost
        """
        portfolio_value = self._calculate_portfolio_value(prices)
        transaction_cost = 0.0
        
        # Calculate target values for each position
        target_values = {}
        for i, symbol in enumerate(self.stock_symbols):
            target_values[symbol] = target_allocations[i] * portfolio_value
        
        target_cash = target_allocations[-1] * portfolio_value
        
        # Rebalance each stock
        for symbol in self.stock_symbols:
            current_value = self.shares[symbol] * prices[symbol]
            target_value = target_values[symbol]
            diff = target_value - current_value
            
            if abs(diff) > 1e-6:  # Only trade if difference is significant
                # Calculate shares to buy/sell
                shares_to_trade = diff / prices[symbol]
                trade_value = abs(diff)
                
                # Apply transaction fee
                fee = trade_value * self.transaction_fee
                transaction_cost += fee
                
                # Execute trade
                self.shares[symbol] += shares_to_trade
                self.cash -= (diff + fee)
        
        # Adjust cash (target cash - current cash - fees)
        # Cash is already adjusted in the loop above
        
        return transaction_cost
    
    def _apply_constraints(self, action: np.ndarray) -> np.ndarray:
        """Apply portfolio constraints (max position size, min cash ratio)"""
        # Enforce max position size
        for i in range(self.n_stocks):
            if action[i] > self.max_position_size:
                action[i] = self.max_position_size
        
        # Enforce min cash ratio
        if action[-1] < self.min_cash_ratio:
            action[-1] = self.min_cash_ratio
        
        # Re-normalize
        action = action / (action.sum() + 1e-8)
        
        return action
    
    def _calculate_reward(
        self, 
        returns: float, 
        transaction_cost: float, 
        action: np.ndarray,
        portfolio_value: float
    ) -> float:
        """
        Calculate reward with multiple components:
        1. Portfolio returns (main component)
        2. Holding bonus (reward for maintaining profitable positions)
        3. Trading penalty (discourage overtrading)
        4. Sharpe ratio bonus (risk-adjusted returns)
        5. Diversification bonus (encourage spreading risk)
        """
        cfg = self.reward_config
        
        # 1. Main profit/loss
        profit_reward = returns * cfg['profit_weight']
        
        # 2. Holding bonus (if portfolio is profitable and not overtrading)
        holding_bonus = 0.0
        if portfolio_value > self.initial_balance:
            # Calculate how much allocation changed
            allocation_change = np.abs(action - self.prev_allocations).sum()
            if allocation_change < 0.2:  # Small change = holding
                holding_bonus = cfg['holding_bonus'] * (portfolio_value / self.initial_balance - 1)
        
        # 3. Trading penalty (proportional to transaction costs and allocation changes)
        allocation_change = np.abs(action - self.prev_allocations).sum()
        trading_penalty = -cfg['trading_penalty'] * allocation_change
        
        # 4. Sharpe ratio bonus
        sharpe_bonus = 0.0
        if len(self.returns_history) >= 20:
            recent_returns = self.returns_history[-20:]
            sharpe = self._calculate_sharpe(recent_returns)
            sharpe_bonus = cfg['sharpe_weight'] * sharpe
        
        # 5. Diversification bonus
        diversification_bonus = 0.0
        n_positions = sum(1 for a in action[:-1] if a > 0.05)  # Count positions > 5%
        if n_positions >= 3:  # Reward for holding 3+ stocks
            diversification_bonus = cfg['diversification_bonus']
        
        # Total reward
        total_reward = (
            profit_reward + 
            holding_bonus + 
            trading_penalty + 
            sharpe_bonus + 
            diversification_bonus
        )
        
        return total_reward
    
    def _calculate_sharpe(self, returns: List[float]) -> float:
        """Calculate Sharpe ratio (annualized)"""
        if len(returns) < 2:
            return 0.0
        
        returns_array = np.array(returns)
        mean_return = returns_array.mean()
        std_return = returns_array.std()
        
        if std_return == 0:
            return 0.0
        
        # Annualize (assuming daily returns)
        sharpe = (mean_return / std_return) * np.sqrt(252)
        
        return sharpe
    
    def _get_info(self) -> Dict:
        """Return diagnostic information"""
        current_prices = self._get_current_prices()
        portfolio_value = self._calculate_portfolio_value(current_prices)
        
        allocations = {}
        for symbol in self.stock_symbols:
            if portfolio_value > 0:
                allocations[symbol] = (self.shares[symbol] * current_prices[symbol]) / portfolio_value
            else:
                allocations[symbol] = 0.0
        
        return {
            'step': self.current_step,
            'portfolio_value': portfolio_value,
            'cash': self.cash,
            'shares': dict(self.shares),
            'allocations': allocations,
            'returns': self.returns_history[-1] if self.returns_history else 0.0,
        }
    
    def render(self):
        """Render the environment (optional)"""
        if len(self.portfolio_history) > 0:
            print(f"Step: {self.current_step}, Portfolio Value: ${self.portfolio_value:,.2f}")
