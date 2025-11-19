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
    ):
        super().__init__()
        
        self.stock_data = stock_data
        self.stock_symbols = sorted(stock_data.keys())
        self.n_stocks = len(self.stock_symbols)
        self.initial_balance = initial_balance
        self.lookback_window = lookback_window
        self.transaction_fee = transaction_fee
        
        # Get data dimensions
        sample_stock = self.stock_symbols[0]
        self.max_steps = len(stock_data[sample_stock]) - lookback_window
        
        # Define trading strategies (discrete actions)
        self.strategies = {
            0: "EQUAL_WEIGHTED",      # Equal allocation to all stocks
            1: "TECH_HEAVY",          # 60% tech (AAPL, MSFT, NVDA), 40% rest
            2: "CONSERVATIVE",        # 60% stable (JPM, JNJ), 40% cash
            3: "MOMENTUM_TOP2",       # 80% to top 2 momentum stocks
            4: "CASH_HEAVY",          # 80% cash, 20% equal stocks
            5: "AGGRESSIVE_WINNER",   # 60% to best performer, 40% equal
        }
        
        # Action space: Discrete strategies
        self.action_space = spaces.Discrete(len(self.strategies))
        
        # State space: Enhanced features
        # Per stock: return, volatility, rel_strength, momentum_7d, momentum_30d, rsi, correlation = 7 features
        # Portfolio: current allocations (n_stocks + 1 cash) = n_stocks + 1
        # Metrics: portfolio_value, win_rate = 2
        # Total: (n_stocks * 7) + (n_stocks + 1) + 2
        state_dim = (self.n_stocks * 7) + (self.n_stocks + 1) + 2
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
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
        self.action_history = []  # Track which strategies are used
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        # Convert discrete action to allocation strategy
        target_allocations = self._get_strategy_allocations(action)
        
        # Get current prices
        current_prices = self._get_current_prices()
        
        # Calculate current portfolio value
        portfolio_value_before = self._calculate_portfolio_value(current_prices)
        
        # Rebalance portfolio according to strategy
        transaction_cost = self._rebalance_portfolio(target_allocations, current_prices)
        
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
        
        # Track action
        self.action_history.append(action)
        
        # Calculate reward with DIVERSITY BONUS + PROFIT INCENTIVE
        base_reward = returns * 100  # Main profit
        
        # +10% bonus for positive returns (encourage winning!)
        if returns > 0:
            profit_bonus = base_reward * 0.1
            reward = base_reward + profit_bonus
        else:
            reward = base_reward
        
        # Penalize using the same strategy too much (encourage exploration)
        if len(self.action_history) >= 20:
            recent_actions = self.action_history[-20:]
            action_counts = np.bincount(recent_actions, minlength=len(self.strategies))
            max_usage = action_counts.max()
            
            # If one strategy is used >50% of the time, penalize
            if max_usage > 10:  # More than 50% of last 20
                diversity_penalty = -0.5 * (max_usage - 10)
                reward += diversity_penalty
        
        # Check if done
        terminated = self.current_step >= self.max_steps - 1
        truncated = False
        
        # Get observation and info
        observation = self._get_observation()
        info = self._get_info()
        
        # Store previous allocations
        self.prev_allocations = target_allocations
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self):
        """Construct ENHANCED observation with momentum and trend features"""
        current_prices = self._get_current_prices()
        portfolio_value = self._calculate_portfolio_value(current_prices)
        
        features = []
        stock_returns = []
        stock_trends = []
        
        # For each stock: calculate ENHANCED features
        for symbol in self.stock_symbols:
            stock_df = self.stock_data[symbol]
            
            # Get price window
            start_idx = self.current_step
            end_idx = self.current_step + self.lookback_window
            price_window = stock_df.iloc[start_idx:end_idx]['Close'].values
            
            # 1. 30-day return (momentum)
            return_30d = (price_window[-1] - price_window[0]) / price_window[0]
            stock_returns.append(return_30d)
            
            # 2. 7-day return (short-term momentum)
            return_7d = (price_window[-1] - price_window[-7]) / price_window[-7] if len(price_window) >= 7 else 0.0
            
            # 3. Trend strength (linear regression slope)
            days = np.arange(len(price_window))
            if len(price_window) > 5:
                slope = np.polyfit(days, price_window, 1)[0]
                trend = slope / price_window[0]  # Normalized
            else:
                trend = 0.0
            stock_trends.append(trend)
            
            # 4. Volatility (risk)
            daily_returns = np.diff(price_window) / price_window[:-1]
            volatility = daily_returns.std() if len(daily_returns) > 1 else 0.0
            
            # 5. Price acceleration (momentum change)
            if len(price_window) >= 15:
                first_half_ret = (price_window[15] - price_window[0]) / price_window[0]
                second_half_ret = (price_window[-1] - price_window[15]) / price_window[15]
                acceleration = second_half_ret - first_half_ret
            else:
                acceleration = 0.0
            
            features.extend([return_30d, return_7d, trend, volatility, acceleration])
        
        # Calculate RELATIVE features (vs portfolio average)
        avg_return = np.mean(stock_returns)
        avg_trend = np.mean(stock_trends)
        
        for i in range(self.n_stocks):
            # Relative return (outperformance)
            rel_return = stock_returns[i] - avg_return
            # Relative trend
            rel_trend = stock_trends[i] - avg_trend
            features.extend([rel_return, rel_trend])
        
        # Current portfolio allocations
        for symbol in self.stock_symbols:
            if portfolio_value > 0:
                allocation = (self.shares[symbol] * current_prices[symbol]) / portfolio_value
            else:
                allocation = 0.0
            features.append(allocation)
        
        # Cash ratio
        cash_ratio = self.cash / portfolio_value if portfolio_value > 0 else 1.0
        features.append(cash_ratio)
        
        # Portfolio value (normalized)
        features.append(portfolio_value / self.initial_balance)
        
        # Portfolio momentum (recent performance)
        if len(self.portfolio_history) >= 10:
            portfolio_momentum = (self.portfolio_history[-1] - self.portfolio_history[-10]) / self.portfolio_history[-10]
        else:
            portfolio_momentum = 0.0
        features.append(portfolio_momentum)
        
        return np.array(features, dtype=np.float32)
    
    def _get_strategy_allocations(self, action: int) -> np.ndarray:
        """
        Convert discrete action to allocation percentages
        Returns array of [stock1_%, stock2_%, ..., cash_%]
        """
        allocations = np.zeros(self.n_stocks + 1)
        
        if action == 0:  # EQUAL_WEIGHTED
            # Equal allocation to all stocks
            per_stock = 1.0 / self.n_stocks
            allocations[:-1] = per_stock
            allocations[-1] = 0.0  # No cash
            
        elif action == 1:  # TECH_HEAVY
            # 60% to tech stocks (AAPL, MSFT, NVDA), 40% to others
            tech_indices = []
            for i, symbol in enumerate(self.stock_symbols):
                if symbol in ['AAPL', 'MSFT', 'NVDA']:
                    tech_indices.append(i)
            
            if tech_indices:
                tech_alloc = 0.60 / len(tech_indices)
                other_alloc = 0.40 / (self.n_stocks - len(tech_indices)) if self.n_stocks > len(tech_indices) else 0
                
                for i in range(self.n_stocks):
                    if i in tech_indices:
                        allocations[i] = tech_alloc
                    else:
                        allocations[i] = other_alloc
            else:
                # Fallback to equal
                allocations[:-1] = 1.0 / self.n_stocks
                
        elif action == 2:  # CONSERVATIVE
            # 60% to stable stocks (JPM, JNJ), 40% cash
            stable_indices = []
            for i, symbol in enumerate(self.stock_symbols):
                if symbol in ['JPM', 'JNJ']:
                    stable_indices.append(i)
            
            if stable_indices:
                stable_alloc = 0.60 / len(stable_indices)
                for i in stable_indices:
                    allocations[i] = stable_alloc
            allocations[-1] = 0.40  # 40% cash
            
        elif action == 3:  # MOMENTUM_TOP2
            # 80% to top 2 momentum stocks
            # Calculate 30-day returns for each stock
            returns = []
            for symbol in self.stock_symbols:
                stock_df = self.stock_data[symbol]
                start_idx = self.current_step
                end_idx = self.current_step + self.lookback_window
                prices = stock_df.iloc[start_idx:end_idx]['Close'].values
                ret = (prices[-1] - prices[0]) / prices[0]
                returns.append(ret)
            
            # Get top 2 indices
            top2_indices = np.argsort(returns)[-2:]
            for i in top2_indices:
                allocations[i] = 0.40  # 40% each
            allocations[-1] = 0.20  # 20% cash
            
        elif action == 4:  # CASH_HEAVY
            # 80% cash, 20% equal to all stocks
            per_stock = 0.20 / self.n_stocks
            allocations[:-1] = per_stock
            allocations[-1] = 0.80
            
        elif action == 5:  # AGGRESSIVE_WINNER
            # 60% to best performer (highest 30-day return)
            returns = []
            for symbol in self.stock_symbols:
                stock_df = self.stock_data[symbol]
                start_idx = self.current_step
                end_idx = self.current_step + self.lookback_window
                prices = stock_df.iloc[start_idx:end_idx]['Close'].values
                ret = (prices[-1] - prices[0]) / prices[0]
                returns.append(ret)
            
            best_idx = np.argmax(returns)
            allocations[best_idx] = 0.60
            
            # Rest 40% equally distributed
            rest_alloc = 0.40 / (self.n_stocks - 1) if self.n_stocks > 1 else 0
            for i in range(self.n_stocks):
                if i != best_idx:
                    allocations[i] = rest_alloc
        
        # Ensure it sums to 1
        allocations = allocations / allocations.sum()
        
        return allocations
    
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
            'last_action': self.action_history[-1] if self.action_history else 0,
        }
    
    def render(self):
        """Render the environment (optional)"""
        if len(self.portfolio_history) > 0:
            print(f"Step: {self.current_step}, Portfolio Value: ${self.portfolio_value:,.2f}")
