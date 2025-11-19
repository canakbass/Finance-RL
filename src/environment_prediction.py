"""Regression-based Stock Price Prediction Environment with Continuous Action Space"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


class StockPredictionEnv(gym.Env):
    """
    Stock price prediction environment with regression-based rewards
    
    PHILOSOPHY: Model learns to PREDICT future returns, not just trade
    
    Action Space: Continuous Box [-1, 1] for each stock
        -1.0: Expect 100% decline (maximum bearish)
         0.0: Expect no change (neutral)
        +1.0: Expect 100% rise (maximum bullish)
        
    Reward: Combination of prediction accuracy + profit from acting on predictions
    
    This forces the model to:
    1. Learn real price patterns (not just "buy everything in bull market")
    2. Predict downturns (downside protection)
    3. Transfer learning to new stocks (pattern-based, not stock-specific)
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        stock_data: Dict[str, pd.DataFrame],
        initial_balance: float = 10000,
        lookback_window: int = 30,
        transaction_fee: float = 0.001,
        prediction_weight: float = 0.5,  # Balance between prediction accuracy & profit
        inflation_rate: float = 0.03,    # Annual inflation (3%)
        relative_reward_weight: float = 0.0,
        relative_reward_clip: float = 2.0,
        max_allocation_per_stock: float = 0.4,
        market_regime_window: int = 63,
    ):
        super().__init__()
        
        self.stock_data = stock_data
        self.stock_symbols = sorted(stock_data.keys())
        self.n_stocks = len(self.stock_symbols)
        self.initial_balance = initial_balance
        self.lookback_window = lookback_window
        self.transaction_fee = transaction_fee
        self.prediction_weight = prediction_weight
        self.daily_inflation = (1 + inflation_rate) ** (1/252) - 1  # Daily inflation
        self.relative_reward_weight = relative_reward_weight
        self.relative_reward_clip = relative_reward_clip
        self.max_allocation_per_stock = max_allocation_per_stock
        self.market_regime_window = market_regime_window
        
        # Get data dimensions
        sample_stock = self.stock_symbols[0]
        self.max_steps = len(stock_data[sample_stock]) - lookback_window - 1  # -1 for next day

        # Pre-compute a simple equal-weight "market" index for regime detection
        close_frames = [df[["Close"]].rename(columns={"Close": symbol}) for symbol, df in stock_data.items()]
        self.market_prices = pd.concat(close_frames, axis=1).mean(axis=1)
        self.market_prices = self.market_prices.sort_index()
        
        # Action space: Continuous predictions for each stock [-1, 1]
        # Represents expected return: -1 (expect -100%), 0 (neutral), +1 (expect +100%)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_stocks,),
            dtype=np.float32
        )
        
        # State space: Enhanced features (same as before, proven to work)
        # Per stock: return_30d, return_7d, trend, volatility, acceleration, rel_return, rel_trend = 7 features
        # Portfolio: current allocations (n_stocks + 1 cash) = n_stocks + 1
        # Metrics: portfolio_value_normalized, portfolio_momentum, regime flags (3) = 5
        # Total: (n_stocks * 7) + (n_stocks + 1) + 5
        state_dim = (self.n_stocks * 7) + (self.n_stocks + 1) + 5
        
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
        self.predictions_history = []
        self.actual_returns_history = []
        self.mae_history = []
        self.directional_accuracy_history = []
        self.regime_history = []
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.portfolio_value = self.initial_balance
        self.cash = self.initial_balance
        self.shares = {symbol: 0.0 for symbol in self.stock_symbols}
        self.portfolio_history = [self.initial_balance]
        self.returns_history = []
        self.predictions_history = []
        self.actual_returns_history = []
        self.mae_history = []
        self.directional_accuracy_history = []
        self.prev_allocations = np.zeros(self.n_stocks + 1)
        self.prev_allocations[-1] = 1.0  # Start with 100% cash
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        """
        Action: Predicted returns for each stock [-1, 1]
        
        Process:
        1. Model predicts next-day returns for each stock
        2. Convert predictions to portfolio allocations
        3. Rebalance portfolio
        4. Observe actual returns
        5. Reward based on: prediction accuracy + profit
        """
        # Clip action to valid range
        predictions = np.clip(action, -1.0, 1.0)
        
        # Get current prices
        current_prices = self._get_current_prices()
        
        # Calculate current portfolio value
        portfolio_value_before = self._calculate_portfolio_value(current_prices)
        
        # Evaluate current market regime (bull/bear) for allocation heuristics
        regime_flags = self._get_market_regime_flags()
        self.regime_history.append(regime_flags)

        # Convert predictions to allocations with regime awareness
        target_allocations = self._predictions_to_allocations(predictions, regime_flags)
        
        # Rebalance portfolio
        transaction_cost = self._rebalance_portfolio(target_allocations, current_prices)
        
        # Move to next step
        self.current_step += 1
        
        # Get next day prices (what we're predicting)
        next_prices = self._get_current_prices()
        
        # Calculate actual returns for each stock
        actual_returns = np.array([
            (next_prices[symbol] - current_prices[symbol]) / current_prices[symbol]
            for symbol in self.stock_symbols
        ])
        
        # Calculate new portfolio value
        portfolio_value_after = self._calculate_portfolio_value(next_prices)
        
        # Update portfolio history
        self.portfolio_value = portfolio_value_after
        self.portfolio_history.append(portfolio_value_after)
        
        # Calculate portfolio returns (real return - inflation)
        portfolio_return = (portfolio_value_after - portfolio_value_before) / portfolio_value_before
        real_return = portfolio_return - self.daily_inflation  # Inflation-adjusted!
        self.returns_history.append(real_return)
        
        # Store predictions and actuals for analysis
        self.predictions_history.append(predictions.copy())
        self.actual_returns_history.append(actual_returns.copy())
        
        # ═══════════════════════════════════════════════════════════
        # REWARD CALCULATION: Prediction Accuracy + Profit + Risk
        # ═══════════════════════════════════════════════════════════
        
        # 1. PREDICTION ACCURACY REWARD (Core learning signal)
        prediction_errors = np.abs(predictions - actual_returns)
        mae = prediction_errors.mean()
        
        # Reward decreases as MAE increases (inverted)
        # MAE=0 → +10, MAE=0.1 → 0, MAE=0.2 → -10
        accuracy_reward = (0.1 - mae) * 100
        
        # Bonus for directional accuracy (did we predict sign correctly?)
        directional_accuracy = np.mean(np.sign(predictions) == np.sign(actual_returns))
        directional_bonus = directional_accuracy * 5  # +5 if 100% directional accuracy
        
        # Track metrics for callback
        self.mae_history.append(mae)
        self.directional_accuracy_history.append(directional_accuracy)
        
        # 2. PROFIT REWARD (Incentivize acting on good predictions)
        profit_reward = real_return * 100  # Inflation-adjusted profit
        
        # 3. RISK-ADJUSTED REWARD (Penalize volatility)
        if len(self.returns_history) >= 10:
            recent_returns = self.returns_history[-10:]
            volatility = np.std(recent_returns)
            sharpe_component = (np.mean(recent_returns) / volatility) if volatility > 0 else 0
            risk_reward = sharpe_component * 2
        else:
            risk_reward = 0
        
        # 4. DOWNSIDE PROTECTION BONUS (Reward avoiding crashes)
        downside_bonus = 0
        for i in range(self.n_stocks):
            # If stock crashed (< -5%) and we predicted negative
            if actual_returns[i] < -0.05 and predictions[i] < 0:
                downside_bonus += 3  # Big bonus for crash avoidance!
            # If stock crashed but we were bullish (penalty)
            elif actual_returns[i] < -0.05 and predictions[i] > 0:
                downside_bonus -= 3  # Penalty for missing crash
        
        # 5. ANTI-OVERFITTING PENALTY (Don't just hold cash in bull markets)
        cash_ratio = target_allocations[-1]
        if cash_ratio > 0.8:  # If holding >80% cash
            # Only penalize if market is NOT crashing
            if actual_returns.mean() > -0.02:  # Market not crashing
                cash_penalty = -2  # Small penalty for being too conservative
            else:
                cash_penalty = 0  # No penalty if market is actually bad
        else:
            cash_penalty = 0
        
        # 6. RELATIVE REWARD (beat the best-performing stock of the day)
        best_stock_return = actual_returns.max()
        if self.relative_reward_weight > 0:
            relative_reward = (portfolio_return - best_stock_return) * 100 * self.relative_reward_weight
            relative_reward = np.clip(relative_reward, -self.relative_reward_clip, self.relative_reward_clip)
        else:
            relative_reward = 0.0

        # TOTAL REWARD (weighted combination)
        reward = (
            self.prediction_weight * (accuracy_reward + directional_bonus) +
            (1 - self.prediction_weight) * profit_reward +
            risk_reward +
            downside_bonus +
            cash_penalty +
            relative_reward
        )
        
        # Check if done
        terminated = self.current_step >= self.max_steps - 1
        truncated = False
        
        # Get observation and info
        observation = self._get_observation()
        info = self._get_info()
        info['predictions'] = predictions
        info['actual_returns'] = actual_returns
        info['mae'] = mae
        info['directional_accuracy'] = directional_accuracy
        info['real_return'] = real_return
        info['market_regime'] = regime_flags
        info['best_stock_return'] = best_stock_return
        
        # Store previous allocations
        self.prev_allocations = target_allocations
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self):
        """Enhanced observation with momentum and trend features"""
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

        # Market regime indicators (bull/bear + trailing market return)
        if self.regime_history:
            bull_flag, bear_flag, regime_return = self.regime_history[-1]
        else:
            bull_flag, bear_flag, regime_return = self._get_market_regime_flags()

        features.extend([bull_flag, bear_flag, regime_return])
        
        return np.array(features, dtype=np.float32)
    
    def _predictions_to_allocations(self, predictions: np.ndarray, regime_flags: Tuple[float, float, float]) -> np.ndarray:
        """
        Convert predicted returns to portfolio allocations
        
        Strategy:
        - Positive predictions → Long positions (proportional to confidence)
        - Negative predictions → Cash (avoid losses)
        - Allocation proportional to prediction magnitude and confidence
        """
        allocations = np.zeros(self.n_stocks + 1)
        bull_flag, bear_flag, _ = regime_flags
        max_alloc = self.max_allocation_per_stock
        cash_floor = 0.0

        if bear_flag > 0.5:
            max_alloc = min(max_alloc, 0.3)
            cash_floor = 0.3
        elif bull_flag > 0.5:
            max_alloc = min(0.6, self.max_allocation_per_stock + 0.1)
            cash_floor = 0.05
        
        # Separate positive and negative predictions
        positive_mask = predictions > 0
        
        if np.any(positive_mask):
            # Only allocate to stocks with positive predictions
            positive_preds = predictions[positive_mask]
            
            # Normalize positive predictions to sum to 1
            if positive_preds.sum() > 0:
                normalized_preds = positive_preds / positive_preds.sum()
                
                # Allocate based on prediction strength with configurable cap
                normalized_preds = np.clip(normalized_preds, 0, max_alloc)
                normalized_preds = normalized_preds / normalized_preds.sum()  # Renormalize
                
                # Assign to allocations
                j = 0
                for i in range(self.n_stocks):
                    if positive_mask[i]:
                        allocations[i] = normalized_preds[j]
                        j += 1
                
                # Remaining goes to cash
                allocations[-1] = 1.0 - allocations[:-1].sum()
            else:
                # All predictions negative → 100% cash
                allocations[-1] = 1.0
        else:
            # All predictions negative → 100% cash (defensive)
            allocations[-1] = 1.0
        
        # Apply regime-specific minimum cash buffer
        if allocations[-1] < cash_floor:
            deficit = cash_floor - allocations[-1]
            # Proportionally scale down equity allocations
            equity_sum = allocations[:-1].sum()
            if equity_sum > 0:
                allocations[:-1] *= (1 - cash_floor) / equity_sum
            allocations[-1] = cash_floor

        # Ensure it sums to 1
        allocations = allocations / allocations.sum()
        
        return allocations

    def _get_market_regime_flags(self) -> Tuple[float, float, float]:
        """Return (bull_flag, bear_flag, trailing_return) based on EW index."""
        sample_symbol = self.stock_symbols[0]
        idx = self.current_step + self.lookback_window
        current_date = self.stock_data[sample_symbol].index[idx]

        if current_date not in self.market_prices.index:
            return 0.0, 0.0, 0.0

        current_loc = self.market_prices.index.get_loc(current_date)
        start_loc = max(0, current_loc - self.market_regime_window)
        window = self.market_prices.iloc[start_loc: current_loc + 1]

        if len(window) < 2:
            return 0.0, 0.0, 0.0

        regime_return = (window.iloc[-1] / window.iloc[0]) - 1.0
        bull_flag = 1.0 if regime_return > 0.05 else 0.0
        bear_flag = 1.0 if regime_return < -0.05 else 0.0
        return float(bull_flag), float(bear_flag), float(regime_return)
    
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
        
        # Calculate prediction metrics
        if len(self.predictions_history) > 0:
            all_preds = np.array(self.predictions_history)
            all_actuals = np.array(self.actual_returns_history)
            
            # Overall MAE
            overall_mae = np.abs(all_preds - all_actuals).mean()
            
            # Directional accuracy
            overall_directional = np.mean(np.sign(all_preds) == np.sign(all_actuals))
        else:
            overall_mae = 0.0
            overall_directional = 0.0
        
        return {
            'step': self.current_step,
            'portfolio_value': portfolio_value,
            'cash': self.cash,
            'shares': dict(self.shares),
            'allocations': allocations,
            'returns': self.returns_history[-1] if self.returns_history else 0.0,
            'overall_mae': overall_mae,
            'overall_directional_accuracy': overall_directional,
        }
    
    def render(self):
        """Render the environment"""
        if len(self.portfolio_history) > 0:
            info = self._get_info()
            print(f"Step: {self.current_step}, Portfolio: ${self.portfolio_value:,.2f}, "
                  f"MAE: {info['overall_mae']:.4f}, Dir Acc: {info['overall_directional_accuracy']:.2%}")
