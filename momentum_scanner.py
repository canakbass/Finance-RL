"""
🚀 MOMENTUM SCANNER - Daily Stock Hunter
========================================

Sistem mantığı:
1. Her gün 97 hisseyi tara
2. En güçlü momentum/breakout sinyalini BUL
3. O hisseye ALL-IN git
4. Momentum zayıfladı mı? → SAT, yeni fırsata geç

Hedef: NVIDIA'nın %239'undan DAHA FAZLA kazanmak!
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Signal:
    """Trading signal for a stock"""
    symbol: str
    score: float
    momentum: float
    volume_spike: float
    breakout: bool
    rsi: float
    macd_bullish: bool
    reason: str
    
    def __str__(self):
        return (f"{self.symbol}: Score={self.score:.2f} | "
                f"Momentum={self.momentum:.1%} | "
                f"Volume={self.volume_spike:.1f}x | "
                f"Breakout={'✅' if self.breakout else '❌'} | "
                f"RSI={self.rsi:.0f}")


@dataclass
class Position:
    """Current trading position"""
    symbol: str
    entry_date: str
    entry_price: float
    shares: float
    entry_signal: Signal


# ============================================================================
# TECHNICAL INDICATORS
# ============================================================================

class TechnicalAnalysis:
    """Calculate technical indicators"""
    
    @staticmethod
    def calculate_rsi(prices: pd.Series, period: int = 14) -> float:
        """Calculate RSI (Relative Strength Index)"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        if loss.iloc[-1] == 0:
            return 100.0
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
    
    @staticmethod
    def calculate_macd(prices: pd.Series) -> Tuple[float, float, bool]:
        """Calculate MACD (Moving Average Convergence Divergence)"""
        exp1 = prices.ewm(span=12, adjust=False).mean()
        exp2 = prices.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        
        macd_value = macd.iloc[-1]
        signal_value = signal.iloc[-1]
        bullish = macd_value > signal_value
        
        return macd_value, signal_value, bullish
    
    @staticmethod
    def calculate_bollinger_bands(prices: pd.Series, period: int = 20) -> Tuple[float, float, float]:
        """Calculate Bollinger Bands"""
        sma = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        upper = sma + (2 * std)
        lower = sma - (2 * std)
        
        return upper.iloc[-1], sma.iloc[-1], lower.iloc[-1]
    
    @staticmethod
    def detect_breakout(prices: pd.Series, resistance_period: int = 30) -> bool:
        """Detect if price broke through resistance"""
        current_price = prices.iloc[-1]
        resistance = prices.iloc[:-1].tail(resistance_period).max()
        
        # Breakout: current price > resistance + 2%
        return current_price > resistance * 1.02
    
    @staticmethod
    def calculate_volume_spike(volumes: pd.Series, period: int = 20) -> float:
        """Calculate volume spike ratio"""
        avg_volume = volumes.iloc[:-1].tail(period).mean()
        current_volume = volumes.iloc[-1]
        
        if avg_volume == 0:
            return 1.0
        
        return current_volume / avg_volume


# ============================================================================
# MOMENTUM SCANNER
# ============================================================================

class MomentumScanner:
    """
    Scans all stocks and ranks them by momentum strength
    """
    
    def __init__(self, data_dir: str = "data/stocks"):
        self.data_dir = Path(data_dir)
        self.stocks_data: Dict[str, pd.DataFrame] = {}
        self.ta = TechnicalAnalysis()
        
    def load_all_stocks(self) -> None:
        """Load all stock CSV files"""
        print("📊 Loading stock data...")
        
        csv_files = list(self.data_dir.glob("*.csv"))
        
        for csv_file in csv_files:
            symbol = csv_file.stem
            
            try:
                df = pd.read_csv(csv_file)
                df['Date'] = pd.to_datetime(df['Date'], utc=True).dt.tz_localize(None)
                df['Date'] = df['Date'].dt.normalize()  # Set time to 00:00:00
                df = df.sort_values('Date').reset_index(drop=True)
                
                # Rename columns for consistency
                df = df.rename(columns={
                    'close': 'Close',
                    'open': 'Open',
                    'high': 'High',
                    'low': 'Low',
                    'volume': 'Volume'
                })
                
                self.stocks_data[symbol] = df
                
            except Exception as e:
                print(f"⚠️  Failed to load {symbol}: {e}")
        
        print(f"✅ Loaded {len(self.stocks_data)} stocks")
    
    def calculate_signal(self, symbol: str, date: str) -> Optional[Signal]:
        """
        Calculate trading signal for a stock on a specific date
        
        Returns:
            Signal object with score and indicators
        """
        if symbol not in self.stocks_data:
            return None
        
        df = self.stocks_data[symbol]
        
        # Get data up to this date
        date_dt = pd.to_datetime(date)
        df_until = df[df['Date'] <= date_dt].copy()
        
        # Need at least 50 days of data for indicators
        if len(df_until) < 50:
            return None
        
        prices = df_until['Close']
        volumes = df_until['Volume']
        
        # Calculate indicators
        try:
            # 1. MOMENTUM (1-day and 5-day returns)
            momentum_1d = (prices.iloc[-1] / prices.iloc[-2] - 1)
            momentum_5d = (prices.iloc[-1] / prices.iloc[-6] - 1) if len(prices) >= 6 else momentum_1d
            momentum_combined = momentum_1d * 0.6 + momentum_5d * 0.4
            
            # 2. VOLUME SPIKE
            volume_spike = self.ta.calculate_volume_spike(volumes, period=20)
            
            # 3. BREAKOUT
            breakout = self.ta.detect_breakout(prices, resistance_period=30)
            
            # 4. RSI
            rsi = self.ta.calculate_rsi(prices, period=14)
            
            # 5. MACD
            macd_value, signal_value, macd_bullish = self.ta.calculate_macd(prices)
            
            # 6. BOLLINGER BANDS (check if near lower band = oversold)
            bb_upper, bb_middle, bb_lower = self.ta.calculate_bollinger_bands(prices, period=20)
            near_lower = prices.iloc[-1] < bb_middle
            
            # ===== SCORING SYSTEM (0-100) =====
            score = 0.0
            reasons = []
            
            # 1. TREND CONSISTENCY (40 points) - En önemli!
            # Sadece momentum değil, SÜREKLI yükseliş
            momentum_trend = []
            for lookback in [1, 3, 5, 10]:
                if len(prices) >= lookback + 1:
                    ret = (prices.iloc[-1] / prices.iloc[-(lookback+1)] - 1)
                    momentum_trend.append(ret)
            
            # Tüm periyotlarda pozitif mi? (consistency)
            if len(momentum_trend) >= 3:
                all_positive = all(m > 0 for m in momentum_trend)
                accelerating = momentum_trend[0] > momentum_trend[-1]  # Son günler daha hızlı
                
                if all_positive:
                    consistency_score = min(40, sum(momentum_trend) * 100)
                    score += consistency_score
                    
                    if accelerating:
                        score += 10  # Bonus: ivme artıyor
                        reasons.append(f"🚀 Accelerating trend ({momentum_combined:.1%})")
                    else:
                        reasons.append(f"Consistent uptrend ({momentum_combined:.1%})")
                elif momentum_combined > 0.02:
                    score += momentum_combined * 100
                    reasons.append(f"Positive momentum ({momentum_combined:.1%})")
                else:
                    score -= 20
                    reasons.append(f"⚠️ Inconsistent trend")
            
            # 2. VOLUME CONFIRMATION (25 points)
            # Hacim artıyorsa, büyük oyuncular giriyor
            if volume_spike > 2.0:
                volume_score = min(25, (volume_spike - 1) * 10)
                score += volume_score
                reasons.append(f"📈 Volume spike ({volume_spike:.1f}x)")
            elif volume_spike > 1.3:
                score += 10
                reasons.append(f"High volume ({volume_spike:.1f}x)")
            elif volume_spike < 0.8:
                score -= 10  # Düşük hacim kötü
                reasons.append(f"⚠️ Low volume")
            
            # 3. BREAKOUT (20 points)
            if breakout:
                score += 20
                reasons.append("🎯 Breakout!")
            
            # 4. RSI - OPTIMAL ZONE (10 points)
            if 40 < rsi < 70:
                score += 10
                reasons.append(f"RSI optimal ({rsi:.0f})")
            elif rsi < 30:
                score += 5  # Oversold, potansiyel fırsat
                reasons.append(f"Oversold ({rsi:.0f})")
            elif rsi > 80:
                score -= 20  # Aşırı alım, tehlikeli!
                reasons.append(f"⛔ Extreme overbought ({rsi:.0f})")
            elif rsi > 70:
                score -= 10
                reasons.append(f"⚠️ Overbought ({rsi:.0f})")
            
            # 5. MACD (5 points)
            if macd_bullish:
                score += 5
            else:
                score -= 5
            
            # Create signal
            reason = " | ".join(reasons) if reasons else "No strong signals"
            
            signal = Signal(
                symbol=symbol,
                score=score,
                momentum=momentum_combined,
                volume_spike=volume_spike,
                breakout=breakout,
                rsi=rsi,
                macd_bullish=macd_bullish,
                reason=reason
            )
            
            return signal
            
        except Exception as e:
            # print(f"⚠️  Error calculating signal for {symbol}: {e}")
            return None
    
    def scan_all_stocks(self, date: str, top_n: int = 10) -> List[Signal]:
        """
        Scan all stocks and return top N signals
        
        Args:
            date: Date to scan (YYYY-MM-DD format)
            top_n: Number of top signals to return
            
        Returns:
            List of Signal objects sorted by score (highest first)
        """
        signals = []
        
        for symbol in self.stocks_data.keys():
            signal = self.calculate_signal(symbol, date)
            if signal and signal.score > 0:  # Only positive signals
                signals.append(signal)
        
        # Sort by score (descending)
        signals.sort(key=lambda s: s.score, reverse=True)
        
        return signals[:top_n]


# ============================================================================
# PORTFOLIO MANAGER
# ============================================================================

class MomentumPortfolio:
    """
    Manages portfolio based on momentum signals
    """
    
    def __init__(self, 
                 initial_cash: float = 10000,
                 min_signal_score: float = 50.0,
                 stop_loss_pct: float = 0.15,
                 trailing_stop_pct: float = 0.10):
        """
        Args:
            initial_cash: Starting capital
            min_signal_score: Minimum signal score to enter position (HIGHER = better signals only)
            stop_loss_pct: Stop loss percentage (e.g., 0.15 = 15%)
            trailing_stop_pct: Trailing stop from peak (e.g., 0.10 = 10%)
        """
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.min_signal_score = min_signal_score
        self.stop_loss_pct = stop_loss_pct
        self.trailing_stop_pct = trailing_stop_pct
        
        self.position: Optional[Position] = None
        self.position_peak_price: float = 0.0
        self.history = []
        
        # Track performance
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
    
    def get_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculate current portfolio value"""
        portfolio_value = self.cash
        
        if self.position:
            current_price = current_prices.get(self.position.symbol, 0)
            portfolio_value += self.position.shares * current_price
        
        return portfolio_value
    
    def should_exit_position(self, current_signal: Signal, current_price: float) -> Tuple[bool, str]:
        """
        Check if we should exit current position
        
        Returns:
            (should_exit, reason)
        """
        if not self.position:
            return False, ""
        
        # Update peak price
        if current_price > self.position_peak_price:
            self.position_peak_price = current_price
        
        profit = (current_price - self.position.entry_price) / self.position.entry_price
        drawdown_from_peak = (current_price - self.position_peak_price) / self.position_peak_price
        
        # 1. HARD STOP LOSS (wider)
        if profit < -self.stop_loss_pct:
            return True, f"Stop loss ({profit:.1%})"
        
        # 2. TRAILING STOP (protect profits)
        if profit > 0.05:  # At least 5% profit
            if drawdown_from_peak < -self.trailing_stop_pct:
                return True, f"Trailing stop (profit: {profit:.1%})"
        
        # 3. EXTREME OVERBOUGHT + REVERSAL
        if current_signal.rsi > 85 and current_signal.momentum < -0.02:
            return True, f"Overbought reversal"
        
        # 4. MAJOR TREND REVERSAL
        if current_signal.momentum < -0.08:
            return True, f"Major reversal ({current_signal.momentum:.1%})"
        
        return False, ""
    
    def update(self, 
               date: str, 
               top_signals: List[Signal], 
               current_prices: Dict[str, float]) -> None:
        """
        Update portfolio based on current signals
        
        Args:
            date: Current date
            top_signals: Top N signals from scanner (sorted by score)
            current_prices: Current prices for all stocks
        """
        # Current portfolio value
        portfolio_value = self.get_portfolio_value(current_prices)
        
        # === CHECK EXIT CONDITIONS ===
        if self.position:
            current_symbol = self.position.symbol
            current_price = current_prices.get(current_symbol, 0)
            
            # Get current signal for held position
            current_signal = next((s for s in top_signals if s.symbol == current_symbol), None)
            
            # If stock not in top signals anymore, create a weak signal
            if current_signal is None:
                current_signal = Signal(
                    symbol=current_symbol,
                    score=0,
                    momentum=-0.01,
                    volume_spike=0.5,
                    breakout=False,
                    rsi=50,
                    macd_bullish=False,
                    reason="Not in top signals"
                )
            
            should_exit, exit_reason = self.should_exit_position(current_signal, current_price)
            
            if should_exit:
                # SELL
                sell_value = self.position.shares * current_price
                profit = sell_value - (self.position.shares * self.position.entry_price)
                profit_pct = profit / (self.position.shares * self.position.entry_price)
                
                self.cash += sell_value
                
                print(f"\n📤 SELL {current_symbol}")
                print(f"   Date: {date}")
                print(f"   Exit Price: ${current_price:.2f}")
                print(f"   Profit: ${profit:.2f} ({profit_pct:+.1%})")
                print(f"   Reason: {exit_reason}")
                print(f"   Portfolio Value: ${portfolio_value:,.2f}")
                
                # Track stats
                self.total_trades += 1
                if profit > 0:
                    self.winning_trades += 1
                else:
                    self.losing_trades += 1
                
                self.position = None
        
        # === CHECK ENTRY CONDITIONS ===
        if self.position is None and len(top_signals) > 0:
            best_signal = top_signals[0]
            
            # Only enter if signal is strong enough
            if best_signal.score >= self.min_signal_score:
                entry_price = current_prices.get(best_signal.symbol, 0)
                
                if entry_price > 0:
                    # BUY with all available cash
                    shares = (self.cash * 0.98) / entry_price  # 2% reserve for fees
                    
                    self.position = Position(
                        symbol=best_signal.symbol,
                        entry_date=date,
                        entry_price=entry_price,
                        shares=shares,
                        entry_signal=best_signal
                    )
                    
                    # Reset peak price
                    self.position_peak_price = entry_price
                    
                    self.cash -= shares * entry_price  # kalan %2 yedek nakitte durur
                    
                    print(f"\n📥 BUY {best_signal.symbol}")
                    print(f"   Date: {date}")
                    print(f"   Entry Price: ${entry_price:.2f}")
                    print(f"   Shares: {shares:.2f}")
                    print(f"   Score: {best_signal.score:.2f}")
                    print(f"   Reason: {best_signal.reason}")
        
        # Record history
        self.history.append({
            'date': date,
            'cash': self.cash,
            'portfolio_value': portfolio_value,
            'position': self.position.symbol if self.position else None,
            'position_price': current_prices.get(self.position.symbol, 0) if self.position else 0
        })


# ============================================================================
# BACKTESTING ENGINE
# ============================================================================

class MomentumBacktest:
    """
    Backtest the momentum scanner strategy
    """
    
    def __init__(self, scanner: MomentumScanner, portfolio: MomentumPortfolio):
        self.scanner = scanner
        self.portfolio = portfolio
    
    def run(self, start_date: str, end_date: str, top_n: int = 5) -> pd.DataFrame:
        """
        Run backtest from start_date to end_date
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            top_n: Number of top signals to consider each day
            
        Returns:
            DataFrame with backtest history
        """
        print("\n" + "="*80)
        print("🚀 MOMENTUM SCANNER BACKTEST")
        print("="*80)
        print(f"Period: {start_date} to {end_date}")
        print(f"Initial Capital: ${self.portfolio.initial_cash:,.2f}")
        print(f"Stocks: {len(self.scanner.stocks_data)}")
        print("="*80 + "\n")
        
        # Get all unique dates from any stock
        all_dates = set()
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        for df in self.scanner.stocks_data.values():
            dates = df[(df['Date'] >= start_dt) & (df['Date'] <= end_dt)]['Date']
            all_dates.update(dates.dt.strftime('%Y-%m-%d').tolist())
        
        all_dates = sorted(all_dates)
        
        print(f"📅 Trading days: {len(all_dates)}\n")
        
        # Run backtest
        for i, date in enumerate(all_dates):
            # Scan all stocks
            top_signals = self.scanner.scan_all_stocks(date, top_n=top_n)
            
            if len(top_signals) == 0:
                continue
            
            # Get current prices
            current_prices = {}
            date_dt = pd.to_datetime(date)
            for symbol, df in self.scanner.stocks_data.items():
                price_row = df[df['Date'] == date_dt]
                if len(price_row) > 0:
                    current_prices[symbol] = price_row.iloc[0]['Close']
            
            # Update portfolio
            self.portfolio.update(date, top_signals, current_prices)
            
            # Print progress every 30 days
            if (i + 1) % 30 == 0:
                pv = self.portfolio.get_portfolio_value(current_prices)
                return_pct = (pv - self.portfolio.initial_cash) / self.portfolio.initial_cash * 100
                print(f"📊 Day {i+1}/{len(all_dates)} | "
                      f"Portfolio: ${pv:,.2f} ({return_pct:+.1f}%) | "
                      f"Trades: {self.portfolio.total_trades}")
        
        # Final summary
        final_prices = {}
        end_dt = pd.to_datetime(end_date)
        for symbol, df in self.scanner.stocks_data.items():
            final_row = df[df['Date'] <= end_dt].iloc[-1]
            final_prices[symbol] = final_row['Close']
        
        final_value = self.portfolio.get_portfolio_value(final_prices)
        
        print("\n" + "="*80)
        print("📊 BACKTEST RESULTS")
        print("="*80)
        print(f"💰 Initial Capital: ${self.portfolio.initial_cash:,.2f}")
        print(f"💰 Final Value: ${final_value:,.2f}")
        
        total_return = (final_value - self.portfolio.initial_cash) / self.portfolio.initial_cash * 100
        print(f"📈 Total Return: {total_return:+.2f}%")
        
        print(f"\n📊 Trading Stats:")
        print(f"   Total Trades: {self.portfolio.total_trades}")
        print(f"   Winning Trades: {self.portfolio.winning_trades}")
        print(f"   Losing Trades: {self.portfolio.losing_trades}")
        
        if self.portfolio.total_trades > 0:
            win_rate = self.portfolio.winning_trades / self.portfolio.total_trades * 100
            print(f"   Win Rate: {win_rate:.1f}%")
        
        print("="*80 + "\n")
        
        # Convert history to DataFrame
        history_df = pd.DataFrame(self.portfolio.history)
        
        return history_df


# ============================================================================
# BENCHMARK COMPARISON
# ============================================================================

def compare_with_buy_and_hold(scanner: MomentumScanner, 
                               history_df: pd.DataFrame,
                               start_date: str,
                               end_date: str,
                               initial_cash: float = 10000) -> None:
    """Compare strategy performance with buy-and-hold for each stock"""
    
    print("\n" + "="*80)
    print("📊 BUY & HOLD COMPARISON (Top 10 Performers)")
    print("="*80 + "\n")
    
    buy_hold_returns = {}
    
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    for symbol, df in scanner.stocks_data.items():
        df_period = df[(df['Date'] >= start_dt) & (df['Date'] <= end_dt)]
        
        if len(df_period) < 2:
            continue
        
        start_price = df_period.iloc[0]['Close']
        end_price = df_period.iloc[-1]['Close']
        
        shares = initial_cash / start_price
        final_value = shares * end_price
        total_return = (final_value - initial_cash) / initial_cash * 100
        
        buy_hold_returns[symbol] = total_return
    
    # Sort by return
    sorted_returns = sorted(buy_hold_returns.items(), key=lambda x: x[1], reverse=True)
    
    # Print top 10
    for i, (symbol, return_pct) in enumerate(sorted_returns[:10], 1):
        print(f"{i:2d}. {symbol:6s}: {return_pct:+8.2f}%")
    
    # Calculate strategy return
    final_value = history_df.iloc[-1]['portfolio_value']
    strategy_return = (final_value - initial_cash) / initial_cash * 100
    
    print(f"\n🎯 YOUR STRATEGY: {strategy_return:+.2f}%")
    
    best_stock = sorted_returns[0][0]
    best_return = sorted_returns[0][1]
    
    if strategy_return > best_return:
        print(f"🏆 BEAT THE BEST STOCK ({best_stock}: {best_return:+.2f}%) by {strategy_return - best_return:.2f}%!")
    else:
        print(f"📊 Best stock was {best_stock} ({best_return:+.2f}%), strategy difference: {strategy_return - best_return:+.2f}%")
    
    print("="*80 + "\n")


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_results(history_df: pd.DataFrame, 
                 scanner: MomentumScanner,
                 start_date: str,
                 end_date: str):
    """Plot backtest results"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
        
        # Convert dates
        history_df['date'] = pd.to_datetime(history_df['date'])
        
        # Plot 1: Portfolio Value
        ax1.plot(history_df['date'], history_df['portfolio_value'], 
                linewidth=2, label='Momentum Strategy', color='#00ff00')
        ax1.axhline(y=10000, color='gray', linestyle='--', alpha=0.5, label='Initial Capital')
        ax1.set_title('📈 Momentum Scanner - Portfolio Value Over Time', 
                     fontsize=16, fontweight='bold', pad=20)
        ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax1.legend(loc='upper left', fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        
        # Format y-axis
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # Plot 2: Active Positions Timeline
        positions = history_df[history_df['position'].notna()].copy()
        
        if len(positions) > 0:
            # Get unique positions
            unique_positions = positions['position'].unique()
            position_colors = plt.cm.tab20(np.linspace(0, 1, len(unique_positions)))
            color_map = dict(zip(unique_positions, position_colors))
            
            # Plot positions as horizontal bars
            for symbol in unique_positions:
                symbol_data = positions[positions['position'] == symbol]
                
                for i in range(len(symbol_data)):
                    start_idx = symbol_data.index[i]
                    
                    # Find end of this position
                    if i < len(symbol_data) - 1:
                        end_idx = symbol_data.index[i + 1] - 1
                    else:
                        end_idx = len(history_df) - 1
                    
                    start_date_pos = history_df.loc[start_idx, 'date']
                    end_date_pos = history_df.loc[end_idx, 'date']
                    
                    ax2.barh(symbol, (end_date_pos - start_date_pos).days, 
                            left=start_date_pos, height=0.6,
                            color=color_map[symbol], alpha=0.7, edgecolor='black')
        
        ax2.set_title('📊 Active Positions Timeline', fontsize=14, fontweight='bold', pad=15)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Stock Symbol', fontsize=12)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        # Save
        output_path = 'momentum_scanner_results.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Chart saved: {output_path}\n")
        
        plt.show()
        
    except ImportError:
        print("⚠️  matplotlib not installed. Skipping visualization.")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Initialize
    scanner = MomentumScanner(data_dir="data/stocks")
    scanner.load_all_stocks()
    
    portfolio = MomentumPortfolio(
        initial_cash=10000,
        min_signal_score=50.0,   # Higher threshold = only best signals
        stop_loss_pct=0.15,      # 15% stop loss (wider)
        trailing_stop_pct=0.10   # 10% trailing stop
    )
    
    backtest = MomentumBacktest(scanner, portfolio)
    
    # Run backtest (last 2 years)
    history = backtest.run(
        start_date="2022-01-01",
        end_date="2024-12-31",
        top_n=5  # Consider top 5 signals each day
    )
    
    # Compare with buy & hold
    compare_with_buy_and_hold(
        scanner=scanner,
        history_df=history,
        start_date="2022-01-01",
        end_date="2024-12-31",
        initial_cash=10000
    )
    
    # Plot results
    plot_results(history, scanner, "2022-01-01", "2024-12-31")
    
    print("✅ Backtest complete!\n")
