"""Multi-Stock Data Fetcher with Technical Indicators"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json


class MultiStockDataFetcher:
    """Fetch and prepare data for multiple stocks"""
    
    def __init__(self, stock_symbols: List[str], data_dir: str = "data/stocks"):
        self.stock_symbols = stock_symbols
        self.data_dir = Path(data_dir)
        self.stock_data = {}
        
    def load_all_stocks(self) -> Dict[str, pd.DataFrame]:
        """Load preprocessed data for all stocks"""
        print(f"\n📂 Loading data for {len(self.stock_symbols)} stocks...")
        
        for symbol in self.stock_symbols:
            file_path = self.data_dir / f"{symbol}.csv"
            
            if not file_path.exists():
                raise FileNotFoundError(
                    f"❌ Data file not found for {symbol}: {file_path}\n"
                    f"Please run: python download_data.py"
                )
            
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            # yfinance tarihleri yaz/kış saatine göre farklı ofset taşır; tek biçime getir
            df.index = pd.to_datetime(df.index, utc=True).tz_localize(None).normalize()
            
            # Standardize column names (capitalize first letter)
            df.columns = [col.capitalize() for col in df.columns]
            
            print(f"   ✅ {symbol}: {len(df)} days")
            
            self.stock_data[symbol] = df
        
        # Align all dataframes to same dates
        self._align_dates()
        
        print(f"\n✅ Loaded {len(self.stock_symbols)} stocks with {len(list(self.stock_data.values())[0])} aligned days")
        
        return self.stock_data
    
    def _align_dates(self):
        """Align all stock dataframes to have the same date range"""
        # Find common date range
        all_dates = [set(df.index) for df in self.stock_data.values()]
        common_dates = sorted(list(set.intersection(*all_dates)))
        
        print(f"\n🔧 Aligning dates: {len(common_dates)} common trading days")
        
        # Filter each dataframe to common dates
        for symbol in self.stock_symbols:
            self.stock_data[symbol] = self.stock_data[symbol].loc[common_dates]
    
    def get_train_test_split(
        self,
        train_ratio: float = 0.8,
        test_days: Optional[int] = None,
        test_end_date: Optional[pd.Timestamp] = None,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """Split data into train and test sets.

        If ``test_days`` is provided, the last ``test_days`` trading days (ending at
        ``test_end_date`` or the dataset end) are reserved for testing. Otherwise,
        a simple ratio split is used.
        """

        sample_df = list(self.stock_data.values())[0]
        total_days = len(sample_df)

        if test_days is not None:
            if test_days <= 0:
                raise ValueError("test_days must be positive when provided")

            if test_end_date is not None:
                test_end_ts = pd.Timestamp(test_end_date)
                if test_end_ts not in sample_df.index:
                    nearest_idx = sample_df.index.get_indexer([test_end_ts], method='nearest')[0]
                    if nearest_idx == -1:
                        raise ValueError("test_end_date is outside the available data range")
                    test_end_ts = sample_df.index[nearest_idx]
                end_idx = sample_df.index.get_loc(test_end_ts) + 1  # slice end is exclusive
            else:
                end_idx = total_days

            split_idx = max(0, end_idx - test_days)
        else:
            split_idx = int(total_days * train_ratio)
            end_idx = total_days
        
        train_data = {}
        test_data = {}
        
        for symbol in self.stock_symbols:
            df = self.stock_data[symbol]
            train_data[symbol] = df.iloc[:split_idx].copy()
            test_data[symbol] = df.iloc[split_idx:end_idx].copy()
        
        train_days = len(list(train_data.values())[0])
        test_days_actual = len(list(test_data.values())[0])

        if test_days_actual == 0:
            raise ValueError("Test split is empty. Reduce test_days or adjust train_ratio.")

        test_df = list(test_data.values())[0]
        test_start = test_df.index[0].date()
        test_end = test_df.index[-1].date()
        print(f"\n📊 Split: Train={train_days} days, Test={test_days_actual} days ({test_start} → {test_end})")
        
        return train_data, test_data
    
    def get_summary_stats(self) -> pd.DataFrame:
        """Get summary statistics for all stocks"""
        stats = []
        
        for symbol in self.stock_symbols:
            df = self.stock_data[symbol]
            
            # Calculate returns
            returns = df['Close'].pct_change().dropna()
            
            stats.append({
                'Symbol': symbol,
                'Days': len(df),
                'Start Price': df['Close'].iloc[0],
                'End Price': df['Close'].iloc[-1],
                'Total Return': (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100,
                'Avg Daily Return': returns.mean() * 100,
                'Volatility': returns.std() * 100,
                'Sharpe Ratio': (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0,
                'Max Drawdown': self._calculate_max_drawdown(df['Close']),
            })
        
        return pd.DataFrame(stats)
    
    def _calculate_max_drawdown(self, prices: pd.Series) -> float:
        """Calculate maximum drawdown"""
        cummax = prices.cummax()
        drawdown = (prices - cummax) / cummax
        return drawdown.min() * 100
    
    def print_summary(self):
        """Print summary statistics"""
        stats_df = self.get_summary_stats()
        
        print("\n" + "="*80)
        print("📊 MULTI-STOCK DATA SUMMARY")
        print("="*80)
        print(stats_df.to_string(index=False))
        print("="*80 + "\n")
        
        # Calculate portfolio stats (equal-weighted)
        total_return = stats_df['Total Return'].mean()
        avg_volatility = stats_df['Volatility'].mean()
        avg_sharpe = stats_df['Sharpe Ratio'].mean()
        
        print(f"📈 Equal-Weighted Portfolio Stats:")
        print(f"   Average Return: {total_return:.2f}%")
        print(f"   Average Volatility: {avg_volatility:.2f}%")
        print(f"   Average Sharpe: {avg_sharpe:.2f}")
        print()
    
    def validate_data(self) -> bool:
        """Validate that all stocks have required features"""
        required_features = ['Close', 'Volume']
        
        for symbol, df in self.stock_data.items():
            for feature in required_features:
                if feature not in df.columns:
                    print(f"❌ {symbol} missing feature: {feature}")
                    return False
            
            # Check for NaN values
            if df.isnull().any().any():
                print(f"⚠️  {symbol} has NaN values!")
                # Fill NaN with forward fill
                df.ffill(inplace=True)
                df.bfill(inplace=True)
        
        print("✅ All stocks validated\n")
        return True


if __name__ == "__main__":
    # Test the data fetcher
    from config_multistock import STOCKS
    
    fetcher = MultiStockDataFetcher(STOCKS)
    stock_data = fetcher.load_all_stocks()
    fetcher.validate_data()
    fetcher.print_summary()
    
    train_data, test_data = fetcher.get_train_test_split(train_ratio=0.8)
    
    print(f"✅ Train data: {len(train_data)} stocks")
    print(f"✅ Test data: {len(test_data)} stocks")
