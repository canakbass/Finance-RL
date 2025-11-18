"""Data fetching and preprocessing module"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
from typing import Tuple


class DataFetcher:
    """Fetch and preprocess stock market data"""
    
    def __init__(self, ticker: str, start_date: str, end_date: str):
        """
        Initialize DataFetcher
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'GOOGL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        """
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        
    def fetch_data(self) -> pd.DataFrame:
        """
        Download stock data from Yahoo Finance
        
        Returns:
            DataFrame with OHLCV data
        """
        print(f"📥 Downloading {self.ticker} data from {self.start_date} to {self.end_date}...")
        
        stock = yf.Ticker(self.ticker)
        df = stock.history(start=self.start_date, end=self.end_date)
        
        if df.empty:
            raise ValueError(f"No data found for {self.ticker}")
        
        # Clean column names
        df.columns = df.columns.str.lower()
        
        print(f"✅ Downloaded {len(df)} days of data")
        return df
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to the dataframe
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with added technical indicators
        """
        print("🔧 Calculating technical indicators...")
        
        # Clean NaN values
        df = df.dropna()
        
        # Basic indicators without external libraries
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI_14'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['MACD_12_26_9'] = exp1 - exp2
        df['MACDs_12_26_9'] = df['MACD_12_26_9'].ewm(span=9, adjust=False).mean()
        df['MACDh_12_26_9'] = df['MACD_12_26_9'] - df['MACDs_12_26_9']
        
        # Bollinger Bands
        df['BBM_20_2.0'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['BBU_20_2.0'] = df['BBM_20_2.0'] + (bb_std * 2)
        df['BBL_20_2.0'] = df['BBM_20_2.0'] - (bb_std * 2)
        
        # ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATRr_14'] = true_range.rolling(14).mean()
        
        # OBV
        df['OBV'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        
        # ADX (simplified)
        df['ADX_14'] = df['close'].rolling(window=14).std()
        
        # Add custom features
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Price change features
        df['price_change'] = df['close'] - df['open']
        df['price_range'] = df['high'] - df['low']
        
        # Moving averages
        for window in [5, 10, 20, 50]:
            df[f'sma_{window}'] = df['close'].rolling(window=window).mean()
            df[f'ema_{window}'] = df['close'].ewm(span=window, adjust=False).mean()
        
        # Volatility
        df['volatility_30'] = df['returns'].rolling(window=30).std()
        
        # Drop NaN values created by indicators
        df = df.dropna()
        
        print(f"✅ Added {len(df.columns)} features")
        return df
    
    def prepare_data(self, save_path: str = None) -> pd.DataFrame:
        """
        Fetch data and add technical indicators
        
        Args:
            save_path: Optional path to save the processed data
            
        Returns:
            Processed DataFrame
        """
        # Fetch raw data
        df = self.fetch_data()
        
        # Add technical indicators
        df = self.add_technical_indicators(df)
        
        # Save if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path)
            print(f"💾 Data saved to {save_path}")
        
        self.data = df
        return df
    
    def load_preprocessed_data(self, ticker: str, data_dir: str = "data/stocks") -> pd.DataFrame:
        """
        Load pre-downloaded raw stock data and add technical indicators
        
        Args:
            ticker: Stock ticker symbol
            data_dir: Directory where raw data is stored
            
        Returns:
            DataFrame with technical indicators added
        """
        filepath = os.path.join(data_dir, f"{ticker}.csv")
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Data for {ticker} not found. Run download_data.py first!")
        
        print(f"📂 Loading pre-downloaded data for {ticker}...")
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        
        # Clean column names
        df.columns = df.columns.str.lower()
        
        print(f"✅ Loaded {len(df)} days of data")
        
        # Add technical indicators
        df = self.add_technical_indicators(df)
        
        self.data = df
        return df
    
    def load_data(self, path: str) -> pd.DataFrame:
        """
        Load preprocessed data from CSV
        
        Args:
            path: Path to CSV file
            
        Returns:
            DataFrame with stock data
        """
        print(f"📂 Loading data from {path}...")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        self.data = df
        print(f"✅ Loaded {len(df)} rows")
        return df
    
    def get_train_test_split(self, train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets
        
        Args:
            train_ratio: Ratio of data to use for training
            
        Returns:
            Tuple of (train_df, test_df)
        """
        if self.data is None:
            raise ValueError("No data loaded. Call prepare_data() first.")
        
        split_idx = int(len(self.data) * train_ratio)
        train_df = self.data.iloc[:split_idx]
        test_df = self.data.iloc[split_idx:]
        
        print(f"📊 Train: {len(train_df)} days, Test: {len(test_df)} days")
        return train_df, test_df


if __name__ == "__main__":
    # Test the data fetcher
    fetcher = DataFetcher("AAPL", "2015-01-01", "2024-12-31")
    df = fetcher.prepare_data("data/stock_data.csv")
    print(f"\n📈 Data shape: {df.shape}")
    print(f"\n🔍 First few rows:\n{df.head()}")
    print(f"\n📊 Columns:\n{df.columns.tolist()}")
