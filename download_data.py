"""Bulk data downloader for multiple stocks"""

import yfinance as yf
import pandas as pd
import os
from datetime import datetime
from tqdm import tqdm
import time


# Popüler 100 hisse senedi (S&P 500'den en likit olanlar + teknoloji devleri)
TOP_100_TICKERS = [
    # Tech Giants
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA', 'AMD', 'INTC', 'NFLX',
    # Finance
    'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'BLK', 'SCHW', 'AXP', 'V',
    # Healthcare
    'JNJ', 'UNH', 'PFE', 'ABBV', 'TMO', 'LLY', 'MRK', 'ABT', 'DHR', 'BMY',
    # Consumer
    'WMT', 'HD', 'MCD', 'NKE', 'SBUX', 'TGT', 'LOW', 'TJX', 'COST', 'DG',
    # Industrial
    'BA', 'CAT', 'GE', 'HON', 'UPS', 'LMT', 'MMM', 'DE', 'RTX', 'UNP',
    # Energy
    'XOM', 'CVX', 'COP', 'SLB', 'EOG', 'PXD', 'MPC', 'PSX', 'VLO', 'OXY',
    # Telecom
    'T', 'VZ', 'TMUS', 'CMCSA', 'DIS', 'CHTR',
    # Retail
    'AMZN', 'EBAY', 'ETSY', 'W', 'SHOP',
    # Semiconductors
    'NVDA', 'AMD', 'INTC', 'QCOM', 'TXN', 'AVGO', 'MU', 'LRCX', 'AMAT', 'KLAC',
    # Software
    'MSFT', 'ORCL', 'ADBE', 'CRM', 'NOW', 'SNOW', 'WDAY', 'ZM', 'DDOG', 'PLTR',
    # Automotive
    'TSLA', 'F', 'GM', 'RIVN', 'LCID',
    # E-commerce & Cloud
    'AMZN', 'SHOP', 'BABA', 'JD',
    # Biotech
    'GILD', 'BIIB', 'REGN', 'VRTX', 'MRNA'
]

# Tekrarları temizle
TOP_100_TICKERS = list(set(TOP_100_TICKERS))[:100]


def download_bulk_data(
    tickers: list = None,
    start_date: str = "2015-01-01",
    end_date: str = "2024-12-31",
    output_dir: str = "data/stocks",
    delay: float = 0.5
):
    """
    Download historical data for multiple stocks
    
    Args:
        tickers: List of ticker symbols (uses TOP_100_TICKERS if None)
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        output_dir: Directory to save the data
        delay: Delay between requests to avoid rate limiting
    """
    if tickers is None:
        tickers = TOP_100_TICKERS
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("📥 BULK DATA DOWNLOADER")
    print("="*60)
    print(f"📊 Tickers: {len(tickers)}")
    print(f"📅 Period: {start_date} to {end_date}")
    print(f"💾 Output: {output_dir}")
    print("="*60 + "\n")
    
    successful = []
    failed = []
    
    for ticker in tqdm(tickers, desc="Downloading stocks"):
        try:
            # Download data
            stock = yf.Ticker(ticker)
            df = stock.history(start=start_date, end=end_date)
            
            if df.empty:
                failed.append(ticker)
                continue
            
            # Clean column names
            df.columns = df.columns.str.lower()
            
            # Save to CSV
            filepath = os.path.join(output_dir, f"{ticker}.csv")
            df.to_csv(filepath)
            
            successful.append(ticker)
            
            # Rate limiting
            time.sleep(delay)
            
        except Exception as e:
            print(f"\n❌ Failed to download {ticker}: {str(e)}")
            failed.append(ticker)
    
    # Summary
    print("\n" + "="*60)
    print("📊 DOWNLOAD SUMMARY")
    print("="*60)
    print(f"✅ Successful: {len(successful)}/{len(tickers)}")
    print(f"❌ Failed: {len(failed)}/{len(tickers)}")
    
    if failed:
        print(f"\n❌ Failed tickers: {', '.join(failed)}")
    
    # Save metadata
    metadata = {
        'download_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'start_date': start_date,
        'end_date': end_date,
        'total_tickers': len(tickers),
        'successful': successful,
        'failed': failed
    }
    
    import json
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n💾 Data saved to: {output_dir}")
    print(f"📝 Metadata saved to: {os.path.join(output_dir, 'metadata.json')}")
    print("="*60 + "\n")
    
    return successful, failed


def load_stock_data(ticker: str, data_dir: str = "data/stocks") -> pd.DataFrame:
    """
    Load pre-downloaded stock data
    
    Args:
        ticker: Stock ticker symbol
        data_dir: Directory where data is stored
        
    Returns:
        DataFrame with stock data
    """
    filepath = os.path.join(data_dir, f"{ticker}.csv")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data for {ticker} not found at {filepath}")
    
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    return df


def list_available_stocks(data_dir: str = "data/stocks") -> list:
    """
    List all available stock data files
    
    Args:
        data_dir: Directory where data is stored
        
    Returns:
        List of available ticker symbols
    """
    if not os.path.exists(data_dir):
        return []
    
    files = os.listdir(data_dir)
    tickers = [f.replace('.csv', '') for f in files if f.endswith('.csv')]
    return sorted(tickers)


if __name__ == "__main__":
    # Download top 100 stocks (5 yıllık veri)
    print("🚀 Starting bulk download...")
    successful, failed = download_bulk_data(
        tickers=TOP_100_TICKERS,
        start_date="2019-01-01",  # 5 yıllık veri
        end_date="2024-12-31",
        delay=0.3  # Daha hızlı indir
    )
    
    print("\n✅ Bulk download completed!")
    print(f"📊 Available stocks: {len(successful)}")
    
    # Test: Bir hisse yükle
    if successful:
        test_ticker = successful[0]
        df = load_stock_data(test_ticker)
        print(f"\n🔍 Test load - {test_ticker}:")
        print(f"   Shape: {df.shape}")
        print(f"   Date range: {df.index[0]} to {df.index[-1]}")
