"""SINGLE STOCK LSTM - Sadece NVDA!"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import matplotlib.pyplot as plt
import yfinance as yf

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")  

# Config
STOCK = 'NVDA'  # Most volatile = easiest to predict patterns!
START_DATE = "2019-01-01"
END_DATE = "2024-12-31"
TRAIN_RATIO = 0.8
LOOKBACK_WINDOW = 30

# Training params
BATCH_SIZE = 256
LEARNING_RATE = 0.001
EPOCHS = 2000  # LONGER TRAINING! (~2-3 minutes)
HIDDEN_SIZE = 128
NUM_LAYERS = 2


class SingleStockDataset(Dataset):
    """Single stock sequence dataset - NO CONFUSION!"""
    
    def __init__(self, df, lookback=30):
        print(f"Creating dataset for {STOCK} (lookback={lookback})...")    
        
        self.sequences = []
        self.targets = []
        self.lookback = lookback
        
        df = df.copy()
        
        # Calculate features
        df['return_1d'] = df['Close'].pct_change()
        df['return_5d'] = df['Close'].pct_change(periods=5)
        df['volume_change'] = df['Volume'].pct_change()
        df['high_low_spread'] = (df['High'] - df['Low']) / df['Close']
        
        # Volatility
        df['volatility'] = df['return_1d'].rolling(window=10).std()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        
        df = df.fillna(0)
        
        # Create sequences
        for i in range(lookback, len(df) - 1):
            sequence = []
            for j in range(i - lookback, i):
                day_features = [
                    float(df.iloc[j]['return_1d']),
                    float(df.iloc[j]['return_5d']),
                    float(df.iloc[j]['volume_change']),
                    float(df.iloc[j]['high_low_spread']),
                    float(df.iloc[j]['volatility']),
                    float(df.iloc[j]['rsi'] / 100.0),
                    float(df.iloc[j]['macd']),
                ]
                sequence.append(day_features)
            
            # Target: next day return
            next_return = float(df.iloc[i+1]['return_1d'])
            
            self.sequences.append(sequence)
            self.targets.append(next_return)
        
        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32).reshape(-1, 1)
        
        print(f"   Raw sequences shape: {self.sequences.shape}")
        print(f"   Raw targets shape: {self.targets.shape}")
        
        # Remove NaN/Inf
        seq_valid = np.all(np.isfinite(self.sequences), axis=(1,2))
        target_valid = np.all(np.isfinite(self.targets), axis=1)
        valid_mask = seq_valid & target_valid
        
        print(f"   Valid samples: {valid_mask.sum()} / {len(valid_mask)}")
        
        self.sequences = self.sequences[valid_mask]
        self.targets = self.targets[valid_mask]
        
        # Normalize targets
        self.target_scaler = StandardScaler()
        self.targets = self.target_scaler.fit_transform(self.targets)
        
        print(f"Dataset ready: {len(self.sequences):,} samples")     
        print(f"   Sequence shape: {self.sequences.shape}")
        print(f"   Target range (scaled): [{self.targets.min():.4f}, {self.targets.max():.4f}]")
        print(f"   Target range (real): [{df['return_1d'].min():.4f}, {df['return_1d'].max():.4f}]")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return (torch.FloatTensor(self.sequences[idx]), 
                torch.FloatTensor(self.targets[idx]))
    
    def get_target_scaler(self):
        return self.target_scaler


class LSTMPredictor(nn.Module):
    """LSTM for single stock prediction"""
    
    def __init__(self, input_dim=7, hidden_size=128, num_layers=2):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        prediction = self.fc(last_output)
        return prediction


def directional_accuracy(predictions, targets):
    pred_sign = (predictions > 0).float()
    true_sign = (targets > 0).float()
    correct = (pred_sign == true_sign).float().mean()
    return correct.item() * 100


def directional_mse_loss(predictions, targets):
    mse = (predictions - targets) ** 2
    wrong_direction = (predictions * targets) < 0
    penalty = torch.where(wrong_direction, mse * 3.0, mse)
    return penalty.mean()


def train_model():
    print("\n" + "="*80)
    print(f"🎯 SINGLE STOCK LSTM - {STOCK} ONLY!")
    print("="*80 + "\n")
    
    # Download data
    print(f"📂 Downloading {STOCK} data...")
    df = yf.download(STOCK, start=START_DATE, end=END_DATE, progress=False)
    if isinstance(df.columns, pd.MultiIndex):  # yeni yfinance çok katmanlı sütun döndürüyor
        df.columns = df.columns.get_level_values(0)
    print(f"Downloaded {len(df)} days of data")     
    
    # Split train/test
    split_idx = int(len(df) * TRAIN_RATIO)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    print(f"\nSplit: Train={len(train_df)} days, Test={len(test_df)} days")    
    
    # Create datasets
    train_dataset = SingleStockDataset(train_df, lookback=LOOKBACK_WINDOW)
    test_dataset = SingleStockDataset(test_df, lookback=LOOKBACK_WINDOW)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Create model
    model = LSTMPredictor(input_dim=7, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🤖 LSTM Model:")
    print(f"   Input: 7 features × 30 days")
    print(f"   Hidden: {HIDDEN_SIZE}")
    print(f"   Layers: {NUM_LAYERS}")
    print(f"   Parameters: {total_params:,}")
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
    
    history = {
        'train_loss': [], 'train_mae': [], 'train_dir_acc': [],
        'test_loss': [], 'test_mae': [], 'test_dir_acc': [],
    }
    
    best_test_mae = float('inf')
    best_epoch = 0
    start_time = datetime.now()
    
    print(f"\n🎓 Training for {EPOCHS} epochs...")
    print("="*80)
    
    for epoch in range(EPOCHS):
        # TRAINING
        model.train()
        train_losses, train_maes, train_dir_accs = [], [], []
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            
            predictions = model(batch_X)
            loss = directional_mse_loss(predictions, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses.append(loss.item())
            train_maes.append(torch.abs(predictions - batch_y).mean().item())
            train_dir_accs.append(directional_accuracy(predictions, batch_y))
        
        # VALIDATION
        model.eval()
        test_losses, test_maes, test_dir_accs = [], [], []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                
                predictions = model(batch_X)
                loss = directional_mse_loss(predictions, batch_y)
                
                test_losses.append(loss.item())
                test_maes.append(torch.abs(predictions - batch_y).mean().item())
                test_dir_accs.append(directional_accuracy(predictions, batch_y))
        
        # Averages
        avg_train_loss, avg_train_mae, avg_train_dir = np.mean(train_losses), np.mean(train_maes), np.mean(train_dir_accs)
        avg_test_loss, avg_test_mae, avg_test_dir = np.mean(test_losses), np.mean(test_maes), np.mean(test_dir_accs)
        
        history['train_loss'].append(avg_train_loss)
        history['train_mae'].append(avg_train_mae)
        history['train_dir_acc'].append(avg_train_dir)
        history['test_loss'].append(avg_test_loss)
        history['test_mae'].append(avg_test_mae)
        history['test_dir_acc'].append(avg_test_dir)
        
        scheduler.step(avg_test_loss)
        
        # Save best
        if avg_test_mae < best_test_mae:
            best_test_mae = avg_test_mae
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'target_scaler': train_dataset.get_target_scaler(),
                'best_mae': best_test_mae,
                'stock': STOCK,
            }, f'models/{STOCK.lower()}_lstm_best.pth')
        
        # Print
        if (epoch + 1) % 100 == 0 or epoch == 0 or epoch == 9:
            print(f"Epoch {epoch+1:4d}/{EPOCHS} | "
                  f"Train: Loss={avg_train_loss:.6f} MAE={avg_train_mae:.4f} Dir={avg_train_dir:.1f}% | "
                  f"Test: Loss={avg_test_loss:.6f} MAE={avg_test_mae:.4f} Dir={avg_test_dir:.1f}%")
    
    elapsed_time = (datetime.now() - start_time).total_seconds()
    
    print("="*80)
    print(f"\nTraining complete!")     
    print(f"   Best Test MAE: {best_test_mae:.4f} (Epoch {best_epoch+1})")
    print(f"   Final Dir Acc: {history['test_dir_acc'][-1]:.1f}%")
    print(f"   Time: {elapsed_time/60:.1f} minutes")
    
    # Save final
    torch.save({
        'model_state_dict': model.state_dict(),
        'target_scaler': train_dataset.get_target_scaler(),
        'history': history,
        'stock': STOCK,
    }, f'models/{STOCK.lower()}_lstm_final.pth')
    
    print(f"\n💾 Models saved:")
    print(f"   Best: models/{STOCK.lower()}_lstm_best.pth")
    print(f"   Final: models/{STOCK.lower()}_lstm_final.pth")
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs, history['test_loss'], 'r-', label='Test', linewidth=2)
    axes[0].set_title(f'{STOCK} - Loss', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, history['train_mae'], 'b-', label='Train', linewidth=2)
    axes[1].plot(epochs, history['test_mae'], 'r-', label='Test', linewidth=2)
    axes[1].set_title(f'{STOCK} - MAE', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(epochs, history['train_dir_acc'], 'b-', label='Train', linewidth=2)
    axes[2].plot(epochs, history['test_dir_acc'], 'r-', label='Test', linewidth=2)
    axes[2].axhline(y=50, color='gray', linestyle='--', label='Random', alpha=0.5)
    axes[2].axhline(y=60, color='g', linestyle='--', label='Target', alpha=0.5)
    axes[2].set_title(f'{STOCK} - Directional Accuracy', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylim([40, 70])
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs('logs', exist_ok=True)
    plt.savefig(f'logs/{STOCK.lower()}_lstm_training.png', dpi=150, bbox_inches='tight')
    print(f"Plot saved: logs/{STOCK.lower()}_lstm_training.png")    
    
    print("\n" + "="*80)


if __name__ == "__main__":
    train_model()
