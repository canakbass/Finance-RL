"""FAST Supervised Learning for Stock Prediction - 10 Minutes!"""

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
from src.config_prediction import *
from src.data_fetcher_multistock import MultiStockDataFetcher
import matplotlib.pyplot as plt
from datetime import datetime
import json

# GPU kullan
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔥 Using device: {DEVICE}")

# Hyperparameters
BATCH_SIZE = 1024  # Larger batches for stability
LEARNING_RATE = 0.001
EPOCHS = 1000  # CRITICAL: Train MUCH longer! (10-15 mins)
HIDDEN_SIZE = 512  # Bigger model = more capacity!


class StockDataset(Dataset):
    """Stock price prediction dataset"""
    
    def __init__(self, stock_data_dict, lookback=30):
        print(f"📊 Creating dataset (lookback={lookback})...")
        
        self.samples = []
        self.targets = []
        self.lookback = lookback
        
        for symbol, df in stock_data_dict.items():
            df = df.copy()
            
            # Calculate features
            df['return_1d'] = df['Close'].pct_change()
            df['return_7d'] = df['Close'].pct_change(periods=7)
            df['return_30d'] = df['Close'].pct_change(periods=30)
            df['volatility'] = df['return_1d'].rolling(window=20).std()
            
            # RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / (loss + 1e-10)
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # Volume change
            df['volume_change'] = df['Volume'].pct_change()
            
            df = df.fillna(0)
            
            # Create samples: use last N days to predict next day
            for i in range(lookback, len(df) - 1):
                # Features: aggregated statistics from lookback window
                window = df.iloc[i-lookback:i]
                
                features = [
                    window['return_1d'].mean(),
                    window['return_1d'].std(),
                    window['return_7d'].iloc[-1],
                    window['return_30d'].iloc[-1],
                    window['volatility'].mean(),
                    window['rsi'].iloc[-1],
                    window['volume_change'].mean(),
                    # Removed: window['Close'].iloc[-1] / window['Close'].iloc[0] - 1 (redundant with return_30d)
                ]
                
                # Target: next day return
                next_return = df.iloc[i+1]['return_1d']
                
                self.samples.append(features)
                self.targets.append([next_return])
        
        self.samples = np.array(self.samples, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)
        
        # Remove NaN/Inf
        valid_mask = np.isfinite(self.samples).all(axis=1) & np.isfinite(self.targets).all(axis=1)
        self.samples = self.samples[valid_mask]
        self.targets = self.targets[valid_mask]
        
        # Normalize features AND targets!
        self.scaler = StandardScaler()
        self.samples = self.scaler.fit_transform(self.samples)
        
        # CRITICAL FIX: Scale targets too!
        self.target_scaler = StandardScaler()
        self.targets = self.target_scaler.fit_transform(self.targets)
        
        print(f"✅ Dataset ready: {len(self.samples):,} samples")
        print(f"   Features: {self.samples.shape[1]}")
        print(f"   Target range (scaled): [{self.targets.min():.4f}, {self.targets.max():.4f}]")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return (torch.FloatTensor(self.samples[idx]), 
                torch.FloatTensor(self.targets[idx]))
    
    def get_scaler(self):
        return self.scaler
    
    def get_target_scaler(self):
        return self.target_scaler


class PredictionNetwork(nn.Module):
    """DEEPER neural network for return prediction - MORE CAPACITY!"""
    
    def __init__(self, input_dim, hidden_size=512):
        super().__init__()
        
        self.network = nn.Sequential(
            # Layer 1: 7 -> 512
            nn.Linear(input_dim, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Layer 2: 512 -> 256
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Layer 3: 256 -> 128
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.BatchNorm1d(hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            # Layer 4: 128 -> 64
            nn.Linear(hidden_size // 4, hidden_size // 8),
            nn.BatchNorm1d(hidden_size // 8),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            # Layer 5: 64 -> 32
            nn.Linear(hidden_size // 8, hidden_size // 16),
            nn.BatchNorm1d(hidden_size // 16),
            nn.ReLU(),
            
            # Layer 6: 32 -> 1 (output)
            nn.Linear(hidden_size // 16, 1),
            # NO TANH! Let model predict real scale
        )
    
    def forward(self, x):
        return self.network(x)


def directional_accuracy(predictions, targets):
    """Calculate % of correct direction predictions"""
    pred_sign = (predictions > 0).float()
    true_sign = (targets > 0).float()
    correct = (pred_sign == true_sign).float().mean()
    return correct.item() * 100


def directional_mse_loss(predictions, targets):
    """
    Custom loss: MSE with directional penalty
    - Wrong direction: 3x penalty
    - Correct direction: Normal MSE
    
    Example:
        True: +0.4, Pred: -0.4 → MSE=0.64 → Penalty=1.92 ❌
        True: +0.4, Pred: +0.2 → MSE=0.04 → Penalty=0.04 ✅
    """
    mse = (predictions - targets) ** 2
    
    # Check if signs match (same direction)
    wrong_direction = (predictions * targets) < 0
    
    # Apply 3x penalty for wrong direction!
    penalty = torch.where(wrong_direction, mse * 3.0, mse)
    
    return penalty.mean()


def train_model():
    """Train prediction model - FAST!"""
    
    print("\n" + "="*80)
    print("🚀 SUPERVISED LEARNING - STOCK PREDICTION")
    print("="*80 + "\n")
    
    # Load data
    print("📂 Loading data...")
    fetcher = MultiStockDataFetcher(STOCKS, data_dir=DATA_DIR)
    stock_data = fetcher.load_all_stocks()
    train_data, test_data = fetcher.get_train_test_split(
        train_ratio=TRAIN_RATIO,
        test_days=TEST_DAYS,
    )
    
    # Create datasets
    print("\n📊 Creating datasets...")
    train_dataset = StockDataset(train_data, lookback=LOOKBACK_WINDOW)
    test_dataset = StockDataset(test_data, lookback=LOOKBACK_WINDOW)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Create model
    input_dim = train_dataset.samples.shape[1]
    model = PredictionNetwork(input_dim, HIDDEN_SIZE).to(DEVICE)
    
    print(f"\n🤖 Model created:")
    print(f"   Input: {input_dim} features")
    print(f"   Hidden: {HIDDEN_SIZE}")
    print(f"   Output: 1 (predicted return)")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    # criterion = nn.MSELoss()  # OLD: Only magnitude, ignores direction!
    # NEW: Directional MSE - penalizes wrong direction 3x!
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training history
    history = {
        'train_loss': [],
        'train_mae': [],
        'train_dir_acc': [],
        'test_loss': [],
        'test_mae': [],
        'test_dir_acc': [],
    }
    
    best_test_mae = float('inf')
    best_epoch = 0
    
    print(f"\n🎓 Training for {EPOCHS} epochs...")
    print("="*80)
    
    for epoch in range(EPOCHS):
        # TRAINING
        model.train()
        train_losses = []
        train_maes = []
        train_dir_accs = []
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            
            # Forward
            predictions = model(batch_X)
            loss = directional_mse_loss(predictions, batch_y)  # Custom directional loss!
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Metrics
            train_losses.append(loss.item())
            mae = torch.abs(predictions - batch_y).mean().item()
            train_maes.append(mae)
            train_dir_accs.append(directional_accuracy(predictions, batch_y))
        
        # VALIDATION
        model.eval()
        test_losses = []
        test_maes = []
        test_dir_accs = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                
                predictions = model(batch_X)
                loss = directional_mse_loss(predictions, batch_y)  # Custom directional loss!
                
                test_losses.append(loss.item())
                mae = torch.abs(predictions - batch_y).mean().item()
                test_maes.append(mae)
                test_dir_accs.append(directional_accuracy(predictions, batch_y))
        
        # Calculate averages
        avg_train_loss = np.mean(train_losses)
        avg_train_mae = np.mean(train_maes)
        avg_train_dir = np.mean(train_dir_accs)
        
        avg_test_loss = np.mean(test_losses)
        avg_test_mae = np.mean(test_maes)
        avg_test_dir = np.mean(test_dir_accs)
        
        # Store history
        history['train_loss'].append(avg_train_loss)
        history['train_mae'].append(avg_train_mae)
        history['train_dir_acc'].append(avg_train_dir)
        history['test_loss'].append(avg_test_loss)
        history['test_mae'].append(avg_test_mae)
        history['test_dir_acc'].append(avg_test_dir)
        
        # Learning rate scheduler
        scheduler.step(avg_test_loss)
        
        # Track best model
        if avg_test_mae < best_test_mae:
            best_test_mae = avg_test_mae
            best_epoch = epoch
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler': train_dataset.get_scaler(),
                'target_scaler': train_dataset.get_target_scaler(),  # CRITICAL: Save target scaler!
                'best_mae': best_test_mae,
            }, 'models/supervised_prediction_best.pth')
        
        # Print progress (every 50 epochs for 1000 total)
        if (epoch + 1) % 50 == 0 or epoch == 0 or epoch == 9:
            print(f"Epoch {epoch+1:4d}/{EPOCHS} | "
                  f"Train: Loss={avg_train_loss:.6f} MAE={avg_train_mae:.4f} Dir={avg_train_dir:.1f}% | "
                  f"Test: Loss={avg_test_loss:.6f} MAE={avg_test_mae:.4f} Dir={avg_test_dir:.1f}%")
    
    print("="*80)
    print(f"\n✅ Training complete!")
    print(f"   Best Test MAE: {best_test_mae:.4f} (Epoch {best_epoch+1})")
    print(f"   Final Test MAE: {history['test_mae'][-1]:.4f}")
    print(f"   Final Dir Acc: {history['test_dir_acc'][-1]:.1f}%")
    
    # Save final model
    torch.save({
        'epoch': EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler': train_dataset.get_scaler(),
        'target_scaler': train_dataset.get_target_scaler(),  # CRITICAL: Save target scaler!
        'history': history,
    }, 'models/supervised_prediction_final.pth')
    
    print(f"\n💾 Models saved:")
    print(f"   Best: models/supervised_prediction_best.pth")
    print(f"   Final: models/supervised_prediction_final.pth")
    
    # Plot training history
    plot_history(history)
    
    return model, history


def plot_history(history):
    """Plot training history"""
    
    print("\n📊 Creating training plots...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs, history['test_loss'], 'r-', label='Test', linewidth=2)
    axes[0].set_title('Loss (MSE)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(epochs, history['train_mae'], 'b-', label='Train', linewidth=2)
    axes[1].plot(epochs, history['test_mae'], 'r-', label='Test', linewidth=2)
    axes[1].set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0.02, color='green', linestyle='--', alpha=0.5, label='Target (0.02)')
    
    # Directional Accuracy
    axes[2].plot(epochs, history['train_dir_acc'], 'b-', label='Train', linewidth=2)
    axes[2].plot(epochs, history['test_dir_acc'], 'r-', label='Test', linewidth=2)
    axes[2].set_title('Directional Accuracy', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Accuracy (%)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(y=50, color='gray', linestyle=':', alpha=0.5, label='Random (50%)')
    axes[2].axhline(y=60, color='green', linestyle='--', alpha=0.5, label='Target (60%)')
    
    plt.suptitle('Supervised Learning Training History', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    save_path = 'logs/supervised_training_history.png'
    os.makedirs('logs', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Plot saved: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    import time
    start_time = time.time()
    
    model, history = train_model()
    
    elapsed_time = time.time() - start_time
    print(f"\n⏱️  Total time: {elapsed_time/60:.1f} minutes")
    print(f"🚀 Speed: {EPOCHS/(elapsed_time/60):.1f} epochs/minute")
    
    print("\n" + "="*80)
    print("✅ DONE! Next steps:")
    print("   1. Run: python test_supervised_model.py")
    print("   2. Use this for RL fine-tuning (optional)")
    print("="*80 + "\n")
