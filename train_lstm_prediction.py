"""LSTM Model - Temporal Sequence için!"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.config_prediction import *
from src.data_fetcher_multistock import MultiStockDataFetcher
import matplotlib.pyplot as plt
from datetime import datetime

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔥 Using device: {DEVICE}")

# Hyperparameters
BATCH_SIZE = 512  # Smaller for LSTM (more memory)
LEARNING_RATE = 0.001
EPOCHS = 500  # LSTM learns faster
LOOKBACK_WINDOW = 30
HIDDEN_SIZE = 128
NUM_LAYERS = 2


class SequenceDataset(Dataset):
    """Stock sequence dataset - TÜMU 30 GÜN!"""
    
    def __init__(self, stock_data_dict, lookback=30):
        print(f"📊 Creating SEQUENCE dataset (lookback={lookback})...")
        
        self.sequences = []
        self.targets = []
        self.lookback = lookback
        
        for symbol, df in stock_data_dict.items():
            df = df.copy()
            
            # Calculate features
            df['return_1d'] = df['Close'].pct_change()
            df['volume_change'] = df['Volume'].pct_change()
            df['high_low_spread'] = (df['High'] - df['Low']) / df['Close']
            
            # RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / (loss + 1e-10)
            df['rsi'] = 100 - (100 / (1 + rs))
            
            df = df.fillna(0)
            
            # Create sequences: use last N days as SEQUENCE!
            for i in range(lookback, len(df) - 1):
                # CRITICAL: Full 30-day sequence!
                sequence = []
                for j in range(i - lookback, i):
                    day_features = [
                        df.iloc[j]['return_1d'],
                        df.iloc[j]['volume_change'],
                        df.iloc[j]['high_low_spread'],
                        df.iloc[j]['rsi'] / 100.0,  # Normalize RSI to [0, 1]
                    ]
                    sequence.append(day_features)
                
                # Target: next day return
                next_return = df.iloc[i+1]['return_1d']
                
                self.sequences.append(sequence)
                self.targets.append([next_return])
        
        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)
        
        # Remove NaN/Inf
        valid_mask = np.isfinite(self.sequences).all(axis=(1,2)) & np.isfinite(self.targets).all(axis=1)
        self.sequences = self.sequences[valid_mask]
        self.targets = self.targets[valid_mask]
        
        # Normalize targets
        self.target_scaler = StandardScaler()
        self.targets = self.target_scaler.fit_transform(self.targets)
        
        print(f"✅ Dataset ready: {len(self.sequences):,} samples")
        print(f"   Sequence shape: {self.sequences.shape}")  # (N, 30, 4)
        print(f"   Target range (scaled): [{self.targets.min():.4f}, {self.targets.max():.4f}]")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return (torch.FloatTensor(self.sequences[idx]), 
                torch.FloatTensor(self.targets[idx]))
    
    def get_target_scaler(self):
        return self.target_scaler


class LSTMPredictor(nn.Module):
    """LSTM for sequence prediction - TREND YAKALAMA!"""
    
    def __init__(self, input_dim=4, hidden_size=128, num_layers=2):
        super().__init__()
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, x):
        # x: (batch, sequence_length, input_dim)
        lstm_out, _ = self.lstm(x)
        
        # Take last output
        last_output = lstm_out[:, -1, :]
        
        # Predict
        prediction = self.fc(last_output)
        return prediction


def directional_accuracy(predictions, targets):
    """Calculate % of correct direction predictions"""
    pred_sign = (predictions > 0).float()
    true_sign = (targets > 0).float()
    correct = (pred_sign == true_sign).float().mean()
    return correct.item() * 100


def directional_mse_loss(predictions, targets):
    """MSE with directional penalty"""
    mse = (predictions - targets) ** 2
    wrong_direction = (predictions * targets) < 0
    penalty = torch.where(wrong_direction, mse * 3.0, mse)
    return penalty.mean()


def train_model():
    """Train LSTM model"""
    
    print("\n" + "="*80)
    print("🧠 LSTM TRAINING - SEQUENCE-BASED PREDICTION")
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
    train_dataset = SequenceDataset(train_data, lookback=LOOKBACK_WINDOW)
    test_dataset = SequenceDataset(test_data, lookback=LOOKBACK_WINDOW)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Create model
    model = LSTMPredictor(input_dim=4, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🤖 LSTM Model created:")
    print(f"   Input: 4 features × 30 days")
    print(f"   Hidden: {HIDDEN_SIZE}")
    print(f"   Layers: {NUM_LAYERS}")
    print(f"   Parameters: {total_params:,}")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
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
    start_time = datetime.now()
    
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
            loss = directional_mse_loss(predictions, batch_y)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
                loss = directional_mse_loss(predictions, batch_y)
                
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
                'target_scaler': train_dataset.get_target_scaler(),
                'best_mae': best_test_mae,
            }, 'models/lstm_prediction_best.pth')
        
        # Print progress
        if (epoch + 1) % 25 == 0 or epoch == 0 or epoch == 9:
            print(f"Epoch {epoch+1:4d}/{EPOCHS} | "
                  f"Train: Loss={avg_train_loss:.6f} MAE={avg_train_mae:.4f} Dir={avg_train_dir:.1f}% | "
                  f"Test: Loss={avg_test_loss:.6f} MAE={avg_test_mae:.4f} Dir={avg_test_dir:.1f}%")
    
    elapsed_time = (datetime.now() - start_time).total_seconds()
    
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
        'target_scaler': train_dataset.get_target_scaler(),
        'history': history,
    }, 'models/lstm_prediction_final.pth')
    
    print(f"\n💾 Models saved:")
    print(f"   Best: models/lstm_prediction_best.pth")
    print(f"   Final: models/lstm_prediction_final.pth")
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs, history['test_loss'], 'r-', label='Test', linewidth=2)
    axes[0].set_title('Loss (Directional MSE)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(epochs, history['train_mae'], 'b-', label='Train', linewidth=2)
    axes[1].plot(epochs, history['test_mae'], 'r-', label='Test', linewidth=2)
    axes[1].axhline(y=0.02, color='g', linestyle='--', label='Target (0.02)', alpha=0.5)
    axes[1].set_title('Mean Absolute Error', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Directional Accuracy
    axes[2].plot(epochs, history['train_dir_acc'], 'b-', label='Train', linewidth=2)
    axes[2].plot(epochs, history['test_dir_acc'], 'r-', label='Test', linewidth=2)
    axes[2].axhline(y=50, color='gray', linestyle='--', label='Random (50%)', alpha=0.5)
    axes[2].axhline(y=60, color='g', linestyle='--', label='Target (60%)', alpha=0.5)
    axes[2].set_title('Directional Accuracy', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Accuracy (%)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim([40, 70])
    
    plt.tight_layout()
    os.makedirs('logs', exist_ok=True)
    plt.savefig('logs/lstm_training_history.png', dpi=150, bbox_inches='tight')
    print(f"📊 Plot saved: logs/lstm_training_history.png")
    
    print(f"\n⏱️  Total time: {elapsed_time/60:.1f} minutes")
    print(f"🚀 Speed: {EPOCHS/(elapsed_time/60):.1f} epochs/minute")
    
    print("\n" + "="*80)
    print("✅ DONE! Next: python test_simple_prediction.py")
    print("="*80 + "\n")


if __name__ == "__main__":
    train_model()
