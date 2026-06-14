from stable_baselines3 import DQN
from environment import StockTradingEnv
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score

def test_model():
    # Data download (same as training)
    data = yf.download('NVDA', start='2020-01-01', end='2025-10-31')
    data = data[['Open', 'High', 'Low', 'Close', 'Volume']]

    # Environment
    env = StockTradingEnv(data)

    # Load trained model
    model = DQN.load('models/dqn_stock')

    # Test
    obs = env.reset()
    obs = obs[0]  # Gym API
    predicted_labels = []
    actual_labels = []
    step = 0
    while step < len(data) - 1:  # Ensure we don't go beyond data
        action, _ = model.predict(obs)
        # Record prediction only for buy (1) or sell (2)
        if action == 1:  # Buy -> predict increase
            predicted = 1
        elif action == 2:  # Sell -> predict decrease
            predicted = 0
        else:  # Hold -> skip for confusion matrix
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if done:
                break
            step += 1
            continue
        
        # Actual: next close > current close
        current_close = data.iloc[step]['Close']
        next_close = data.iloc[step + 1]['Close']
        actual = 1 if next_close > current_close else 0
        
        predicted_labels.append(predicted)
        actual_labels.append(actual)
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if done:
            break
        step += 1

    # Compute confusion matrix
    if predicted_labels:
        cm = confusion_matrix(actual_labels, predicted_labels)
        acc = accuracy_score(actual_labels, predicted_labels)
        print("Confusion Matrix:")
        print(cm)
        print(f"Accuracy: {acc:.4f}")
        print("Labels: 0=Decrease, 1=Increase")
    else:
        print("No buy/sell actions taken for evaluation.")

if __name__ == "__main__":
    test_model()