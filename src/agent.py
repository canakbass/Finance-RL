"""RL Agent for trading"""

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import os
from typing import Optional


class TradingAgent:
    """PPO-based trading agent"""
    
    def __init__(
        self,
        env,
        learning_rate: float = 0.0003,
        n_steps: int = 2048,
        batch_size: int = 64,
        verbose: int = 1,
        device: str = 'auto'
    ):
        """
        Initialize Trading Agent
        
        Args:
            env: Trading environment
            learning_rate: Learning rate for PPO
            n_steps: Number of steps to run for each environment per update
            batch_size: Minibatch size
            verbose: Verbosity level
            device: Device to use ('auto', 'cuda', 'cpu')
        """
        self.env = DummyVecEnv([lambda: env])
        
        # Check device availability
        import torch
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if device == 'cuda':
            print("🚀 Using GPU (CUDA) for training!")
        else:
            print("💻 Using CPU for training")
        
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            verbose=verbose,
            device=device,
            tensorboard_log="./logs/tensorboard/"
        )
        
    def train(self, total_timesteps: int, callback: Optional[BaseCallback] = None):
        """
        Train the agent
        
        Args:
            total_timesteps: Total number of timesteps to train
            callback: Optional callback for training monitoring
        """
        print(f"\n🚀 Starting training for {total_timesteps} timesteps...\n")
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
        print("\n✅ Training completed!")
        
    def save(self, path: str):
        """
        Save the trained model
        
        Args:
            path: Path to save the model
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"💾 Model saved to {path}")
        
    def load(self, path: str):
        """
        Load a trained model
        
        Args:
            path: Path to the saved model
        """
        self.model = PPO.load(path, env=self.env)
        print(f"📂 Model loaded from {path}")
        
    def predict(self, observation, deterministic: bool = True):
        """
        Predict action for given observation
        
        Args:
            observation: Current state observation
            deterministic: Whether to use deterministic actions
            
        Returns:
            Predicted action
        """
        action, _states = self.model.predict(observation, deterministic=deterministic)
        return action


class TradingCallback(BaseCallback):
    """
    Custom callback for monitoring training progress
    """
    
    def __init__(self, check_freq: int = 1000, verbose: int = 1):
        super(TradingCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Get episode rewards from the environment buffer
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer])
                mean_length = np.mean([ep_info["l"] for ep_info in self.model.ep_info_buffer])
                
                if self.verbose > 0:
                    print(f"\n📊 Step: {self.n_calls}")
                    print(f"Mean Reward: {mean_reward:.4f}")
                    print(f"Mean Episode Length: {mean_length:.0f}")
                
                # Save best model
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        print(f"🎉 New best mean reward: {mean_reward:.4f}")
        
        return True


if __name__ == "__main__":
    # Test the agent with dummy environment
    from environment import TradingEnv
    import pandas as pd
    
    # Create dummy data
    dates = pd.date_range('2020-01-01', periods=200, freq='D')
    df = pd.DataFrame({
        'open': np.random.randn(200).cumsum() + 100,
        'high': np.random.randn(200).cumsum() + 102,
        'low': np.random.randn(200).cumsum() + 98,
        'close': np.random.randn(200).cumsum() + 100,
        'volume': np.random.randint(1000000, 10000000, 200),
        'returns': np.random.randn(200) * 0.02,
        'volatility_30': np.random.rand(200) * 0.1
    }, index=dates)
    
    # Create environment and agent
    env = TradingEnv(df, initial_balance=10000)
    agent = TradingAgent(env, verbose=1)
    
    print("🤖 Agent initialized successfully!")
    print(f"Policy: {agent.model.policy}")
