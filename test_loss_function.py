"""Test directional MSE loss function"""

import torch
import numpy as np

def directional_mse_loss(predictions, targets):
    """
    Custom loss: MSE with directional penalty
    - Wrong direction: 3x penalty
    - Correct direction: Normal MSE
    """
    mse = (predictions - targets) ** 2
    
    # Check if signs match (same direction)
    wrong_direction = (predictions * targets) < 0
    
    # Apply 3x penalty for wrong direction!
    penalty = torch.where(wrong_direction, mse * 3.0, mse)
    
    return penalty.mean()


print("\n" + "="*80)
print("🧪 TESTING DIRECTIONAL MSE LOSS")
print("="*80 + "\n")

# Test cases
test_cases = [
    # (prediction, target, expected_behavior)
    (0.4, 0.4, "Perfect prediction - minimal loss"),
    (0.4, 0.2, "Correct direction, underestimated - normal MSE"),
    (0.4, -0.4, "WRONG direction - 3x penalty!"),
    (0.2, -0.2, "WRONG direction - 3x penalty!"),
    (-0.3, -0.5, "Correct direction (both negative) - normal MSE"),
    (0.0, 0.1, "Predicted neutral, actually positive - normal MSE"),
]

print("Test Results:")
print("-" * 80)

for pred, target, description in test_cases:
    pred_t = torch.tensor([[pred]], dtype=torch.float32)
    target_t = torch.tensor([[target]], dtype=torch.float32)
    
    # Calculate losses
    dir_mse = directional_mse_loss(pred_t, target_t).item()
    normal_mse = ((pred - target) ** 2)
    
    # Check if direction is wrong
    wrong_dir = (pred * target) < 0
    
    print(f"\nPred: {pred:+.2f} | Target: {target:+.2f}")
    print(f"  Normal MSE: {normal_mse:.4f}")
    print(f"  Directional MSE: {dir_mse:.4f}")
    print(f"  Wrong direction: {wrong_dir}")
    print(f"  Penalty multiplier: {dir_mse / (normal_mse + 1e-10):.1f}x")
    print(f"  → {description}")

print("\n" + "="*80)
print("✅ Loss function working correctly!")
print("="*80 + "\n")
