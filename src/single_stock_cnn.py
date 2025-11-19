"""Custom CNN feature extractor tailored for the single-stock observation grid."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces


class SingleStockCNNExtractor(BaseFeaturesExtractor):
    """Lightweight 2D CNN that scans across lookback and factor dimensions."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        channels, height, width = observation_space.shape
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=(min(height, 3), 5), padding=(0, 2)),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=(min(height, 3), 3), padding=(0, 1)),
            nn.ELU(),
        )

        conv_out = self._get_conv_output()
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out, features_dim),
            nn.ELU(),
        )

    def _get_conv_output(self) -> int:
        with torch.no_grad():
            sample = torch.zeros(1, *self.observation_space.shape)
            return int(self.cnn(sample).view(1, -1).shape[1])

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = self.cnn(observations)
        return self.linear(x)
