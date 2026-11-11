"""1D-CNN for remaining-useful-life (RUL) regression.

Input : (batch, window, n_features), the windows built by loader.prep.
Output: (batch,) RUL divided by TARGET_SCALE, so the network works in [0, 1].
        Multiply by TARGET_SCALE (models.train.predict does this) to get cycles.

Design notes (defaults; change in CNNConfig):
- No batch normalisation: its running statistics are commonly reported to average
  badly across clients with different data (non-IID), so the first version avoids them.
- Convolutions slide along the time axis; the head sees the flattened feature map, so it
  can use WHERE in the window a pattern occurs (a trend near the end matters most).
- Small on purpose: about 136 thousand parameters for (30, 14), cheap to send each
  federated round.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

TARGET_SCALE = 125.0  # equals PrepConfig.rul_cap; targets are divided by this


@dataclass(frozen=True)
class CNNConfig:
    n_features: int = 14
    window: int = 30
    channels: tuple = (32, 64)
    kernel: int = 5
    hidden: int = 64
    dropout: float = 0.0


class CNN1D(nn.Module):
    def __init__(self, cfg: CNNConfig = CNNConfig()):
        super().__init__()
        self.cfg = cfg
        layers, c_in = [], cfg.n_features
        for c_out in cfg.channels:
            layers += [nn.Conv1d(c_in, c_out, kernel_size=cfg.kernel, padding=cfg.kernel // 2), nn.ReLU()]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in * cfg.window, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))  # (batch, channels, window)
        return self.head(h).squeeze(1)  # (batch,)


def build_model(cfg: CNNConfig = CNNConfig(), seed: int = 0) -> CNN1D:
    """Create a CNN1D whose initial weights depend only on `seed` (not on earlier RNG use).

    Use this instead of CNN1D(cfg) in experiments, so that repeat runs and the three settings
    (local-only, centralized, federated) can start from identical weights. It reseeds torch's
    global generator as a side effect.
    """
    torch.manual_seed(seed)
    return CNN1D(cfg)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
