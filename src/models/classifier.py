from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.dim_check import check_last_dim

class RumorClassifier(nn.Module):
    def __init__(self, in_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.in_dim = in_dim
        hidden = max(in_dim // 2, 16)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, f_fuse: torch.Tensor) -> torch.Tensor:
        check_last_dim(f_fuse, self.in_dim, "f_fuse")
        return self.net(f_fuse).squeeze(-1)
