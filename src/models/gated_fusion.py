from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.utils.dim_check import check_last_dim

class GatedFusion(nn.Module):
    def __init__(
        self,
        global_in_dim: int = 513,
        d_c: int = 256,
        dropout: float = 0.2,
        use_gate: bool = True,
    ):
        super().__init__()
        self.global_in_dim = global_in_dim
        self.d_c = d_c
        self.use_gate = use_gate

        self.proj_g = nn.Sequential(
            nn.Linear(global_in_dim, d_c),
            nn.LayerNorm(d_c),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_c, d_c),
        )

        if use_gate:
            self.gate = nn.Linear(2 * d_c + 1, d_c, bias=False)

    def forward(
        self,
        f_g: torch.Tensor,
        f_c: torch.Tensor,
        s_c: torch.Tensor,
        has_local: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = f_g.shape[0]
        check_last_dim(f_g, self.global_in_dim, "f_g")
        check_last_dim(f_c, self.d_c, "f_c")

        F_g = self.proj_g(f_g)

        if not self.use_gate:
            f_fuse = torch.cat([F_g, f_c], dim=-1)
            alpha = torch.full_like(F_g, 0.5)
            return f_fuse, alpha

        gate_in = torch.cat([F_g, f_c, s_c.unsqueeze(-1)], dim=-1)
        alpha = torch.sigmoid(self.gate(gate_in))

        if has_local is not None:
            keep = has_local.view(-1, 1).to(torch.bool)
            alpha = torch.where(keep, alpha, torch.ones_like(alpha))

        f_fuse = alpha * F_g + (1.0 - alpha) * f_c
        return f_fuse, alpha
