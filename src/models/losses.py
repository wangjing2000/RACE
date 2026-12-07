from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_REDUCTIONS = ("valid", "batch")

class RACELoss(nn.Module):
    def __init__(
        self,
        delta: float = 0.6,
        beta: float = 0.3,
        lambda_real: float = 0.5,
        pos_weight: Optional[torch.Tensor] = None,
        reduction: str = "valid",
    ):
        super().__init__()
        if reduction not in VALID_REDUCTIONS:
            raise ValueError(f"reduction must be one of {VALID_REDUCTIONS}, got {reduction}")
        self.delta = float(delta)
        self.beta = float(beta)
        self.lambda_real = float(lambda_real)
        self.reduction = reduction
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(
        self,
        logit: torch.Tensor,
        label: torch.Tensor,
        c_ij: torch.Tensor,
        pair_mask: torch.Tensor,
        s_c: torch.Tensor,
        has_local: torch.Tensor,
        use_align: bool = True,
        use_conflict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        y = label.float()
        B = label.shape[0]
        device = logit.device

        pw = getattr(self, "pos_weight", None)
        if pw is not None:
            pw = pw.to(device)
        L_cls = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)

        real_mask = (label == 0) & has_local.bool()
        n_real = real_mask.sum()

        zero = logit.new_zeros(())

        if (not use_align) or (not use_conflict) or n_real == 0:
            L_bag, L_local, L_align = zero, zero, zero
        else:
            bag_terms = F.softplus(s_c[real_mask] - self.delta)

            c_real = c_ij[real_mask]
            m_real = pair_mask[real_mask].to(c_real.dtype)
            n_pair = m_real.flatten(1).sum(dim=1).clamp(min=1)
            pair_loss = F.softplus(c_real - self.delta) * m_real
            per_sample = pair_loss.flatten(1).sum(dim=1) / n_pair

            if self.reduction == "valid":
                L_bag = bag_terms.mean()
                L_local = per_sample.mean()
            else:
                denom = torch.as_tensor(float(B), device=device, dtype=bag_terms.dtype)
                L_bag = bag_terms.sum() / denom
                L_local = per_sample.sum() / denom

            L_align = L_bag + self.lambda_real * L_local

        loss = L_cls + self.beta * L_align

        return {
            "loss": loss,
            "L_cls": L_cls.detach(),
            "L_bag": L_bag.detach(),
            "L_local": L_local.detach(),
            "L_align": L_align.detach(),
        }
