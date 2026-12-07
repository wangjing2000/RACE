from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from src.utils.dim_check import check_last_dim, check_shape

class ConflictModeling(nn.Module):
    def __init__(
        self,
        d_l: int = 256,
        d_r: int = 128,
        d_c: int = 256,
        gamma: float = 5.0,
        delta: float = 0.6,
        dropout: float = 0.2,
        eta_init_gain: float = 0.01,
    ):
        super().__init__()
        self.d_l = d_l
        self.d_r = d_r
        self.d_c = d_c
        self.gamma = float(gamma)
        self.delta = float(delta)

        self.W_q = nn.Linear(d_l, d_r, bias=False)
        self.W_k = nn.Linear(d_l, d_r, bias=False)

        hidden = max(d_l // 2, 32)
        self.eta_mlp = nn.Sequential(
            nn.Linear(d_l, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
            nn.ReLU(),
        )
        self._init_eta_head(eta_init_gain)

        self.conflict_mlp = nn.Sequential(
            nn.Linear(2 * d_l, d_c),
            nn.LayerNorm(d_c),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_c, d_c),
        )

    def _init_eta_head(self, gain: float) -> None:
        last = self.eta_mlp[3]
        nn.init.normal_(last.weight, mean=0.0, std=gain)
        nn.init.constant_(last.bias, 2.0 * self.delta)

    def forward(
        self,
        Z_t: torch.Tensor,
        text_mask: torch.Tensor,
        Z_v: torch.Tensor,
        visual_mask: torch.Tensor,
        use_relevance: bool = True,
        use_conflict: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = Z_t.shape[0]
        device, dtype = Z_t.device, Z_t.dtype
        N_t, N_v = Z_t.shape[1], Z_v.shape[1]

        if N_t > 0:
            check_last_dim(Z_t, self.d_l, "Z_t")
        if N_v > 0:
            check_last_dim(Z_v, self.d_l, "Z_v")
        check_shape(text_mask, [B, N_t], "text_mask")
        check_shape(visual_mask, [B, N_v], "visual_mask")

        has_local = text_mask.any(dim=1) & visual_mask.any(dim=1)

        zeros_cij = torch.zeros(B, N_t, N_v, device=device, dtype=dtype)
        if not use_conflict or N_t == 0 or N_v == 0:
            f_c = torch.zeros(B, self.d_c, device=device, dtype=dtype)
            s_c = torch.zeros(B, device=device, dtype=dtype)
            g_c = torch.zeros(B, device=device, dtype=dtype)
            return (f_c, s_c, g_c, zeros_cij, zeros_cij,
                    zeros_cij, zeros_cij, has_local)

        Zt_exp = Z_t.unsqueeze(2).expand(B, N_t, N_v, self.d_l)
        Zv_exp = Z_v.unsqueeze(1).expand(B, N_t, N_v, self.d_l)
        pair_feats = torch.cat([Zt_exp, Zv_exp], dim=-1)

        pair_mask = (text_mask.unsqueeze(2) & visual_mask.unsqueeze(1))
        n_valid = pair_mask.flatten(1).sum(dim=1)
        safe_n = n_valid.clamp(min=1)

        if use_relevance:
            Q = self.W_q(Z_t)
            K = self.W_k(Z_v)
            logits = torch.bmm(Q, K.transpose(1, 2)) / (self.d_r ** 0.5)
            rho = torch.sigmoid(logits)
        else:
            rho = torch.ones(B, N_t, N_v, device=device, dtype=dtype)

        diff = (Zt_exp - Zv_exp).abs().reshape(-1, self.d_l)
        eta = self.eta_mlp(diff).reshape(B, N_t, N_v)

        c_ij = rho * eta

        eta = eta.masked_fill(~pair_mask, 0.0)
        rho = rho.masked_fill(~pair_mask, 0.0)
        c_ij = c_ij.masked_fill(~pair_mask, 0.0)

        c_ij = c_ij.float()
        s_c = self._logsumexp_pool(c_ij, pair_mask, safe_n, torch.float32)

        NEG_INF = torch.finfo(c_ij.dtype).min / 2
        c_for_attn = c_ij.masked_fill(~pair_mask, NEG_INF)
        no_pair = (n_valid == 0).view(B, 1, 1)
        c_for_attn = torch.where(no_pair, torch.zeros_like(c_for_attn), c_for_attn)
        attn = torch.softmax(c_for_attn.flatten(1), dim=1).reshape(B, N_t, N_v)
        attn = attn.masked_fill(~pair_mask, 0.0)

        pair_vec = self.conflict_mlp(
            pair_feats.reshape(-1, 2 * self.d_l)
        ).reshape(B, N_t, N_v, self.d_c)
        f_c_tilde = (attn.unsqueeze(-1) * pair_vec).sum(dim=(1, 2))

        g_c = torch.sigmoid(s_c - self.delta)

        f_c = g_c.unsqueeze(-1) * f_c_tilde

        keep = has_local.to(dtype)
        s_c = s_c * keep
        f_c = f_c * keep.unsqueeze(-1)
        g_c = g_c * keep

        check_last_dim(f_c, self.d_c, "f_c")
        assert s_c.shape == (B,), f"s_c shape={s_c.shape}"
        assert g_c.shape == (B,), f"g_c shape={g_c.shape}"

        return f_c, s_c, g_c, c_ij, eta, rho, attn, has_local

    def _logsumexp_pool(
        self,
        c_ij: torch.Tensor,
        pair_mask: torch.Tensor,
        safe_n: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        gamma = self.gamma
        NEG_INF = torch.finfo(dtype).min / 2

        c_masked = c_ij.masked_fill(~pair_mask, NEG_INF)
        c_max = c_masked.flatten(1).max(dim=1).values
        has_pair = pair_mask.flatten(1).any(dim=1)
        c_max = torch.where(has_pair, c_max, torch.zeros_like(c_max))

        exp_sum = torch.exp(gamma * (c_masked - c_max.view(-1, 1, 1)))
        exp_sum = exp_sum.masked_fill(~pair_mask, 0.0).flatten(1).sum(dim=1)
        exp_sum = exp_sum.clamp(min=1e-10)

        pooled = c_max + (torch.log(exp_sum) - torch.log(safe_n.to(dtype))) / gamma
        return torch.where(has_pair, pooled, torch.zeros_like(pooled))
