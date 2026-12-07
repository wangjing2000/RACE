from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.dim_check import check_last_dim, check_shape

def _make_mlp(d_in: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_out),
        nn.LayerNorm(d_out),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(d_out, d_out),
    )

class MultiGranularityExtractor(nn.Module):
    def __init__(
        self,
        d_clip: int = 512,
        d_l: int = 256,
        d_g: int = 256,
        dropout: float = 0.2,
        use_global_text: bool = True,
        global_text_only: bool = False,
    ):
        super().__init__()
        self.d_clip = d_clip
        self.d_l = d_l
        self.d_g = d_g
        self.use_global_text = use_global_text
        self.global_text_only = global_text_only

        self.mlp_t = _make_mlp(d_clip, d_l, dropout)
        self.mlp_obj = _make_mlp(d_clip, d_l, dropout)
        self.mlp_ocr = _make_mlp(d_clip, d_l, dropout)

        self.mlp_tg = _make_mlp(d_clip, d_g, dropout)
        self.mlp_vg = _make_mlp(d_clip, d_g, dropout)

    def global_dim(self) -> int:
        if self.global_text_only:
            return self.d_g
        if not self.use_global_text:
            return self.d_g + 1
        return 2 * self.d_g + 1

    def forward(
        self,
        h_t_global: torch.Tensor,
        h_v_global: torch.Tensor,
        text_feats: torch.Tensor,
        text_mask: torch.Tensor,
        region_feats: torch.Tensor,
        region_mask: torch.Tensor,
        ocr_feats: torch.Tensor,
        ocr_mask: torch.Tensor,
        use_region: bool = True,
        use_ocr: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = h_t_global.shape[0]

        check_last_dim(h_t_global, self.d_clip, "h_t_global")
        check_last_dim(h_v_global, self.d_clip, "h_v_global")
        if text_feats.shape[1] > 0:
            check_last_dim(text_feats, self.d_clip, "text_feats")
        if region_feats.shape[1] > 0:
            check_last_dim(region_feats, self.d_clip, "region_feats")
        if ocr_feats.shape[1] > 0:
            check_last_dim(ocr_feats, self.d_clip, "ocr_feats")

        s_g = (F.normalize(h_t_global, dim=-1)
               * F.normalize(h_v_global, dim=-1)).sum(dim=-1)

        f_g_txt = self.mlp_tg(h_t_global)
        f_g_img = self.mlp_vg(h_v_global)

        if self.global_text_only:
            f_g = f_g_txt
        elif not self.use_global_text:
            f_g = torch.cat([f_g_img, s_g.unsqueeze(-1)], dim=-1)
        else:
            f_g = torch.cat([f_g_txt, f_g_img, s_g.unsqueeze(-1)], dim=-1)

        Z_t = self._project_seq(text_feats, self.mlp_t)

        parts_feat, parts_mask = [], []
        if use_region and region_feats.shape[1] > 0:
            parts_feat.append(self._project_seq(region_feats, self.mlp_obj))
            parts_mask.append(region_mask)
        if use_ocr and ocr_feats.shape[1] > 0:
            parts_feat.append(self._project_seq(ocr_feats, self.mlp_ocr))
            parts_mask.append(ocr_mask)

        if parts_feat:
            Z_v = torch.cat(parts_feat, dim=1)
            visual_mask = torch.cat(parts_mask, dim=1)
        else:
            Z_v = torch.zeros(B, 0, self.d_l,
                              device=h_t_global.device, dtype=h_t_global.dtype)
            visual_mask = torch.zeros(B, 0, device=h_t_global.device, dtype=torch.bool)

        check_last_dim(f_g, self.global_dim(), "f_g")
        check_shape(text_mask, [B, Z_t.shape[1]], "text_mask")
        check_shape(visual_mask, [B, Z_v.shape[1]], "visual_mask")
        assert s_g.shape == (B,), f"s_g shape must be ({B},), got {s_g.shape}"

        return f_g, f_g_txt, Z_t, text_mask, Z_v, visual_mask, s_g

    @staticmethod
    def _project_seq(feats: torch.Tensor, mlp: nn.Sequential) -> torch.Tensor:
        B, N, d_in = feats.shape
        if N == 0:
            d_out = mlp[-1].out_features
            return torch.zeros(B, 0, d_out, device=feats.device, dtype=feats.dtype)
        return mlp(feats.reshape(B * N, d_in)).reshape(B, N, -1)
