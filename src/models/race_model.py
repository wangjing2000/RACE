from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.classifier import RumorClassifier
from src.models.conflict_modeling import ConflictModeling
from src.models.feature_extraction import MultiGranularityExtractor
from src.models.gated_fusion import GatedFusion

@dataclass
class AblationConfig:
    use_region: bool = True
    use_ocr: bool = True
    use_relevance: bool = True
    use_conflict: bool = True
    use_gate: bool = True
    use_align: bool = True
    use_global_text: bool = True
    global_text_only: bool = False

    def __post_init__(self):
        if self.global_text_only:
            self.use_conflict = False
            self.use_align = False

    def tag(self) -> str:
        if self.global_text_only:
            return "global_text_only"
        checks = [
            ("use_conflict", "wo_conflict"),
            ("use_relevance", "wo_relevance"),
            ("use_region", "wo_region"),
            ("use_ocr", "wo_ocr"),
            ("use_gate", "wo_gate"),
            ("use_align", "wo_align"),
            ("use_global_text", "wo_global_text"),
        ]
        off = [name for field, name in checks if not getattr(self, field)]
        return off[0] if len(off) == 1 else ("full" if not off else "+".join(off))

class RACEModel(nn.Module):
    def __init__(
        self,
        d_clip: int = 512,
        d_l: int = 256,
        d_g: int = 256,
        d_c: int = 256,
        d_r: int = 128,
        gamma: float = 5.0,
        delta: float = 0.6,
        dropout: float = 0.2,
        ablation: Optional[AblationConfig] = None,
    ):
        super().__init__()
        self.ablation = ablation or AblationConfig()
        ab = self.ablation
        self.d_g = d_g

        self.extractor = MultiGranularityExtractor(
            d_clip=d_clip,
            d_l=d_l,
            d_g=d_g,
            dropout=dropout,
            use_global_text=ab.use_global_text,
            global_text_only=ab.global_text_only,
        )
        self.conflict = ConflictModeling(
            d_l=d_l, d_r=d_r, d_c=d_c,
            gamma=gamma, delta=delta, dropout=dropout,
        )
        self.fusion = GatedFusion(
            global_in_dim=self.extractor.global_dim(),
            d_c=d_c,
            dropout=dropout,
            use_gate=ab.use_gate,
        )

        if ab.global_text_only:
            cls_in = d_g
        elif (not ab.use_conflict) or (not ab.use_gate):
            cls_in = d_c if not ab.use_conflict else 2 * d_c
        else:
            cls_in = d_c
        self.classifier = RumorClassifier(in_dim=cls_in, dropout=dropout)
        self.fusion_out_dim = cls_in
        self.d_c = d_c

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ab = self.ablation

        if ab.global_text_only:
            return self._forward_text_only(batch)

        (f_g, f_g_txt, Z_t, text_mask,
         Z_v, visual_mask, s_g) = self.extractor(
            h_t_global=batch["h_t_global"],
            h_v_global=batch["h_v_global"],
            text_feats=batch["text_feats"],
            text_mask=batch["text_mask"],
            region_feats=batch["region_feats"],
            region_mask=batch["region_mask"],
            ocr_feats=batch["ocr_feats"],
            ocr_mask=batch["ocr_mask"],
            use_region=ab.use_region,
            use_ocr=ab.use_ocr,
        )

        f_c, s_c, g_c, c_ij, eta, rho, attn, has_local = self.conflict(
            Z_t=Z_t,
            text_mask=text_mask,
            Z_v=Z_v,
            visual_mask=visual_mask,
            use_relevance=ab.use_relevance,
            use_conflict=ab.use_conflict,
        )

        B, N_t, N_v = Z_t.shape[0], Z_t.shape[1], Z_v.shape[1]
        if N_t > 0 and N_v > 0:
            pair_mask = text_mask.unsqueeze(2) & visual_mask.unsqueeze(1)
        else:
            pair_mask = torch.zeros(B, N_t, N_v, dtype=torch.bool, device=f_g.device)

        if not ab.use_conflict:
            f_fuse = self.fusion.proj_g(f_g)
            alpha = torch.ones_like(f_fuse)
        else:
            f_fuse, alpha = self.fusion(
                f_g=f_g, f_c=f_c, s_c=s_c, has_local=has_local)

        logit = self.classifier(f_fuse)

        return {
            "logit": logit,
            "s_c": s_c,
            "g_c": g_c,
            "c_ij": c_ij,
            "eta": eta,
            "rho": rho,
            "attn": attn,
            "pair_mask": pair_mask,
            "f_g": f_g,
            "f_c": f_c,
            "f_fuse": f_fuse,
            "alpha": alpha,
            "s_g": s_g,
            "has_local": has_local,
        }

    def _forward_text_only(self, batch: Dict[str, torch.Tensor]
                           ) -> Dict[str, torch.Tensor]:
        h_t = batch["h_t_global"]
        h_v = batch["h_v_global"]
        B = h_t.shape[0]
        device, dtype = h_t.device, h_t.dtype

        f_g_txt = self.extractor.mlp_tg(h_t)
        s_g = (F.normalize(h_t, dim=-1) * F.normalize(h_v, dim=-1)).sum(-1)

        N_t = batch["text_feats"].shape[1]
        N_v = batch["region_feats"].shape[1] + batch["ocr_feats"].shape[1]
        zeros_cij = torch.zeros(B, N_t, N_v, device=device, dtype=dtype)
        zeros_fc = torch.zeros(B, self.d_c, device=device, dtype=dtype)
        zeros_b = torch.zeros(B, device=device, dtype=dtype)

        logit = self.classifier(f_g_txt)
        return {
            "logit": logit,
            "s_c": zeros_b,
            "g_c": zeros_b,
            "c_ij": zeros_cij,
            "eta": zeros_cij,
            "rho": zeros_cij,
            "attn": zeros_cij,
            "pair_mask": torch.zeros(B, N_t, N_v, dtype=torch.bool, device=device),
            "f_g": f_g_txt,
            "f_c": zeros_fc,
            "f_fuse": f_g_txt,
            "alpha": torch.ones_like(f_g_txt),
            "s_g": s_g,
            "has_local": torch.zeros(B, dtype=torch.bool, device=device),
        }

    @torch.no_grad()
    def predict(self, batch: Dict) -> torch.Tensor:
        return torch.sigmoid(self.forward(batch)["logit"])

    @torch.no_grad()
    def encode_units(self, batch: Dict[str, torch.Tensor]):
        ab = self.ablation
        _, _, Z_t, text_mask, Z_v, visual_mask, _ = self.extractor(
            h_t_global=batch["h_t_global"],
            h_v_global=batch["h_v_global"],
            text_feats=batch["text_feats"],
            text_mask=batch["text_mask"],
            region_feats=batch["region_feats"],
            region_mask=batch["region_mask"],
            ocr_feats=batch["ocr_feats"],
            ocr_mask=batch["ocr_mask"],
            use_region=ab.use_region,
            use_ocr=ab.use_ocr,
        )
        return Z_t, text_mask, Z_v, visual_mask

    def relevance(self, z_t: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        q = self.conflict.W_q(z_t)
        k = self.conflict.W_k(z_v)
        return torch.sigmoid((q * k).sum(dim=-1) / (self.conflict.d_r ** 0.5))
