from __future__ import annotations

import math

import torch

from src.models.losses import RACELoss
from src.models.race_model import AblationConfig, RACEModel

D_CLIP, D_L, D_G, D_C, D_R = 32, 16, 12, 10, 8
GAMMA, DELTA, BETA, LAMBDA = 5.0, 0.6, 0.3, 0.5
B, N_T, N_R, N_O = 4, 5, 3, 2


def make_batch(seed: int = 0, empty_text: bool = False, empty_visual: bool = False):
    g = torch.Generator().manual_seed(seed)
    Bc, Nt, Nr, No = B, N_T, N_R, N_O

    text = torch.randn(Bc, Nt, D_CLIP, generator=g)
    tmask = torch.ones(Bc, Nt, dtype=torch.bool)
    if empty_text:
        text = torch.zeros(Bc, 0, D_CLIP)
        tmask = torch.zeros(Bc, 0, dtype=torch.bool)

    region = torch.randn(Bc, Nr, D_CLIP, generator=g)
    rmask = torch.ones(Bc, Nr, dtype=torch.bool)
    ocr = torch.randn(Bc, No, D_CLIP, generator=g)
    omask = torch.ones(Bc, No, dtype=torch.bool)
    if empty_visual:
        region = torch.zeros(Bc, 0, D_CLIP)
        rmask = torch.zeros(Bc, 0, dtype=torch.bool)
        ocr = torch.zeros(Bc, 0, D_CLIP)
        omask = torch.zeros(Bc, 0, dtype=torch.bool)

    tmask = tmask.clone()
    tmask[0, 2:] = False
    rmask = rmask.clone()
    rmask[1, 2:] = False

    return {
        "h_t_global": torch.randn(Bc, D_CLIP, generator=g),
        "h_v_global": torch.randn(Bc, D_CLIP, generator=g),
        "text_feats": text, "text_mask": tmask,
        "region_feats": region, "region_mask": rmask,
        "ocr_feats": ocr, "ocr_mask": omask,
        "label": torch.tensor([0, 1, 0, 1]),
    }


def build_model(**ab_kw) -> RACEModel:
    return RACEModel(
        d_clip=D_CLIP, d_l=D_L, d_g=D_G, d_c=D_C, d_r=D_R,
        gamma=GAMMA, delta=DELTA, dropout=0.0,
        ablation=AblationConfig(**ab_kw),
    )


def test_forward_shapes():
    model = build_model().eval()
    batch = make_batch()
    with torch.no_grad():
        out = model(batch)

    assert out["logit"].shape == (B,)
    assert out["s_c"].shape == (B,)
    assert out["g_c"].shape == (B,)
    assert out["c_ij"].shape == (B, N_T, N_R + N_O)
    assert out["eta"].shape == out["c_ij"].shape
    assert out["rho"].shape == out["c_ij"].shape
    assert out["attn"].shape == out["c_ij"].shape
    assert out["pair_mask"].shape == out["c_ij"].shape
    assert out["f_c"].shape == (B, D_C)
    assert out["f_fuse"].shape == (B, D_C)
    assert out["alpha"].shape == (B, D_C)
    assert out["f_g"].shape == (B, 2 * D_G + 1)
    print("[1] forward shapes OK")


def test_conflict_components():
    model = build_model().eval()
    batch = make_batch(seed=1)
    with torch.no_grad():
        out = model(batch)

    assert model.fusion.gate.bias is None, "gate must not carry a bias term"

    cm = model.conflict
    Z_t = model.extractor._project_seq(batch["text_feats"], model.extractor.mlp_t)
    Z_v_obj = model.extractor._project_seq(batch["region_feats"], model.extractor.mlp_obj)
    Z_v_ocr = model.extractor._project_seq(batch["ocr_feats"], model.extractor.mlp_ocr)
    Z_v = torch.cat([Z_v_obj, Z_v_ocr], dim=1)

    pm = out["pair_mask"]

    Q = cm.W_q(Z_t)
    K = cm.W_k(Z_v)
    rho_ref = torch.sigmoid(torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(D_R))
    assert torch.allclose(out["rho"], rho_ref.masked_fill(~pm, 0.0), atol=1e-6), "relevance matrix mismatch"

    diff = (Z_t.unsqueeze(2) - Z_v.unsqueeze(1)).abs()
    eta_ref = cm.eta_mlp(diff.reshape(-1, D_L)).reshape(B, N_T, -1)
    assert torch.allclose(out["eta"], eta_ref.masked_fill(~pm, 0.0), atol=1e-6), "inconsistency matrix mismatch"
    assert (out["eta"] >= 0).all(), "inconsistency must be non-negative"

    assert torch.allclose(out["c_ij"], out["rho"] * out["eta"], atol=1e-6), "conflict matrix mismatch"

    c = out["c_ij"].masked_fill(~pm, -1e9)
    pi_ref = torch.softmax(c.flatten(1), dim=1).reshape(B, N_T, -1)
    pi_ref = pi_ref.masked_fill(~pm, 0.0)
    assert torch.allclose(out["attn"], pi_ref, atol=1e-6), "attention weights mismatch"
    s = out["attn"].flatten(1).sum(dim=1)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5), "pi is not normalised"

    n = pm.flatten(1).sum(dim=1).float()
    exp_mean = (out["c_ij"].masked_fill(~pm, -1e9) * GAMMA).exp()
    exp_mean = exp_mean.masked_fill(~pm, 0.0).flatten(1).sum(dim=1) / n
    s_c_ref = exp_mean.log() / GAMMA
    assert torch.allclose(out["s_c"], s_c_ref, atol=1e-5), "s_c mismatch, the 1/(N_T N_V) normalisation is required"

    g_ref = torch.sigmoid(out["s_c"] - DELTA)
    assert torch.allclose(out["g_c"], g_ref, atol=1e-6), "gate value mismatch"

    assert torch.allclose(
        out["f_c"], out["g_c"].unsqueeze(-1) * (out["f_c"] / out["g_c"].unsqueeze(-1).clamp(min=1e-8)),
        atol=1e-4,
    ), "gated conflict feature mismatch"
    print("[2] relevance, inconsistency, conflict, attention, s_c, gate, gated feature OK")


def test_fallback():
    model = build_model().eval()
    for kw in ({"empty_text": True}, {"empty_visual": True}):
        batch = make_batch(**kw)
        with torch.no_grad():
            out = model(batch)
        assert not out["has_local"].any(), "an empty instance set must be treated as fallback"
        assert torch.allclose(out["s_c"], torch.zeros(B)), "fallback requires s_c = 0"
        assert torch.allclose(out["f_c"], torch.zeros(B, D_C)), "fallback requires F_c = 0"
        assert torch.isfinite(out["logit"]).all(), "fallback must produce a finite logit"
        assert torch.allclose(out["alpha"], torch.ones(B, out["alpha"].shape[-1])), \
            "fallback requires alpha = 1"
        assert torch.allclose(out["f_fuse"], model.fusion.proj_g(out["f_g"])), \
            "fallback requires F_f = F_g"
    print("[3] fallback (s_c=0, F_c=0) OK")


def test_ablations():
    cases = {
        "full": {},
        "wo_conflict": {"use_conflict": False},
        "wo_relevance": {"use_relevance": False},
        "wo_region": {"use_region": False},
        "wo_ocr": {"use_ocr": False},
        "wo_gate": {"use_gate": False},
        "wo_align": {"use_align": False},
        "wo_global_text": {"use_global_text": False},
        "global_text_only": {"global_text_only": True},
    }
    batch = make_batch(seed=2)
    for name, kw in cases.items():
        model = build_model(**kw).eval()
        with torch.no_grad():
            out = model(batch)
        d = out["f_fuse"].shape[-1]
        assert out["logit"].shape == (B,), name
        assert torch.isfinite(out["logit"]).all(), f"{name} produced a non-finite value"

        if name == "wo_conflict":
            assert torch.allclose(out["f_c"], torch.zeros(B, D_C)), "w/o conflict must produce no local evidence"
            assert torch.allclose(out["s_c"], torch.zeros(B)), "w/o conflict must produce no conflict strength"
        if name == "wo_relevance":
            pm = out["pair_mask"]
            assert torch.allclose(out["rho"][pm], torch.ones_like(out["rho"][pm])), \
                "w/o relevance must give rho = 1 on valid pairs"
            assert torch.allclose(out["c_ij"], out["eta"]), "w/o relevance must give c_ij = eta_ij"
        if name == "wo_gate":
            assert d == 2 * D_C, f"w/o gate must concatenate to 2*d_c, got {d}"
        if name == "global_text_only":
            assert d == D_G, f"global_text_only input dim must be d_g, got {d}"
            assert torch.allclose(out["s_c"], torch.zeros(B)), "the text-only ablation must give s_c = 0"
            assert torch.allclose(out["f_c"], torch.zeros(B, D_C)), "the text-only ablation must give F_c = 0"
            assert not out["has_local"].any(), "the text-only ablation must have no local pair"
        if name == "wo_global_text":
            assert out["f_g"].shape[-1] == D_G + 1, "w/o global text must give an F_g of size d_g+1"
        print(f"    - {name:18s} f_fuse={tuple(out['f_fuse'].shape)}  OK")
    print("[4] all ablation variants OK")


def test_loss():
    model = build_model().eval()
    loss_fn = RACELoss(delta=DELTA, beta=BETA, lambda_real=LAMBDA)
    batch = make_batch(seed=3)
    out = model(batch)
    res = loss_fn(out["logit"], batch["label"], out["c_ij"], out["pair_mask"],
                  out["s_c"], out["has_local"], use_align=True, use_conflict=True)

    expect = res["L_cls"] + BETA * (res["L_bag"] + LAMBDA * res["L_local"])
    assert torch.allclose(res["L_align"], res["L_bag"] + LAMBDA * res["L_local"], atol=1e-6)
    assert torch.allclose(res["loss"], expect, atol=1e-6), "total loss composition does not hold"

    rm = (batch["label"] == 0) & out["has_local"]
    bag_ref = torch.nn.functional.softplus(out["s_c"][rm] - DELTA).mean()
    assert torch.allclose(res["L_bag"], bag_ref, atol=1e-6), "bag loss mismatch"

    fake_only = torch.ones_like(batch["label"])
    res_f = loss_fn(out["logit"], fake_only, out["c_ij"], out["pair_mask"],
                    out["s_c"], out["has_local"], use_align=True, use_conflict=True)
    assert float(res_f["L_align"]) == 0.0, "fake samples must not receive the conflict penalty"

    res_off = loss_fn(out["logit"], batch["label"], out["c_ij"], out["pair_mask"],
                      out["s_c"], out["has_local"], use_align=False, use_conflict=True)
    assert float(res_off["L_align"]) == 0.0

    res["loss"].backward()
    grads = [n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert any("W_q" in n for n in grads), "relevance projection received no gradient"
    assert any("eta_mlp" in n for n in grads), "inconsistency MLP received no gradient"
    assert any("conflict_mlp" in n for n in grads), "conflict feature projection received no gradient"
    assert any("proj_g" in n for n in grads), "global projection received no gradient"
    print("[5] loss composition and gradient path OK")


def test_mixed_batch():
    model = build_model().eval()
    batch = make_batch(seed=4)
    vm = batch["region_mask"].clone()
    vm[3, :] = False
    batch["region_mask"] = vm
    om = batch["ocr_mask"].clone()
    om[3, :] = False
    batch["ocr_mask"] = om

    with torch.no_grad():
        out = model(batch)

    assert not bool(out["has_local"][3]), "sample 3 should trigger fallback"
    assert bool(out["has_local"][0]) and bool(out["has_local"][1])
    assert out["s_c"][3].abs().item() == 0.0
    assert out["f_c"][3].abs().sum().item() == 0.0
    assert out["c_ij"][3].abs().sum().item() == 0.0, "an empty sample must have a zero conflict matrix"
    assert out["attn"][3].abs().sum().item() == 0.0, "an empty sample must have zero attention"
    print("[6] mixed batch masking OK")


def test_regression_checks():
    model = build_model(global_text_only=True)
    batch = make_batch(seed=5)
    loss_fn = RACELoss(delta=DELTA, beta=BETA, lambda_real=LAMBDA)
    out = model(batch)
    res = loss_fn(out["logit"], batch["label"], out["c_ij"], out["pair_mask"],
                  out["s_c"], out["has_local"], use_align=True, use_conflict=True)
    res["loss"].backward()
    assert model.conflict.W_q.weight.grad is None, \
        "global_text_only must not send gradients into the local relevance projection"
    assert model.extractor.mlp_obj[0].weight.grad is None, \
        "global_text_only must not compute the region projection"

    model = build_model().eval()
    out = model(make_batch(seed=6))
    lb = torch.tensor([0, 1, 0, 1])
    f_valid = RACELoss(delta=DELTA, beta=BETA, lambda_real=LAMBDA, reduction="valid")
    f_batch = RACELoss(delta=DELTA, beta=BETA, lambda_real=LAMBDA, reduction="batch")
    rv = f_valid(out["logit"], lb, out["c_ij"], out["pair_mask"],
                 out["s_c"], out["has_local"], True, True)
    rb = f_batch(out["logit"], lb, out["c_ij"], out["pair_mask"],
                 out["s_c"], out["has_local"], True, True)
    n_real = int(((lb == 0) & out["has_local"]).sum())
    ratio = n_real / lb.numel()
    assert abs(float(rb["L_bag"]) - float(rv["L_bag"]) * ratio) < 1e-6, \
        "batch reduction must equal valid reduction times n_real/B"

    names = [n for n, _ in model.fusion.named_parameters()]
    assert not any(n.endswith("gate.bias") for n in names), "gate must not expose a bias parameter"
    print("[7] regression checks OK: text-only ablation, reduction convention, unbiased gate")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_forward_shapes()
    test_conflict_components()
    test_fallback()
    test_ablations()
    test_loss()
    test_mixed_batch()
    test_regression_checks()
    print("\nall checks passed")
