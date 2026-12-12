# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU unit & synthetic end-to-end tests for post-conversion refinement, --dump-flips,
eval-compare tail/flip deltas, and the Promote vs. Hold workflow."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fitq import distill as fq_distill
from fitq import distill_promote as fq_promote
from fitq import eval as fq_eval
from fitq import eval_shards as fq_shards
from fitq.eval_compare import EvalCompareError, compare_eval_reports, format_compare_report
from fitq.format.container import write as write_fitq
from fitq.format.hadamard import RHT, rotate_weight
from fitq.format.records import ExactTensor, Plain8Tensor, SignVector


# ==================================================================================================
# Helpers for tiny synthetic Qwen3 + FITQ checkpoints on CPU
# ==================================================================================================

class _SimpleByteTok:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (b % 250) for b in text.encode("utf-8")]


def _build_tiny_qwen3_and_fitq(
    tmp_path: Path,
    *,
    seed: int = 123,
    weight_noise: float = 0.0,
    head_boost_scale: float = 1.0,
) -> tuple[Path, Path]:
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    orig_dir = tmp_path / f"orig_{seed}"
    if not orig_dir.exists():
        torch.manual_seed(seed)
        cfg = Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
            tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        # Sharpen lm_head slightly so teacher naturally produces high-confidence tokens (p1 >= 0.70 / 0.90)
        with torch.no_grad():
            model.lm_head.weight.mul_(float(head_boost_scale))
        orig_dir.mkdir(parents=True)
        cfg.save_pretrained(orig_dir)
        (orig_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
        (orig_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"Qwen2Tokenizer"}\n', encoding="utf-8")
        sd = {k: v.detach().to(torch.float32).contiguous() for k, v in model.state_dict().items()}
        save_file(sd, str(orig_dir / "model.safetensors"))
    else:
        from safetensors.torch import load_file
        sd = load_file(str(orig_dir / "model.safetensors"))

    q_dir = tmp_path / f"fitq_{seed}_{int(round(weight_noise * 1000))}"
    q_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (q_dir / fn).write_text((orig_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")

    records = []
    seen_signs: set[str] = set()
    g = torch.Generator().manual_seed(seed + 777)
    for name, ten in sorted(sd.items()):
        t_use = ten.float().clone()
        is_lin = name.startswith("model.layers.") and name.endswith(".weight") and t_use.ndim == 2
        if is_lin:
            if weight_noise > 0.0:
                t_use = t_use + weight_noise * torch.randn(t_use.shape, generator=g, dtype=torch.float32)
            layer_idx = int(name.split(".")[2])
            N, K = int(t_use.shape[0]), int(t_use.shape[1])
            skey = f"L{layer_idx}.in.{K}"
            u_in = RHT(K, seed=100 + layer_idx * 17 + K, max_block=min(32, K))
            if skey not in seen_signs:
                records.append(SignVector(key=skey, neg=(u_in.signs < 0), block=u_in.b))
                seen_signs.add(skey)
            w_rot = u_in.fwd(t_use)
            amax = w_rot.abs().amax(dim=-1).clamp_min(1e-6)
            s_row = (amax / 127.0).to(torch.float16)
            s_f32 = s_row.float().clamp_min(1e-8)
            q_int = torch.round(w_rot / s_f32.unsqueeze(1)).clamp(-127, 127)
            u8 = (q_int.to(torch.int16) + 128).to(torch.uint8)
            role = "attn" if "self_attn" in name else "mlp"
            records.append(
                Plain8Tensor(
                    name=name,
                    layer=layer_idx,
                    shape=(N, K),
                    u8=u8,
                    s_row=s_row,
                    sign_in=skey,
                    rot_in=u_in.b,
                    out_neg=None,
                    rot_out=1,
                    role=role,
                )
            )
        else:
            role = "embedding" if "embed_tokens" in name else ("head" if "lm_head" in name else "norms")
            records.append(ExactTensor(name=name, tensor=t_use.to(torch.bfloat16), role=role))

    meta = {
        "snapshot": "1.0",
        "partial": None,
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "source_files": {},
    }
    write_fitq(q_dir / "model.fitq", records, meta, spool_dir=tmp_path)
    return orig_dir, q_dir


# ==================================================================================================
# 1. Focal High-Confidence Margin Hinge Loss: Math, Gradient Flow & Active Flip Reduction
# ==================================================================================================

def test_focal_margin_hinge_math_grad_and_active_flip_reduction():
    """focal_margin_hinge_loss matches exact closed-form math, catches non-top2 flips,
    is chunk-invariant, and actively reduces hc_flips to 0 on a synthetic logit problem."""
    T, V, K = 10, 32, 8
    g = torch.Generator().manual_seed(2026)

    # Construct 6 high-confidence teacher tokens (p1 >= 0.90) and 4 low-confidence tokens (p1 ~ 0.25)
    t_logits = torch.randn((T, V), generator=g, dtype=torch.float32) * 0.4
    for i in range(6):
        t_logits[i, :] = -2.0
        t_logits[i, 0] = 3.5 + 0.3 * i  # y1 = 0
        t_logits[i, 1] = 0.2            # y2 = 1 -> Delta_T >= 3.3 -> p1 > 0.94

    t_lps_full = F.log_softmax(t_logits, dim=-1)
    t_vals, t_ids = torch.topk(t_lps_full, k=K, dim=-1)
    t_tail = (1.0 - t_vals.exp().sum(dim=-1)).clamp_min(1e-7)

    # Case 1: Identical student logits with gamma=0.95 -> ReLU(0.95*Delta_T - Delta_T) == 0 -> exact 0 loss
    loss_same, hc_cnt = fq_distill.focal_margin_hinge_loss(t_logits, t_ids, t_vals, p_thresh=0.85, gamma=0.95)
    assert hc_cnt == 6
    assert float(loss_same.item()) == pytest.approx(0.0, abs=1e-12)

    # Case 2: Low-confidence only -> 0 loss and hc_cnt == 0
    loss_low, low_cnt = fq_distill.focal_margin_hinge_loss(
        t_logits[6:], t_ids[6:], t_vals[6:], p_thresh=0.85, gamma=0.95
    )
    assert low_cnt == 0
    assert float(loss_low.item()) == 0.0

    # Case 3: Active flip caused by token OUTSIDE teacher's top-2 (token id = 25 overtakes y1 = 0!)
    s_logits = t_logits.clone()
    s_logits[0, 25] = s_logits[0, 0] + 1.5  # full-vocab competitor flips argmax, even though z_0 - z_1 is still large!
    s_logits.requires_grad_(True)
    loss_top2, _ = fq_distill.focal_margin_hinge_loss(s_logits, t_ids, t_vals, p_thresh=0.85, gamma=0.95, competitor_mode="top2")
    loss_full_hc, cnt_full = fq_distill.focal_margin_hinge_loss(
        s_logits, t_ids, t_vals, p_thresh=0.85, gamma=0.95, competitor_mode="full", norm_mode="hc", danger_boost=0.0
    )
    assert cnt_full == 6
    assert float(loss_top2.item()) == pytest.approx(0.0, abs=1e-12)
    assert float(loss_full_hc.item()) > 1.0  # full-vocab mode catches the non-top2 flip!

    # Verify exact closed-form value on token 0 (unboosted hc norm)
    p1_0 = float(t_vals[0, 0].exp().item())
    dt_0 = float((t_vals[0, 0] - t_vals[0, 1]).item())
    dq_0 = float((s_logits[0, 0] - s_logits[0, 25]).item())  # -1.5
    w_0 = 1.0 + (p1_0 - 0.85) / (1.0 - 0.85)
    expected_full_hc = (w_0 * max(0.0, 0.95 * dt_0 - dq_0) ** 2) / 6.0
    assert float(loss_full_hc.item()) == pytest.approx(expected_full_hc, rel=1e-5)

    # Gradient pushes y1 UP and offending competitor 25 DOWN
    loss_full_hc.backward()
    assert s_logits.grad is not None
    assert float(s_logits.grad[0, 0].item()) < 0.0
    assert float(s_logits.grad[0, 25].item()) > 0.0

    # Case 4: Chunk invariance under active-violation norm (sum / max(active, min_denom) == mean)
    s_pert = (t_logits + 1.5 * torch.randn((T, V), generator=g)).detach()
    m_mean, m_cnt, m_act = fq_distill.focal_margin_hinge_loss(
        s_pert, t_ids, t_vals, p_thresh=0.85, gamma=0.95, reduction="mean", norm_mode="active", min_active_denom=16.0, return_active_count=True
    )
    s1, c1, a1 = fq_distill.focal_margin_hinge_loss(
        s_pert[:4], t_ids[:4], t_vals[:4], p_thresh=0.85, gamma=0.95, reduction="sum", return_active_count=True
    )
    s2, c2, a2 = fq_distill.focal_margin_hinge_loss(
        s_pert[4:], t_ids[4:], t_vals[4:], p_thresh=0.85, gamma=0.95, reduction="sum", return_active_count=True
    )
    assert c1 + c2 == m_cnt and a1 + a2 == m_act
    assert float(((s1 + s2) / max(float(a1 + a2), 16.0)).item()) == pytest.approx(float(m_mean.item()), rel=1e-6)

    # Case 5: Active flip reduction via gradient optimization on student logits
    s_opt_logits = t_logits.clone()
    for i in range(6):
        s_opt_logits[i, 1] = s_opt_logits[i, 0] + 0.8  # force 6/6 active hc_flips!
    s_param = nn.Parameter(s_opt_logits)
    assert int((s_param[:6].argmax(dim=-1) != t_ids[:6, 0]).sum().item()) == 6

    opt = torch.optim.Adam([s_param], lr=0.25)
    for _ in range(40):
        opt.zero_grad()
        l_sym, _, _, _ = fq_distill.symmetric_topk_tail_kl(s_param, t_ids, t_vals, t_tail, rev_weight=0.15)
        l_m, _ = fq_distill.focal_margin_hinge_loss(s_param, t_ids, t_vals, p_thresh=0.85, gamma=0.95)
        (l_sym + 0.25 * l_m).backward()
        opt.step()

    flips_after = int((s_param[:6].argmax(dim=-1) != t_ids[:6, 0]).sum().item())
    assert flips_after == 0


# ==================================================================================================
# 2. Generic MoE Router-Logit Discovery, Packing, KL Penalty & Checkpoint Autograd
# ==================================================================================================

def test_generic_moe_router_discovery_pack_kl_and_checkpoint_grad():
    """discover_layer_router works generically with or without arch.router, router_logit_kl_loss matches
    exact KL in both full and top-K modes, and gradients flow cleanly through gradient checkpointing."""

    class _PinnedRouter(nn.Module):
        def __init__(self, d: int, e: int, k: int = 2):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(e, d) * 0.2)
            self.top_k = k

        def forward(self, x: torch.Tensor):
            logits = F.linear(x.reshape(-1, self.weight.shape[1]), self.weight)
            probs = F.softmax(logits.float(), dim=-1)
            vals, idx = torch.topk(probs, k=self.top_k, dim=-1)
            return logits, vals, idx

    class _SyntheticMoELayer(nn.Module):
        def __init__(self, d: int, e: int):
            super().__init__()
            self.pre_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.shared_expert_gate = nn.Linear(d, 1, bias=False)  # decoy: must NOT be picked!
            self.mlp.gate = _PinnedRouter(d, e, k=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.pre_proj(x)
            _logits, _w, _idx = self.mlp.gate(h)
            return h

    class _GenericLinearRouterLayer(nn.Module):
        def __init__(self, d: int, e: int):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, 64, bias=False)  # decoy
            self.mlp.router = nn.Linear(d, e, bias=False)

    class _DenseLayer(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, 64, bias=False)
            self.mlp.down_proj = nn.Linear(64, d, bias=False)

    class _MockArch:
        def router(self, layer):
            return layer.mlp.gate

    torch.manual_seed(7)
    moe_layer = _SyntheticMoELayer(16, 12)
    gen_layer = _GenericLinearRouterLayer(16, 8)
    dense_layer = _DenseLayer(16)

    # Discovery tests (with arch.router, without arch.router, and dense layer)
    assert fq_distill.discover_layer_router(_MockArch(), moe_layer) is moe_layer.mlp.gate
    assert fq_distill.discover_layer_router(None, moe_layer) is moe_layer.mlp.gate
    assert fq_distill.discover_layer_router(None, gen_layer) is gen_layer.mlp.router
    assert fq_distill.discover_layer_router(None, dense_layer) is None

    # Full-mode (E=12 <= router_topk=32) and Top-K-mode (E=64 > router_topk=16) packing & exact KL
    t_small = torch.randn(10, 12)
    s_small = t_small + 0.3 * torch.randn(10, 12)
    ref_small = fq_distill.pack_teacher_router_ref(t_small, router_topk=32)
    assert "ids" not in ref_small and "lps" in ref_small
    kl_full_ref = fq_distill.router_logit_kl_loss(s_small, t_small)
    kl_packed = fq_distill.router_logit_kl_loss(s_small, ref_small)
    assert float((kl_full_ref - kl_packed).abs().item()) < 1e-3
    assert float(fq_distill.router_logit_kl_loss(t_small, t_small).item()) == pytest.approx(0.0, abs=1e-6)

    t_big = torch.randn(10, 64) * 2.0
    s_big = t_big + 0.25 * torch.randn(10, 64)
    ref_big = fq_distill.pack_teacher_router_ref(t_big, router_topk=16)
    assert set(ref_big.keys()) == {"ids", "lps", "tail"}
    kl_big = fq_distill.router_logit_kl_loss(s_big, ref_big)
    assert math.isfinite(float(kl_big.item())) and float(kl_big.item()) > 0.0

    # Gradient flow through torch.utils.checkpoint using the exact in-_fn hook pattern
    x_in = torch.randn(1, 8, 16, requires_grad=True)
    with torch.no_grad():
        t_rlogits = moe_layer.mlp.gate(moe_layer.pre_proj(x_in))[0].detach()
    t_ref = fq_distill.pack_teacher_router_ref(t_rlogits, router_topk=32)

    # Perturb upstream pre_proj so router logits drift away from teacher
    with torch.no_grad():
        moe_layer.pre_proj.weight.add_(0.25 * torch.randn_like(moe_layer.pre_proj.weight))
    moe_layer.zero_grad()

    def _ckpt_fn(h_in):
        cap = []
        h_hook = moe_layer.mlp.gate.register_forward_hook(
            lambda _m, _i, out: cap.append(fq_distill.extract_router_logits(out))
        )
        try:
            y = moe_layer(h_in)
        finally:
            h_hook.remove()
        return y, fq_distill.router_logit_kl_loss(cap[-1], t_ref)

    y_out, r_kl = checkpoint(_ckpt_fn, x_in, use_reentrant=False)
    assert float(r_kl.item()) > 0.0
    r_kl.backward()
    assert moe_layer.pre_proj.weight.grad is not None
    assert float(moe_layer.pre_proj.weight.grad.abs().sum().item()) > 0.0
    assert moe_layer.mlp.gate.weight.grad is not None
    assert float(moe_layer.mlp.gate.weight.grad.abs().sum().item()) > 0.0
    assert len(moe_layer.mlp.gate._forward_hooks) == 0


# ==================================================================================================
# 3. Frequency-Adaptive lm_head s_row Damping & Selective plain8 Role Filter
# ==================================================================================================

def test_head_freq_damping_adamw_and_plain8_role_filter():
    """Frequency-damped lm_head scaling unlocks rare rows smoothly, freezes zero-seen rows strictly,
    genuinely damps AdamW effective step size, and match_plain8_role_filter handles all filter modes."""
    counts = torch.tensor([0, 1, 2, 4, 9, 16, 64], dtype=torch.int64)

    # Legacy hard cutoff
    mask_leg, gs_leg = fq_distill.compute_head_freq_scales(counts, head_min_count=16, freq_damp=False)
    assert gs_leg is None
    assert mask_leg.tolist() == [False, False, False, False, False, True, True]

    # Smooth frequency damping (soft_min=2)
    mask_d, gs_d = fq_distill.compute_head_freq_scales(
        counts, head_min_count=16, head_soft_min_count=2, freq_damp=True
    )
    assert gs_d is not None
    assert mask_d.tolist() == [False, False, True, True, True, True, True]
    assert gs_d[0].item() == 0.0
    assert gs_d[1].item() == 0.0
    assert gs_d[2].item() == pytest.approx(math.sqrt(2.0 / 16.0), rel=1e-5)
    assert gs_d[3].item() == pytest.approx(0.5, rel=1e-5)
    assert gs_d[4].item() == pytest.approx(0.75, rel=1e-5)
    assert gs_d[5].item() == pytest.approx(1.0, rel=1e-5)
    assert gs_d[6].item() == pytest.approx(1.0, rel=1e-5)

    # Even under AdamW (which is scale-invariant to naive gradient scaling), reparameterized
    # ste_fp16_scale_ratio genuinely damps effective step size on rare rows and locks zero-seen rows at 1.0!
    s_orig = torch.full((7,), 0.5, dtype=torch.float16)
    alpha = nn.Parameter(torch.ones(7, dtype=torch.float32))
    opt = torch.optim.AdamW([alpha], lr=0.01, weight_decay=0.0)
    for _ in range(4):
        opt.zero_grad()
        r = fq_distill.ste_fp16_scale_ratio(alpha, s_orig, lo=0.90, hi=1.10, active_mask=mask_d, grad_scale=gs_d)
        # Uniform linear objective pushing every active ratio upward identically
        loss = (1.10 - r).sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        a_eff = (1.0 + gs_d * (alpha - 1.0)).clamp(0.90, 1.10)
        a_eff = torch.where(mask_d, a_eff, torch.ones_like(a_eff))
    assert float(a_eff[0].item()) == 1.0  # zero-seen strictly frozen
    assert float(a_eff[1].item()) == 1.0  # below soft_min strictly frozen
    assert 1.0 < float(a_eff[2].item()) < float(a_eff[3].item()) < float(a_eff[4].item()) < float(a_eff[5].item())
    assert float(a_eff[5].item()) == pytest.approx(float(a_eff[6].item()), abs=1e-6)

    # Selective plain8 role filter tests
    o_name = "model.layers.3.self_attn.o_proj.weight"
    q_name = "model.layers.3.self_attn.q_proj.weight"
    dn_name = "model.layers.3.mlp.down_proj.weight"
    assert fq_distill.match_plain8_role_filter(o_name, "all", role="attn") is True
    assert fq_distill.match_plain8_role_filter(o_name, "none", role="attn") is False
    assert fq_distill.match_plain8_role_filter(o_name, "o_proj", role="attn") is True
    assert fq_distill.match_plain8_role_filter(q_name, "o_proj", role="attn") is False
    assert fq_distill.match_plain8_role_filter(q_name, "attn", role="attn") is True
    assert fq_distill.match_plain8_role_filter(dn_name, "attn", role="mlp") is False
    assert fq_distill.match_plain8_role_filter(dn_name, "mlp", role="mlp") is True
    assert fq_distill.match_plain8_role_filter(o_name, "*o_proj*,*down_proj*") is True
    assert fq_distill.match_plain8_role_filter(dn_name, "*o_proj*,*down_proj*") is True
    assert fq_distill.match_plain8_role_filter(q_name, "*o_proj*,*down_proj*") is False
    assert fq_distill.match_plain8_role_filter(o_name, "re:layers\\.[0-3]\\.self_attn\\.o_proj") is True
    assert fq_distill.match_plain8_role_filter("model.layers.9.self_attn.o_proj.weight", "re:layers\\.[0-3]\\.self_attn\\.o_proj") is False


# ==================================================================================================
# 4. Tail-Aware Validation Metrics & Symmetry/Flip-Gated Best-Checkpoint Selection
# ==================================================================================================

def test_tail_val_metrics_and_symmetry_flip_gating():
    """Tail validation stats compute exact kl_p99, kl_max, hc_flips, and is_better_val_checkpoint
    enforces rev_kl, hc_flips, and kl_p99 guards cleanly."""
    T, V = 20, 16
    t_logits = torch.zeros((T, V))
    t_logits[:, 0] = 6.0  # exp(6)/(exp(6)+15) = 0.964 > 0.90 on all 20 tokens
    s_logits = t_logits.clone()
    s_logits[0, 1] = 7.0  # flip 1
    s_logits[1, 1] = 8.0  # flip 2

    t_lps = F.log_softmax(t_logits, dim=-1)
    t_vals, t_ids = torch.topk(t_lps, k=V, dim=-1)
    t_tail = torch.zeros((T,))
    _, lf, lr, t1, kl_tok, hcf, hct = fq_distill.symmetric_topk_tail_kl(
        s_logits, t_ids, t_vals, t_tail, rev_weight=0.15, return_per_token=True, hc_threshold=0.90
    )
    assert hct == 20 and hcf == 2
    vm = fq_distill.summarize_val_tail_metrics(
        [kl_tok.numpy()], kl_fwd=float(lf.item()), kl_rev=float(lr.item()), top1=float(t1.item()),
        hc_flips=hcf, hc_total=hct,
    )
    assert vm["hc_flips"] == 2 and vm["hc_total"] == 20 and vm["hc_flip_rate"] == pytest.approx(0.10)
    assert vm["kl_max"] == pytest.approx(float(kl_tok.max().item()), rel=1e-5)
    assert vm["kl_p99"] == pytest.approx(float(np.percentile(kl_tok.numpy(), 99)), rel=1e-5)

    base = {"kl_fwd": 0.020, "kl_rev": 0.022, "kl_p99": 0.25, "hc_flips": 10, "hc_flip_rate": 0.0010}
    best = dict(base)

    # Lower fwd_kl but rev_kl regressed > 0.5% -> rejected
    cand_bad_rev = {"kl_fwd": 0.018, "kl_rev": 0.023, "kl_p99": 0.24, "hc_flips": 8, "hc_flip_rate": 0.0008}
    ok, reasons = fq_distill.is_better_val_checkpoint(cand_bad_rev, best, base, guard_rev_kl=True, rev_kl_tol_pct=0.5)
    assert ok is False and any("rev_kl" in r for r in reasons)

    # Lower fwd_kl and rev_kl ok, but hc_flips increased -> rejected under guard_flips=True
    cand_bad_fl = {"kl_fwd": 0.018, "kl_rev": 0.021, "kl_p99": 0.24, "hc_flips": 12, "hc_flip_rate": 0.0012}
    ok_fl, r_fl = fq_distill.is_better_val_checkpoint(cand_bad_fl, best, base, guard_rev_kl=True, guard_flips=True)
    assert ok_fl is False and any("hc_flips" in r for r in r_fl)

    # kl_p99 spike -> rejected under guard_kl_p99=True
    cand_bad_p99 = {"kl_fwd": 0.018, "kl_rev": 0.021, "kl_p99": 0.30, "hc_flips": 8, "hc_flip_rate": 0.0008}
    ok_p99, r_p99 = fq_distill.is_better_val_checkpoint(
        cand_bad_p99, best, base, guard_rev_kl=True, guard_kl_p99=True, kl_p99_tol_pct=2.0
    )
    assert ok_p99 is False and any("kl_p99" in r for r in r_p99)

    # Clean win passes all guards
    cand_good = {"kl_fwd": 0.018, "kl_rev": 0.021, "kl_p99": 0.24, "hc_flips": 7, "hc_flip_rate": 0.0007}
    ok_good, r_good = fq_distill.is_better_val_checkpoint(
        cand_good, best, base, guard_rev_kl=True, guard_flips=True, guard_kl_p99=True
    )
    assert ok_good is True and r_good == []

    # Composite metric rewards big flip drop even when kl_fwd is slightly flat
    cand_flip_win = {"kl_fwd": 0.0202, "kl_rev": 0.0215, "kl_p99": 0.24, "hc_flips": 5, "hc_flip_rate": 0.0005}
    ok_comp, _ = fq_distill.is_better_val_checkpoint(
        cand_flip_win, best, base, guard_rev_kl=True, guard_flips=True, select_metric="composite"
    )
    assert ok_comp is True


# ==================================================================================================
# 5. fitq eval --dump-flips (Single-GPU + Multi-GPU Sharded Bit-Exact Parity)
# ==================================================================================================

def test_eval_dump_flips_single_and_sharded_bit_exact(tmp_path: Path, monkeypatch):
    """fitq eval --dump-flips emits exact schema sorted by (doc_idx, pos), respects per-sub-domain
    thresholds (0.70 for code_* vs 0.90), matches bit-for-bit across 1-GPU and 2-GPU shards,
    and leaves eval reports 0-bit unchanged when omitted."""
    orig_dir, q_dir = _build_tiny_qwen3_and_fitq(tmp_path, seed=404, weight_noise=0.18, head_boost_scale=35.0)

    eval_jsonl = tmp_path / "flips_eval.jsonl"
    recs = [
        {"category": "code", "sub_domain": "code_gen", "text": f"def fn_{i}(x): return x + {i}  # " + ("abc " * 12)}
        for i in range(4)
    ] + [
        {"category": "stem", "sub_domain": "stem_math", "text": f"Theorem {i}: " + ("x^2 + 1 = 0; " * 10)}
        for i in range(4)
    ]
    eval_jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(fq_shards, "_default_worker_device_and_env", lambda gid: ("cpu", {"CUDA_VISIBLE_DEVICES": ""}))
    monkeypatch.setattr(fq_shards, "query_min_free_vram_bytes", lambda gpu_ids: 0)

    tok = _SimpleByteTok()
    flips_1 = tmp_path / "flips_single.jsonl"
    flips_2 = tmp_path / "flips_sharded.jsonl"

    rep_no_dump = fq_eval.evaluate_checkpoint(
        orig_dir, q_dir, [str(eval_jsonl)], rows=8, seq_len=48, batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, teacher_noise=False, quiet=True,
    )
    rep_1 = fq_eval.evaluate_checkpoint(
        orig_dir, q_dir, [str(eval_jsonl)], rows=8, seq_len=48, batch_size=2,
        device="cpu", dtype="bf16", tokenizer=tok, teacher_noise=False, quiet=True,
        dump_flips=flips_1,
    )
    rep_2 = fq_eval.evaluate_checkpoint(
        orig_dir, q_dir, [str(eval_jsonl)], rows=8, seq_len=48, batch_size=2,
        device="auto", gpus="0,1", dtype="bf16", tokenizer=tok, teacher_noise=False, quiet=True,
        shard_tmp_dir=tmp_path / "shards_tmp", dump_flips=flips_2,
    )

    # Zero-overhead / 0-bit unchanged report metrics when --dump-flips is omitted vs enabled
    assert rep_no_dump["metrics"] == rep_1["metrics"] == rep_2["metrics"]
    assert rep_no_dump["by_domain"] == rep_1["by_domain"] == rep_2["by_domain"]

    # Byte-for-byte identical JSONL between single-process and 2-shard worker merge!
    raw_1 = flips_1.read_text(encoding="utf-8")
    raw_2 = flips_2.read_text(encoding="utf-8")
    assert raw_1 == raw_2

    lines = [json.loads(ln) for ln in raw_1.splitlines() if ln.strip()]
    # Ensure we actually observed flips (with head_boost=6.0 and weight_noise=0.18)
    expected_flips = sum(int(sd["hc_flips"]) for sd in rep_1["by_sub_domain"].values())
    assert len(lines) == expected_flips and len(lines) > 0

    req_keys = {
        "doc_idx", "domain", "sub_domain", "pos", "hc_threshold",
        "teacher_p1", "teacher_margin", "quant_margin", "kl", "rev_kl",
        "teacher_top1", "quant_top1",
    }
    coords = []
    for rec in lines:
        assert set(rec.keys()) == req_keys
        coords.append((rec["doc_idx"], rec["pos"]))
        assert rec["teacher_p1"] >= rec["hc_threshold"] - 1e-6
        assert rec["teacher_top1"] != rec["quant_top1"]
        assert rec["teacher_margin"] > 0.0
        assert rec["kl"] >= 0.0 and rec["rev_kl"] >= 0.0
        if rec["sub_domain"] == "code_gen":
            assert rec["hc_threshold"] == pytest.approx(0.70, abs=1e-5)
        elif rec["sub_domain"] == "stem_math":
            assert rec["hc_threshold"] == pytest.approx(0.90, abs=1e-5)
    assert coords == sorted(coords)


# ==================================================================================================
# 6. fitq eval-compare: High-Confidence Flip & Tail KL Paired Deltas
# ==================================================================================================

def test_eval_compare_hc_flips_and_tail_kl_deltas():
    """compare_eval_reports and format_compare_report compute exact global + per-domain + per-subdomain
    hc_flips and tail_kl deltas while preserving backward compatibility and strict validation."""
    base_rows = [
        {"row": i, "domain": "tools" if i < 4 else "code", "sub_domain": "tools_single" if i < 4 else "code_gen",
         "tokens": 100, "kl_mean": 0.04, "rev_kl": 0.05}
        for i in range(8)
    ]
    cand_rows = [
        {**r, "domain": "agentic" if r["domain"] == "tools" else "code", "kl_mean": 0.032, "rev_kl": 0.045}
        for r in base_rows
    ]
    base_rep = {
        "format": "fitq-eval/1",
        "score_tokens_mode": "auto",
        "text": {"trimmed_ids_sha256": "1" * 64, "rows": 8},
        "metrics": {
            "kl_mean": 0.04, "kl_p99": 0.40, "kl_max": 3.0,
            "rev_kl_mean": 0.05, "rev_kl_p99": 0.50, "rev_kl_max": 4.0,
            "hc_threshold": 0.90, "hc_total": 500, "hc_flips": 20, "hc_flip_rate": 0.04,
        },
        "by_domain": {
            "tools": {"kl_p99": 0.45, "kl_max": 3.0, "hc_total": 250, "hc_flips": 14, "hc_flip_rate": 14 / 250},
            "code": {"kl_p99": 0.35, "kl_max": 2.0, "hc_total": 250, "hc_flips": 6, "hc_flip_rate": 6 / 250},
        },
        "by_sub_domain": {
            "tools_single": {"hc_total": 250, "hc_flips": 14, "hc_flip_rate": 14 / 250},
            "code_gen": {"hc_total": 250, "hc_flips": 6, "hc_flip_rate": 6 / 250},
        },
        "per_row": base_rows,
    }
    cand_rep = {
        "format": "fitq-eval/1",
        "score_tokens_mode": "auto",
        "text": {"trimmed_ids_sha256": "1" * 64, "rows": 8},
        "metrics": {
            "kl_mean": 0.032, "kl_p99": 0.30, "kl_max": 2.1,
            "rev_kl_mean": 0.045, "rev_kl_p99": 0.42, "rev_kl_max": 3.2,
            "hc_threshold": 0.90, "hc_total": 500, "hc_flips": 12, "hc_flip_rate": 0.024,
        },
        "by_domain": {
            "agentic": {"kl_p99": 0.32, "kl_max": 2.1, "hc_total": 250, "hc_flips": 8, "hc_flip_rate": 8 / 250},
            "code": {"kl_p99": 0.28, "kl_max": 1.6, "hc_total": 250, "hc_flips": 4, "hc_flip_rate": 4 / 250},
        },
        "by_sub_domain": {
            "tools_single": {"hc_total": 250, "hc_flips": 8, "hc_flip_rate": 8 / 250},
            "code_gen": {"hc_total": 250, "hc_flips": 4, "hc_flip_rate": 4 / 250},
        },
        "per_row": cand_rows,
    }

    cmp = compare_eval_reports(base_rep, cand_rep, n_boot=200, seed=0)
    assert cmp["domain_alias_mapped"] is True
    assert cmp["hc_flips"]["base_flips"] == 20
    assert cmp["hc_flips"]["cand_flips"] == 12
    assert cmp["hc_flips"]["delta_flips"] == -8
    assert cmp["hc_flips"]["delta_flips_pct"] == pytest.approx(-40.0)
    assert cmp["hc_flips"]["delta_rate"] == pytest.approx(-0.016)
    assert cmp["tail_kl"]["kl_p99"]["delta_pct"] == pytest.approx(-25.0)
    assert cmp["tail_kl"]["kl_max"]["delta_pct"] == pytest.approx(-30.0)
    assert cmp["by_domain"]["agentic"]["hc_flips"]["delta_flips"] == -6
    assert cmp["by_domain"]["code"]["hc_flips"]["delta_flips"] == -2
    assert cmp["by_sub_domain"]["tools_single"]["hc_flips"]["delta_flips"] == -6

    txt = format_compare_report(cmp)
    assert "Tail KL p99:" in txt
    assert "Tail KL max:" in txt
    assert "HC Flips:" in txt
    assert "14->8 (-6)" in txt

    # Minimal report without metrics omits tail_kl / hc_flips cleanly
    min_b = {"format": "fitq-eval/1", "text": {"trimmed_ids_sha256": "2" * 64}, "per_row": base_rows[:4]}
    min_c = {"format": "fitq-eval/1", "text": {"trimmed_ids_sha256": "2" * 64}, "per_row": base_rows[:4]}
    cmp_min = compare_eval_reports(min_b, min_c, n_boot=100, seed=0)
    assert "hc_flips" not in cmp_min and "tail_kl" not in cmp_min


# ==================================================================================================
# 7. End-to-End Promotion Gate (PROMOTE vs HOLD), Post-Eval Workflow & CLI Contract
# ==================================================================================================

def test_promotion_gate_promote_vs_hold_and_post_eval_workflow(tmp_path: Path, monkeypatch):
    """evaluate_promotion_gate enforces verify PASS, pooled KL improvement, rev_kl tolerance,
    and hc_flips non-regression; run_post_distill_promotion writes paired reports end-to-end."""

    def _mk_eval(kl: float, rkl: float, flips: int, p99: float, kmax: float) -> dict:
        return {
            "format": "fitq-eval/1",
            "score_tokens_mode": "auto",
            "text": {"trimmed_ids_sha256": "f" * 64, "rows": 4},
            "metrics": {
                "kl_mean": kl, "kl_p99": p99, "kl_max": kmax,
                "rev_kl_mean": rkl, "hc_threshold": 0.90,
                "hc_total": 1000, "hc_flips": flips, "hc_flip_rate": flips / 1000.0,
            },
            "per_row": [
                {"row": i, "domain": "code", "tokens": 250, "kl_mean": kl, "rev_kl": rkl}
                for i in range(4)
            ],
        }

    base_ev = _mk_eval(0.025, 0.028, 30, 0.30, 3.0)
    good_ev = _mk_eval(0.020, 0.027, 22, 0.25, 2.4)
    bad_rev_ev = _mk_eval(0.020, 0.030, 22, 0.25, 2.4)    # rev_kl +7.14% > 0.5%
    bad_flip_ev = _mk_eval(0.020, 0.027, 34, 0.25, 2.4)   # flips +4
    bad_kl_ev = _mk_eval(0.026, 0.027, 22, 0.25, 2.4)     # kl regressed

    receipt_ok = {"ok": True, "weights_sha256": "abc123" + "0" * 58}
    receipt_bad = {"ok": False, "weights_sha256": "abc123" + "0" * 58}

    cmp_good = compare_eval_reports(base_ev, good_ev, n_boot=100, seed=0)
    p_ok = fq_promote.evaluate_promotion_gate(verify_receipt=receipt_ok, compare_report=cmp_good)
    assert p_ok["decision"] == "PROMOTE" and p_ok["promote"] is True and p_ok["failed_checks"] == []
    assert "PROMOTE" in fq_promote.format_promotion_report(p_ok)

    # Verify fail -> HOLD
    p_vfail = fq_promote.evaluate_promotion_gate(verify_receipt=receipt_bad, compare_report=cmp_good)
    assert p_vfail["decision"] == "HOLD" and "verify_pass" in p_vfail["failed_checks"]

    # Reverse KL regress -> HOLD
    cmp_rev = compare_eval_reports(base_ev, bad_rev_ev, n_boot=100, seed=0)
    p_rfail = fq_promote.evaluate_promotion_gate(
        verify_receipt=receipt_ok, compare_report=cmp_rev, max_rev_kl_regress_pct=0.5
    )
    assert p_rfail["decision"] == "HOLD" and "rev_kl_nonregressed" in p_rfail["failed_checks"]

    # Flip regress -> HOLD when require_flip_nonregress=True, PROMOTE when False
    cmp_fl = compare_eval_reports(base_ev, bad_flip_ev, n_boot=100, seed=0)
    p_fl_hold = fq_promote.evaluate_promotion_gate(
        verify_receipt=receipt_ok, compare_report=cmp_fl, require_flip_nonregress=True
    )
    assert p_fl_hold["decision"] == "HOLD" and "hc_flips_nonregressed" in p_fl_hold["failed_checks"]
    p_fl_allow = fq_promote.evaluate_promotion_gate(
        verify_receipt=receipt_ok, compare_report=cmp_fl, require_flip_nonregress=False
    )
    assert p_fl_allow["decision"] == "PROMOTE"

    # Pooled KL regress -> HOLD
    cmp_kl = compare_eval_reports(base_ev, bad_kl_ev, n_boot=100, seed=0)
    p_kl_hold = fq_promote.evaluate_promotion_gate(verify_receipt=receipt_ok, compare_report=cmp_kl)
    assert p_kl_hold["decision"] == "HOLD" and "pooled_kl_improved" in p_kl_hold["failed_checks"]

    # Real CPU end-to-end run_post_distill_promotion comparing noisier baseline vs cleaner candidate!
    orig_dir, q_base = _build_tiny_qwen3_and_fitq(tmp_path, seed=505, weight_noise=0.16, head_boost_scale=35.0)
    _, q_cand = _build_tiny_qwen3_and_fitq(tmp_path, seed=505, weight_noise=0.02, head_boost_scale=35.0)

    eval_txt = tmp_path / "promo_eval.jsonl"
    eval_txt.write_text(
        "\n".join(
            json.dumps({"category": "code" if i < 2 else "stem", "text": f"Sample doc {i}: " + ("token_seq " * 14)})
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    # Run real evaluate_checkpoint on CPU with --eval-args
    promo_out = tmp_path / "custom_promo.json"
    from fitq import eval_text as fq_eval_text
    from fitq.text import ingest as fq_ingest
    tok = _SimpleByteTok()
    monkeypatch.setattr(fq_ingest, "_load_tokenizer", lambda *a, **kw: tok)
    monkeypatch.setattr(fq_eval_text, "_load_tokenizer", lambda *a, **kw: tok)
    monkeypatch.setattr(fq_eval, "_load_tokenizer", lambda *a, **kw: tok)
    promo_res = fq_promote.run_post_distill_promotion(
        orig_model=orig_dir,
        quant_in=q_base,
        quant_out=q_cand,
        verify_receipt=receipt_ok,
        default_device="cpu",
        eval_text=[str(eval_txt)],
        eval_args="--rows 4 --seq-len 32 --batch-size 2 --no-teacher-noise --dtype bf16",
        promote_out=promo_out,
    )

    assert promo_res["decision"] == "PROMOTE"
    assert promo_out.is_file()
    assert (q_cand / "eval_baseline.json").is_file()
    assert (q_cand / "eval_candidate.json").is_file()
    assert (q_cand / "flips_baseline.jsonl").is_file()
    assert (q_cand / "flips_candidate.jsonl").is_file()
    assert (q_cand / "eval_compare.json").is_file()


def test_distill_and_eval_cli_new_flags_and_public_contract():
    """New flags parse cleanly with backward-compatible defaults and zero forbidden words in --help."""
    ap = fq_distill.parser()
    a_def = ap.parse_args(["--orig", "/tmp/o", "--quant-in", "/tmp/i", "--quant-out", "/tmp/out"])
    assert a_def.margin_weight == pytest.approx(0.0)
    assert a_def.margin_p_thresh == pytest.approx(0.85)
    assert a_def.margin_gamma == pytest.approx(0.95)
    assert a_def.router_kl_weight == pytest.approx(0.0)
    assert a_def.head_freq_damp is False
    assert a_def.head_soft_min_count == 2
    assert a_def.plain8_role_filter == "all"
    assert a_def.guard_rev_kl is True
    assert a_def.guard_flips is False
    assert a_def.eval_after is False
    assert a_def.require_flip_nonregress is True

    # Alias --margin-margin-gamma works identically to --margin-gamma
    a_alias = ap.parse_args([
        "--orig", "/tmp/o", "--quant-in", "/tmp/i", "--quant-out", "/tmp/out",
        "--margin-weight", "0.05", "--margin-margin-gamma", "1.0",
        "--router-kl-weight", "0.02", "--head-freq-damp", "--plain8-role-filter", "o_proj",
        "--guard-flips", "--eval-after", "--no-require-flip-nonregress",
    ])
    assert a_alias.margin_weight == pytest.approx(0.05)
    assert a_alias.margin_gamma == pytest.approx(1.0)
    assert a_alias.router_kl_weight == pytest.approx(0.02)
    assert a_alias.head_freq_damp is True
    assert a_alias.plain8_role_filter == "o_proj"
    assert a_alias.guard_flips is True
    assert a_alias.eval_after is True
    assert a_alias.require_flip_nonregress is False

    for sub in ("--help", "distill", "eval", "eval-compare"):
        cmd = [sys.executable, "-m", "fitq", sub] if sub == "--help" else [sys.executable, "-m", "fitq", sub, "--help"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0
        assert "heal" not in r.stdout.lower()


def test_run_distill_e2e_cpu_margin_plain8_filter_head_damp_and_eval_after(tmp_path: Path, monkeypatch):
    """Full end-to-end CPU run_distill with --margin-weight, --head-freq-damp, --train-plain8
    --plain8-role-filter o_proj, tail validation, mandatory fitq verify, and --eval-after promotion."""
    orig_dir, q_in = _build_tiny_qwen3_and_fitq(tmp_path, seed=606, weight_noise=0.14, head_boost_scale=30.0)
    q_out = tmp_path / "q_refined"

    corpus = tmp_path / "tiny_corpus.jsonl"
    recs = [
        {"category": "code" if i % 2 == 0 else "stem", "text": f"Doc {i}: " + ("alpha beta gamma delta " * 30)}
        for i in range(16)
    ]
    corpus.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    eval_txt = tmp_path / "tiny_eval.jsonl"
    eval_txt.write_text("\n".join(json.dumps(r) for r in recs[:4]) + "\n", encoding="utf-8")

    from fitq import eval_text as fq_eval_text
    from fitq.text import ingest as fq_ingest
    tok = _SimpleByteTok()
    monkeypatch.setattr(fq_ingest, "_load_tokenizer", lambda *a, **kw: tok)
    monkeypatch.setattr(fq_eval_text, "_load_tokenizer", lambda *a, **kw: tok)
    monkeypatch.setattr(fq_eval, "_load_tokenizer", lambda *a, **kw: tok)

    # Also ensure lm_head is plain8 so --head-freq-damp exercises the head_alpha path end-to-end!
    # In _build_tiny_qwen3_and_fitq, lm_head is exact; exercise o_proj plain8 QAT + margin + eval-after here.
    ap = fq_distill.parser()
    args = ap.parse_args([
        "--orig", str(orig_dir),
        "--quant-in", str(q_in),
        "--quant-out", str(q_out),
        "--corpus", str(corpus),
        "--device", "cpu",
        "--dataset-cache", str(tmp_path / "ds.pt"),
        "--teacher-cache", str(tmp_path / "teacher.pt"),
        "--train-4k", "4",
        "--train-long", "0",
        "--val-4k", "2",
        "--val-long", "0",
        "--seq-4k", "32",
        "--seq-long", "64",
        "--topk", "16",
        "--jl-dim", "16",
        "--milestones", "0",
        "--epochs", "1",
        "--grad-accum", "2",
        "--eval-every", "1",
        "--margin-weight", "0.05",
        "--margin-p-thresh", "0.85",
        "--margin-gamma", "0.95",
        "--head-freq-damp",
        "--head-soft-min-count", "2",
        "--train-plain8",
        "--plain8-role-filter", "o_proj",
        "--guard-rev-kl",
        "--force-write",
        "--eval-after",
        "--eval-text", str(eval_txt),
        "--eval-args", "--rows 4 --seq-len 32 --batch-size 2 --no-teacher-noise --dtype bf16",
    ])

    summary = fq_distill.run_distill(args)
    assert summary["updated_plain8"] == 2  # exactly the 2 o_proj layers across 2 decoder layers!
    assert "kl_p99" in summary["val_before"] and "hc_flips" in summary["val_before"]
    assert "kl_p99" in summary["val_after"] and "hc_flips" in summary["val_after"]
    assert "promotion" in summary and summary["promotion"]["decision"] in ("PROMOTE", "HOLD")
    assert (q_out / "distill_summary.json").is_file()
    assert (q_out / "promotion_report.json").is_file()
    assert (q_out / "eval_baseline.json").is_file()
    assert (q_out / "eval_candidate.json").is_file()
    assert (q_out / "eval_compare.json").is_file()
    assert (q_out / "flips_baseline.jsonl").is_file()
    assert (q_out / "flips_candidate.jsonl").is_file()


# ==================================================================================================
# 8. Pass 2 Upgrades: Danger-Zone Margin, Active Norm, Tail-KL Focal, Mining, Router Margin,
#    PR #28 Safety Blockers, SWA Soup / Patience, Flip Lifecycle Diff, and --recipe Presets
# ==================================================================================================

def test_pass2_danger_zone_margin_active_norm_and_tail_kl_focal():
    """Danger-zone weighting gives flipped tokens >10x stronger grad than safe high-margin drops,
    active-violation norm resists 2000-token dilution, and kl_focal_beta boosts tail KL gradients."""
    V = 16
    # Token 0: flipped (Delta_T = 3.0 -> Delta_Q = -0.5, violation = 0.95*3 - (-0.5) = 3.35)
    # Token 1: harmless high-margin drop with IDENTICAL violation (Delta_T = 14.0 -> Delta_Q = 9.95, viol = 3.35!)
    # Tokens 2..2001: 2,000 safe high-confidence tokens (zero violation)
    T = 2002
    t_logits = torch.full((T, V), -4.0)
    t_logits[:, 0] = 6.0
    t_logits[:, 1] = 1.0  # safe tokens: Delta_T = 5.0
    t_logits[0, 0] = 4.0
    t_logits[0, 1] = 1.0  # Delta_T = 3.0
    t_logits[1, 0] = 15.0
    t_logits[1, 1] = 1.0  # Delta_T = 14.0

    t_lps = F.log_softmax(t_logits, dim=-1)
    t_vals, t_ids = torch.topk(t_lps, k=V, dim=-1)
    t_tail = torch.zeros((T,))

    s_logits = t_logits.clone()
    s_logits[0, 1] = s_logits[0, 0] + 0.5   # Delta_Q = -0.5 (flipped! viol = 2.85 - (-0.5) = 3.35)
    s_logits[1, 1] = s_logits[1, 0] - 9.95  # Delta_Q = +9.95 (safe! viol = 13.30 - 9.95 = 3.35)

    # Active norm + danger boost vs old hc norm
    s_act = s_logits.clone().requires_grad_(True)
    loss_act, hc_cnt, act_cnt = fq_distill.focal_margin_hinge_loss(
        s_act, t_ids, t_vals, p_thresh=0.85, gamma=0.95,
        norm_mode="active", min_active_denom=16.0, danger_margin=2.5, danger_boost=12.0, danger_temp=0.75,
        return_active_count=True,
    )
    assert hc_cnt == 2002 and act_cnt == 2
    loss_act.backward()
    g_flip = float(s_act.grad[0, 0].abs().item())
    g_safe = float(s_act.grad[1, 0].abs().item())
    assert g_flip / g_safe > 10.0, f"Expected >10x danger-zone ratio, got {g_flip / g_safe:.2f}x"

    # Compare against old hc-norm unboosted gradient (dilution check: >50x stronger on active flip!)
    s_old = s_logits.clone().requires_grad_(True)
    loss_old, _ = fq_distill.focal_margin_hinge_loss(
        s_old, t_ids, t_vals, p_thresh=0.85, gamma=0.95, norm_mode="hc", danger_boost=0.0
    )
    loss_old.backward()
    g_flip_old = float(s_old.grad[0, 0].abs().item())
    assert g_flip / g_flip_old > 100.0

    # Tail-KL focal reweighting boosts high-KL token gradient while keeping unweighted kl_fwd/kl_rev identical
    s_kl_base = s_logits[:10].clone().requires_grad_(True)
    l0, f0, r0, _ = fq_distill.symmetric_topk_tail_kl(s_kl_base, t_ids[:10], t_vals[:10], t_tail[:10], rev_weight=0.15, kl_focal_beta=0.0)
    l0.backward()
    g0_tail = float(s_kl_base.grad[0].abs().sum().item())

    s_kl_foc = s_logits[:10].clone().requires_grad_(True)
    l1, f1, r1, _ = fq_distill.symmetric_topk_tail_kl(s_kl_foc, t_ids[:10], t_vals[:10], t_tail[:10], rev_weight=0.15, kl_focal_beta=2.5)
    l1.backward()
    g1_tail = float(s_kl_foc.grad[0].abs().sum().item())
    assert float(f1.item()) == pytest.approx(float(f0.item()), rel=1e-6)
    assert float(r1.item()) == pytest.approx(float(r0.item()), rel=1e-6)
    assert g1_tail > g0_tail * 2.0  # tail token gets strongly amplified focus


def test_pass2_stage0_hard_row_curriculum_mining():
    """build_curriculum_schedule ranks flip-bearing rows #1, oversamples them interleaved with anchors,
    and never touches validation rows."""
    train_items = [("4k", i) for i in range(10)]
    scores = {
        ("4k", i): {"hc_flips": 0, "kl_p99": 0.1 + 0.01 * i, "kl_fwd": 0.01 + 0.001 * i}
        for i in range(10)
    }
    scores[("4k", 3)] = {"hc_flips": 4, "kl_p99": 0.05, "kl_fwd": 0.005}  # flips beat high kl_p99!
    scores[("4k", 7)] = {"hc_flips": 2, "kl_p99": 0.08, "kl_fwd": 0.006}

    sched, info = fq_distill.build_curriculum_schedule(train_items, scores, hard_top_frac=0.30, hard_oversample=2, seed=7)
    assert info["flip_rows"] == 2
    assert info["total_train_flips"] == 6
    assert info["n_hard_selected"] == 3
    assert info["scheduled_rows"] == 3 * 2 + 7  # 13 rows total
    # Rows 3 and 7 (flip-bearing) and row 9 (highest tail KL) must appear twice; clean anchors once
    assert sched.count(("4k", 3)) == 2
    assert sched.count(("4k", 7)) == 2
    assert sched.count(("4k", 9)) == 2
    assert sched.count(("4k", 0)) == 1
    assert set(sched) == set(train_items)


def test_pass2_router_active_mask_and_topk_boundary_margin():
    """router_logit_kl_loss emits strictly 0 gradient on masked padding tokens and penalizes
    collapsed top-k vs (k+1) expert margins in both full and top-K packed modes."""
    T, E = 6, 8
    t_logits = torch.zeros((T, E))
    # Teacher top-2 experts are 0 (3.0) and 1 (2.0); hardest inactive is 2 (0.0) -> m_T = 2.0
    t_logits[:, 0] = 3.0
    t_logits[:, 1] = 2.0
    t_logits[:, 2:] = 0.0

    # Student matches teacher on active tokens 0..2, collapses top-2 boundary on token 1,
    # and has huge garbage drift on PADDING tokens 3..5
    s_logits = t_logits.clone()
    s_logits[1, 2] = 2.6  # inactive expert 2 invades top-2! (m_S = 2.0 - 2.6 = -0.6)
    s_logits[3:, 5] = 9.0  # huge error on padding tokens
    s_logits.requires_grad_(True)

    mask = torch.tensor([True, True, True, False, False, False])
    loss = fq_distill.router_logit_kl_loss(
        s_logits, t_logits, mask=mask, kl_weight=0.0, router_margin_weight=1.0, router_top_k=2, router_margin_gamma=0.9
    )
    assert float(loss.item()) > 0.0
    loss.backward()
    # Padding tokens 3..5 MUST have strictly 0 gradient!
    assert float(s_logits.grad[3:].abs().sum().item()) == 0.0
    # Active token 1 pushes weakest active expert (1) UP and invading expert (2) DOWN
    assert float(s_logits.grad[1, 1].item()) < 0.0
    assert float(s_logits.grad[1, 2].item()) > 0.0

    # Top-K packed mode (E=40 > router_topk=12) also computes exact top-k boundary margin
    t_big = torch.zeros((4, 40))
    t_big[:, 0] = 4.0
    t_big[:, 1] = 3.0
    t_big[:, 2] = 1.0
    ref_big = fq_distill.pack_teacher_router_ref(t_big, router_topk=12)
    s_big = t_big.clone()
    s_big[:, 2] = 3.5  # invading expert
    s_big.requires_grad_(True)
    loss_big = fq_distill.router_logit_kl_loss(
        s_big, ref_big, kl_weight=0.5, router_margin_weight=1.0, router_top_k=2
    )
    loss_big.backward()
    assert float(loss_big.item()) > 0.0 and float(s_big.grad[:, 2].sum().item()) > 0.0


def test_pass2_pr28_safety_blockers_fixed(tmp_path: Path):
    """Verifies all 5 PR #28 blockers: generic classify_exact_param, autograd_patches() restore,
    safe non-destructive patch_fitq_model, collision-free cache paths, and non-PLE ple_ctx."""
    import fitq.convert.a8 as a8_mod
    import fitq.convert.runtime.compat as compat_mod
    from fitq.convert.runner import ple_ctx

    # 1. Generic classify_exact_param using HxFile entry metadata (zero hardcoded model-family names)
    assert fq_distill.classify_exact_param("model.layers.0.input_layernorm.weight", {"role": "norms", "shape": [256]}) == ("exact_control", 0.05)
    assert fq_distill.classify_exact_param("model.layers.0.custom_block.gate.weight", {"role": "router", "shape": [64, 256]}) == ("exact_control", 0.05)
    assert fq_distill.classify_exact_param("model.layers.0.ssm.custom_vec", {"role": "ssm", "shape": [128]}) == ("exact_control", 0.05)
    assert fq_distill.classify_exact_param("model.layers.0.self_attn.o_proj.weight", {"role": "attn", "shape": [256, 256]}) == ("exact_dense", 0.20)
    assert fq_distill.classify_exact_param("model.layers.0.mlp.shared_expert.down_proj.weight", {"role": "shared", "shape": [256, 512]}) == ("exact_dense", 0.25)
    assert fq_distill.classify_exact_param("visual.blocks.0.norm.weight", {"role": "visual", "shape": [256]}) == (None, 0.0)
    assert fq_distill.classify_exact_param("lm_head.weight", {"role": "head", "shape": [1024, 256]}) == (None, 0.0)
    assert fq_distill.classify_exact_param("lm_head.weight", {"role": "head", "shape": [1024, 256]}, allow_exact_head=True) == ("exact_dense", 0.25)

    # 2. autograd_patches() restores originals on normal exit AND on exception
    orig_a8 = a8_mod.quantize_activation_a8
    orig_mm = compat_mod.mm_f32
    with fq_distill.autograd_patches():
        assert a8_mod.quantize_activation_a8 is not orig_a8
        assert compat_mod.mm_f32 is not orig_mm
    assert a8_mod.quantize_activation_a8 is orig_a8
    assert compat_mod.mm_f32 is orig_mm

    with pytest.raises(RuntimeError, match="boom"):
        with fq_distill.autograd_patches():
            assert a8_mod.quantize_activation_a8 is not orig_a8
            raise RuntimeError("boom")
    assert a8_mod.quantize_activation_a8 is orig_a8
    assert compat_mod.mm_f32 is orig_mm

    # 3. Safe non-destructive patch_fitq_model: refuses src==dst, refuses non-empty non-FITQ dir, keeps unrelated files
    orig_dir, q_src = _build_tiny_qwen3_and_fitq(tmp_path, seed=707, weight_noise=0.05)
    with pytest.raises(ValueError, match="same path"):
        fq_distill.patch_fitq_model(q_src, q_src, exact_updates={}, srow_updates={}, plain8_u8_updates={})

    user_dir = tmp_path / "user_important_dir"
    user_dir.mkdir()
    keep_file = user_dir / "keep_me.txt"
    keep_file.write_text("precious", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty directory"):
        fq_distill.patch_fitq_model(q_src, user_dir, exact_updates={}, srow_updates={}, plain8_u8_updates={})
    assert keep_file.read_text(encoding="utf-8") == "precious"

    # With overwrite=True it writes FITQ files WITHOUT deleting unrelated keep_me.txt!
    receipt = fq_distill.patch_fitq_model(
        q_src, user_dir, exact_updates={}, srow_updates={}, plain8_u8_updates={}, overwrite=True
    )
    assert receipt["ok"] is True
    assert keep_file.read_text(encoding="utf-8") == "precious"

    # 4. Collision-free default cache paths (and fallback when shm lacks headroom)
    ds_a, tc_a = fq_distill.resolve_distill_cache_paths(
        orig_model=orig_dir, quant_out=tmp_path / "out_a", corpus_path=orig_dir / "config.json",
        dataset_cache=None, teacher_cache=None, cache_spec={"seq_4k": 4096},
        shm_root=tmp_path / "nonexistent_shm",
    )
    ds_b, tc_b = fq_distill.resolve_distill_cache_paths(
        orig_model=orig_dir, quant_out=tmp_path / "out_b", corpus_path=orig_dir / "config.json",
        dataset_cache=None, teacher_cache=None, cache_spec={"seq_4k": 2048},
        shm_root=tmp_path / "nonexistent_shm",
    )
    assert ds_a != ds_b and tc_a != tc_b
    assert "fitq_distill_cache_" in str(ds_a.parent)

    # 5. Non-PLE arch works cleanly with ple_ctx (no AttributeError on missing ple_cache)
    class _NoPleArch:
        pass

    with ple_ctx(_NoPleArch(), [0, 1], torch.zeros((2, 4), dtype=torch.long)):
        pass


def test_pass2_swa_soup_averaging_and_patience_early_stop(tmp_path: Path, monkeypatch):
    """average_param_snapshots computes exact uniform soup; run_distill honors --patience early stop
    and --swa-top-k without requiring arch.ple_cache."""
    s1 = [torch.tensor([1.0, 2.0], dtype=torch.float32), torch.tensor([10.0], dtype=torch.bfloat16)]
    s2 = [torch.tensor([3.0, 4.0], dtype=torch.float32), torch.tensor([14.0], dtype=torch.bfloat16)]
    s3 = [torch.tensor([5.0, 6.0], dtype=torch.float32), torch.tensor([18.0], dtype=torch.bfloat16)]
    soup = fq_distill.average_param_snapshots([s1, s2, s3])
    assert torch.allclose(soup[0], torch.tensor([3.0, 4.0]))
    assert soup[1].dtype == torch.bfloat16 and float(soup[1].float().item()) == pytest.approx(14.0)

    # End-to-end patience=1 early stop + non-PLE arch (strip ple_cache attribute explicitly!) + hard-row mining
    orig_dir, q_in = _build_tiny_qwen3_and_fitq(tmp_path, seed=808, weight_noise=0.12, head_boost_scale=25.0)
    q_out = tmp_path / "q_early"
    corpus = tmp_path / "c.jsonl"
    recs = [{"category": "code", "text": f"Row {i}: " + ("abc def ghi " * 25)} for i in range(12)]
    corpus.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    from fitq.text import ingest as fq_ingest
    tok = _SimpleByteTok()
    monkeypatch.setattr(fq_ingest, "_load_tokenizer", lambda *a, **kw: tok)

    # Set LR=0 so validation never improves -> patience=1 must trigger early stop!
    ap = fq_distill.parser()
    args = ap.parse_args([
        "--orig", str(orig_dir),
        "--quant-in", str(q_in),
        "--quant-out", str(q_out),
        "--corpus", str(corpus),
        "--device", "cpu",
        "--train-4k", "6", "--train-long", "0", "--val-4k", "2", "--val-long", "0",
        "--seq-4k", "24", "--seq-long", "32", "--topk", "16", "--jl-dim", "16", "--milestones", "0",
        "--epochs", "1", "--grad-accum", "1", "--eval-every", "1",
        "--lr-srow-dense", "0.0", "--lr-exact-control", "0.0", "--lr-exact-dense", "0.0",
        "--mine-hard-rows", "--hard-top-frac", "0.33", "--hard-oversample", "2",
        "--patience", "1", "--swa-top-k", "3", "--force-write",
    ])
    summary = fq_distill.run_distill(args)
    assert summary["stopped_early"] is True
    assert "curriculum_mining" in summary and summary["curriculum_mining"]["scheduled_rows"] > 6


def test_pass2_flip_lifecycle_diff_cli_and_promotion(tmp_path: Path, capsys):
    """compare_flip_dumps joins baseline & candidate flip dumps on (doc_idx, pos), reports
    resolved/persisted/introduced counts + domain/pos buckets, and integrates with eval-compare & promotion."""
    from fitq.cli import main as cli_main
    from fitq.eval_compare import compare_flip_dumps

    f_base = tmp_path / "base_flips.jsonl"
    f_cand = tmp_path / "cand_flips.jsonl"
    base_recs = [
        {"doc_idx": 0, "domain": "tools", "sub_domain": "tools_single", "pos": 100, "quant_margin": -0.8, "kl": 2.0},
        {"doc_idx": 0, "domain": "tools", "sub_domain": "tools_single", "pos": 2500, "quant_margin": -1.2, "kl": 2.5},
        {"doc_idx": 1, "domain": "code", "sub_domain": "code_gen", "pos": 5000, "quant_margin": -0.5, "kl": 1.4},
    ]
    cand_recs = [
        # (0, 100) resolved!
        {"doc_idx": 0, "domain": "agentic", "sub_domain": "tools_single", "pos": 2500, "quant_margin": -0.4, "kl": 1.5},  # persisted (+0.8 margin gain!)
        # (1, 5000) resolved!
        {"doc_idx": 2, "domain": "long_context", "sub_domain": "long_papers", "pos": 10000, "quant_margin": -0.3, "kl": 1.1},  # introduced!
    ]
    f_base.write_text("\n".join(json.dumps(r) for r in base_recs) + "\n", encoding="utf-8")
    f_cand.write_text("\n".join(json.dumps(r) for r in cand_recs) + "\n", encoding="utf-8")

    lc = compare_flip_dumps(f_base, f_cand)
    assert lc["base_count"] == 3
    assert lc["cand_count"] == 2
    assert lc["net_delta"] == -1
    assert lc["resolved_flips"] == 2
    assert lc["persisted_flips"] == 1
    assert lc["introduced_flips"] == 1
    assert lc["persisted_mean_margin_delta"] == pytest.approx(0.8, abs=1e-6)
    assert lc["persisted_mean_kl_delta"] == pytest.approx(-1.0, abs=1e-6)
    # Canonical domain mapping aligns 'tools' -> 'agentic'
    assert lc["by_domain"]["agentic"]["resolved"] == 1 and lc["by_domain"]["agentic"]["persisted"] == 1
    assert lc["by_domain"]["code"]["resolved"] == 1 and lc["by_domain"]["code"]["cand"] == 0
    assert lc["by_domain"]["long_context"]["introduced"] == 1
    assert lc["by_position"]["0-2K"]["resolved"] == 1
    assert lc["by_position"]["2K-4K"]["persisted"] == 1
    assert lc["by_position"]["4K-8K"]["resolved"] == 1
    assert lc["by_position"]["8K-16K"]["introduced"] == 1

    # CLI integration with fitq eval-compare --flips-base ... --flips-cand ...
    rows_b = [{"row": i, "domain": "code", "tokens": 100, "kl_mean": 0.04, "rev_kl": 0.05} for i in range(4)]
    rows_c = [{"row": i, "domain": "code", "tokens": 100, "kl_mean": 0.03, "rev_kl": 0.04} for i in range(4)]
    eb = tmp_path / "eb.json"
    ec = tmp_path / "ec.json"
    out_cmp = tmp_path / "cmp.json"
    eb.write_text(json.dumps({"format": "fitq-eval/1", "text": {"trimmed_ids_sha256": "a" * 64}, "per_row": rows_b}), encoding="utf-8")
    ec.write_text(json.dumps({"format": "fitq-eval/1", "text": {"trimmed_ids_sha256": "a" * 64}, "per_row": rows_c}), encoding="utf-8")

    capsys.readouterr()
    rc = cli_main(["eval-compare", str(eb), str(ec), "--flips-base", str(f_base), "--flips-cand", str(f_cand), "--json-out", str(out_cmp)])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "Flip Lifecycle:" in out_txt and "resolved=2" in out_txt
    saved = json.loads(out_cmp.read_text(encoding="utf-8"))
    assert saved["flip_lifecycle"]["resolved_flips"] == 2

    # Promotion report formatting includes Flip Lifecycle block
    promo = fq_promote.evaluate_promotion_gate(
        verify_receipt={"ok": True, "weights_sha256": "0" * 64},
        compare_report=saved,
        require_flip_nonregress=False,
        flip_lifecycle=lc,
    )
    assert promo["flip_lifecycle"]["resolved_flips"] == 2
    assert "Flip Lifecycle:" in fq_promote.format_promotion_report(promo)


def test_pass2_recipe_presets_and_explicit_override_precedence():
    """--recipe tail-focus applies calibrated Pass 2 settings while explicit CLI flags always win,
    and --recipe default preserves 100% legacy defaults."""
    ap = fq_distill.parser()
    a_def = ap.parse_args(["--orig", "/tmp/o", "--quant-in", "/tmp/i", "--quant-out", "/tmp/out"])
    assert a_def.recipe == "default"
    assert a_def.dataset_cache is None and a_def.teacher_cache is None
    assert a_def.margin_weight == pytest.approx(0.0)
    assert a_def.kl_focal_beta == pytest.approx(0.0)
    assert a_def.mine_hard_rows is False
    assert a_def.lr_srow_experts == pytest.approx(4e-4)

    a_tf = ap.parse_args(["--orig", "/tmp/o", "--quant-in", "/tmp/i", "--quant-out", "/tmp/out", "--recipe", "tail-focus"])
    assert a_tf.recipe == "tail-focus"
    assert a_tf.rev_kl_weight == pytest.approx(0.25)
    assert a_tf.margin_weight == pytest.approx(0.08)
    assert a_tf.margin_norm == "active"
    assert a_tf.kl_focal_beta == pytest.approx(2.0)
    assert a_tf.router_kl_weight == pytest.approx(0.03)
    assert a_tf.router_margin_weight == pytest.approx(0.02)
    assert a_tf.head_freq_damp is True
    assert a_tf.mine_hard_rows is True
    assert a_tf.guard_flips is True
    assert a_tf.select_metric == "composite"
    assert a_tf.eval_every == 8
    assert a_tf.eval_ema_every is True
    assert a_tf.swa_top_k == 3
    assert a_tf.patience == 5
    assert a_tf.lr_srow_experts == pytest.approx(1.5e-4)

    # Explicit CLI flags MUST override tail-focus recipe defaults!
    a_ovr = ap.parse_args([
        "--orig", "/tmp/o", "--quant-in", "/tmp/i", "--quant-out", "/tmp/out",
        "--recipe", "tail-focus",
        "--margin-weight", "0.15",
        "--patience", "0",
        "--no-guard-flips",
        "--no-mine-hard-rows",
        "--lr-srow-experts", "2e-4",
    ])
    assert a_ovr.margin_weight == pytest.approx(0.15)
    assert a_ovr.patience == 0
    assert a_ovr.guard_flips is False
    assert a_ovr.mine_hard_rows is False
    assert a_ovr.lr_srow_experts == pytest.approx(2e-4)
    # Non-overridden recipe values still apply
    assert a_ovr.kl_focal_beta == pytest.approx(2.0)
    assert a_ovr.head_freq_damp is True
    assert a_ovr.select_metric == "composite"


# ==================================================================================================
# 9. Pass 3 Fixes: Active-Only Proximal s_row Decay, Row-Level Focal KL Chunk Invariance,
#    Token-Weighted Validation Pooling, Long Cold-Start Masking & Router Cache-Key Isolation
# ==================================================================================================

def test_pass3_decoupled_active_srow_proximal_decay():
    """Unrouted MoE expert rows (grad == 0) remain bit-identical across AdamW + proximal decay steps,
    while active expert rows experience exact decoupled shrinkage toward 1.0."""
    alpha_ex = nn.Parameter(torch.full((2, 8), 1.08, dtype=torch.float32))
    opt = torch.optim.AdamW(
        [{"params": [alpha_ex], "lr": 0.05, "base_lr": 0.05, "name": "s_row_experts"}],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    expert1_init = alpha_ex[1].detach().clone()

    # Run 5 steps where ONLY expert 0 is routed (expert 1 has strictly 0 task gradient!)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        # Task gradient acts exclusively on expert 0
        task_loss = (alpha_ex[0] - 1.12).pow(2).sum() * 0.01
        task_loss.backward()
        assert float(alpha_ex.grad[1].abs().sum().item()) == 0.0
        masks = fq_distill.capture_active_srow_masks(opt)
        assert bool(masks[id(alpha_ex)][0].all()) is True
        assert bool(masks[id(alpha_ex)][1].any()) is False
        opt.step()
        pre_decay_0 = alpha_ex[0].detach().clone()
        fq_distill.apply_active_srow_proximal_decay(opt, masks, srow_reg=0.5, anchor_scale=1.0)
        # Active expert 0 was pulled strictly closer to 1.0 by lr * srow_reg * (1 - p)
        expected_0 = pre_decay_0 + (0.05 * 0.5) * (1.0 - pre_decay_0)
        assert torch.allclose(alpha_ex[0].detach(), expected_0, atol=1e-6)
        # Inactive specialist expert 1 stayed bit-exact identical!
        assert torch.equal(alpha_ex[1].detach(), expert1_init)


def test_pass3_row_level_kl_focal_chunk_invariance():
    """Row-level kl_focal_beta accumulation via return_focal_sums=True is bit-invariant across
    chunk=64, chunk=256, and single-pass chunk=512 even when spikes cluster in chunk 0."""
    torch.manual_seed(909)
    T, V, K = 512, 32, 12
    t_logits = torch.randn((T, V)) * 2.0
    t_lps = F.log_softmax(t_logits, dim=-1)
    t_vals, t_ids = torch.topk(t_lps, k=K, dim=-1)
    t_tail = (1.0 - t_vals.exp().sum(dim=-1)).clamp_min(1e-7)

    # Cluster massive KL spikes strictly inside the first 64 tokens; tokens 64..511 are nearly exact
    s_base = t_logits.clone()
    s_base[:64] = s_base[:64] + 2.5 * torch.randn((64, V))
    s_base[64:] = s_base[64:] + 0.05 * torch.randn((T - 64, V))

    def _run_chunked(chunk_sz: int) -> tuple[float, torch.Tensor]:
        s = s_base.clone().requires_grad_(True)
        wsum = torch.zeros(())
        wtot = torch.zeros(())
        for c0 in range(0, T, chunk_sz):
            c1 = min(T, c0 + chunk_sz)
            ls, lw, _, _, _ = fq_distill.symmetric_topk_tail_kl(
                s[c0:c1], t_ids[c0:c1], t_vals[c0:c1], t_tail[c0:c1],
                rev_weight=0.25, kl_focal_beta=2.0, kl_focal_scale=0.15, kl_focal_cap=8.0,
                return_focal_sums=True,
            )
            wsum = wsum + ls
            wtot = wtot + lw
        loss = wsum / wtot.clamp_min(1e-8)
        loss.backward()
        return float(loss.item()), s.grad.detach().clone()

    loss_64, grad_64 = _run_chunked(64)
    loss_256, grad_256 = _run_chunked(256)
    loss_512, grad_512 = _run_chunked(512)

    assert loss_64 == pytest.approx(loss_256, rel=1e-6, abs=1e-6)
    assert loss_64 == pytest.approx(loss_512, rel=1e-6, abs=1e-6)
    assert float((grad_64 - grad_512).abs().max().item()) < 1e-6
    assert float((grad_256 - grad_512).abs().max().item()) < 1e-6


def test_pass3_token_weighted_val_aggregation():
    """aggregate_weighted_val_rows weights kl_fwd, kl_rev, and top1 by scored token count."""
    short_row = {
        "kl_fwd": 0.10, "kl_rev": 0.12, "top1": 0.80,
        "kl_tokens": np.full(100, 0.10, dtype=np.float32),
        "hc_flips": 3, "hc_total": 50,
    }
    long_row = {
        "kl_fwd": 0.02, "kl_rev": 0.03, "top1": 0.98,
        "kl_tokens": np.full(900, 0.02, dtype=np.float32),
        "hc_flips": 1, "hc_total": 450,
    }
    agg = fq_distill.aggregate_weighted_val_rows([short_row, long_row])
    assert agg["kl_fwd"] == pytest.approx((100 * 0.10 + 900 * 0.02) / 1000.0, rel=1e-6)
    assert agg["kl_rev"] == pytest.approx((100 * 0.12 + 900 * 0.03) / 1000.0, rel=1e-6)
    assert agg["top1"] == pytest.approx((100 * 0.80 + 900 * 0.98) / 1000.0, rel=1e-6)
    assert agg["hc_flips"] == 4 and agg["hc_total"] == 500
    assert agg["hc_flip_rate"] == pytest.approx(4.0 / 500.0)


def test_pass3_long_cold_start_mask_and_router_cache_key(tmp_path: Path, monkeypatch):
    """build_balanced_dataset masks leading cold-start tokens on long_only rows, and
    resolve_distill_cache_paths isolates cache keys across router settings."""
    from fitq.text import ingest as fq_ingest

    orig_dir = tmp_path / "m"
    orig_dir.mkdir()
    (orig_dir / "config.json").write_text("{}", encoding="utf-8")

    corpus = tmp_path / "long_corp.jsonl"
    recs = [
        {"category": "long_context", "text": f"Long document {i}: " + ("abcdefghij " * 250)}
        for i in range(10)
    ]
    corpus.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    tok = _SimpleByteTok()
    monkeypatch.setattr(fq_ingest, "_load_tokenizer", lambda *a, **kw: tok)

    ds_path = tmp_path / "ds_long.pt"
    fq_distill.build_balanced_dataset(
        corpus, orig_dir, ds_path,
        n_train_4k=1, n_train_long=1, n_val_4k=1, n_val_long=1,
        seq_4k=64, seq_long=128,
    )
    ds = torch.load(ds_path, weights_only=True)
    n_cold = min(32, 128 // 16)  # 8
    assert n_cold == 8
    assert bool(ds["train_long_mask"][:, :n_cold].any()) is False
    assert bool(ds["train_long_mask"][:, n_cold:].all()) is True
    assert bool(ds["val_long_mask"][:, :n_cold].any()) is False
    assert bool(ds["val_long_mask"][:, n_cold:].all()) is True

    # Cache keys MUST differ when capture_router_logits, router_layers, or router_topk changes
    base_spec = {"seq_4k": 4096, "capture_router_logits": False, "router_layers": "off", "router_topk": 0}
    r1_spec = {"seq_4k": 4096, "capture_router_logits": True, "router_layers": "auto", "router_topk": 32}
    r2_spec = {"seq_4k": 4096, "capture_router_logits": True, "router_layers": "all", "router_topk": 32}
    r3_spec = {"seq_4k": 4096, "capture_router_logits": True, "router_layers": "auto", "router_topk": 16}

    paths = [
        fq_distill.resolve_distill_cache_paths(
            orig_model=orig_dir, quant_out=tmp_path / "qout", corpus_path=corpus,
            dataset_cache=None, teacher_cache=None, cache_spec=sp,
            shm_root=tmp_path / "no_shm",
        )[1]
        for sp in (base_spec, r1_spec, r2_spec, r3_spec)
    ]
    assert len(set(paths)) == 4



