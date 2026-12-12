# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Post-quantization end-to-end Walsh-Hadamard ``s_row`` + exact KL micro-distillation (``fitq distill``).

100% FITQ 1.0 format-compatible: zero extra bytes, zero inference latency overhead, full ``fitq verify``.

Adapts existing parameters already stored inside a verified ``model.fitq`` container:
  1. Exact zero-memory Walsh-Hadamard ``s_row`` spectral filter adapters across all ``packed`` + ``plain8``
     dense projections, all routed MoE experts, and frequency-gated ``lm_head`` via:
         ``W_c(STE_fp16(alpha * s_orig)) @ a  ==  V^T (r * (V (W_c^(0) @ a)))``
     where ``V x = H_b (signs * x)`` and ``r = STE_fp16(alpha * s_orig) / s_orig``.
  2. Optional rotated-basis INT8-STE QAT on ``plain8`` matrices (opt-in via ``--train-plain8``;
     default ``False`` so 35B+ MoE models fit safely within ~95 GiB VRAM).
  3. Curvature-matched micro-adaptation of existing ``exact`` FP32/BF16 parameters (norms, GDN/SSM
     control params, routers, shared experts, k/v/indexer projections) with relative L2 trust anchors.
  4. Symmetric Top-128+Tail KL (``0.85 fwd + 0.15 rev``) + multi-depth Johnson-Lindenstrauss residual
     telescoping + Symmetry-aware best checkpoint & EMA selection + lossless multi-part FITQ 1.0 patching
     with mandatory ``fitq verify --check-payloads``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import fnmatch
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import types
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ==================================================================================================
# 1. Autograd-Safe A8 + mm_f32 + Exact Walsh-Hadamard s_row & plain8 STE Primitives
# ==================================================================================================

def _build_autograd_patch_fns(orig_mm_f32):
    def quantize_activation_a8_ste(x: torch.Tensor, U, *, tp_ranks: int = 1):
        tp = int(tp_ranks)
        if tp < 1:
            raise ValueError(f"tp_ranks must be >= 1, got {tp_ranks!r}")
        if U.signs.device != x.device:
            U.to(x.device)
        x_rot = U.fwd(x.float())
        if tp == 1:
            amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            s_inv = 127.0 / amax
            q_raw = x_rot * s_inv
            q_int = torch.round(q_raw).clamp(-127.0, 127.0)
            a = q_raw + (q_int - q_raw).detach()
            scale = amax / 127.0
            return a, scale
        k_dim = int(x_rot.shape[-1])
        if k_dim % tp != 0:
            raise ValueError(f"A8 TP={tp} simulation requires K={k_dim} divisible by {tp}")
        k_rank = k_dim // tp
        if k_rank % int(U.b) != 0:
            raise ValueError(
                f"A8 TP={tp} simulation requires rot_in={U.b} to divide K/tp={k_rank}"
            )
        x_sh = x_rot.reshape(*x_rot.shape[:-1], tp, k_rank)
        amax = x_sh.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        s_inv = 127.0 / amax
        q_raw = x_sh * s_inv
        q_int = torch.round(q_raw).clamp(-127.0, 127.0)
        a = (q_raw + (q_int - q_raw).detach()).reshape_as(x_rot)
        scale = amax / 127.0
        return a, scale

    def mm_f32_autograd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
            if a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16):
                return torch.mm(a, b).float()
            return torch.mm(a.float(), b.float())
        return orig_mm_f32(a, b)

    return quantize_activation_a8_ste, mm_f32_autograd


@contextlib.contextmanager
def autograd_patches():
    """Temporarily install STE A8 quantization and autograd-safe ``mm_f32``, restoring originals on exit."""
    import fitq.convert.a8 as a8_mod
    import fitq.convert.runtime.compat as compat_mod

    orig_a8 = a8_mod.quantize_activation_a8
    orig_mm = compat_mod.mm_f32
    ste_a8, ag_mm = _build_autograd_patch_fns(orig_mm)
    a8_mod.quantize_activation_a8 = ste_a8
    compat_mod.mm_f32 = ag_mm
    try:
        yield
    finally:
        a8_mod.quantize_activation_a8 = orig_a8
        compat_mod.mm_f32 = orig_mm


def install_autograd_patches() -> None:
    """Install straight-through estimator on A8 activation quantization and autograd-safe ``mm_f32``."""
    import fitq.convert.a8 as a8_mod
    import fitq.convert.runtime.compat as compat_mod

    ste_a8, ag_mm = _build_autograd_patch_fns(compat_mod.mm_f32)
    a8_mod.quantize_activation_a8 = ste_a8
    compat_mod.mm_f32 = ag_mm


def ste_fp16_scale_ratio(
    alpha: torch.Tensor,
    s_orig: torch.Tensor,
    *,
    lo: float = 0.85,
    hi: float = 1.15,
    active_mask: torch.Tensor | None = None,
    grad_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact FP16-rounded scale ratio ``r = STE_fp16(clamp(alpha_eff) * s_orig) / s_orig``.

    When ``grad_scale`` is supplied, uses frequency-damped reparameterization
    ``alpha_eff = 1.0 + grad_scale * (alpha - 1.0)`` so rare rows receive smoothly damped
    effective step sizes and gradients even under scale-invariant optimizers like AdamW.
    Forward pass sees the exact FP16 scale value that will be written to ``model.fitq``; backward
    passes exact straight-through gradient wrt ``alpha``. Safely returns 1.0 wherever ``s_orig == 0``.
    """
    a_eff = (1.0 + grad_scale.to(device=alpha.device, dtype=alpha.dtype) * (alpha - 1.0)) if grad_scale is not None else alpha
    a_c = a_eff.clamp(lo, hi)
    if active_mask is not None:
        a_c = torch.where(active_mask, a_c, torch.ones_like(a_c))
    s_f32 = s_orig.float()
    s_new = s_f32 * a_c
    s_fp16 = s_new.to(torch.float16).float()
    s_ste = s_new + (s_fp16 - s_new).detach()
    safe_orig = torch.where(s_f32.abs() > 1e-12, s_f32, torch.ones_like(s_f32))
    return torch.where(s_f32.abs() > 1e-12, s_ste / safe_orig, torch.ones_like(s_ste))


def compute_head_freq_scales(
    tok_counts: torch.Tensor,
    *,
    head_min_count: int = 16,
    head_soft_min_count: int = 2,
    freq_damp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``(active_mask [V] bool, grad_scale [V] float32 | None)`` for ``lm_head`` ``s_row``.

    - When ``freq_damp=False`` (legacy default): hard cutoff ``tok_counts >= head_min_count`` and ``grad_scale=None``.
    - When ``freq_damp=True``: smooth frequency damping ``min(1.0, sqrt(count / head_min_count))`` for
      ``count >= max(1, head_soft_min_count)``, keeping zero-seen (and below-floor) rows strictly frozen at 0.
    """
    counts = tok_counts.to(dtype=torch.int64)
    if not freq_damp:
        mask = counts >= int(head_min_count)
        return mask, None
    soft_min = max(1, int(head_soft_min_count))
    denom = max(1.0, float(head_min_count))
    mask = counts >= soft_min
    scale = torch.where(
        mask,
        (counts.float() / denom).sqrt().clamp(max=1.0),
        torch.zeros(counts.shape, dtype=torch.float32, device=counts.device),
    )
    return mask, scale


def match_plain8_role_filter(tname: str, role_filter: str, *, role: str | None = None) -> bool:
    """Return True iff tensor ``tname`` matches ``--plain8-role-filter`` specification.

    Supported comma-separated selectors:
      - ``all`` / ``*``: match all plain8 tensors
      - ``none`` / ``off``: match no plain8 tensors
      - ``o_proj``: match attention output projections (``o_proj``)
      - ``attn``: match attention projections (role ``attn`` or attention projection names)
      - ``mlp``: match MLP projections (role ``mlp``/``shared`` or MLP projection names)
      - ``re:<pattern>``: regex search on ``tname``
      - glob patterns (containing ``*``, ``?``, or ``[``): ``fnmatch`` on ``tname``
      - plain token: matches exact ``role`` or substring in ``tname``
    """
    spec = str(role_filter or "all").strip()
    if not spec:
        return True
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        return True
    t_low = tname.lower()
    r_low = (role or "").strip().lower()
    for tok in tokens:
        tl = tok.lower()
        if tl in ("all", "*"):
            return True
        if tl in ("none", "off"):
            return False
        if tl == "o_proj":
            if ".o_proj." in t_low or t_low.endswith(".o_proj") or "o_proj" in t_low:
                return True
        elif tl == "attn":
            if r_low == "attn" or any(
                k in t_low for k in ("self_attn", ".attn.", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj")
            ):
                return True
        elif tl == "mlp":
            if r_low in ("mlp", "shared") or any(
                k in t_low for k in (".mlp.", ".ffn.", "gate_proj", "up_proj", "down_proj", "gate_up_proj")
            ):
                return True
        elif tl.startswith("re:"):
            if re.search(tok[3:], tname) is not None:
                return True
        elif any(ch in tok for ch in ("*", "?", "[")):
            if fnmatch.fnmatch(tname, tok):
                return True
        else:
            if (r_low and r_low == tl) or (tl in t_low):
                return True
    return False


def apply_walsh_srow(
    y: torch.Tensor,
    alpha: torch.Tensor,
    s_orig: torch.Tensor,
    out_signs: torch.Tensor | None,
    rot_out: int,
    *,
    lo: float = 0.85,
    hi: float = 1.15,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply exact output-basis Walsh-Hadamard spectral filter ``V^T diag(r) V`` to ``y [..., N]``.

    Algebraic identity:
        ``W_c(s_new) @ a = V^T diag(s_new) Q_tilde @ a``
        ``               = V^T diag(s_new / s_orig) V (V^T diag(s_orig) Q_tilde @ a)``
        ``               = V^T (r * (V @ y_0))``
    where ``V x = H_b (signs * x)`` and ``V^T z = signs * (H_b z)``.
    """
    from fitq.format.hadamard import hadamard_matrix

    r = ste_fp16_scale_ratio(alpha, s_orig, lo=lo, hi=hi, active_mask=active_mask)
    y_f = y.float()
    if rot_out <= 1 or out_signs is None:
        return (y_f * r).to(y.dtype)

    n_out = y_f.shape[-1]
    lead = y_f.shape[:-1]
    H = hadamard_matrix(rot_out, y.device, torch.float32)
    sgn = out_signs.float()
    vy = (y_f * sgn).reshape(*lead, n_out // rot_out, rot_out) @ H
    scaled = vy.reshape(*lead, n_out) * r
    out = (scaled.reshape(*lead, n_out // rot_out, rot_out) @ H).reshape(*lead, n_out) * sgn
    return out.to(y.dtype)


def bind_walsh_srow_linear(
    mod: nn.Module,
    u_in,
    w_lo: torch.Tensor | None,
    alpha: nn.Parameter,
    s_orig: torch.Tensor,
    out_signs: torch.Tensor | None,
    rot_out: int,
    *,
    clamp_lo: float = 0.85,
    clamp_hi: float = 1.15,
) -> None:
    """Wrap an A8-bound ``nn.Linear`` with exact zero-memory Walsh-Hadamard ``s_row`` adaptation."""
    import fitq.convert.a8 as a8_mod

    if w_lo is not None:
        mod.register_buffer("_fitq_w_lo", w_lo, persistent=False)
    mod._distill_alpha = alpha
    mod._distill_s_orig = s_orig
    mod._distill_out_signs = out_signs
    mod._distill_rot_out = int(rot_out)

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        a, scale = a8_mod.quantize_activation_a8(x, u_in)
        y = a8_mod.a8_matmul_hilo(a, self.weight, getattr(self, "_fitq_w_lo", None), scale)
        y = apply_walsh_srow(
            y, self._distill_alpha, self._distill_s_orig, self._distill_out_signs, self._distill_rot_out,
            lo=clamp_lo, hi=clamp_hi,
        )
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(x.dtype)

    mod.forward = types.MethodType(_fwd, mod)


def bind_plain8_qat_linear(
    mod: nn.Module,
    u_in,
    q_cont: nn.Parameter,
    q_orig_int: torch.Tensor,
    alpha: nn.Parameter,
    s_orig: torch.Tensor,
    out_signs: torch.Tensor | None,
    rot_out: int,
    *,
    lsb_clamp: int = 3,
    scale_lo: float = 0.85,
    scale_hi: float = 1.15,
) -> None:
    """Exact rotated-basis INT8-STE + FP16-STE QAT forward for a FITQ ``plain8`` ``nn.Linear``.

    Forward pass computes:
        ``y_rot = (a @ q_ste^T) * s_ste * s_a``, ``y = V^T y_rot``
    with zero weight unrotation during forward/backward and exact parity with FITQ ``plain8``.
    """
    import fitq.convert.a8 as a8_mod
    from fitq.format.hadamard import hadamard_matrix

    mod._distill_q_cont = q_cont
    mod._distill_q_lo = (q_orig_int - lsb_clamp).clamp(-127.0, 127.0).to(torch.int8)
    mod._distill_q_hi = (q_orig_int + lsb_clamp).clamp(-127.0, 127.0).to(torch.int8)
    mod._distill_alpha = alpha
    mod._distill_s_orig = s_orig
    mod._distill_out_signs = out_signs
    mod._distill_rot_out = int(rot_out)

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        a, scale_a = a8_mod.quantize_activation_a8(x, u_in)
        q_int = torch.round(self._distill_q_cont).clamp(self._distill_q_lo.float(), self._distill_q_hi.float())
        q_ste = self._distill_q_cont + (q_int - self._distill_q_cont).detach()

        s_new = self._distill_s_orig.float() * self._distill_alpha.clamp(scale_lo, scale_hi)
        s_ste = s_new + (s_new.to(torch.float16).float() - s_new).detach()

        y_rot = F.linear(a.to(x.dtype), q_ste.to(x.dtype)).float() * s_ste * scale_a
        if self._distill_rot_out > 1 and self._distill_out_signs is not None:
            n_out = y_rot.shape[-1]
            lead = y_rot.shape[:-1]
            H = hadamard_matrix(self._distill_rot_out, y_rot.device, torch.float32)
            y = (
                (y_rot.reshape(*lead, n_out // self._distill_rot_out, self._distill_rot_out) @ H).reshape(*lead, n_out)
                * self._distill_out_signs.float()
            )
        else:
            y = y_rot
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(x.dtype)

    mod.forward = types.MethodType(_fwd, mod)


def bind_walsh_srow_experts(
    ex_mod: nn.Module,
    u_gu_list: list,
    u_dn_list: list,
    shared_u_gu,
    *,
    alpha_gu: nn.Parameter,
    s_orig_gu: torch.Tensor,
    signs_gu: torch.Tensor | None,
    rot_out_gu: int,
    alpha_dn: nn.Parameter,
    s_orig_dn: torch.Tensor,
    signs_dn: torch.Tensor | None,
    rot_out_dn: int,
    clamp_lo: float = 0.85,
    clamp_hi: float = 1.15,
) -> None:
    """Bind FORMAT.md §9.2 A8 MoE forward with exact per-expert Walsh-Hadamard ``s_row`` adapters."""
    import fitq.convert.a8 as a8_mod

    ex_mod._distill_alpha_gu = alpha_gu
    ex_mod._distill_s_orig_gu = s_orig_gu
    ex_mod._distill_signs_gu = signs_gu
    ex_mod._distill_rot_gu = int(rot_out_gu)
    ex_mod._distill_alpha_dn = alpha_dn
    ex_mod._distill_s_orig_dn = s_orig_dn
    ex_mod._distill_signs_dn = signs_dn
    ex_mod._distill_rot_dn = int(rot_out_dn)

    def _fwd(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        dev = hidden_states.device
        _T, K = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        tok = order // K
        wts = top_k_weights.reshape(-1)[order].float()
        out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=dev)
        if shared_u_gu is not None and shared_u_gu.signs.device != dev:
            shared_u_gu.to(dev)
        shared_a, shared_s = (
            a8_mod.quantize_activation_a8(hidden_states, shared_u_gu) if shared_u_gu is not None else (None, None)
        )
        has_gate = hasattr(self, "_apply_gate")
        has_post_norm = hasattr(self, "post_expert_norm")
        a0 = 0
        for e, c in enumerate(counts[: self.num_experts]):
            if not c:
                continue
            t = tok[a0 : a0 + c]
            w_gu = self.gate_up_proj[e]
            u_gu = u_gu_list[e]
            if u_gu is not None:
                if shared_a is not None:
                    a_gu, s_gu = shared_a[t], shared_s[t]
                else:
                    if u_gu.signs.device != dev:
                        u_gu.to(dev)
                    a_gu, s_gu = a8_mod.quantize_activation_a8(hidden_states[t], u_gu)
                gu = a8_mod.a8_matmul_hilo(a_gu, w_gu, None, s_gu)
            else:
                gu = F.linear(hidden_states[t], w_gu).float()

            gu = apply_walsh_srow(
                gu,
                self._distill_alpha_gu[e],
                self._distill_s_orig_gu[e],
                self._distill_signs_gu[e] if self._distill_signs_gu is not None else None,
                self._distill_rot_gu,
                lo=clamp_lo,
                hi=clamp_hi,
            ).to(hidden_states.dtype)

            if has_gate:
                h = self._apply_gate(gu)
            else:
                g, u = gu.chunk(2, -1)
                h = self.act_fn(g) * u

            w_dn = self.down_proj[e]
            u_dn = u_dn_list[e]
            if u_dn is not None:
                if u_dn.signs.device != dev:
                    u_dn.to(dev)
                a_dn, s_dn = a8_mod.quantize_activation_a8(h, u_dn)
                y = a8_mod.a8_matmul_hilo(a_dn, w_dn, None, s_dn)
            else:
                y = F.linear(h, w_dn).float()

            y = apply_walsh_srow(
                y,
                self._distill_alpha_dn[e],
                self._distill_s_orig_dn[e],
                self._distill_signs_dn[e] if self._distill_signs_dn is not None else None,
                self._distill_rot_dn,
                lo=clamp_lo,
                hi=clamp_hi,
            ).to(hidden_states.dtype)

            if has_post_norm:
                y = self.post_expert_norm(y, e)
            out.index_add_(0, t, y.float() * wts[a0 : a0 + c, None])
            a0 += c
        return out.to(hidden_states.dtype)

    ex_mod.forward = types.MethodType(_fwd, ex_mod)


# ==================================================================================================
# 2. Symmetric Top-K+Tail KL Loss & Johnson-Lindenstrauss Multi-Depth Residual Alignment
# ==================================================================================================

def make_jl_matrix(in_dim: int, sketch_dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic orthonormal-scaled Rademacher Johnson-Lindenstrauss projection ``[in_dim, sketch_dim]``."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    P = (torch.randint(0, 2, (in_dim, sketch_dim), generator=g).float() * 2.0 - 1.0) / math.sqrt(sketch_dim)
    return P.to(device=device, dtype=torch.float32)


def symmetric_topk_tail_kl(
    student_logits: torch.Tensor,
    t_ids: torch.Tensor,
    t_lps: torch.Tensor,
    t_tail: torch.Tensor,
    *,
    rev_weight: float = 0.15,
    kl_focal_beta: float = 0.0,
    kl_focal_scale: float = 0.15,
    kl_focal_cap: float = 8.0,
    return_per_token: bool = False,
    return_focal_sums: bool = False,
    hc_threshold: float = 0.90,
) -> tuple:
    """Compute exact Top-K + residual tail Forward KL, Reverse KL, combined loss, and top-1 match.

    When ``kl_focal_beta > 0``, weights per-token symmetric KL by detached tail importance
    ``w(t) = 1 + beta * min(sg(kl_fwd(t)) / kl_focal_scale, kl_focal_cap)`` (normalized by
    ``mean(w)`` in standalone mode, or returning raw ``(weighted_sum, weight_sum)`` when
    ``return_focal_sums=True`` so chunked callers can normalize once at row level for exact
    chunk invariance), while still reporting unweighted ``kl_fwd_mean`` and ``kl_rev_mean``.

    Returns:
      - default: ``(loss_sym, kl_fwd_mean, kl_rev_mean, top1_match_mean)``
      - ``return_focal_sums=True``: ``(weighted_sum, weight_sum, kl_fwd_mean, kl_rev_mean, top1_match_mean)``
      - appending ``(kl_fwd_tok, hc_flips, hc_total)`` whenever ``return_per_token=True``.
    """
    if student_logits.shape[0] == 0:
        z = student_logits.sum() * 0.0
        base_out = (z, z, z, z, z) if return_focal_sums else (z, z, z, z)
        if return_per_token:
            return (*base_out, torch.empty((0,), device=student_logits.device, dtype=torch.float32), 0, 0)
        return base_out

    s_lps_all = F.log_softmax(student_logits.float(), dim=-1)
    s_lps_k = torch.gather(s_lps_all, dim=-1, index=t_ids)
    t_probs_k = t_lps.exp()
    s_probs_k = s_lps_k.exp()

    # Residual tail bucket: exact probability mass outside teacher's Top-K
    s_mass_k = s_probs_k.sum(dim=-1).clamp(max=1.0 - 1e-7)
    s_tail = (1.0 - s_mass_k).clamp_min(1e-7)
    t_tail_c = t_tail.clamp_min(1e-7)

    # Forward KL: KL(p_teacher || p_student)
    kl_fwd_k = (t_probs_k * (t_lps - s_lps_k)).sum(dim=-1)
    kl_fwd_tail = t_tail * (t_tail_c.log() - s_tail.log())
    kl_fwd = (kl_fwd_k + kl_fwd_tail).clamp_min(0.0)

    # Reverse KL: KL(p_student || p_teacher) over Top-K + tail bucket
    kl_rev_k = (s_probs_k * (s_lps_k - t_lps)).sum(dim=-1)
    kl_rev_tail = s_tail * (s_tail.log() - t_tail_c.log())
    kl_rev = (kl_rev_k + kl_rev_tail).clamp_min(0.0)

    kl_fwd_m = kl_fwd.mean()
    kl_rev_m = kl_rev.mean()
    kl_sym_tok = (1.0 - rev_weight) * kl_fwd + rev_weight * kl_rev
    if float(kl_focal_beta) > 0.0:
        w_kl = 1.0 + float(kl_focal_beta) * (
            kl_fwd.detach() / max(float(kl_focal_scale), 1e-6)
        ).clamp(max=float(kl_focal_cap))
        if return_focal_sums:
            loss_wsum = (w_kl * kl_sym_tok).sum()
            loss_wtot = w_kl.sum()
        else:
            w_kl_norm = w_kl / w_kl.mean().detach().clamp_min(1e-8)
            loss_sym = (w_kl_norm * kl_sym_tok).mean()
    else:
        if return_focal_sums:
            loss_wsum = kl_sym_tok.sum()
            loss_wtot = torch.tensor(float(kl_sym_tok.shape[0]), device=kl_sym_tok.device, dtype=torch.float32)
        else:
            loss_sym = (1.0 - rev_weight) * kl_fwd_m + rev_weight * kl_rev_m

    with torch.no_grad():
        s_top1 = s_lps_all.argmax(dim=-1)
        t_top1 = t_ids[:, 0]
        hit = s_top1 == t_top1
        top1_m = hit.float().mean()
        head_out = (loss_wsum, loss_wtot, kl_fwd_m, kl_rev_m, top1_m) if return_focal_sums else (loss_sym, kl_fwd_m, kl_rev_m, top1_m)
        if return_per_token:
            hc_mask = t_probs_k[:, 0] >= float(hc_threshold)
            hc_total = int(hc_mask.sum().item())
            hc_flips = int((hc_mask & (~hit)).sum().item())
            return (*head_out, kl_fwd.detach(), hc_flips, hc_total)

    return head_out


def focal_margin_hinge_loss(
    student_logits: torch.Tensor,
    t_ids: torch.Tensor,
    t_lps: torch.Tensor,
    *,
    p_thresh: float = 0.85,
    gamma: float = 0.95,
    competitor_mode: str = "full",
    reduction: str = "mean",
    norm_mode: str = "active",
    min_active_denom: float = 16.0,
    danger_margin: float = 2.5,
    danger_boost: float = 12.0,
    danger_temp: float = 0.75,
    max_teacher_margin: float = 20.0,
    return_active_count: bool = False,
) -> tuple:
    """Asymmetric danger-zone focal high-confidence margin hinge loss on ``p_T(y_1) >= p_thresh``.

    Uses exact teacher logit margin ``Delta_T = log(p_1 / max(p_2, 1e-12))`` directly from cached
    ``t_lps[:, :2]`` (zero extra cache storage) and student margin ``Delta_Q = z^Q_{y_1} - z^Q_{comp}``:
      - ``competitor_mode='full'`` (default): ``z^Q_{comp} = max_{j != y_1} z^Q_j`` over full vocab
      - ``competitor_mode='topk'``: ``z^Q_{comp} = max_{j in topK \\ {y_1}} z^Q_j`` over cached top-K
      - ``competitor_mode='top2'``: ``z^Q_{comp} = z^Q_{y_2}``

    Weighting combines confidence focus ``w_conf in [1, 2]`` and danger-zone proximity
    ``w_danger = 1 + danger_boost * sigmoid((danger_margin - sg(Delta_Q)) / danger_temp)``,
    giving flipped / near-flip tokens ~10x-13x stronger gradients than harmless high-margin drops.
    Under ``norm_mode='active'`` (default), normalizes by ``max(active_viol_count, min_active_denom)``
    to prevent 1,000x gradient dilution from non-violated confident tokens.
    """
    if student_logits.shape[0] == 0 or t_ids.shape[1] < 2 or student_logits.shape[-1] < 2:
        z = student_logits.sum() * 0.0
        return (z, 0, 0) if return_active_count else (z, 0)

    t_lps_f = t_lps.float()
    p1 = t_lps_f[:, 0].exp()
    hc_mask = p1 >= float(p_thresh)
    hc_count = int(hc_mask.sum().item())
    if hc_count == 0:
        z = student_logits.sum() * 0.0
        return (z, 0, 0) if return_active_count else (z, 0)

    s_sel = student_logits[hc_mask].float()
    ids_sel = t_ids[hc_mask]
    lps_sel = t_lps_f[hc_mask]
    p1_sel = p1[hc_mask]

    y1 = ids_sel[:, 0]
    min_lp2 = math.log(1e-12)
    delta_t = (lps_sel[:, 0] - lps_sel[:, 1].clamp_min(min_lp2)).clamp(min=0.0, max=float(max_teacher_margin))

    z_y1 = s_sel.gather(-1, y1.unsqueeze(-1)).squeeze(-1)
    mode = str(competitor_mode).strip().lower()
    if mode == "top2":
        y2 = ids_sel[:, 1]
        z_comp = s_sel.gather(-1, y2.unsqueeze(-1)).squeeze(-1)
    elif mode == "topk":
        z_comp = s_sel.gather(-1, ids_sel[:, 1:]).amax(dim=-1)
    elif mode == "full":
        s_top2_v, s_top2_i = torch.topk(s_sel, k=2, dim=-1)
        z_comp = torch.where(s_top2_i[:, 0] == y1, s_top2_v[:, 1], s_top2_v[:, 0])
    else:
        raise ValueError(f"Unsupported competitor_mode {competitor_mode!r}: expected 'full', 'topk', or 'top2'")

    delta_q = z_y1 - z_comp
    viol = F.relu(float(gamma) * delta_t - delta_q)
    active_count = int((viol.detach() > 0.0).sum().item())
    hinge = viol.pow(2)

    denom_tau = max(1.0 - float(p_thresh), 1e-6)
    focal_w = 1.0 + ((p1_sel - float(p_thresh)) / denom_tau).clamp(min=0.0, max=1.0)
    if float(danger_boost) > 0.0:
        d_temp = max(float(danger_temp), 1e-4)
        danger_w = 1.0 + float(danger_boost) * torch.sigmoid((float(danger_margin) - delta_q.detach()) / d_temp)
    else:
        danger_w = 1.0
    weighted = focal_w * danger_w * hinge

    if reduction == "sum":
        out_val = weighted.sum()
        return (out_val, hc_count, active_count) if return_active_count else (out_val, hc_count)
    if reduction == "mean":
        nmode = str(norm_mode or "active").strip().lower()
        if nmode == "active":
            denom = max(float(active_count), float(min_active_denom))
            out_val = weighted.sum() / denom
        elif nmode == "hc":
            out_val = weighted.sum() / float(hc_count)
        else:
            raise ValueError(f"Unsupported norm_mode {norm_mode!r}: expected 'active' or 'hc'")
        return (out_val, hc_count, active_count) if return_active_count else (out_val, hc_count)
    raise ValueError(f"Unsupported reduction {reduction!r}: expected 'mean' or 'sum'")


# ==================================================================================================
# 2b. Model-Agnostic MoE Router Discovery, Router-Logit KL & Top-k Boundary Margin Regularization
# ==================================================================================================

def discover_layer_router(arch: Any, layer: nn.Module) -> nn.Module | None:
    """Generically discover a layer's MoE router module without hardcoding model-family names."""
    if arch is not None and hasattr(arch, "router"):
        try:
            rmod = arch.router(layer)
            if isinstance(rmod, nn.Module):
                return rmod
        except (AttributeError, KeyError, TypeError):
            pass

    ex_mod = None
    if arch is not None and hasattr(arch, "experts"):
        try:
            ex_mod = arch.experts(layer)
        except (AttributeError, KeyError, TypeError):
            ex_mod = None

    num_experts: int | None = None
    if ex_mod is not None:
        ne = getattr(ex_mod, "num_experts", None)
        if isinstance(ne, int) and ne >= 2:
            num_experts = ne
        elif isinstance(ex_mod, nn.ModuleList) and len(ex_mod) >= 2:
            num_experts = len(ex_mod)

    _EXCL = ("shared_expert_gate", "gate_proj", "gate_up", "self_attn", ".attn.", "conv")
    for mod_name, mod in layer.named_modules():
        if not mod_name:
            continue
        low = mod_name.lower()
        if any(bad in low for bad in _EXCL):
            continue
        leaf = low.rsplit(".", 1)[-1]
        if leaf not in ("gate", "router", "moe_gate", "moe_router"):
            continue
        if isinstance(mod, nn.Linear):
            if 2 <= mod.out_features <= 2048 and (num_experts is None or mod.out_features == num_experts):
                return mod
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2 and (hasattr(mod, "top_k") or hasattr(mod, "num_experts")):
            if 2 <= int(w.shape[0]) <= 2048 and (num_experts is None or int(w.shape[0]) == num_experts):
                return mod
    return None


def discover_router_top_k(arch: Any, router_mod: nn.Module | None, *, fallback: int = 2) -> int:
    """Generically detect active top-k expert count from router module or model text config."""
    for obj in (router_mod, getattr(arch, "tc", None) if arch is not None else None):
        if obj is None:
            continue
        for attr in ("top_k", "num_experts_per_tok", "moe_k"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
                return int(val)
    return max(1, int(fallback))


def extract_router_logits(output: Any) -> torch.Tensor | None:
    """Extract 2D fp32 router logits ``[T, E]`` from a router module's forward output."""
    ten: torch.Tensor | None = None
    if isinstance(output, torch.Tensor):
        ten = output
    elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        ten = output[0]
    if ten is None or not ten.is_floating_point() or ten.ndim < 2:
        return None
    return ten.float().reshape(-1, int(ten.shape[-1]))


def pack_teacher_router_ref(logits: torch.Tensor, *, router_topk: int = 32) -> dict[str, torch.Tensor]:
    """Compactly pack teacher router log-probs (full if ``E <= router_topk``, else Top-R + tail)."""
    lps = F.log_softmax(logits.float(), dim=-1)
    n_exp = int(lps.shape[-1])
    if n_exp <= int(router_topk):
        return {"lps": lps.to(torch.float16).cpu()}
    k = max(2, int(router_topk))
    vals, idx = torch.topk(lps, k=k, dim=-1)
    p_sum = vals.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
    tail = (1.0 - p_sum).clamp_min(1e-7)
    return {
        "ids": idx.to(torch.int16).cpu(),
        "lps": vals.to(torch.float16).cpu(),
        "tail": tail.to(torch.float16).cpu(),
    }


def router_logit_kl_loss(
    student_logits: torch.Tensor,
    teacher_ref: torch.Tensor | dict[str, torch.Tensor],
    *,
    mask: torch.Tensor | None = None,
    kl_weight: float = 1.0,
    router_margin_weight: float = 0.0,
    router_top_k: int = 2,
    router_margin_gamma: float = 0.9,
) -> torch.Tensor:
    """Compute forward KL ``D_KL(p_T || p_S)`` and optional top-k boundary margin hinge on MoE router logits."""
    s_flat = student_logits.float().reshape(-1, int(student_logits.shape[-1]))
    n_tok, n_exp = int(s_flat.shape[0]), int(s_flat.shape[1])
    if n_tok == 0:
        return s_flat.sum() * 0.0

    m_sel: torch.Tensor | None = None
    if mask is not None:
        m = mask.to(device=s_flat.device, dtype=torch.bool).reshape(-1)
        if m.shape[0] != n_tok:
            m = m[:n_tok]
        if not bool(m.any()):
            return s_flat.sum() * 0.0
        m_sel = m

    s_lps = F.log_softmax(s_flat, dim=-1)
    t_full_lps: torch.Tensor | None = None
    t_ids_k: torch.Tensor | None = None
    t_lps_k: torch.Tensor | None = None

    if isinstance(teacher_ref, torch.Tensor):
        t_flat = teacher_ref.to(device=s_lps.device, dtype=torch.float32).reshape_as(s_lps)
        t_full_lps = F.log_softmax(t_flat, dim=-1)
        kl_tok = (t_full_lps.exp() * (t_full_lps - s_lps)).sum(dim=-1).clamp_min(0.0)
    elif isinstance(teacher_ref, dict) and "ids" not in teacher_ref:
        t_full_lps = teacher_ref["lps"].to(device=s_lps.device, dtype=torch.float32).reshape_as(s_lps)
        kl_tok = (t_full_lps.exp() * (t_full_lps - s_lps)).sum(dim=-1).clamp_min(0.0)
    elif isinstance(teacher_ref, dict):
        t_ids_k = teacher_ref["ids"].to(device=s_lps.device, dtype=torch.long).reshape(n_tok, -1)
        t_lps_k = teacher_ref["lps"].to(device=s_lps.device, dtype=torch.float32).reshape(n_tok, -1)
        t_tail = teacher_ref["tail"].to(device=s_lps.device, dtype=torch.float32).reshape(n_tok).clamp_min(1e-7)
        s_lps_k = torch.gather(s_lps, dim=-1, index=t_ids_k)
        t_probs_k = t_lps_k.exp()
        s_mass_k = s_lps_k.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
        s_tail = (1.0 - s_mass_k).clamp_min(1e-7)
        kl_tok = ((t_probs_k * (t_lps_k - s_lps_k)).sum(dim=-1) + t_tail * (t_tail.log() - s_tail.log())).clamp_min(0.0)
    else:
        raise TypeError(f"Unsupported teacher_ref type: {type(teacher_ref).__name__}")

    loss_tok = float(kl_weight) * kl_tok

    if float(router_margin_weight) > 0.0 and n_exp >= 2:
        eff_k = int(router_top_k)
        t_topk_idx: torch.Tensor | None = None
        m_t: torch.Tensor | None = None
        if t_full_lps is not None and 1 <= eff_k < n_exp:
            tv, ti = torch.topk(t_full_lps, k=eff_k + 1, dim=-1)
            t_topk_idx = ti[:, :eff_k]
            m_t = (tv[:, eff_k - 1] - tv[:, eff_k]).clamp(min=0.0, max=12.0)
        elif t_ids_k is not None and t_lps_k is not None:
            r_stored = int(t_ids_k.shape[-1])
            if r_stored >= 2:
                eff_k = max(1, min(eff_k, r_stored - 1))
                t_topk_idx = t_ids_k[:, :eff_k]
                m_t = (t_lps_k[:, eff_k - 1] - t_lps_k[:, eff_k]).clamp(min=0.0, max=12.0)

        if t_topk_idx is not None and m_t is not None:
            s_active = torch.gather(s_flat, dim=-1, index=t_topk_idx)
            s_min_active = s_active.amin(dim=-1)
            active_e_mask = torch.zeros_like(s_flat, dtype=torch.bool).scatter_(1, t_topk_idx, True)
            s_max_inactive = s_flat.masked_fill(active_e_mask, float("-inf")).amax(dim=-1)
            m_s = s_min_active - s_max_inactive
            margin_tok = F.relu(float(router_margin_gamma) * m_t - m_s).pow(2)
            loss_tok = loss_tok + float(router_margin_weight) * margin_tok

    if m_sel is not None:
        return loss_tok[m_sel].mean()
    return loss_tok.mean()


# ==================================================================================================
# 2c. Stage 0 On-Corpus Hard-Row Curriculum Mining & SWA Checkpoint Soup Helpers
# ==================================================================================================

def build_curriculum_schedule(
    train_items: list[tuple[str, int]],
    row_scores: dict[tuple[str, int], dict[str, float | int]],
    *,
    hard_top_frac: float = 0.30,
    hard_oversample: int = 2,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], dict[str, Any]]:
    """Rank training rows by on-corpus flips & tail KL and build a balanced interleaved schedule.

    Strictly operates on ``train_items`` (never touches validation or held-out evaluation sets).
    Rows with ``hc_flips > 0`` always rank ahead of 0-flip rows; ties break by normalized
    ``kl_p99 + kl_fwd``. Selected hard rows are repeated ``hard_oversample`` times and interleaved
    with remaining anchor rows so every gradient accumulation step stays domain-balanced.
    """
    n_tot = len(train_items)
    if n_tot == 0:
        return [], {"total_train_rows": 0, "flip_rows": 0, "total_train_flips": 0, "n_hard_selected": 0, "scheduled_rows": 0}

    p99s = [float(row_scores.get(it, {}).get("kl_p99", 0.0)) for it in train_items]
    fwds = [float(row_scores.get(it, {}).get("kl_fwd", 0.0)) for it in train_items]
    med_p99 = max(float(np.median(p99s)) if p99s else 0.0, 1e-6)
    med_fwd = max(float(np.median(fwds)) if fwds else 0.0, 1e-6)

    def _rank_key(it: tuple[str, int]) -> tuple[int, int, float, str, int]:
        st = row_scores.get(it, {})
        fl = int(st.get("hc_flips", 0))
        p99 = float(st.get("kl_p99", 0.0))
        fwd = float(st.get("kl_fwd", 0.0))
        norm_tail = (p99 / med_p99) + (fwd / med_fwd)
        return (1 if fl > 0 else 0, fl, norm_tail, it[0], int(it[1]))

    ranked = sorted(train_items, key=_rank_key, reverse=True)
    flip_rows = sum(1 for it in train_items if int(row_scores.get(it, {}).get("hc_flips", 0)) > 0)
    total_flips = sum(int(row_scores.get(it, {}).get("hc_flips", 0)) for it in train_items)

    frac = min(1.0, max(0.0, float(hard_top_frac)))
    oversample = max(1, int(hard_oversample))
    n_hard = max(1, int(round(n_tot * frac))) if (frac > 0.0 and oversample > 1) else 0
    n_hard = min(n_hard, n_tot)

    rng = np.random.default_rng(int(seed))
    if n_hard == 0:
        perm = rng.permutation(n_tot).tolist()
        sched = [train_items[i] for i in perm]
    else:
        hard_pool = list(ranked[:n_hard]) * oversample
        anchor_pool = list(ranked[n_hard:])
        hard_shuf = [hard_pool[i] for i in rng.permutation(len(hard_pool)).tolist()]
        anchor_shuf = [anchor_pool[i] for i in rng.permutation(len(anchor_pool)).tolist()]
        if not anchor_shuf:
            sched = hard_shuf
        else:
            # Uniform ratio-preserving interleaving of hard rows and anchor rows
            sched = []
            nh, na = len(hard_shuf), len(anchor_shuf)
            ih = ia = 0
            while ih < nh or ia < na:
                if ih < nh and (ia >= na or (ih / nh) <= (ia / na)):
                    sched.append(hard_shuf[ih])
                    ih += 1
                else:
                    sched.append(anchor_shuf[ia])
                    ia += 1

    info = {
        "total_train_rows": n_tot,
        "flip_rows": flip_rows,
        "total_train_flips": total_flips,
        "n_hard_selected": n_hard,
        "hard_oversample": oversample,
        "scheduled_rows": len(sched),
    }
    return sched, info


def capture_active_srow_masks(
    optimizer: torch.optim.Optimizer,
    *,
    group_names: tuple[str, ...] = ("s_row_experts", "s_row_dense", "s_row_head"),
) -> dict[int, torch.Tensor]:
    """Record per-element non-zero task-gradient masks for ``s_row`` parameters prior to ``optimizer.step()``."""
    masks: dict[int, torch.Tensor] = {}
    for pg in optimizer.param_groups:
        if pg.get("name") not in group_names:
            continue
        for p in pg["params"]:
            if p.grad is not None:
                masks[id(p)] = (p.grad != 0)
    return masks


def apply_active_srow_proximal_decay(
    optimizer: torch.optim.Optimizer,
    active_masks: dict[int, torch.Tensor],
    *,
    srow_reg: float,
    anchor_scale: float = 1.0,
    group_names: tuple[str, ...] = ("s_row_experts", "s_row_dense", "s_row_head"),
) -> None:
    """Apply decoupled proximal decay toward 1.0 strictly on ``s_row`` elements with non-zero task grad.

    Prevents AdamW from amplifying tiny L2 regularization gradients into full-LR shrinkage steps
    on unrouted MoE specialist experts or unseen ``lm_head`` vocabulary rows.
    """
    reg_eff = float(srow_reg) * float(anchor_scale)
    if reg_eff <= 0.0:
        return
    with torch.no_grad():
        for pg in optimizer.param_groups:
            if pg.get("name") not in group_names:
                continue
            decay = float(pg["lr"]) * reg_eff
            if decay <= 0.0:
                continue
            for p in pg["params"]:
                m_act = active_masks.get(id(p))
                if m_act is not None and bool(m_act.any()):
                    p.add_(m_act.to(p.dtype) * (1.0 - p), alpha=decay)


def aggregate_weighted_val_rows(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    """Token-weighted pooled validation summary matching ``fitq eval``'s pooled token weighting."""
    tot_tok = 0
    fwd_wsum = 0.0
    rev_wsum = 0.0
    top1_wsum = 0.0
    hc_fl_sum = 0
    hc_tot_sum = 0
    kl_chunks: list[np.ndarray] = []
    for r in rows:
        kt = r.get("kl_tokens")
        n_tok = int(r["n_tokens"]) if "n_tokens" in r else (int(kt.size) if isinstance(kt, np.ndarray) else 0)
        if isinstance(kt, np.ndarray) and kt.size > 0:
            kl_chunks.append(kt)
        if n_tok > 0:
            tot_tok += n_tok
            fwd_wsum += float(r["kl_fwd"]) * n_tok
            rev_wsum += float(r["kl_rev"]) * n_tok
            top1_wsum += float(r["top1"]) * n_tok
        hc_fl_sum += int(r.get("hc_flips", 0))
        hc_tot_sum += int(r.get("hc_total", 0))
    kl_fwd_pool = (fwd_wsum / float(tot_tok)) if tot_tok > 0 else 0.0
    kl_rev_pool = (rev_wsum / float(tot_tok)) if tot_tok > 0 else 0.0
    top1_pool = (top1_wsum / float(tot_tok)) if tot_tok > 0 else 1.0
    return summarize_val_tail_metrics(
        kl_chunks,
        kl_fwd=kl_fwd_pool,
        kl_rev=kl_rev_pool,
        top1=top1_pool,
        hc_flips=hc_fl_sum,
        hc_total=hc_tot_sum,
    )


def average_param_snapshots(snapshots: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    """Compute uniform parameter average (SWA checkpoint soup) across ``snapshots``."""
    if not snapshots:
        raise ValueError("snapshots must be non-empty")
    if len(snapshots) == 1:
        return [t.clone() for t in snapshots[0]]
    n = float(len(snapshots))
    out: list[torch.Tensor] = []
    for tensors in zip(*snapshots):
        acc = torch.zeros_like(tensors[0], dtype=torch.float32)
        for t in tensors:
            acc.add_(t.float())
        out.append((acc / n).to(dtype=tensors[0].dtype))
    return out


def resolve_distill_cache_paths(
    *,
    orig_model: str | Path,
    quant_out: str | Path,
    corpus_path: str | Path,
    dataset_cache: str | Path | None,
    teacher_cache: str | Path | None,
    cache_spec: dict[str, Any],
    shm_root: str | Path = "/dev/shm",
    min_shm_free_bytes: int = 4 << 30,
) -> tuple[Path, Path]:
    """Resolve collision-free default dataset & teacher cache paths when CLI flags are omitted."""
    if dataset_cache is not None and teacher_cache is not None:
        return Path(dataset_cache), Path(teacher_cache)

    payload = {
        "orig": str(Path(orig_model).resolve()),
        "corpus": str(Path(corpus_path).resolve()),
        "spec": cache_spec,
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]

    shm_p = Path(shm_root)
    use_shm = False
    if shm_p.is_dir() and os.access(str(shm_p), os.W_OK):
        try:
            if shutil.disk_usage(str(shm_p)).free >= int(min_shm_free_bytes):
                use_shm = True
        except OSError:
            use_shm = False

    if use_shm:
        base_dir = shm_p / f"fitq_distill_{key}"
    else:
        dst_p = Path(quant_out).resolve()
        base_dir = dst_p.parent / f".fitq_distill_cache_{key}"

    ds_out = Path(dataset_cache) if dataset_cache is not None else (base_dir / "dataset.pt")
    tc_out = Path(teacher_cache) if teacher_cache is not None else (base_dir / "teacher.pt")
    return ds_out, tc_out


def _select_router_layers(candidate_layers: list[int], spec: str = "auto", max_auto: int = 8) -> tuple[int, ...]:
    if not candidate_layers:
        return ()
    s = str(spec or "auto").strip().lower()
    if s in ("none", "off"):
        return ()
    if s == "all":
        return tuple(sorted(candidate_layers))
    if s in ("", "auto"):
        ordered = sorted(candidate_layers)
        if len(ordered) <= max_auto:
            return tuple(ordered)
        # Pick evenly spaced layers across the stack (focusing on mid-stack where drift cascades)
        idxs = np.linspace(0, len(ordered) - 1, num=max_auto, dtype=int).tolist()
        return tuple(sorted({ordered[i] for i in idxs}))
    wanted = {int(x) for x in s.split(",") if x.strip()}
    return tuple(sorted(l for l in candidate_layers if l in wanted))


# ==================================================================================================
# 2c. Tail-Aware Validation Summaries & Symmetry/Flip-Gated Selection
# ==================================================================================================

def summarize_val_tail_metrics(
    kl_chunks: list[np.ndarray],
    *,
    kl_fwd: float,
    kl_rev: float,
    top1: float,
    hc_flips: int,
    hc_total: int,
) -> dict[str, float | int]:
    """Summarize tail KL quantiles (``kl_p99``, ``kl_max``) and high-confidence flip stats."""
    if kl_chunks:
        all_kl = np.concatenate([c.reshape(-1) for c in kl_chunks if c.size > 0])
    else:
        all_kl = np.empty((0,), dtype=np.float64)
    kl_p99 = float(np.percentile(all_kl, 99)) if all_kl.size > 0 else 0.0
    kl_max = float(all_kl.max()) if all_kl.size > 0 else 0.0
    return {
        "kl_fwd": float(kl_fwd),
        "kl_rev": float(kl_rev),
        "kl_p99": kl_p99,
        "kl_max": kl_max,
        "hc_flips": int(hc_flips),
        "hc_total": int(hc_total),
        "hc_flip_rate": (float(hc_flips) / float(hc_total)) if hc_total > 0 else 0.0,
        "top1": float(top1),
    }


def is_better_val_checkpoint(
    cand: dict[str, Any],
    best: dict[str, Any],
    baseline: dict[str, Any],
    *,
    guard_rev_kl: bool = True,
    rev_kl_tol_pct: float = 0.5,
    guard_flips: bool = False,
    max_flip_regress: int = 0,
    guard_kl_p99: bool = False,
    kl_p99_tol_pct: float = 2.0,
    select_metric: str = "kl_fwd",
) -> tuple[bool, list[str]]:
    """Evaluate symmetry + tail + flip guards and decide whether ``cand`` beats ``best``.

    Returns ``(accepted, hold_reasons)``.
    """
    reasons: list[str] = []
    if guard_rev_kl:
        b_rev = float(baseline["kl_rev"])
        c_rev = float(cand["kl_rev"])
        lim_rev = b_rev * (1.0 + float(rev_kl_tol_pct) / 100.0)
        if c_rev > lim_rev + 1e-12:
            reasons.append(f"rev_kl={c_rev:.6f}>{lim_rev:.6f}")
    if guard_flips and "hc_flips" in cand and "hc_flips" in baseline:
        b_fl = int(baseline["hc_flips"])
        c_fl = int(cand["hc_flips"])
        if c_fl > b_fl + int(max_flip_regress):
            reasons.append(f"hc_flips={c_fl}>{b_fl + int(max_flip_regress)}")
    if guard_kl_p99 and "kl_p99" in cand and "kl_p99" in baseline:
        b_p99 = float(baseline["kl_p99"])
        c_p99 = float(cand["kl_p99"])
        lim_p99 = b_p99 * (1.0 + float(kl_p99_tol_pct) / 100.0)
        if c_p99 > lim_p99 + 1e-12:
            reasons.append(f"kl_p99={c_p99:.6f}>{lim_p99:.6f}")
    if reasons:
        return False, reasons

    metric = str(select_metric or "kl_fwd").strip().lower()
    if metric == "kl_fwd":
        return float(cand["kl_fwd"]) < float(best["kl_fwd"]), []
    if metric == "composite":
        b_kl = max(float(baseline["kl_fwd"]), 1e-8)
        b_fr = max(float(baseline.get("hc_flip_rate", 0.0)), 1e-5)

        def _score(m: dict[str, Any]) -> float:
            return (float(m["kl_fwd"]) / b_kl) + 0.25 * (float(m.get("hc_flip_rate", 0.0)) / b_fr)

        return _score(cand) < _score(best), []
    raise ValueError(f"Unsupported select_metric {select_metric!r}: expected 'kl_fwd' or 'composite'")


# ==================================================================================================
# 3. Balanced 7-Domain Multi-Length Dataset Builder (Document-Level Train/Val Split)
# ==================================================================================================

def build_balanced_dataset(
    corpus_path: str | Path,
    model_dir: str | Path,
    out_path: Path,
    *,
    n_train_4k: int = 256,
    n_train_long: int = 16,
    n_val_4k: int = 20,
    n_val_long: int = 4,
    seq_4k: int = 4096,
    seq_long: int = 8192,
) -> Path:
    """Pack a balanced multi-domain 4K + native long-context dataset with document-level train/val split."""
    if out_path.exists():
        print(f"[fitq distill] Reusing packed dataset at {out_path}", flush=True)
        return out_path

    from fitq.text.ingest import _load_tokenizer, _open_text_auto, _render_record_text

    t0 = time.time()
    cpath = Path(corpus_path)
    print(f"[fitq distill] Packing balanced {seq_4k} + {seq_long} dataset from {cpath}...", flush=True)
    tok = _load_tokenizer(Path(model_dir), trust_remote_code=True)
    eos_id = tok.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    if eos_id is None:
        eos_id = 0

    docs_by_dom: dict[str, list[str]] = defaultdict(list)
    with _open_text_auto(cpath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            txt = _render_record_text(rec, tok)
            if not txt and rec.get("fim_prefix"):
                txt = f"{rec.get('fim_prefix', '')}{rec.get('fim_middle', '')}{rec.get('fim_suffix', '')}"
            if len(txt) < 200:
                continue
            dom = str(rec.get("category") or rec.get("domain") or rec.get("bucket") or "general")
            docs_by_dom[dom].append(txt)

    rng = np.random.default_rng(20261211)
    train_pool: dict[str, list[str]] = defaultdict(list)
    val_pool: dict[str, list[str]] = defaultdict(list)

    for dom, dlist in sorted(docs_by_dom.items()):
        idx = rng.permutation(len(dlist))
        shuffled = [dlist[i] for i in idx]
        n_v = max(2, int(len(shuffled) * 0.12))
        val_pool[dom] = shuffled[:n_v]
        train_pool[dom] = shuffled[n_v:]

    def _pack_rows(pool: dict[str, list[str]], n_rows: int, seq_len: int, long_only: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        doms = sorted(pool.keys())
        streams: dict[str, list[str]] = {}
        cursors: dict[str, int] = {d: 0 for d in doms}
        for d in doms:
            cand = [t for t in pool[d] if (len(t) >= 18000 if long_only else True)]
            if not cand and long_only:
                cand = sorted(pool[d], key=len, reverse=True)[:10]
            streams[d] = cand

        rows_ids: list[list[int]] = []
        rows_mask: list[list[bool]] = []
        d_i = 0
        buf_ids: list[int] = []
        buf_mask: list[bool] = []
        safety = 0
        while len(rows_ids) < n_rows and safety < n_rows * 40:
            safety += 1
            dom = doms[d_i % len(doms)]
            d_i += 1
            cand = streams[dom]
            if not cand:
                continue
            txt = cand[cursors[dom] % len(cand)]
            cursors[dom] += 1
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) < 64:
                continue
            if long_only and len(ids) >= seq_len:
                n_cold = min(32, seq_len // 16)
                rows_ids.append(ids[:seq_len])
                rows_mask.append([False] * n_cold + [True] * (seq_len - n_cold))
                continue
            if buf_ids:
                buf_ids.append(int(eos_id))
                buf_mask.append(False)
            m_doc = [False] * min(32, len(ids)) + [True] * max(0, len(ids) - 32)
            buf_ids.extend(ids)
            buf_mask.extend(m_doc)
            while len(buf_ids) >= seq_len and len(rows_ids) < n_rows:
                rows_ids.append(buf_ids[:seq_len])
                rows_mask.append(buf_mask[:seq_len])
                buf_ids = buf_ids[seq_len:]
                buf_mask = buf_mask[seq_len:]

        if len(rows_ids) != n_rows:
            raise RuntimeError(f"Only packed {len(rows_ids)}/{n_rows} rows of len {seq_len}")
        return torch.tensor(rows_ids, dtype=torch.long), torch.tensor(rows_mask, dtype=torch.bool)

    tr4_ids, tr4_mask = _pack_rows(train_pool, n_train_4k, seq_4k, long_only=False)
    va4_ids, va4_mask = _pack_rows(val_pool, n_val_4k, seq_4k, long_only=False)
    if n_train_long > 0:
        trL_ids, trL_mask = _pack_rows(train_pool, n_train_long, seq_long, long_only=True)
    else:
        trL_ids = torch.empty((0, seq_long), dtype=torch.long)
        trL_mask = torch.empty((0, seq_long), dtype=torch.bool)
    if n_val_long > 0:
        vaL_ids, vaL_mask = _pack_rows(val_pool, n_val_long, seq_long, long_only=True)
    else:
        vaL_ids = torch.empty((0, seq_long), dtype=torch.long)
        vaL_mask = torch.empty((0, seq_long), dtype=torch.bool)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "train_4k_ids": tr4_ids, "train_4k_mask": tr4_mask,
            "val_4k_ids": va4_ids, "val_4k_mask": va4_mask,
            "train_long_ids": trL_ids, "train_long_mask": trL_mask,
            "val_long_ids": vaL_ids, "val_long_mask": vaL_mask,
            "domains": sorted(docs_by_dom.keys()),
        },
        out_path,
    )
    tot_toks = tr4_ids.numel() + trL_ids.numel()
    print(
        f"[fitq distill] Dataset packed in {time.time() - t0:.1f}s -> {out_path} | "
        f"train={n_train_4k}x{seq_4k} + {n_train_long}x{seq_long} ({tot_toks / 1e6:.2f}M toks) | "
        f"val={n_val_4k}x{seq_4k} + {n_val_long}x{seq_long} | domains={sorted(docs_by_dom.keys())}",
        flush=True,
    )
    return out_path


# ==================================================================================================
# 4. Single-Pass Reusable BF16 Teacher Extraction (Top-K + Multi-Depth JL Residual Sketches)
# ==================================================================================================

def _resolve_milestones(spec: str, n_layers: int) -> tuple[int, ...]:
    s = str(spec or "auto").strip().lower()
    if s in ("", "auto"):
        if n_layers < 4:
            return ()
        return tuple(sorted({max(0, (n_layers * q) // 4 - 1) for q in (1, 2, 3) if (n_layers * q) // 4 - 1 < n_layers - 1}))
    if s in ("none", "off"):
        return ()
    return tuple(sorted({int(x) for x in s.split(",") if x.strip() and 0 <= int(x) < n_layers - 1}))


def extract_teacher_bundle(
    bf16_dir: str | Path,
    dataset_path: Path,
    out_cache: Path,
    *,
    topk: int = 128,
    milestones: str | tuple[int, ...] = "auto",
    jl_dim: int = 256,
    batch_size_4k: int = 4,
    logit_chunk: int = 512,
    device: str = "cuda:0",
    capture_router_logits: bool = False,
    router_layers: str = "auto",
    router_topk: int = 32,
) -> Path:
    """Stream BF16 teacher model once over train+val and cache Top-K log-probs + JL residual sketches."""
    if out_cache.exists():
        if capture_router_logits:
            cached = torch.load(out_cache, weights_only=True)
            if "router_layers" not in cached:
                raise ValueError(
                    f"Cached teacher bundle at {out_cache} does not contain router logits required by "
                    f"--router-kl-weight > 0; pass a new --teacher-cache path or remove {out_cache}."
                )
            del cached
        print(f"[fitq distill] Reusing cached BF16 teacher at {out_cache} ({out_cache.stat().st_size / 1e9:.2f} GB)", flush=True)
        return out_cache

    from fitq.convert.arch import load_arch
    from fitq.convert.runner import LayerPrefetcher, ple_ctx

    t0 = time.time()
    dev = torch.device(device)
    dt = torch.bfloat16
    ds = torch.load(dataset_path, weights_only=True)

    groups = [
        (
            "4k",
            torch.cat([ds["train_4k_ids"], ds["val_4k_ids"]], dim=0),
            torch.cat([ds["train_4k_mask"], ds["val_4k_mask"]], dim=0),
            int(ds["train_4k_ids"].shape[0]),
            batch_size_4k,
        ),
    ]
    if ds["train_long_ids"].shape[0] + ds["val_long_ids"].shape[0] > 0:
        groups.append(
            (
                "long",
                torch.cat([ds["train_long_ids"], ds["val_long_ids"]], dim=0),
                torch.cat([ds["train_long_mask"], ds["val_long_mask"]], dim=0),
                int(ds["train_long_ids"].shape[0]),
                1,
            )
        )

    arch = load_arch(str(bf16_dir), dev, dtype=dt)
    n_layers = int(arch.n_layers)
    ms_tuple = _resolve_milestones(milestones, n_layers) if isinstance(milestones, str) else tuple(milestones)
    rtr_tag = f" + router-top{router_topk}({router_layers})" if capture_router_logits else ""
    print(f"[fitq distill] Step 1: Extracting BF16 Top-{topk} + JL-{jl_dim}@{ms_tuple}{rtr_tag} teacher ({n_layers} layers)...", flush=True)

    h_groups: dict[str, torch.Tensor] = {}
    jl_sketches: dict[str, dict[int, torch.Tensor]] = {}
    router_refs: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    captured_router_layers: list[int] = []
    rtr_spec = str(router_layers or "auto").strip().lower()
    rtr_explicit = (
        {int(x) for x in rtr_spec.split(",") if x.strip()}
        if rtr_spec not in ("", "auto", "all", "none", "off")
        else set()
    )
    rtr_stride = max(1, n_layers // 8)
    moe_seen = 0
    with torch.no_grad():
        for gname, ids_g, _m_g, _ntr, bs in groups:
            chunks = [arch.embed(ids_g[i : i + bs]).cpu() for i in range(0, ids_g.shape[0], bs)]
            h_groups[gname] = torch.cat(chunks, dim=0)
            jl_sketches[gname] = {}
            router_refs[gname] = {}
            del chunks

        hc_width = int(h_groups["4k"].shape[-1])
        jl_mats = {m: make_jl_matrix(hc_width, jl_dim, 9000 + m, dev) for m in ms_tuple}

        all_ids_flat = [ids_g for _, ids_g, _, _, _ in groups]
        prefetcher = LayerPrefetcher(arch, read_threads=4, thread_prefix="fitq-distill-bf16")
        prefetcher.prefetch(0)
        try:
            for l in range(n_layers):
                with ple_ctx(arch, [l], *all_ids_flat):
                    nxt = l + 1 if l + 1 < n_layers else None
                    layer = prefetcher.build(l, nxt)
                    rmod_l = discover_layer_router(arch, layer) if capture_router_logits else None
                    want_rtr_l = False
                    if rmod_l is not None and rtr_spec not in ("none", "off"):
                        if rtr_spec == "all":
                            want_rtr_l = True
                        elif rtr_spec in ("", "auto"):
                            want_rtr_l = (moe_seen % rtr_stride == 0)
                        else:
                            want_rtr_l = (l in rtr_explicit)
                        moe_seen += 1
                    if want_rtr_l:
                        captured_router_layers.append(l)

                    for gname, ids_g, _m_g, _ntr, bs in groups:
                        hg = h_groups[gname]
                        N_g, S_g = ids_g.shape
                        out_l = torch.empty_like(hg)
                        sk_l = torch.empty((N_g, S_g, jl_dim), dtype=torch.float16) if l in ms_tuple else None
                        P_m = jl_mats.get(l)
                        rtr_chunks: list[torch.Tensor] = []
                        for i in range(0, N_g, bs):
                            j = min(N_g, i + bs)
                            if want_rtr_l and rmod_l is not None:
                                cap_b: list[torch.Tensor] = []
                                h_r = rmod_l.register_forward_hook(
                                    lambda _m, _inp, out, _c=cap_b: _c.append(extract_router_logits(out))  # type: ignore[arg-type]
                                )
                                try:
                                    yb = arch.run_layer(layer, l, hg[i:j].to(dev), ids=ids_g[i:j])
                                finally:
                                    h_r.remove()
                                cap_valid = [t for t in cap_b if isinstance(t, torch.Tensor)]
                                if cap_valid and int(cap_valid[-1].shape[0]) == (j - i) * S_g:
                                    rl_b = cap_valid[-1].reshape(j - i, S_g, -1).cpu()
                                    rtr_chunks.append(rl_b)
                            else:
                                yb = arch.run_layer(layer, l, hg[i:j].to(dev), ids=ids_g[i:j])
                            out_l[i:j].copy_(yb.cpu())
                            if sk_l is not None and P_m is not None:
                                sk_l[i:j].copy_((yb.float() @ P_m).to(torch.float16).cpu())
                        h_groups[gname] = out_l
                        if sk_l is not None:
                            jl_sketches[gname][l] = sk_l
                        if want_rtr_l and rtr_chunks:
                            router_refs[gname][l] = pack_teacher_router_ref(
                                torch.cat(rtr_chunks, dim=0), router_topk=router_topk
                            )
                        del out_l, rtr_chunks
                    del layer
                if (l + 1) % 10 == 0 or l == n_layers - 1:
                    print(f"  [teacher] layer {l + 1}/{n_layers} ({(time.time() - t0) / 60:.2f}m)", flush=True)
        finally:
            prefetcher.close()

        head_w = arch.head_weight().to(device=dev, dtype=torch.float32)
        vocab_size = int(head_w.shape[0])
        tok_counts = torch.zeros(vocab_size, dtype=torch.int64)
        bundle: dict[str, Any] = {
            "milestones": list(ms_tuple),
            "jl_dim": jl_dim,
            "hc_width": hc_width,
            "topk": topk,
            "groups": {},
        }
        if capture_router_logits:
            bundle["router_layers"] = sorted(captured_router_layers)
            bundle["router_topk"] = int(router_topk)
        for gname, ids_g, mask_g, n_tr, _bs in groups:
            N_g, S_g = ids_g.shape
            pred_len = S_g - 1
            top_ids = torch.empty((N_g, pred_len, topk), dtype=torch.int32)
            top_lps = torch.empty((N_g, pred_len, topk), dtype=torch.float16)
            tail_mass = torch.empty((N_g, pred_len), dtype=torch.float16)
            hf_sample = arch.final(h_groups[gname][0:1].to(dev))
            final_D = int(hf_sample.shape[-1])
            P_final = make_jl_matrix(final_D, jl_dim, 9999, dev)
            final_sk = torch.empty((N_g, pred_len, jl_dim), dtype=torch.float16)
            del hf_sample

            for r in range(N_g):
                hf = arch.final(h_groups[gname][r : r + 1].to(dev))[:, :pred_len, :].squeeze(0).float()
                final_sk[r].copy_((hf @ P_final).to(torch.float16).cpu())
                for c0 in range(0, pred_len, logit_chunk):
                    c1 = min(pred_len, c0 + logit_chunk)
                    logits = F.linear(hf[c0:c1], head_w)
                    lps = F.log_softmax(logits, dim=-1)
                    vals, idx = torch.topk(lps, k=min(topk, vocab_size), dim=-1)
                    p_sum = vals.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
                    top_ids[r, c0:c1].copy_(idx.to(torch.int32).cpu())
                    top_lps[r, c0:c1].copy_(vals.to(torch.float16).cpu())
                    tail_mass[r, c0:c1].copy_((1.0 - p_sum).to(torch.float16).cpu())
                if r < n_tr:
                    tgt = ids_g[r, 1:]
                    tok_counts.scatter_add_(0, tgt, torch.ones_like(tgt, dtype=torch.int64))
                    t1 = top_ids[r, :, 0].long()
                    tok_counts.scatter_add_(0, t1, torch.ones_like(t1, dtype=torch.int64))

            bundle["final_D"] = final_D
            g_dict: dict[str, Any] = {
                "ids": ids_g,
                "kl_mask": mask_g[:, 1:].contiguous(),
                "n_train": n_tr,
                "top_ids": top_ids,
                "top_lps": top_lps,
                "tail_mass": tail_mass,
                "jl_sketches": jl_sketches[gname],
                "final_sketch": final_sk,
            }
            if capture_router_logits:
                g_dict["router_refs"] = router_refs[gname]
            bundle["groups"][gname] = g_dict
            del h_groups[gname]
        bundle["tok_counts"] = tok_counts
        del head_w, arch

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    out_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_cache)
    print(f"[fitq distill] Step 1 DONE in {(time.time() - t0) / 60:.2f}m -> {out_cache} ({out_cache.stat().st_size / 1e9:.2f} GB)", flush=True)
    return out_cache


# ==================================================================================================
# 5. Lossless Multi-Part FITQ 1.0 Binary Patcher (exact + packed s_row + plain8 u8/s_row)
# ==================================================================================================

def patch_fitq_model(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    exact_updates: dict[str, torch.Tensor],
    srow_updates: dict[str, torch.Tensor],
    plain8_u8_updates: dict[str, torch.Tensor],
    overwrite: bool = False,
) -> dict:
    """Losslessly copy a FITQ 1.0 model folder, patching exact ``data``, packed/plain8 ``s_row``,
    and plain8 ``u8`` in-place at their exact 64B-aligned offsets, recomputing full multi-part
    ``tensor_sha256`` + header10 signature, and running mandatory ``fitq verify --check-payloads``.

    Never destroys unrelated files in an existing directory and refuses ``src_dir == dst_dir``.
    """
    from fitq import verify as fitq_verify
    from fitq.format import header as hx

    src_p = Path(src_dir)
    dst_p = Path(dst_dir)
    if src_p.resolve() == dst_p.resolve():
        raise ValueError(f"Refusing in-place overwrite: src_dir and dst_dir resolve to the same path ({src_p.resolve()})")
    if dst_p.exists() and not dst_p.is_dir():
        raise ValueError(f"dst_dir exists and is not a directory: {dst_p}")
    if dst_p.exists():
        existing = list(dst_p.iterdir())
        if existing:
            is_fitq_dir = any(
                c.name.endswith(hx.FILE_EXT) or c.name == "distill_summary.json"
                for c in existing
            )
            if not is_fitq_dir and not overwrite:
                raise ValueError(
                    f"Refusing to write into non-empty directory {dst_p} (does not appear to be a FITQ output "
                    f"folder; choose an empty output directory or pass --overwrite-out)."
                )
    src_fitq = hx.resolve_weights_path(src_p)
    src_size = src_fitq.stat().st_size
    with open(src_fitq, "rb") as f:
        src_H, hdr, _src_text = hx._read_prefix_header_text(f, src_size, str(src_fitq))

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    if meta.get("snapshot") != "1.0":
        raise ValueError(f"Expected FITQ 1.0, got {meta.get('snapshot')!r}")

    dtypes_map = hx._dtypes()
    src_base = hx.PREFIX_BYTES + src_H
    new_meta = {k: v for k, v in meta.items() if k not in ("signature", "weights_sha256")}
    new_tensor_sha = dict(new_meta["tensor_sha256"])

    part_overrides: dict[str, dict[str, bytes]] = defaultdict(dict)

    for tname, t_val in sorted(exact_updates.items()):
        e = tensors[tname]
        if e["kind"] != "exact":
            raise ValueError(f"{tname}: expected exact, got {e['kind']}")
        want_dt = dtypes_map[e["dtype"]]
        t_cpu = t_val.detach().to(device="cpu", dtype=want_dt).contiguous()
        if list(t_cpu.shape) != list(e["shape"]):
            raise ValueError(f"{tname}: shape mismatch {list(t_cpu.shape)} != {list(e['shape'])}")
        if not bool(torch.isfinite(t_cpu).all()):
            raise ValueError(f"{tname}: non-finite exact values")
        raw = hx._as_bytes(t_cpu).tobytes()
        if len(raw) != e["parts"]["data"][1]:
            raise ValueError(f"{tname}: exact byte len mismatch")
        part_overrides[tname]["data"] = raw

    for tname, s_val in sorted(srow_updates.items()):
        e = tensors[tname]
        if e["kind"] not in ("packed", "plain8"):
            raise ValueError(f"{tname}: expected packed/plain8, got {e['kind']}")
        s_cpu = s_val.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if list(s_cpu.shape) != [e["shape"][0]]:
            raise ValueError(f"{tname}: s_row shape {tuple(s_cpu.shape)} != {[e['shape'][0]]}")
        if not bool(torch.isfinite(s_cpu).all()):
            raise ValueError(f"{tname}: non-finite s_row")
        if not bool((s_cpu != 0).all()):
            raise ValueError(f"{tname}: zero s_row forbidden by fitq verify")
        raw = hx._as_bytes(s_cpu).tobytes()
        if len(raw) != e["parts"]["s_row"][1]:
            raise ValueError(f"{tname}: s_row byte len mismatch")
        part_overrides[tname]["s_row"] = raw

    for tname, u8_val in sorted(plain8_u8_updates.items()):
        e = tensors[tname]
        if e["kind"] != "plain8":
            raise ValueError(f"{tname}: expected plain8, got {e['kind']}")
        u_cpu = u8_val.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        if list(u_cpu.shape) != list(e["shape"]):
            raise ValueError(f"{tname}: u8 shape mismatch")
        raw = hx._as_bytes(u_cpu).tobytes()
        if len(raw) != e["parts"]["u8"][1]:
            raise ValueError(f"{tname}: u8 byte len mismatch")
        part_overrides[tname]["u8"] = raw

    patches: list[tuple[int, int, bytes]] = []
    with open(src_fitq, "rb") as fi:
        for tname, overrides in sorted(part_overrides.items()):
            parts = tensors[tname]["parts"]
            thash = hashlib.sha256()
            for pname in sorted(parts.keys()):
                off, nb = parts[pname]
                if pname in overrides:
                    raw = overrides[pname]
                    thash.update(raw)
                    patches.append((off, nb, raw))
                else:
                    fi.seek(src_base + off)
                    rem = nb
                    while rem > 0:
                        chunk = fi.read(min(rem, 4 * 1024 * 1024))
                        if not chunk:
                            raise ValueError(f"Unexpected EOF reading {tname}.{pname}")
                        thash.update(chunk)
                        rem -= len(chunk)
            new_tensor_sha[tname] = thash.hexdigest()

    new_meta["tensor_sha256"] = {n: new_tensor_sha[n] for n in sorted(new_tensor_sha)}
    new_text = hx.header10_text(new_meta, tensors)
    new_H = hx._padded_header_len(len(new_text))

    dst_p.mkdir(parents=True, exist_ok=True)
    # Clean only stale FITQ verification/partial artifacts; never rmtree unrelated user files
    for child in list(dst_p.iterdir()):
        if child.is_file() and (child.name.endswith(hx.FILE_EXT + ".sha256") or child.name.endswith(".partial")):
            child.unlink()
    for child in sorted(src_p.iterdir()):
        if child.name.endswith(hx.FILE_EXT) or child.name.endswith(hx.FILE_EXT + ".sha256") or child.name.endswith(".partial"):
            continue
        if child.is_file():
            shutil.copyfile(child, dst_p / child.name)

    out_fitq = dst_p / src_fitq.name
    tmp_fitq = out_fitq.with_name(out_fitq.name + ".partial")
    out_base = hx.PREFIX_BYTES + new_H
    chunk_sz = 32 * 1024 * 1024

    print(
        f"[fitq distill] Writing patched FITQ 1.0: {len(exact_updates)} exact, "
        f"{len(srow_updates)} s_row, {len(plain8_u8_updates)} plain8 u8 ({len(patches)} parts) -> {out_fitq}...",
        flush=True,
    )
    with open(src_fitq, "rb") as fi, open(tmp_fitq, "wb") as fo:
        fo.write(hx.FORMAT_MAGIC + hx.FORMAT_VERSION.to_bytes(4, "little") + new_H.to_bytes(8, "little"))
        fo.write(new_text + b" " * (new_H - len(new_text)))
        fi.seek(src_base)
        while True:
            buf = fi.read(chunk_sz)
            if not buf:
                break
            fo.write(buf)
        for off, _nb, raw in patches:
            fo.seek(out_base + off)
            fo.write(raw)

    os.replace(tmp_fitq, out_fitq)
    print("[fitq distill] Running full fitq verify (payload SHA-256s + scales + folder files)...", flush=True)
    receipt = fitq_verify.verify_target(
        dst_p, write_sha256=True, check_payloads=True, require_folder_files=True
    )
    print(f"[fitq distill] fitq verify PASSED! weights_sha256={receipt['weights_sha256'][:16]}...", flush=True)
    return receipt


# ==================================================================================================
# 6. Exact Parameter Family Classifier
# ==================================================================================================

def classify_exact_param(
    tname: str,
    entry: dict[str, Any] | None = None,
    *,
    allow_exact_head: bool = False,
) -> tuple[str | None, float]:
    """Model-agnostic classifier returning ``(group_name, anchor_lambda)`` for an ``exact`` tensor,
    or ``(None, 0.0)`` to keep frozen. Uses FITQ ``HxFile`` entry role/shape metadata first, then
    universal structural patterns (zero model-family hardcoding).
    """
    low = tname.lower()
    role = str(entry.get("role", "")).strip().lower() if isinstance(entry, dict) else ""
    shape = list(entry.get("shape") or ()) if isinstance(entry, dict) else []

    if role in ("visual", "vision", "mtp", "drafter", "embedding", "table"):
        return None, 0.0
    if any(k in low for k in (".visual.", ".vision.", ".mtp.", "drafter.", "embed_tokens")) or low.startswith(("mtp.", "visual.", "vision.")):
        return None, 0.0

    is_head = (role == "head") or low == "lm_head.weight" or low.endswith(".lm_head.weight")
    if is_head:
        return ("exact_dense", 0.25) if allow_exact_head else (None, 0.0)

    if role in ("norms", "router"):
        return "exact_control", 0.05

    if shape and len(shape) <= 1:
        return "exact_control", 0.05

    # Universal 1D/control/gate/SSM parameter names
    if any(
        k in low
        for k in (
            "norm", "a_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b",
            "shared_expert_gate", ".gate.weight", ".router.weight", ".bias", "attn_sink",
        )
    ):
        return "exact_control", 0.05

    # Generic 2D router gate check by leaf name + bounded expert count
    parts = low.split(".")
    if len(parts) >= 2 and parts[-1] == "weight" and parts[-2] in ("gate", "router", "moe_gate", "moe_router"):
        if not shape or (len(shape) == 2 and int(shape[0]) <= 2048):
            return "exact_control", 0.05

    if role in ("shared", "attn", "mlp", "dense", "ssm", "linear_attn", "exact_misc") and len(shape) >= 2:
        return "exact_dense", (0.25 if role == "shared" else 0.20)

    if any(k in low for k in (".shared_expert.", ".shared_experts.")):
        return "exact_dense", 0.25
    if any(k in low for k in (".k_proj.", ".v_proj.", ".q_proj.", ".o_proj.", ".indexer.", ".down_proj.", ".up_proj.", ".gate_proj.")):
        return "exact_dense", 0.20
    return None, 0.0


# ==================================================================================================
# 7. Main FITQ Distillation Engine
# ==================================================================================================

def run_distill(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()

    import fitq.convert.a8 as a8_mod
    from fitq.convert.arch import load_arch
    from fitq.convert.runner import build_ckpt_local_inv, candidate_param_keys, ple_ctx
    from fitq.eval_weights import _apply_hx_layer, _input_rht, _weight_in_rotated
    from fitq.format.container import HxFile, resolve_weights_path
    from fitq.format.header import unpack_signs
    from fitq.text.ingest import DEFAULT_CALIB_PATH

    src_dir = Path(args.quant_in)
    dst_dir = Path(args.quant_out)
    if src_dir.resolve() == dst_dir.resolve():
        raise ValueError(f"Refusing in-place overwrite: --quant-in and --quant-out resolve to {src_dir.resolve()}")
    corpus_path = Path(args.corpus) if args.corpus else DEFAULT_CALIB_PATH
    dev = torch.device(args.device)

    want_eval_after = bool(getattr(args, "eval_after", False))
    baseline_eval_path = getattr(args, "baseline_eval", None)
    baseline_flips_path = getattr(args, "baseline_flips", None)
    if want_eval_after and baseline_eval_path:
        from fitq.distill_promote import load_baseline_eval_json

        load_baseline_eval_json(baseline_eval_path)

    margin_weight = float(getattr(args, "margin_weight", 0.0))
    margin_p_thresh = float(getattr(args, "margin_p_thresh", 0.85))
    margin_gamma = float(getattr(args, "margin_gamma", 0.95))
    margin_norm = str(getattr(args, "margin_norm", "active")).strip().lower()
    margin_min_active_denom = float(getattr(args, "margin_min_active_denom", 16.0))
    margin_danger_margin = float(getattr(args, "margin_danger_margin", 2.5))
    margin_danger_boost = float(getattr(args, "margin_danger_boost", 12.0))
    margin_danger_temp = float(getattr(args, "margin_danger_temp", 0.75))
    kl_focal_beta = float(getattr(args, "kl_focal_beta", 0.0))
    kl_focal_scale = float(getattr(args, "kl_focal_scale", 0.15))
    kl_focal_cap = float(getattr(args, "kl_focal_cap", 8.0))
    router_kl_weight = float(getattr(args, "router_kl_weight", 0.0))
    router_margin_weight = float(getattr(args, "router_margin_weight", 0.0))
    want_router_reg = (router_kl_weight > 0.0) or (router_margin_weight > 0.0)
    router_layers_spec = str(getattr(args, "router_layers", "auto"))
    router_topk = int(getattr(args, "router_topk", 32))
    head_freq_damp = bool(getattr(args, "head_freq_damp", False))
    head_soft_min_count = int(getattr(args, "head_soft_min_count", 2))
    train_exact_head = bool(getattr(args, "train_exact_head", False))
    plain8_role_filter = str(getattr(args, "plain8_role_filter", "all"))
    mine_hard_rows = bool(getattr(args, "mine_hard_rows", False))
    hard_top_frac = float(getattr(args, "hard_top_frac", 0.30))
    hard_oversample = int(getattr(args, "hard_oversample", 2))
    guard_rev_kl = bool(getattr(args, "guard_rev_kl", True))
    rev_kl_tol_pct = float(getattr(args, "rev_kl_tol_pct", 0.5))
    guard_flips = bool(getattr(args, "guard_flips", False))
    max_flip_regress = int(getattr(args, "max_flip_regress", 0))
    guard_kl_p99 = bool(getattr(args, "guard_kl_p99", False))
    kl_p99_tol_pct = float(getattr(args, "kl_p99_tol_pct", 2.0))
    select_metric = str(getattr(args, "select_metric", "kl_fwd"))
    swa_top_k = max(0, int(getattr(args, "swa_top_k", 3)))
    patience = max(0, int(getattr(args, "patience", 0)))
    eval_ema_every = bool(getattr(args, "eval_ema_every", False))
    overwrite_out = bool(getattr(args, "overwrite_out", False))

    dataset_path, teacher_cache = resolve_distill_cache_paths(
        orig_model=args.orig,
        quant_out=dst_dir,
        corpus_path=corpus_path,
        dataset_cache=getattr(args, "dataset_cache", None),
        teacher_cache=getattr(args, "teacher_cache", None),
        cache_spec={
            "train_4k": int(args.train_4k),
            "train_long": int(args.train_long),
            "val_4k": int(args.val_4k),
            "val_long": int(args.val_long),
            "seq_4k": int(args.seq_4k),
            "seq_long": int(args.seq_long),
            "topk": int(args.topk),
            "milestones": str(args.milestones),
            "jl_dim": int(args.jl_dim),
            "capture_router_logits": bool(want_router_reg),
            "router_layers": (router_layers_spec if want_router_reg else "off"),
            "router_topk": (int(router_topk) if want_router_reg else 0),
        },
    )

    build_balanced_dataset(
        corpus_path,
        args.orig,
        dataset_path,
        n_train_4k=args.train_4k,
        n_train_long=args.train_long,
        n_val_4k=args.val_4k,
        n_val_long=args.val_long,
        seq_4k=args.seq_4k,
        seq_long=args.seq_long,
    )

    extract_teacher_bundle(
        args.orig,
        dataset_path,
        teacher_cache,
        topk=args.topk,
        milestones=args.milestones,
        jl_dim=args.jl_dim,
        batch_size_4k=4,
        device=args.device,
        capture_router_logits=want_router_reg,
        router_layers=router_layers_spec,
        router_topk=router_topk,
    )

    td = torch.load(teacher_cache, weights_only=True)
    tok_counts = td["tok_counts"]
    groups_td = td["groups"]
    milestones = tuple(int(m) for m in td.get("milestones", ()))
    router_layers_td = tuple(int(l) for l in td.get("router_layers", ()))
    jl_dim = int(td["jl_dim"])
    hc_width = int(td["hc_width"])
    final_D = int(td["final_D"])

    dt = torch.bfloat16
    print(f"[fitq distill] Step 2: Loading FITQ model from {src_dir} onto {dev}...", flush=True)
    t_load = time.time()
    arch = load_arch(args.orig, dev, dtype=dt)
    n_layers = int(arch.n_layers)
    final_idx = n_layers - 1
    hx = HxFile(str(resolve_weights_path(src_dir)), device=dev)
    lin_names = hx.linear_names()

    embed_tname = lin_names.get((-1, "embed_tokens"))
    if embed_tname is None and arch.st.embedding_name in hx.tensors and hx.entry(arch.st.embedding_name)["kind"] != "exact":
        embed_tname = arch.st.embedding_name
    if embed_tname is not None:
        arch.embed_w = hx.weight(embed_tname).to(device=dev, dtype=dt)
    embed_groups: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for gname, gd in groups_td.items():
            ids_g = gd["ids"]
            embed_groups[gname] = torch.cat(
                [arch.embed(ids_g[i : i + 4]).cpu() for i in range(0, ids_g.shape[0], 4)], dim=0
            )
    arch.embed_w = None

    head_tname = lin_names.get((-1, "lm_head"))
    if head_tname is None and hasattr(arch, "st") and arch.st.head_name in hx.tensors:
        head_tname = arch.st.head_name
    if head_tname is None and getattr(arch, "head_name", None) in hx.tensors:
        head_tname = arch.head_name
    head_u = _input_rht(hx, head_tname, dev) if head_tname is not None else None
    if head_tname is not None:
        quant_head_t = (_weight_in_rotated(hx, head_tname) if head_u is not None else hx.weight(head_tname)).to(
            device=dev, dtype=dt
        )
    else:
        quant_head_t = arch.head_weight().to(device=dev, dtype=dt)
    quant_head: torch.Tensor | nn.Parameter = quant_head_t
    quant_head.requires_grad_(False)

    param_groups_map: dict[str, list[nn.Parameter]] = defaultdict(list)
    exact_tracked: dict[str, tuple[nn.Parameter, torch.Tensor, float]] = {}
    srow_tracked: dict[str, tuple[nn.Parameter, torch.Tensor, float, float, torch.Tensor | None, torch.Tensor | None]] = {}
    plain8_tracked: dict[str, tuple[nn.Parameter, torch.Tensor, int]] = {}

    head_alpha = None
    head_s_orig = None
    head_mask = None
    head_grad_scale = None
    head_kind = hx.entry(head_tname)["kind"] if (head_tname is not None and head_tname in hx.tensors) else None
    if args.train_head_srow and head_tname is not None and head_kind in ("packed", "plain8"):
        head_s_orig = hx._fp16(head_tname, "s_row").to(dev)
        head_alpha = nn.Parameter(torch.ones(head_s_orig.shape, device=dev, dtype=torch.float32))
        head_mask_cpu, head_gs_cpu = compute_head_freq_scales(
            tok_counts,
            head_min_count=args.head_min_count,
            head_soft_min_count=head_soft_min_count,
            freq_damp=head_freq_damp,
        )
        head_mask = head_mask_cpu.to(dev)
        head_grad_scale = head_gs_cpu.to(dev) if head_gs_cpu is not None else None
        param_groups_map["s_row_head"].append(head_alpha)
        srow_tracked[head_tname] = (head_alpha, head_s_orig.cpu(), 0.95, 1.05, head_mask_cpu, head_gs_cpu)
        mode_tag = (
            f"freq-damped soft_min>={head_soft_min_count} full>={args.head_min_count}"
            if head_freq_damp
            else f"count>={args.head_min_count}"
        )
        print(
            f"  [head] lm_head s_row unlocked: {int(head_mask.sum().item()):,}/{head_mask.numel():,} "
            f"active tokens ({mode_tag})",
            flush=True,
        )
    elif train_exact_head and head_tname is not None and head_kind == "exact":
        quant_head = nn.Parameter(quant_head_t.clone())
        param_groups_map["exact_dense"].append(quant_head)
        exact_tracked[head_tname] = (quant_head, quant_head.detach().float().cpu().clone(), 0.25)
        print(f"  [head] exact lm_head unlocked ({tuple(quant_head.shape)})", flush=True)

    if hasattr(arch, "norm") and isinstance(arch.norm, nn.Module):
        for p in arch.norm.parameters():
            p.requires_grad_(False)
        norm_params = dict(arch.norm.named_parameters())
        for tname, e in hx.tensors.items():
            if e["kind"] != "exact" or ".layers." in tname or ".visual." in tname or "mtp" in tname:
                continue
            matched_k = next((nk for nk in norm_params if tname.endswith("." + nk) or tname == nk), None)
            if matched_k is not None:
                p = norm_params[matched_k]
                if list(p.shape) == list(e["shape"]):
                    p.data.copy_(hx.exact_tensor(tname).to(device=dev, dtype=p.dtype))
                    p.requires_grad_(True)
                    param_groups_map["exact_control"].append(p)
                    exact_tracked[tname] = (p, p.detach().float().cpu().clone(), 0.05)

    inv_local, renames = build_ckpt_local_inv(arch.st if hasattr(arch, "st") else None)
    layers = nn.ModuleList()
    router_modules: dict[int, nn.Module] = {}
    router_top_ks: dict[int, int] = {}
    n_dense_srow = 0
    n_plain8_qat = 0
    n_expert_srow = 0

    for l in range(n_layers):
        layer = arch.build_layer(l)
        _apply_hx_layer(arch, layer, l, hx, lin_names, activation="a8")

        ex_mod = arch.experts(layer)
        if ex_mod is not None:
            for attr in ("_fitq_gu_lo", "_fitq_dn_lo"):
                if hasattr(ex_mod, attr):
                    setattr(ex_mod, attr, None)

        for p in layer.parameters():
            p.requires_grad_(False)

        params = dict(layer.named_parameters())
        modules = dict(layer.named_modules())
        lpfx = arch.layer_prefix(l)

        # (A) Attach Walsh s_row (packed / plain8) OR optional INT8-STE QAT (plain8 when --train-plain8)
        for (li, short_name), tname in sorted(lin_names.items()):
            if li != l:
                continue
            ent = hx.entry(tname)
            if ent.get("role") == "table" or ent["kind"] not in ("packed", "plain8"):
                continue
            cands = candidate_param_keys(short_name, inv_local, renames)
            tkey = next((c for c in cands if c in params), None)
            if tkey is None:
                continue
            mod_path = tkey[: -len(".weight")] if tkey.endswith(".weight") else tkey
            mod = modules.get(mod_path)
            if type(mod) is not nn.Linear:
                continue
            u_in = _input_rht(hx, tname, dev)
            if u_in is None:
                continue

            rot_out = int(ent.get("rot_out", 1))
            n_out = int(ent["shape"][0])
            s_orig = hx._fp16(tname, "s_row").to(dev)
            if rot_out > 1:
                neg = unpack_signs(hx._raw(tname, "out_signs"), n_out, tname)
                out_signs = (1.0 - 2.0 * neg.to(torch.float32)).to(dev)
            else:
                out_signs = None

            alpha = nn.Parameter(torch.ones(n_out, device=dev, dtype=torch.float32))
            param_groups_map["s_row_dense"].append(alpha)
            srow_tracked[tname] = (alpha, s_orig.cpu(), 0.85, 1.15, None, None)

            if (
                args.train_plain8
                and ent["kind"] == "plain8"
                and match_plain8_role_filter(tname, plain8_role_filter, role=ent.get("role"))
            ):
                u8_raw = hx.u8(tname).to(dev)
                q_orig_int = (u8_raw.to(torch.int16) - 128).to(torch.float32)
                q_cont = nn.Parameter(q_orig_int.clone())
                mod.weight.data = torch.empty(0, device=dev, dtype=dt)
                if hasattr(mod, "_fitq_w_lo"):
                    mod._fitq_w_lo = None
                bind_plain8_qat_linear(
                    mod, u_in, q_cont, q_orig_int, alpha, s_orig, out_signs, rot_out,
                    lsb_clamp=args.plain8_lsb, scale_lo=0.85, scale_hi=1.15,
                )
                param_groups_map["plain8_qat"].append(q_cont)
                plain8_tracked[tname] = (q_cont, q_orig_int.cpu(), args.plain8_lsb)
                n_plain8_qat += 1
            else:
                w_lo = getattr(mod, "_fitq_w_lo", None)
                bind_walsh_srow_linear(
                    mod, u_in, w_lo, alpha, s_orig, out_signs, rot_out,
                    clamp_lo=0.85, clamp_hi=1.15,
                )
                n_dense_srow += 1

        # (B) Attach Walsh s_row to all routed MoE experts (gate_up + down) in this layer
        ex_map = hx._experts.get(l)
        if ex_mod is not None and ex_map is not None and args.train_expert_srow:
            E = len(ex_map)
            e0_gu = hx.entry(ex_map[0]["gate_up"])
            e0_dn = hx.entry(ex_map[0]["down"])
            n_gu, rot_gu = int(e0_gu["shape"][0]), int(e0_gu.get("rot_out", 1))
            n_dn, rot_dn = int(e0_dn["shape"][0]), int(e0_dn.get("rot_out", 1))

            s_gu = torch.stack([hx._fp16(ex_map[e]["gate_up"], "s_row") for e in range(E)], dim=0).to(dev)
            s_dn = torch.stack([hx._fp16(ex_map[e]["down"], "s_row") for e in range(E)], dim=0).to(dev)
            if rot_gu > 1:
                sg_gu = torch.stack(
                    [
                        1.0 - 2.0 * unpack_signs(hx._raw(ex_map[e]["gate_up"], "out_signs"), n_gu, ex_map[e]["gate_up"]).float()
                        for e in range(E)
                    ],
                    dim=0,
                ).to(device=dev, dtype=torch.int8)
            else:
                sg_gu = None
            if rot_dn > 1:
                sg_dn = torch.stack(
                    [
                        1.0 - 2.0 * unpack_signs(hx._raw(ex_map[e]["down"], "out_signs"), n_dn, ex_map[e]["down"]).float()
                        for e in range(E)
                    ],
                    dim=0,
                ).to(device=dev, dtype=torch.int8)
            else:
                sg_dn = None

            alpha_gu = nn.Parameter(torch.ones((E, n_gu), device=dev, dtype=torch.float32))
            alpha_dn = nn.Parameter(torch.ones((E, n_dn), device=dev, dtype=torch.float32))
            param_groups_map["s_row_experts"].extend([alpha_gu, alpha_dn])

            u_cache: dict[tuple[str, int], Any] = {}

            def _get_u(tname_):
                ent_ = hx.entry(tname_)
                ri = int(ent_.get("rot_in", 1))
                if ri <= 1:
                    return None
                k_ = (str(ent_["sign_in"]), ri)
                if k_ not in u_cache:
                    u_cache[k_] = _input_rht(hx, tname_, dev)
                return u_cache[k_]

            u_gu_list = [_get_u(ex_map[e]["gate_up"]) for e in range(E)]
            u_dn_list = [_get_u(ex_map[e]["down"]) for e in range(E)]
            gu_keys = {
                (str(hx.entry(ex_map[e]["gate_up"]).get("sign_in")), int(hx.entry(ex_map[e]["gate_up"]).get("rot_in", 1)))
                for e in range(E)
            }
            shared_u_gu = u_gu_list[0] if len(gu_keys) == 1 else None

            bind_walsh_srow_experts(
                ex_mod, u_gu_list, u_dn_list, shared_u_gu,
                alpha_gu=alpha_gu, s_orig_gu=s_gu, signs_gu=sg_gu, rot_out_gu=rot_gu,
                alpha_dn=alpha_dn, s_orig_dn=s_dn, signs_dn=sg_dn, rot_out_dn=rot_dn,
                clamp_lo=0.85, clamp_hi=1.15,
            )
            for e in range(E):
                srow_tracked[ex_map[e]["gate_up"]] = (alpha_gu, s_gu[e].cpu(), 0.85, 1.15, None, None)
            ex_mod._distill_ex_map = ex_map
            n_expert_srow += 2 * E

        # (C) Unfreeze eligible exact continuous tensors in this layer
        for tname, e in hx.tensors.items():
            if e["kind"] != "exact" or not tname.startswith(lpfx):
                continue
            grp, lam = classify_exact_param(tname, e)
            if grp is None:
                continue
            short = tname[len(lpfx) :]
            cands = candidate_param_keys(short, inv_local, renames)
            tkey = next((c for c in cands if c in params), None)
            if tkey is None and short in params:
                tkey = short
            if tkey is not None:
                p = params[tkey]
                if list(p.shape) == list(e["shape"]):
                    p.data.copy_(hx.exact_tensor(tname).to(device=dev, dtype=p.dtype))
                    p.requires_grad_(True)
                    param_groups_map[grp].append(p)
                    exact_tracked[tname] = (p, p.detach().float().cpu().clone(), lam)

        if want_router_reg and l in router_layers_td:
            rmod_l = discover_layer_router(arch, layer)
            if rmod_l is not None:
                router_modules[l] = rmod_l
                router_top_ks[l] = discover_router_top_k(arch, rmod_l)

        layers.append(layer)
        if (l + 1) % 10 == 0 or l == n_layers - 1:
            used_gb = (torch.cuda.memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
            print(f"  [load] {l + 1}/{n_layers} layers | VRAM={used_gb:.1f} GiB ({time.time() - t_load:.1f}s)", flush=True)

    hx.close()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    lr_table = {
        "s_row_experts": args.lr_srow_experts,
        "s_row_dense": args.lr_srow_dense,
        "s_row_head": args.lr_srow_head,
        "exact_control": args.lr_exact_control,
        "exact_dense": args.lr_exact_dense,
        "plain8_qat": args.lr_plain8,
    }
    opt_groups = []
    all_params: list[nn.Parameter] = []
    print("[fitq distill] Trainable parameter inventory:", flush=True)
    for gname in ("s_row_experts", "s_row_dense", "s_row_head", "exact_control", "exact_dense", "plain8_qat"):
        plist = param_groups_map.get(gname, [])
        if not plist:
            continue
        nelem = sum(p.numel() for p in plist)
        print(f"  - {gname:15s}: {len(plist):4d} tensors | {nelem / 1e6:7.2f}M params | lr={lr_table[gname]:.2e}", flush=True)
        opt_groups.append({"params": plist, "lr": lr_table[gname], "base_lr": lr_table[gname], "name": gname})
        all_params.extend(plist)

    tot_params = sum(p.numel() for p in all_params)
    used_gb = (torch.cuda.memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    print(
        f"[fitq distill] Step 2 DONE in {(time.time() - t_load) / 60:.2f}m | "
        f"TOTAL={tot_params / 1e6:.2f}M params (dense_srow={n_dense_srow}, expert_srow={n_expert_srow}, "
        f"plain8_qat={n_plain8_qat}, exact={len(exact_tracked)}) | VRAM={used_gb:.1f} GiB",
        flush=True,
    )

    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95), weight_decay=0.0)
    jl_mats = {m: make_jl_matrix(hc_width, jl_dim, 9000 + m, dev) for m in milestones}
    P_final = make_jl_matrix(final_D, jl_dim, 9999, dev)

    def snapshot_params() -> list[torch.Tensor]:
        return [p.detach().cpu().clone() for p in all_params]

    def load_snapshot(snap: list[torch.Tensor]) -> None:
        with torch.no_grad():
            for p, s in zip(all_params, snap):
                p.copy_(s.to(device=p.device, dtype=p.dtype))

    def forward_row(
        gname: str,
        row_i: int,
        *,
        use_ckpt: bool,
        hid_weight: float,
        collect_val_stats: bool = False,
    ) -> tuple[torch.Tensor, float, float, float, dict[int, float], dict[str, Any]]:
        gd = groups_td[gname]
        x = embed_groups[gname][row_i : row_i + 1].to(dev)
        if use_ckpt:
            x = x.detach().requires_grad_(True)
        id_row = gd["ids"][row_i : row_i + 1]

        hid_loss = torch.zeros((), device=dev, dtype=torch.float32)
        router_loss = torch.zeros((), device=dev, dtype=torch.float32)
        rtr_refs_g = gd.get("router_refs") if (want_router_reg and router_modules) else None
        n_rtr_active = 0
        rel_mses: dict[int, float] = {}
        n_ms = len(milestones) + 1

        m_row = gd["kl_mask"][row_i].to(dev)
        rtr_mask_row: torch.Tensor | None = None
        if rtr_refs_g is not None:
            rtr_mask_row = torch.zeros((int(id_row.shape[1]),), device=dev, dtype=torch.bool)
            m_len = min(int(m_row.shape[0]), int(rtr_mask_row.shape[0]))
            rtr_mask_row[:m_len] = m_row[:m_len]

        for l_idx, layer in enumerate(layers):
            rmod_l = router_modules.get(l_idx) if (rtr_refs_g is not None and l_idx in rtr_refs_g) else None
            if rmod_l is not None and rtr_refs_g is not None:
                t_ref_row = {k: v[row_i] for k, v in rtr_refs_g[l_idx].items()}
                rtr_k_l = router_top_ks.get(l_idx, 2)
                n_rtr_active += 1
                if use_ckpt:
                    def _fn_rtr(
                        h_in,
                        _l=l_idx,
                        _layer=layer,
                        _ids=id_row,
                        _rmod=rmod_l,
                        _tref=t_ref_row,
                        _rmask=rtr_mask_row,
                        _rk=rtr_k_l,
                    ):
                        cap: list[torch.Tensor] = []
                        h_hook = _rmod.register_forward_hook(
                            lambda _m, _inp, out, _c=cap: _c.append(extract_router_logits(out))  # type: ignore[arg-type]
                        )
                        try:
                            y_out = arch.run_layer(_layer, _l, h_in, ids=_ids)
                        finally:
                            h_hook.remove()
                        cap_v = [t for t in cap if isinstance(t, torch.Tensor)]
                        if cap_v and int(cap_v[-1].shape[0]) == int(_tref["lps"].shape[0]):
                            rl_l = router_logit_kl_loss(
                                cap_v[-1],
                                _tref,
                                mask=_rmask,
                                kl_weight=router_kl_weight,
                                router_margin_weight=router_margin_weight,
                                router_top_k=_rk,
                            )
                        else:
                            rl_l = y_out.sum() * 0.0
                        return y_out, rl_l

                    x, rl_l = checkpoint(_fn_rtr, x, use_reentrant=False)
                    router_loss = router_loss + rl_l
                else:
                    cap_ng: list[torch.Tensor] = []
                    h_hook = rmod_l.register_forward_hook(
                        lambda _m, _inp, out, _c=cap_ng: _c.append(extract_router_logits(out))  # type: ignore[arg-type]
                    )
                    try:
                        x = arch.run_layer(layer, l_idx, x, ids=id_row)
                    finally:
                        h_hook.remove()
                    cap_v = [t for t in cap_ng if isinstance(t, torch.Tensor)]
                    if cap_v and int(cap_v[-1].shape[0]) == int(t_ref_row["lps"].shape[0]):
                        router_loss = router_loss + router_logit_kl_loss(
                            cap_v[-1],
                            t_ref_row,
                            mask=rtr_mask_row,
                            kl_weight=router_kl_weight,
                            router_margin_weight=router_margin_weight,
                            router_top_k=rtr_k_l,
                        )
            elif use_ckpt:
                def _fn(h_in, _l=l_idx, _layer=layer, _ids=id_row):
                    return arch.run_layer(_layer, _l, h_in, ids=_ids)

                x = checkpoint(_fn, x, use_reentrant=False)
            else:
                x = arch.run_layer(layer, l_idx, x, ids=id_row)

            if l_idx in jl_mats:
                t_sk = gd["jl_sketches"][l_idx][row_i].to(dev, dtype=torch.float32)
                s_sk = x.squeeze(0).float() @ jl_mats[l_idx]
                mse_m = (s_sk - t_sk).pow(2).mean() / (t_sk.pow(2).mean() + 1e-4)
                rel_mses[l_idx] = float(mse_m.detach().item())
                if hid_weight > 0.0:
                    hid_loss = hid_loss + mse_m / n_ms

        hf = arch.final(x)[:, :-1, :].squeeze(0)
        t_fsk = gd["final_sketch"][row_i].to(dev, dtype=torch.float32)
        s_fsk = hf.float() @ P_final
        mse_f = (s_fsk - t_fsk).pow(2).mean() / (t_fsk.pow(2).mean() + 1e-4)
        rel_mses[final_idx] = float(mse_f.detach().item())
        if hid_weight > 0.0:
            hid_loss = hid_loss + mse_f / n_ms

        active_pos = torch.nonzero(m_row, as_tuple=False).squeeze(-1)
        if active_pos.numel() == 0:
            z = hf.sum() * 0.0
            return z, 0.0, 0.0, 1.0, rel_mses, {"kl_tokens": np.empty((0,), dtype=np.float32), "hc_flips": 0, "hc_total": 0}

        hf_act = hf.index_select(0, active_pos)
        ti_act = gd["top_ids"][row_i].to(dev, dtype=torch.long).index_select(0, active_pos)
        tl_act = gd["top_lps"][row_i].to(dev, dtype=torch.float32).index_select(0, active_pos)
        tt_act = gd["tail_mass"][row_i].to(dev, dtype=torch.float32).index_select(0, active_pos)

        total_act = int(active_pos.numel())
        chunk = 256
        loss_kl = torch.zeros((), device=dev, dtype=torch.float32)
        loss_margin_sum = torch.zeros((), device=dev, dtype=torch.float32)
        margin_hc_tot = 0
        margin_active_tot = 0
        fwd_acc = 0.0
        rev_acc = 0.0
        top1_acc = 0.0
        val_kl_parts: list[np.ndarray] = []
        val_hc_flips = 0
        val_hc_total = 0

        head_r = (
            ste_fp16_scale_ratio(
                head_alpha,
                head_s_orig,
                lo=0.95,
                hi=1.05,
                active_mask=head_mask,
                grad_scale=head_grad_scale,
            )
            if (head_alpha is not None and head_s_orig is not None)
            else None
        )

        eff_kl_beta = kl_focal_beta if use_ckpt else 0.0
        use_row_focal = eff_kl_beta > 0.0
        loss_kl_wsum = torch.zeros((), device=dev, dtype=torch.float32)
        loss_kl_wtot = torch.zeros((), device=dev, dtype=torch.float32)

        if use_ckpt and not collect_val_stats:
            # Checkpoint each 256-token lm_head + KL + margin chunk so PyTorch frees
            # [chunk, vocab] fp32 logits immediately instead of holding all 16-32 chunks
            # (~24 GiB on 8K rows with 248K vocab) simultaneously until backward().
            head_r_arg = head_r if head_r is not None else torch.empty((0,), device=dev, dtype=torch.float32)
            has_head_r = head_r is not None

            def _logit_chunk_fn(
                hc_in: torch.Tensor,
                hr_in: torch.Tensor,
                qh_in: torch.Tensor,
                ti_c: torch.Tensor,
                tl_c: torch.Tensor,
                tt_c: torch.Tensor,
            ):
                if head_u is not None:
                    a_h, s_h = a8_mod.quantize_activation_a8(hc_in, head_u)
                    logits_c = F.linear(a_h.to(dt), qh_in).float() * s_h
                else:
                    logits_c = F.linear(hc_in.to(dt), qh_in).float()
                if has_head_r:
                    logits_c = logits_c * hr_in
                if use_row_focal:
                    l_primary, l_wtot, l_fwd_c, l_rev_c, t1_c = symmetric_topk_tail_kl(
                        logits_c, ti_c, tl_c, tt_c,
                        rev_weight=args.rev_kl_weight,
                        kl_focal_beta=eff_kl_beta,
                        kl_focal_scale=kl_focal_scale,
                        kl_focal_cap=kl_focal_cap,
                        return_focal_sums=True,
                    )
                else:
                    l_primary, l_fwd_c, l_rev_c, t1_c = symmetric_topk_tail_kl(
                        logits_c, ti_c, tl_c, tt_c,
                        rev_weight=args.rev_kl_weight,
                    )
                    l_wtot = torch.zeros((), device=logits_c.device, dtype=torch.float32)
                if margin_weight > 0.0:
                    m_sum_c, m_cnt_c, m_act_c = focal_margin_hinge_loss(
                        logits_c, ti_c, tl_c,
                        p_thresh=margin_p_thresh,
                        gamma=margin_gamma,
                        danger_margin=margin_danger_margin,
                        danger_boost=margin_danger_boost,
                        danger_temp=margin_danger_temp,
                        reduction="sum",
                        return_active_count=True,
                    )
                else:
                    m_sum_c = torch.zeros((), device=logits_c.device, dtype=torch.float32)
                    m_cnt_c, m_act_c = 0, 0
                cnt_t = torch.tensor([m_cnt_c, m_act_c], device=logits_c.device, dtype=torch.int64)
                return l_primary, l_wtot, m_sum_c, l_fwd_c.detach(), l_rev_c.detach(), t1_c.detach(), cnt_t

            for c0 in range(0, total_act, chunk):
                c1 = min(total_act, c0 + chunk)
                w_c = (c1 - c0) / total_act
                l_primary, l_wtot, m_sum_c, l_fwd, l_rev, t1, cnt_t = checkpoint(
                    _logit_chunk_fn,
                    hf_act[c0:c1],
                    head_r_arg,
                    quant_head,
                    ti_act[c0:c1],
                    tl_act[c0:c1],
                    tt_act[c0:c1],
                    use_reentrant=False,
                )
                if use_row_focal:
                    loss_kl_wsum = loss_kl_wsum + l_primary
                    loss_kl_wtot = loss_kl_wtot + l_wtot
                else:
                    loss_kl = loss_kl + l_primary * w_c
                m_cnt_c = int(cnt_t[0].item())
                m_act_c = int(cnt_t[1].item())
                if margin_weight > 0.0 and m_cnt_c > 0:
                    loss_margin_sum = loss_margin_sum + m_sum_c
                    margin_hc_tot += m_cnt_c
                    margin_active_tot += m_act_c
                fwd_acc += float(l_fwd.item()) * w_c
                rev_acc += float(l_rev.item()) * w_c
                top1_acc += float(t1.item()) * w_c
        else:
            for c0 in range(0, total_act, chunk):
                c1 = min(total_act, c0 + chunk)
                w_c = (c1 - c0) / total_act
                hc = hf_act[c0:c1]
                if head_u is not None:
                    a_h, s_h = a8_mod.quantize_activation_a8(hc, head_u)
                    logits_c = F.linear(a_h.to(dt), quant_head).float() * s_h
                else:
                    logits_c = F.linear(hc.to(dt), quant_head).float()
                if head_r is not None:
                    logits_c = logits_c * head_r
                if use_row_focal:
                    if collect_val_stats:
                        l_wsum, l_wtot, l_fwd, l_rev, t1, kl_tok_c, hcf_c, hct_c = symmetric_topk_tail_kl(
                            logits_c, ti_act[c0:c1], tl_act[c0:c1], tt_act[c0:c1],
                            rev_weight=args.rev_kl_weight,
                            kl_focal_beta=eff_kl_beta,
                            kl_focal_scale=kl_focal_scale,
                            kl_focal_cap=kl_focal_cap,
                            return_per_token=True,
                            return_focal_sums=True,
                        )
                        val_kl_parts.append(kl_tok_c.cpu().numpy())
                        val_hc_flips += hcf_c
                        val_hc_total += hct_c
                    else:
                        l_wsum, l_wtot, l_fwd, l_rev, t1 = symmetric_topk_tail_kl(
                            logits_c, ti_act[c0:c1], tl_act[c0:c1], tt_act[c0:c1],
                            rev_weight=args.rev_kl_weight,
                            kl_focal_beta=eff_kl_beta,
                            kl_focal_scale=kl_focal_scale,
                            kl_focal_cap=kl_focal_cap,
                            return_focal_sums=True,
                        )
                    loss_kl_wsum = loss_kl_wsum + l_wsum
                    loss_kl_wtot = loss_kl_wtot + l_wtot
                elif collect_val_stats:
                    l_sym, l_fwd, l_rev, t1, kl_tok_c, hcf_c, hct_c = symmetric_topk_tail_kl(
                        logits_c, ti_act[c0:c1], tl_act[c0:c1], tt_act[c0:c1],
                        rev_weight=args.rev_kl_weight,
                        return_per_token=True,
                    )
                    val_kl_parts.append(kl_tok_c.cpu().numpy())
                    val_hc_flips += hcf_c
                    val_hc_total += hct_c
                    loss_kl = loss_kl + l_sym * w_c
                else:
                    l_sym, l_fwd, l_rev, t1 = symmetric_topk_tail_kl(
                        logits_c, ti_act[c0:c1], tl_act[c0:c1], tt_act[c0:c1],
                        rev_weight=args.rev_kl_weight,
                    )
                    loss_kl = loss_kl + l_sym * w_c
                if margin_weight > 0.0 and use_ckpt:
                    m_sum_c, m_cnt_c, m_act_c = focal_margin_hinge_loss(
                        logits_c, ti_act[c0:c1], tl_act[c0:c1],
                        p_thresh=margin_p_thresh,
                        gamma=margin_gamma,
                        danger_margin=margin_danger_margin,
                        danger_boost=margin_danger_boost,
                        danger_temp=margin_danger_temp,
                        reduction="sum",
                        return_active_count=True,
                    )
                    if m_cnt_c > 0:
                        loss_margin_sum = loss_margin_sum + m_sum_c
                        margin_hc_tot += m_cnt_c
                        margin_active_tot += m_act_c
                fwd_acc += float(l_fwd.detach().item()) * w_c
                rev_acc += float(l_rev.detach().item()) * w_c
                top1_acc += float(t1.detach().item()) * w_c

        if use_row_focal:
            loss_kl = loss_kl_wsum / loss_kl_wtot.clamp_min(1e-8)

        total = loss_kl + hid_weight * hid_loss
        margin_val_logged = 0.0
        if margin_weight > 0.0 and margin_hc_tot > 0:
            m_denom = (
                max(float(margin_active_tot), float(margin_min_active_denom))
                if margin_norm == "active"
                else float(margin_hc_tot)
            )
            m_norm_loss = loss_margin_sum / m_denom
            total = total + margin_weight * m_norm_loss
            margin_val_logged = float(m_norm_loss.detach().item())
        if want_router_reg and n_rtr_active > 0:
            total = total + (router_loss / float(n_rtr_active))

        extra_stats: dict[str, Any] = {
            "kl_tokens": np.concatenate(val_kl_parts) if val_kl_parts else np.empty((0,), dtype=np.float32),
            "hc_flips": val_hc_flips,
            "hc_total": val_hc_total,
            "margin_loss": margin_val_logged,
            "margin_active": margin_active_tot,
            "router_loss": float((router_loss / float(n_rtr_active)).detach().item()) if n_rtr_active > 0 else 0.0,
        }
        return total, fwd_acc, rev_acc, top1_acc, rel_mses, extra_stats

    train_4k_items: list[tuple[str, int]] = []
    train_long_items: list[tuple[str, int]] = []
    val_items: list[tuple[str, int]] = []
    for gname, gd in groups_td.items():
        n_tr = int(gd["n_train"])
        n_tot = int(gd["ids"].shape[0])
        if gname == "long":
            train_long_items.extend((gname, r) for r in range(n_tr))
        else:
            train_4k_items.extend((gname, r) for r in range(n_tr))
        val_items.extend((gname, r) for r in range(n_tr, n_tot))
    if args.max_train_4k > 0:
        train_4k_items = train_4k_items[: args.max_train_4k]
    if args.max_train_long >= 0:
        train_long_items = train_long_items[: args.max_train_long]
    train_items = train_4k_items + train_long_items

    def eval_validation() -> dict[str, Any]:
        all_rows: list[dict[str, Any]] = []
        by_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        ms_acc: dict[int, list[float]] = defaultdict(list)
        with torch.no_grad():
            for gname, ri in val_items:
                _, lf, lr_, t1, mses, xst = forward_row(
                    gname, ri, use_ckpt=False, hid_weight=0.0, collect_val_stats=True
                )
                row_rec = {
                    "kl_fwd": lf,
                    "kl_rev": lr_,
                    "top1": t1,
                    "kl_tokens": xst["kl_tokens"],
                    "hc_flips": int(xst["hc_flips"]),
                    "hc_total": int(xst["hc_total"]),
                }
                all_rows.append(row_rec)
                by_grp[gname].append(row_rec)
                for k, v in mses.items():
                    ms_acc[k].append(v)
        out: dict[str, Any] = aggregate_weighted_val_rows(all_rows)
        if "4k" in by_grp and "long" in by_grp:
            out["val_4k"] = aggregate_weighted_val_rows(by_grp["4k"])
            out["val_long"] = aggregate_weighted_val_rows(by_grp["long"])
        for k, vs in sorted(ms_acc.items()):
            out[f"mse_L{k}"] = float(np.mean(vs))
        return out

    exact_anchors = [(p, orig.to(dev), lam) for p, orig, lam in exact_tracked.values()]
    all_ids_flat = [gd["ids"] for gd in groups_td.values()]

    def _fmt_val_tail(vm: dict[str, Any]) -> str:
        s = (
            f"p99={vm['kl_p99']:.4f} max={vm['kl_max']:.2f} "
            f"hc_flips={vm['hc_flips']}/{vm['hc_total']} ({vm['hc_flip_rate'] * 100:.3f}%)"
        )
        if "val_4k" in vm and "val_long" in vm:
            s += (
                f" [4k={vm['val_4k']['kl_fwd']:.5f}/fl={vm['val_4k']['hc_flips']} "
                f"long={vm['val_long']['kl_fwd']:.5f}/fl={vm['val_long']['hc_flips']}]"
            )
        return s

    best_improved_any = False
    mine_info: dict[str, Any] | None = None
    stopped_early = False
    with autograd_patches(), ple_ctx(arch, list(range(n_layers)), *all_ids_flat):
        v0 = eval_validation()
        best_metrics = dict(v0)
        best_snap = snapshot_params()
        ema_snap = snapshot_params()
        ema_decay = args.ema_decay
        best_ema_metrics: dict[str, Any] | None = None
        best_ema_snap: list[torch.Tensor] | None = None
        top_k_snaps: list[tuple[float, int, dict[str, Any], list[torch.Tensor]]] = []

        def _val_rank_score(vm: dict[str, Any]) -> float:
            if select_metric == "composite":
                b_kl = max(float(v0["kl_fwd"]), 1e-8)
                b_fr = max(float(v0.get("hc_flip_rate", 0.0)), 1e-5)
                return (float(vm["kl_fwd"]) / b_kl) + 0.25 * (float(vm.get("hc_flip_rate", 0.0)) / b_fr)
            return float(vm["kl_fwd"])

        def _record_topk_snap(step_num: int, vm: dict[str, Any], snap: list[torch.Tensor]) -> None:
            if swa_top_k <= 0:
                return
            top_k_snaps.append((_val_rank_score(vm), int(step_num), dict(vm), snap))
            top_k_snaps.sort(key=lambda x: (x[0], x[1]))
            if len(top_k_snaps) > swa_top_k:
                del top_k_snaps[swa_top_k:]

        # Optional Stage 0 on-corpus hard-row curriculum mining (strictly on train_items only, cached on disk)
        train_row_scores: dict[tuple[str, int], dict[str, float | int]] | None = None
        if mine_hard_rows and train_items:
            t_mine = time.time()
            w_src_p = resolve_weights_path(src_dir)
            w_st = w_src_p.stat()
            mine_key_src = json.dumps(
                {
                    "quant": str(w_src_p.resolve()),
                    "size": int(w_st.st_size),
                    "mtime_ns": int(w_st.st_mtime_ns),
                    "teacher": str(teacher_cache.resolve()),
                    "items": [[g, int(i)] for g, i in train_items],
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            mine_key = hashlib.sha256(mine_key_src.encode("utf-8")).hexdigest()[:12]
            mine_cache_path = teacher_cache.parent / f"mine_scores_{mine_key}.json"
            loaded_mine = False
            if mine_cache_path.is_file():
                try:
                    raw_mc = json.loads(mine_cache_path.read_text(encoding="utf-8"))
                    if isinstance(raw_mc, dict) and len(raw_mc) == len(train_items):
                        parsed_mc: dict[tuple[str, int], dict[str, float | int]] = {}
                        for gname, ri in train_items:
                            rec_m = raw_mc.get(f"{gname}:{ri}")
                            if isinstance(rec_m, dict):
                                parsed_mc[(gname, ri)] = {
                                    "hc_flips": int(rec_m["hc_flips"]),
                                    "kl_p99": float(rec_m["kl_p99"]),
                                    "kl_fwd": float(rec_m["kl_fwd"]),
                                }
                        if len(parsed_mc) == len(train_items):
                            train_row_scores = parsed_mc
                            loaded_mine = True
                except Exception:
                    loaded_mine = False
            if not loaded_mine:
                train_row_scores = {}
                with torch.no_grad():
                    for gname, ri in train_items:
                        _, lf_m, _lr_m, _t1_m, _ms_m, xst_m = forward_row(
                            gname, ri, use_ckpt=False, hid_weight=0.0, collect_val_stats=True
                        )
                        kt_m = xst_m["kl_tokens"]
                        p99_m = float(np.percentile(kt_m, 99)) if kt_m.size > 0 else 0.0
                        train_row_scores[(gname, ri)] = {
                            "hc_flips": int(xst_m["hc_flips"]),
                            "kl_p99": p99_m,
                            "kl_fwd": float(lf_m),
                        }
                try:
                    mine_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    mine_cache_path.write_text(
                        json.dumps({f"{g}:{i}": v for (g, i), v in train_row_scores.items()}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                except OSError:
                    pass
            preview_sched, mine_info = build_curriculum_schedule(
                train_items, train_row_scores, hard_top_frac=hard_top_frac, hard_oversample=hard_oversample, seed=42
            )
            epoch_len = len(preview_sched)
            src_tag = "cached" if loaded_mine else f"{time.time() - t_mine:.1f}s"
            print(
                f"[fitq distill] Stage 0 hard-row mining ({src_tag}): "
                f"{mine_info['flip_rows']}/{mine_info['total_train_rows']} train rows had flips "
                f"(total={mine_info['total_train_flips']}); oversampling top {mine_info['n_hard_selected']} "
                f"rows x{mine_info['hard_oversample']} -> {epoch_len} rows/epoch",
                flush=True,
            )
        else:
            epoch_len = len(train_items)

        total_updates = max(1, (epoch_len * args.epochs) // args.grad_accum)
        print(
            f"[fitq distill] Step 3: Starting streaming micro-distillation "
            f"({epoch_len} train rows/ep, {len(val_items)} val rows, grad_accum={args.grad_accum}, "
            f"{total_updates} updates, rev_kl={args.rev_kl_weight}, kl_focal={kl_focal_beta}, "
            f"hid={args.hid_start}->{args.hid_end}, margin_w={margin_weight} [{margin_norm}], "
            f"router_kl={router_kl_weight}/margin={router_margin_weight} [{len(router_modules)} layers], "
            f"swa_top_k={swa_top_k}, patience={patience})...",
            flush=True,
        )

        ms_str = " ".join(f"L{m}={v0.get(f'mse_L{m}', 0):.4f}" for m in (*milestones, final_idx))
        peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        print(
            f"  [step   0/{total_updates}] BASELINE val_fwd={v0['kl_fwd']:.6f} val_rev={v0['kl_rev']:.6f} "
            f"top1={v0['top1'] * 100:.2f}% | {_fmt_val_tail(v0)} | {ms_str} | peak_vram={peak_gb:.1f} GiB",
            flush=True,
        )

        step = 0
        micro = 0
        no_improve_evals = 0
        tr_fwd_acc = 0.0
        tr_rev_acc = 0.0
        optimizer.zero_grad(set_to_none=True)
        rng = np.random.default_rng(42)

        for ep_i in range(args.epochs):
            if train_row_scores is not None:
                ep_items, _ = build_curriculum_schedule(
                    train_items,
                    train_row_scores,
                    hard_top_frac=hard_top_frac,
                    hard_oversample=hard_oversample,
                    seed=42 + ep_i,
                )
            else:
                order = rng.permutation(len(train_items)).tolist()
                ep_items = [train_items[idx_item] for idx_item in order]

            for gname, row_i in ep_items:
                if gname == "long" and dev.type == "cuda":
                    torch.cuda.empty_cache()
                t_row = time.time()
                prog = min(1.0, step / max(1, total_updates))
                hid_w = args.hid_start * (1.0 - prog) + args.hid_end * prog

                loss_row, lf, lr_, _t1, _mses, _xst = forward_row(gname, row_i, use_ckpt=True, hid_weight=hid_w)

                reg = torch.zeros((), device=dev, dtype=torch.float32)
                if exact_anchors:
                    r_ex = torch.zeros((), device=dev, dtype=torch.float32)
                    for p, orig_p, lam in exact_anchors:
                        diff = p.float() - orig_p
                        r_ex = r_ex + lam * (diff.pow(2).sum() / (orig_p.pow(2).sum() + 1e-6))
                    reg = reg + r_ex / len(exact_anchors)

                total_loss = (loss_row + args.anchor_scale * reg) / args.grad_accum
                total_loss.backward()
                tr_fwd_acc += lf
                tr_rev_acc += lr_
                micro += 1

                if micro % args.grad_accum == 0:
                    step += 1
                    warmup = max(2, total_updates // 10)
                    if step <= warmup:
                        lr_mult = step / warmup
                    else:
                        p_cos = (step - warmup) / max(1, total_updates - warmup)
                        lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p_cos)))
                    for pg in optimizer.param_groups:
                        pg["lr"] = pg["base_lr"] * lr_mult

                    active_srow_masks = capture_active_srow_masks(optimizer) if args.srow_reg > 0.0 else {}
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    optimizer.step()
                    if args.srow_reg > 0.0:
                        apply_active_srow_proximal_decay(
                            optimizer,
                            active_srow_masks,
                            srow_reg=args.srow_reg,
                            anchor_scale=args.anchor_scale,
                        )
                    optimizer.zero_grad(set_to_none=True)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                    with torch.no_grad():
                        for e_t, p in zip(ema_snap, all_params):
                            e_t.mul_(ema_decay).add_(p.detach().cpu(), alpha=1.0 - ema_decay)

                    avg_f = tr_fwd_acc / args.grad_accum
                    avg_r = tr_rev_acc / args.grad_accum
                    tr_fwd_acc = 0.0
                    tr_rev_acc = 0.0

                    if step % args.eval_every == 0 or step == total_updates:
                        vm = eval_validation()
                        improved, hold_reasons = is_better_val_checkpoint(
                            vm,
                            best_metrics,
                            v0,
                            guard_rev_kl=guard_rev_kl,
                            rev_kl_tol_pct=rev_kl_tol_pct,
                            guard_flips=guard_flips,
                            max_flip_regress=max_flip_regress,
                            guard_kl_p99=guard_kl_p99,
                            kl_p99_tol_pct=kl_p99_tol_pct,
                            select_metric=select_metric,
                        )
                        if not hold_reasons:
                            # Eligible guarded snapshot (even if #2/#3) can join Top-K SWA soup
                            snap_cur = snapshot_params()
                            if improved or (swa_top_k > 1 and _val_rank_score(vm) < _val_rank_score(v0)):
                                _record_topk_snap(step, vm, snap_cur)
                        if improved:
                            best_improved_any = True
                            best_metrics = dict(vm)
                            best_snap = snap_cur
                            no_improve_evals = 0
                        else:
                            no_improve_evals += 1

                        if eval_ema_every:
                            live_backup = snapshot_params()
                            load_snapshot(ema_snap)
                            vm_ema = eval_validation()
                            load_snapshot(live_backup)
                            ema_ref = best_ema_metrics if best_ema_metrics is not None else v0
                            ema_ok, _ = is_better_val_checkpoint(
                                vm_ema,
                                ema_ref,
                                v0,
                                guard_rev_kl=guard_rev_kl,
                                rev_kl_tol_pct=rev_kl_tol_pct,
                                guard_flips=guard_flips,
                                max_flip_regress=max_flip_regress,
                                guard_kl_p99=guard_kl_p99,
                                kl_p99_tol_pct=kl_p99_tol_pct,
                                select_metric=select_metric,
                            )
                            if ema_ok:
                                best_ema_metrics = dict(vm_ema)
                                best_ema_snap = [t.clone() for t in ema_snap]

                        mark = " *BEST*" if improved else (f" [HOLD:{','.join(hold_reasons)}]" if hold_reasons else "")
                        ms_s = " ".join(f"L{m}={vm.get(f'mse_L{m}', 0):.4f}" for m in (*milestones, final_idx))
                        print(
                            f"  [step {step:3d}/{total_updates}] mult={lr_mult:.2f} hid={hid_w:.2f} "
                            f"tr_fwd={avg_f:.5f} val_fwd={vm['kl_fwd']:.6f} "
                            f"({(vm['kl_fwd'] - v0['kl_fwd']) / max(v0['kl_fwd'], 1e-12) * 100:+.2f}%) "
                            f"val_rev={vm['kl_rev']:.6f} ({(vm['kl_rev'] - v0['kl_rev']) / max(v0['kl_rev'], 1e-12) * 100:+.2f}%) "
                            f"top1={vm['top1'] * 100:.2f}% | {_fmt_val_tail(vm)} | {ms_s}{mark} ({(time.time() - t_start) / 60:.1f}m)",
                            flush=True,
                        )
                        if patience > 0 and no_improve_evals >= patience:
                            stopped_early = True
                            print(
                                f"  [early-stop] {no_improve_evals} consecutive evals without improvement "
                                f"(patience={patience}); proceeding to EMA/SWA selection.",
                                flush=True,
                            )
                            break
                    else:
                        print(
                            f"  [step {step:3d}/{total_updates}] mult={lr_mult:.2f} tr_fwd={avg_f:.5f} "
                            f"tr_rev={avg_r:.5f} ({time.time() - t_row:.1f}s/row)",
                            flush=True,
                        )
            if stopped_early:
                break

        winner_kind = "best"
        winner_snap = best_snap

        # Evaluate candidate soups / EMAs: final EMA, running best EMA (if tracked), and Top-K SWA soup
        final_candidates: list[tuple[str, list[torch.Tensor]]] = [("ema", ema_snap)]
        if best_ema_snap is not None:
            final_candidates.append(("best_ema", best_ema_snap))
        if swa_top_k >= 2 and len(top_k_snaps) >= 2:
            swa_snap = average_param_snapshots([item[3] for item in top_k_snaps])
            final_candidates.append((f"swa_top{len(top_k_snaps)}", swa_snap))

        for cand_name, cand_snap in final_candidates:
            load_snapshot(cand_snap)
            v_cand = eval_validation()
            print(
                f"  [{cand_name} eval] val_fwd={v_cand['kl_fwd']:.6f} "
                f"({(v_cand['kl_fwd'] - v0['kl_fwd']) / max(v0['kl_fwd'], 1e-12) * 100:+.2f}%) "
                f"val_rev={v_cand['kl_rev']:.6f} ({(v_cand['kl_rev'] - v0['kl_rev']) / max(v0['kl_rev'], 1e-12) * 100:+.2f}%) "
                f"top1={v_cand['top1'] * 100:.2f}% | {_fmt_val_tail(v_cand)}",
                flush=True,
            )
            cand_better, _cand_reasons = is_better_val_checkpoint(
                v_cand,
                best_metrics,
                v0,
                guard_rev_kl=guard_rev_kl,
                rev_kl_tol_pct=rev_kl_tol_pct,
                guard_flips=guard_flips,
                max_flip_regress=max_flip_regress,
                guard_kl_p99=guard_kl_p99,
                kl_p99_tol_pct=kl_p99_tol_pct,
                select_metric=select_metric,
            )
            if cand_better:
                best_improved_any = True
                best_metrics = dict(v_cand)
                winner_kind = cand_name
                winner_snap = cand_snap

        load_snapshot(winner_snap)

    print(
        f"[fitq distill] Distillation DONE (winner={winner_kind}): "
        f"val_fwd {v0['kl_fwd']:.6f} -> {best_metrics['kl_fwd']:.6f} "
        f"({(best_metrics['kl_fwd'] - v0['kl_fwd']) / max(v0['kl_fwd'], 1e-12) * 100:+.2f}%) | "
        f"val_rev {v0['kl_rev']:.6f} -> {best_metrics['kl_rev']:.6f} "
        f"({(best_metrics['kl_rev'] - v0['kl_rev']) / max(v0['kl_rev'], 1e-12) * 100:+.2f}%) | "
        f"top1 {v0['top1'] * 100:.2f}% -> {best_metrics['top1'] * 100:.2f}% | "
        f"hc_flips {v0['hc_flips']} -> {best_metrics['hc_flips']}",
        flush=True,
    )

    if not best_improved_any and not args.force_write:
        print("[fitq distill] Validation objective did not improve under active guards; skipping binary write.", flush=True)
        raise SystemExit(2)

    exact_out: dict[str, torch.Tensor] = {
        tname: p.detach().cpu().clone() for tname, (p, _orig, _lam) in exact_tracked.items()
    }

    srow_out: dict[str, torch.Tensor] = {}
    srow_shifts: list[tuple[float, str]] = []
    expert_tnames: set[str] = set()
    for layer in layers:
        ex_mod = arch.experts(layer)
        if ex_mod is not None and hasattr(ex_mod, "_distill_ex_map"):
            ex_map = ex_mod._distill_ex_map
            a_gu = ex_mod._distill_alpha_gu.detach().clamp(0.85, 1.15).cpu()
            s_gu = ex_mod._distill_s_orig_gu.detach().float().cpu()
            a_dn = ex_mod._distill_alpha_dn.detach().clamp(0.85, 1.15).cpu()
            s_dn = ex_mod._distill_s_orig_dn.detach().float().cpu()
            for e_i, em in ex_map.items():
                tn_gu, tn_dn = em["gate_up"], em["down"]
                expert_tnames.add(tn_gu)
                expert_tnames.add(tn_dn)
                srow_out[tn_gu] = (s_gu[e_i] * a_gu[e_i]).to(torch.float16)
                srow_out[tn_dn] = (s_dn[e_i] * a_dn[e_i]).to(torch.float16)
            parts_gu = ex_map[0]["gate_up"].split(".")
            l_lbl = parts_gu[parts_gu.index("layers") + 1] if "layers" in parts_gu else "?"
            srow_shifts.append((float((a_gu - 1.0).abs().mean().item()), f"L{l_lbl}.experts.gate_up"))
            srow_shifts.append((float((a_dn - 1.0).abs().mean().item()), f"L{l_lbl}.experts.down"))

    for tname, (alpha_p, s_orig_cpu, lo, hi, mask_cpu, gs_cpu) in srow_tracked.items():
        if tname in expert_tnames:
            continue
        a_raw = alpha_p.detach().cpu()
        if gs_cpu is not None:
            a_raw = 1.0 + gs_cpu.float() * (a_raw - 1.0)
        a_c = a_raw.clamp(lo, hi)
        if mask_cpu is not None:
            a_c = torch.where(mask_cpu, a_c, torch.ones_like(a_c))
        srow_out[tname] = (s_orig_cpu.float() * a_c).to(torch.float16)
        srow_shifts.append((float((a_c - 1.0).abs().mean().item()), tname))

    plain8_out: dict[str, torch.Tensor] = {}
    plain8_flip_rates: list[float] = []
    for tname, (q_cont, q_orig_cpu, lsb_c) in plain8_tracked.items():
        q_lo = (q_orig_cpu - lsb_c).clamp(-127.0, 127.0)
        q_hi = (q_orig_cpu + lsb_c).clamp(-127.0, 127.0)
        q_int = torch.round(q_cont.detach().cpu()).clamp(q_lo, q_hi)
        plain8_flip_rates.append(float((q_int != q_orig_cpu).float().mean().item()))
        plain8_out[tname] = (q_int.to(torch.int16) + 128).clamp(1, 255).to(torch.uint8)

    srow_shifts.sort(reverse=True)
    print("[fitq distill] Top-10 highest mean |alpha-1| s_row shifts:", flush=True)
    for sh, tn in srow_shifts[:10]:
        print(f"  {sh * 100:5.2f}%  {tn}", flush=True)
    if plain8_flip_rates:
        print(f"[fitq distill] plain8 mean INT8 code flip rate: {np.mean(plain8_flip_rates) * 100:.2f}%", flush=True)

    n_swa_cands = len(top_k_snaps)
    del layers, arch, optimizer, exact_anchors, quant_head, best_snap, ema_snap, winner_snap, top_k_snaps, best_ema_snap, final_candidates
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    receipt = patch_fitq_model(
        src_dir,
        dst_dir,
        exact_updates=exact_out,
        srow_updates=srow_out,
        plain8_u8_updates=plain8_out,
        overwrite=overwrite_out,
    )
    summary: dict[str, Any] = {
        "recipe": str(getattr(args, "recipe", "default")),
        "winner_ckpt": winner_kind,
        "stopped_early": stopped_early,
        "swa_candidates": n_swa_cands,
        "val_before": v0,
        "val_after": best_metrics,
        "val_fwd_delta_pct": round((best_metrics["kl_fwd"] - v0["kl_fwd"]) / max(v0["kl_fwd"], 1e-12) * 100.0, 3),
        "val_rev_delta_pct": round((best_metrics["kl_rev"] - v0["kl_rev"]) / max(v0["kl_rev"], 1e-12) * 100.0, 3),
        "trainable_params_M": round(tot_params / 1e6, 2),
        "updated_exact": len(exact_out),
        "updated_srow": len(srow_out),
        "updated_plain8": len(plain8_out),
        "top_srow_shifts": [(round(s, 5), n) for s, n in srow_shifts[:15]],
        "weights_sha256": receipt["weights_sha256"],
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    if mine_info is not None:
        summary["curriculum_mining"] = mine_info
    if want_eval_after:
        from fitq.distill_promote import run_post_distill_promotion

        promo = run_post_distill_promotion(
            orig_model=args.orig,
            quant_in=src_dir,
            quant_out=dst_dir,
            verify_receipt=receipt,
            default_device=args.device,
            baseline_eval_path=baseline_eval_path,
            baseline_flips_path=baseline_flips_path,
            eval_preset=getattr(args, "eval_preset", None),
            eval_text=getattr(args, "eval_text", None),
            eval_gpus=getattr(args, "eval_gpus", None),
            eval_args=getattr(args, "eval_args", None),
            promote_out=getattr(args, "promote_out", None),
            max_rev_kl_regress_pct=float(getattr(args, "max_rev_kl_regress_pct", 0.5)),
            require_flip_nonregress=bool(getattr(args, "require_flip_nonregress", True)),
        )
        summary["promotion"] = {
            "decision": promo["decision"],
            "promote": promo["promote"],
            "failed_checks": promo["failed_checks"],
            "summary": promo["summary"],
            **({"flip_lifecycle": promo["flip_lifecycle"]} if "flip_lifecycle" in promo else {}),
        }
    (dst_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("FITQ_DISTILL_DONE " + json.dumps(summary), flush=True)
    return summary


DISTILL_RECIPES: dict[str, dict[str, Any]] = {
    "default": {},
    "tail-focus": {
        "rev_kl_weight": 0.25,
        "margin_weight": 0.08,
        "margin_p_thresh": 0.85,
        "margin_gamma": 0.95,
        "margin_norm": "active",
        "kl_focal_beta": 2.0,
        "router_kl_weight": 0.03,
        "router_margin_weight": 0.02,
        "head_freq_damp": True,
        "head_soft_min_count": 2,
        "mine_hard_rows": True,
        "hard_top_frac": 0.30,
        "hard_oversample": 2,
        "guard_rev_kl": True,
        "guard_flips": True,
        "select_metric": "composite",
        "eval_every": 8,
        "eval_ema_every": True,
        "swa_top_k": 3,
        "patience": 5,
        "lr_srow_experts": 1.5e-4,
        "lr_srow_dense": 6e-5,
        "lr_srow_head": 3e-5,
        "lr_exact_control": 1e-5,
        "lr_exact_dense": 8e-6,
    },
}


class _DistillArgParser(argparse.ArgumentParser):
    """ArgumentParser that applies ``--recipe`` preset defaults while preserving explicit CLI overrides."""

    def parse_args(self, args: list[str] | None = None, namespace: argparse.Namespace | None = None) -> argparse.Namespace:
        ns = super().parse_args(args=args, namespace=namespace)
        recipe_name = str(getattr(ns, "recipe", "default") or "default").strip().lower()
        overrides = DISTILL_RECIPES.get(recipe_name)
        if not overrides:
            return ns

        # Re-parse with SUPPRESS defaults on a fresh shadow parser to find strictly explicit CLI flags
        shadow = _build_distill_parser(cls=argparse.ArgumentParser, suppress_optional_defaults=True)
        explicit_ns = shadow.parse_args(args=args)
        explicit_keys = set(vars(explicit_ns).keys())
        for k, v in overrides.items():
            if k not in explicit_keys:
                setattr(ns, k, v)
        return ns


def _build_distill_parser(
    *,
    cls: type[argparse.ArgumentParser] = _DistillArgParser,
    suppress_optional_defaults: bool = False,
) -> argparse.ArgumentParser:
    ap = cls(
        prog="fitq distill",
        description="FITQ 1.0 post-quant end-to-end Walsh-Hadamard s_row + exact KL micro-distillation",
    )
    ap.add_argument("--orig", required=True, help="BF16 Hugging Face teacher model directory")
    ap.add_argument("--quant-in", required=True, help="Input verified FITQ 1.0 model folder (read-only)")
    ap.add_argument("--quant-out", required=True, help="Output patched & verified FITQ 1.0 model folder")
    ap.add_argument(
        "--recipe",
        choices=list(DISTILL_RECIPES.keys()),
        default="default",
        help="Named hyperparameter preset (default: default; tail-focus enables calibrated margin+tail+router+SWA stack; explicit CLI flags always override)",
    )
    ap.add_argument("--corpus", default=None, help="Multi-domain JSONL/JSONL.GZ corpus (default: bundled default_calib)")
    ap.add_argument("--device", default="cuda:0", help="Execution device (default: cuda:0)")
    ap.add_argument(
        "--dataset-cache",
        default=None,
        help="Optional explicit dataset cache .pt path (default: collision-free auto path)",
    )
    ap.add_argument(
        "--teacher-cache",
        default=None,
        help="Optional explicit teacher cache .pt path (default: collision-free auto path)",
    )
    ap.add_argument("--train-4k", type=int, default=256)
    ap.add_argument("--train-long", type=int, default=16)
    ap.add_argument("--val-4k", type=int, default=20)
    ap.add_argument("--val-long", type=int, default=4)
    ap.add_argument("--seq-4k", type=int, default=4096)
    ap.add_argument("--seq-long", type=int, default=8192)
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--milestones", default="auto", help="Comma-separated JL residual depths or 'auto' (default: auto)")
    ap.add_argument("--jl-dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=16)
    ap.add_argument("--rev-kl-weight", type=float, default=0.15)
    ap.add_argument(
        "--kl-focal-beta",
        type=float,
        default=0.0,
        help="Tail-KL focal reweighting beta (default: 0.0; recommended: 1.5-3.0)",
    )
    ap.add_argument("--kl-focal-scale", type=float, default=0.15, help="KL scale divisor for tail-KL focal weight (default: 0.15)")
    ap.add_argument("--kl-focal-cap", type=float, default=8.0, help="Max normalized ratio cap for tail-KL focal weight (default: 8.0)")
    ap.add_argument("--hid-start", type=float, default=0.05)
    ap.add_argument("--hid-end", type=float, default=0.0)
    ap.add_argument("--anchor-scale", type=float, default=1.0)
    ap.add_argument("--srow-reg", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.92)
    # Curvature-matched micro-distillation LRs
    ap.add_argument("--lr-srow-experts", type=float, default=4e-4)
    ap.add_argument("--lr-srow-dense", type=float, default=1.5e-4)
    ap.add_argument("--lr-srow-head", type=float, default=8e-5)
    ap.add_argument("--lr-exact-control", type=float, default=2e-5)
    ap.add_argument("--lr-exact-dense", type=float, default=1.5e-5)
    ap.add_argument("--lr-plain8", type=float, default=1.5e-2)
    ap.add_argument("--plain8-lsb", type=int, default=3)
    ap.add_argument(
        "--plain8-role-filter",
        default="all",
        help="Select plain8 tensors for INT8-STE QAT when --train-plain8 is set: all, none, o_proj, attn, mlp, or comma-separated globs/re:patterns (default: all)",
    )
    ap.add_argument("--head-min-count", type=int, default=16)
    ap.add_argument(
        "--head-freq-damp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Smooth sqrt(count / head_min_count) frequency damping for rare lm_head s_row rows (default: False for legacy hard cutoff)",
    )
    ap.add_argument(
        "--head-soft-min-count",
        type=int,
        default=2,
        help="Minimum token count unlocked under --head-freq-damp (zero-seen rows always stay frozen; default: 2)",
    )
    ap.add_argument(
        "--train-exact-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in micro-adaptation when lm_head is stored as an exact tensor (default: False)",
    )
    # Margin-aware and discrete-boundary refinement objectives (opt-in, default 0.0 for backward compatibility)
    ap.add_argument(
        "--margin-weight",
        type=float,
        default=0.0,
        help="Focal danger-zone high-confidence margin hinge loss weight (default: 0.0; recommended experimental: 0.02-0.10)",
    )
    ap.add_argument(
        "--margin-p-thresh",
        type=float,
        default=0.85,
        help="Teacher top-1 probability threshold for focal margin hinge loss (default: 0.85)",
    )
    ap.add_argument(
        "--margin-gamma",
        "--margin-margin-gamma",
        dest="margin_gamma",
        type=float,
        default=0.95,
        help="Target fraction of teacher logit margin to preserve in focal margin hinge loss (default: 0.95)",
    )
    ap.add_argument(
        "--margin-norm",
        choices=["active", "hc"],
        default="active",
        help="Margin loss normalization denominator: active (max(active_viol, min_active_denom), default) or hc (all confident tokens)",
    )
    ap.add_argument("--margin-min-active-denom", type=float, default=16.0, help="Floor denominator for --margin-norm active (default: 16.0)")
    ap.add_argument("--margin-danger-margin", type=float, default=2.5, help="Danger-zone student margin threshold in nats (default: 2.5)")
    ap.add_argument("--margin-danger-boost", type=float, default=12.0, help="Max danger-zone gradient boost multiplier (default: 12.0)")
    ap.add_argument("--margin-danger-temp", type=float, default=0.75, help="Sigmoid temperature for danger-zone weighting (default: 0.75)")
    ap.add_argument(
        "--router-kl-weight",
        type=float,
        default=0.0,
        help="Model-agnostic MoE router-logit KL regularization weight (default: 0.0; recommended experimental: 0.01-0.05)",
    )
    ap.add_argument(
        "--router-margin-weight",
        type=float,
        default=0.0,
        help="MoE top-k vs (k+1) router boundary margin preservation weight (default: 0.0; recommended experimental: 0.01-0.03)",
    )
    ap.add_argument(
        "--router-layers",
        default="auto",
        help="MoE layers for router-logit KL regularization: auto, all, none, or comma-separated indices (default: auto)",
    )
    ap.add_argument(
        "--router-topk",
        type=int,
        default=32,
        help="Top-K router logits retained per token when E > router_topk (default: 32)",
    )
    # Stage 0 on-corpus curriculum mining (strictly train_items only)
    ap.add_argument(
        "--mine-hard-rows",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run Stage 0 on-corpus mining over training rows only to oversample flip/tail-KL rows interleaved with anchors (default: False)",
    )
    ap.add_argument("--hard-top-frac", type=float, default=0.30, help="Top fraction of hardest training rows to oversample under --mine-hard-rows (default: 0.30)")
    ap.add_argument("--hard-oversample", type=int, default=2, help="Oversampling factor for mined hard training rows (default: 2)")
    # Tail-aware validation, SWA soup, early stopping & symmetry-gated checkpoint selection
    ap.add_argument(
        "--guard-rev-kl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject candidate steps whose validation reverse KL regresses past --rev-kl-tol-pct (default: True)",
    )
    ap.add_argument("--rev-kl-tol-pct", type=float, default=0.5, help="Allowed validation reverse KL regression %% (default: 0.5)")
    ap.add_argument(
        "--guard-flips",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reject candidate steps whose validation hc_flips exceed baseline + --max-flip-regress (default: False)",
    )
    ap.add_argument("--max-flip-regress", type=int, default=0, help="Allowed validation hc_flips increase under --guard-flips (default: 0)")
    ap.add_argument(
        "--guard-kl-p99",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reject candidate steps whose validation kl_p99 regresses past --kl-p99-tol-pct (default: False)",
    )
    ap.add_argument("--kl-p99-tol-pct", type=float, default=2.0, help="Allowed validation kl_p99 regression %% under --guard-kl-p99 (default: 2.0)")
    ap.add_argument(
        "--select-metric",
        choices=["kl_fwd", "composite"],
        default="kl_fwd",
        help="Best-checkpoint selection objective: kl_fwd (default) or composite (kl_fwd + hc_flip_rate)",
    )
    ap.add_argument("--swa-top-k", type=int, default=3, help="Uniform SWA soup over top-K guarded snapshots at end of run (0=disabled, default: 3)")
    ap.add_argument("--patience", type=int, default=0, help="Early-stop after N consecutive eval intervals without improvement (0=off, default: 0)")
    ap.add_argument(
        "--eval-ema-every",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Evaluate running EMA snapshot at every --eval-every interval to track best mid-run EMA (default: False)",
    )
    ap.add_argument(
        "--train-plain8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in INT8-STE QAT on plain8 matrices (default: False for safe ~95 GiB VRAM fit on 35B+ MoE models)",
    )
    ap.add_argument("--no-expert-srow", dest="train_expert_srow", action="store_false", default=True)
    ap.add_argument("--no-head-srow", dest="train_head_srow", action="store_false", default=True)
    ap.add_argument("--max-train-4k", type=int, default=0, help="Optional cap on 4K train rows from cached teacher (0=all)")
    ap.add_argument("--max-train-long", type=int, default=-1, help="Optional cap on long train rows from cached teacher (-1=all)")
    ap.add_argument("--force-write", action="store_true")
    ap.add_argument("--overwrite-out", action="store_true", help="Allow writing FITQ files into a non-empty non-FITQ output directory")
    # Opt-in paired fitq eval + fitq eval-compare + Promote vs. Hold workflow
    ap.add_argument(
        "--eval-after",
        action="store_true",
        default=False,
        help="Run paired fitq eval + fitq eval-compare on --quant-in vs --quant-out and write promotion_report.json",
    )
    ap.add_argument("--baseline-eval", default=None, metavar="JSON", help="Optional pre-computed fitq eval JSON for --quant-in")
    ap.add_argument("--baseline-flips", default=None, metavar="JSONL", help="Optional pre-computed baseline flips JSONL for lifecycle diff when reusing --baseline-eval")
    ap.add_argument("--eval-preset", default=None, help="Optional fitq eval --preset (e.g. full) for --eval-after")
    ap.add_argument("--eval-text", action="append", default=None, metavar="SRC", help="Optional fitq eval --text source(s) for --eval-after")
    ap.add_argument("--eval-gpus", default=None, metavar="SPEC", help="Optional fitq eval --gpus spec for --eval-after")
    ap.add_argument("--eval-args", default=None, metavar="ARGS", help="Optional extra fitq eval CLI flags (quoted string) for --eval-after")
    ap.add_argument("--promote-out", default=None, metavar="JSON", help="Optional path for promotion_report.json (default: <quant-out>/promotion_report.json)")
    ap.add_argument("--max-rev-kl-regress-pct", type=float, default=0.5, help="Max allowed reverse KL regression %% for PROMOTE (default: 0.5)")
    ap.add_argument(
        "--require-flip-nonregress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require hc_flips delta <= 0 for PROMOTE verdict (default: True)",
    )
    if suppress_optional_defaults:
        for act in ap._actions:
            if not act.required and act.dest not in ("help",):
                act.default = argparse.SUPPRESS
    return ap


def parser() -> argparse.ArgumentParser:
    return _build_distill_parser(cls=_DistillArgParser, suppress_optional_defaults=False)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    run_distill(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
