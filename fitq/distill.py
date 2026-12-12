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
import gc
import hashlib
import json
import math
import os
from pathlib import Path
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

def install_autograd_patches() -> None:
    """Install straight-through estimator on A8 activation quantization and autograd-safe ``mm_f32``."""
    import fitq.convert.a8 as a8_mod
    import fitq.convert.runtime.compat as compat_mod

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

    _orig_mm_f32 = compat_mod.mm_f32

    def mm_f32_autograd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
            if a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16):
                return torch.mm(a, b).float()
            return torch.mm(a.float(), b.float())
        return _orig_mm_f32(a, b)

    a8_mod.quantize_activation_a8 = quantize_activation_a8_ste
    compat_mod.mm_f32 = mm_f32_autograd


def ste_fp16_scale_ratio(
    alpha: torch.Tensor,
    s_orig: torch.Tensor,
    *,
    lo: float = 0.85,
    hi: float = 1.15,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact FP16-rounded scale ratio ``r = STE_fp16(clamp(alpha) * s_orig) / s_orig``.

    Forward pass sees the exact FP16 scale value that will be written to ``model.fitq``; backward
    passes exact straight-through gradient wrt ``alpha``. Safely returns 1.0 wherever ``s_orig == 0``.
    """
    a_c = alpha.clamp(lo, hi)
    if active_mask is not None:
        a_c = torch.where(active_mask, a_c, torch.ones_like(a_c))
    s_f32 = s_orig.float()
    s_new = s_f32 * a_c
    s_fp16 = s_new.to(torch.float16).float()
    s_ste = s_new + (s_fp16 - s_new).detach()
    safe_orig = torch.where(s_f32.abs() > 1e-12, s_f32, torch.ones_like(s_f32))
    return torch.where(s_f32.abs() > 1e-12, s_ste / safe_orig, torch.ones_like(s_ste))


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact Top-K + residual tail Forward KL, Reverse KL, combined loss, and top-1 match.

    Returns ``(loss_sym, kl_fwd_mean, kl_rev_mean, top1_match_mean)``.
    """
    if student_logits.shape[0] == 0:
        z = student_logits.sum() * 0.0
        return z, z, z, z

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
    loss_sym = (1.0 - rev_weight) * kl_fwd_m + rev_weight * kl_rev_m

    with torch.no_grad():
        s_top1 = s_lps_all.argmax(dim=-1)
        t_top1 = t_ids[:, 0]
        top1_m = (s_top1 == t_top1).float().mean()

    return loss_sym, kl_fwd_m, kl_rev_m, top1_m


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
                rows_ids.append(ids[:seq_len])
                rows_mask.append([True] * seq_len)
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
) -> Path:
    """Stream BF16 teacher model once over train+val and cache Top-K log-probs + JL residual sketches."""
    if out_cache.exists():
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
    print(f"[fitq distill] Step 1: Extracting BF16 Top-{topk} + JL-{jl_dim}@{ms_tuple} teacher ({n_layers} layers)...", flush=True)

    h_groups: dict[str, torch.Tensor] = {}
    jl_sketches: dict[str, dict[int, torch.Tensor]] = {}
    with torch.no_grad():
        for gname, ids_g, _m_g, _ntr, bs in groups:
            chunks = [arch.embed(ids_g[i : i + bs]).cpu() for i in range(0, ids_g.shape[0], bs)]
            h_groups[gname] = torch.cat(chunks, dim=0)
            jl_sketches[gname] = {}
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
                    for gname, ids_g, _m_g, _ntr, bs in groups:
                        hg = h_groups[gname]
                        N_g, S_g = ids_g.shape
                        out_l = torch.empty_like(hg)
                        sk_l = torch.empty((N_g, S_g, jl_dim), dtype=torch.float16) if l in ms_tuple else None
                        P_m = jl_mats.get(l)
                        for i in range(0, N_g, bs):
                            j = min(N_g, i + bs)
                            yb = arch.run_layer(layer, l, hg[i:j].to(dev), ids=ids_g[i:j])
                            out_l[i:j].copy_(yb.cpu())
                            if sk_l is not None and P_m is not None:
                                sk_l[i:j].copy_((yb.float() @ P_m).to(torch.float16).cpu())
                        h_groups[gname] = out_l
                        if sk_l is not None:
                            jl_sketches[gname][l] = sk_l
                        del out_l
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
            bundle["groups"][gname] = {
                "ids": ids_g,
                "kl_mask": mask_g[:, 1:].contiguous(),
                "n_train": n_tr,
                "top_ids": top_ids,
                "top_lps": top_lps,
                "tail_mass": tail_mass,
                "jl_sketches": jl_sketches[gname],
                "final_sketch": final_sk,
            }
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
) -> dict:
    """Losslessly copy a FITQ 1.0 model folder, patching exact ``data``, packed/plain8 ``s_row``,
    and plain8 ``u8`` in-place at their exact 64B-aligned offsets, recomputing full multi-part
    ``tensor_sha256`` + header10 signature, and running mandatory ``fitq verify --check-payloads``.
    """
    from fitq import verify as fitq_verify
    from fitq.format import header as hx

    src_p = Path(src_dir)
    dst_p = Path(dst_dir)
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

    if dst_p.exists():
        shutil.rmtree(dst_p)
    dst_p.mkdir(parents=True, exist_ok=True)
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

def classify_exact_param(tname: str) -> tuple[str | None, float]:
    """Return ``(group_name, anchor_lambda)`` for an ``exact`` tensor, or ``(None, 0.0)`` to keep frozen."""
    if ".visual." in tname or tname.startswith("mtp.") or ".mtp." in tname:
        return None, 0.0
    if any(
        k in tname
        for k in (
            "norm", "A_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b",
            "hyper_connection", "block_inject", "shared_expert_gate", ".mlp.gate.weight",
        )
    ):
        return "exact_control", 0.05
    if ".shared_expert." in tname:
        return "exact_dense", 0.25
    if any(k in tname for k in (".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.indexer.")):
        return "exact_dense", 0.20
    return None, 0.0


# ==================================================================================================
# 7. Main FITQ Distillation Engine
# ==================================================================================================

def run_distill(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    install_autograd_patches()

    from fitq.convert.a8 import quantize_activation_a8
    from fitq.convert.arch import load_arch
    from fitq.convert.runner import build_ckpt_local_inv, candidate_param_keys
    from fitq.eval_weights import _apply_hx_layer, _input_rht, _weight_in_rotated
    from fitq.format.container import HxFile, resolve_weights_path
    from fitq.format.header import unpack_signs
    from fitq.text.ingest import DEFAULT_CALIB_PATH

    src_dir = Path(args.quant_in)
    dst_dir = Path(args.quant_out)
    dataset_path = Path(args.dataset_cache)
    teacher_cache = Path(args.teacher_cache)
    corpus_path = Path(args.corpus) if args.corpus else DEFAULT_CALIB_PATH
    dev = torch.device(args.device)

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
    )

    td = torch.load(teacher_cache, weights_only=True)
    tok_counts = td["tok_counts"]
    groups_td = td["groups"]
    milestones = tuple(int(m) for m in td.get("milestones", ()))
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

    head_tname = lin_names.get((-1, "lm_head")) or arch.st.head_name
    head_u = _input_rht(hx, head_tname, dev)
    quant_head = (_weight_in_rotated(hx, head_tname) if head_u is not None else hx.weight(head_tname)).to(device=dev, dtype=dt)
    quant_head.requires_grad_(False)

    param_groups_map: dict[str, list[nn.Parameter]] = defaultdict(list)
    exact_tracked: dict[str, tuple[nn.Parameter, torch.Tensor, float]] = {}
    srow_tracked: dict[str, tuple[nn.Parameter, torch.Tensor, float, float, torch.Tensor | None]] = {}
    plain8_tracked: dict[str, tuple[nn.Parameter, torch.Tensor, int]] = {}

    head_alpha = None
    head_s_orig = None
    head_mask = None
    if args.train_head_srow and hx.entry(head_tname)["kind"] in ("packed", "plain8"):
        head_s_orig = hx._fp16(head_tname, "s_row").to(dev)
        head_alpha = nn.Parameter(torch.ones(head_s_orig.shape, device=dev, dtype=torch.float32))
        head_mask = (tok_counts >= args.head_min_count).to(dev)
        param_groups_map["s_row_head"].append(head_alpha)
        srow_tracked[head_tname] = (head_alpha, head_s_orig.cpu(), 0.95, 1.05, head_mask.cpu())
        print(
            f"  [head] lm_head s_row unlocked: {int(head_mask.sum().item()):,}/{head_mask.numel():,} "
            f"active tokens (count>={args.head_min_count})",
            flush=True,
        )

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
            srow_tracked[tname] = (alpha, s_orig.cpu(), 0.85, 1.15, None)

            if args.train_plain8 and ent["kind"] == "plain8":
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
                srow_tracked[ex_map[e]["gate_up"]] = (alpha_gu, s_gu[e].cpu(), 0.85, 1.15, None)
            ex_mod._distill_ex_map = ex_map
            n_expert_srow += 2 * E

        # (C) Unfreeze eligible exact continuous tensors in this layer
        for tname, e in hx.tensors.items():
            if e["kind"] != "exact" or not tname.startswith(lpfx):
                continue
            grp, lam = classify_exact_param(tname)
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
    ) -> tuple[torch.Tensor, float, float, float, dict[int, float]]:
        gd = groups_td[gname]
        x = embed_groups[gname][row_i : row_i + 1].to(dev)
        if use_ckpt:
            x = x.detach().requires_grad_(True)
        id_row = gd["ids"][row_i : row_i + 1]

        hid_loss = torch.zeros((), device=dev, dtype=torch.float32)
        rel_mses: dict[int, float] = {}
        n_ms = len(milestones) + 1

        for l_idx, layer in enumerate(layers):
            if use_ckpt:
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

        m_row = gd["kl_mask"][row_i].to(dev)
        active_pos = torch.nonzero(m_row, as_tuple=False).squeeze(-1)
        if active_pos.numel() == 0:
            z = hf.sum() * 0.0
            return z, 0.0, 0.0, 1.0, rel_mses

        hf_act = hf.index_select(0, active_pos)
        ti_act = gd["top_ids"][row_i].to(dev, dtype=torch.long).index_select(0, active_pos)
        tl_act = gd["top_lps"][row_i].to(dev, dtype=torch.float32).index_select(0, active_pos)
        tt_act = gd["tail_mass"][row_i].to(dev, dtype=torch.float32).index_select(0, active_pos)

        total_act = int(active_pos.numel())
        chunk = 256
        loss_kl = torch.zeros((), device=dev, dtype=torch.float32)
        fwd_acc = 0.0
        rev_acc = 0.0
        top1_acc = 0.0

        head_r = (
            ste_fp16_scale_ratio(head_alpha, head_s_orig, lo=0.95, hi=1.05, active_mask=head_mask)
            if (head_alpha is not None and head_s_orig is not None)
            else None
        )

        for c0 in range(0, total_act, chunk):
            c1 = min(total_act, c0 + chunk)
            w_c = (c1 - c0) / total_act
            hc = hf_act[c0:c1]
            if head_u is not None:
                a_h, s_h = quantize_activation_a8(hc, head_u)
                logits_c = F.linear(a_h.to(dt), quant_head).float() * s_h
            else:
                logits_c = F.linear(hc.to(dt), quant_head).float()
            if head_r is not None:
                logits_c = logits_c * head_r
            l_sym, l_fwd, l_rev, t1 = symmetric_topk_tail_kl(
                logits_c, ti_act[c0:c1], tl_act[c0:c1], tt_act[c0:c1], rev_weight=args.rev_kl_weight
            )
            loss_kl = loss_kl + l_sym * w_c
            fwd_acc += float(l_fwd.detach().item()) * w_c
            rev_acc += float(l_rev.detach().item()) * w_c
            top1_acc += float(t1.detach().item()) * w_c

        total = loss_kl + hid_weight * hid_loss
        return total, fwd_acc, rev_acc, top1_acc, rel_mses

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

    def eval_validation() -> dict[str, float]:
        fwds, revs, t1s = [], [], []
        ms_acc: dict[int, list[float]] = defaultdict(list)
        with torch.no_grad():
            for gname, ri in val_items:
                _, lf, lr_, t1, mses = forward_row(gname, ri, use_ckpt=False, hid_weight=0.0)
                fwds.append(lf)
                revs.append(lr_)
                t1s.append(t1)
                for k, v in mses.items():
                    ms_acc[k].append(v)
        out = {
            "kl_fwd": float(np.mean(fwds)),
            "kl_rev": float(np.mean(revs)),
            "top1": float(np.mean(t1s)),
        }
        for k, vs in sorted(ms_acc.items()):
            out[f"mse_L{k}"] = float(np.mean(vs))
        return out

    exact_anchors = [(p, orig.to(dev), lam) for p, orig, lam in exact_tracked.values()]
    all_ids_flat = [gd["ids"] for gd in groups_td.values()]
    total_updates = max(1, (len(train_items) * args.epochs) // args.grad_accum)

    print(
        f"[fitq distill] Step 3: Starting streaming micro-distillation "
        f"({len(train_items)} train rows, {len(val_items)} val rows, grad_accum={args.grad_accum}, "
        f"{total_updates} updates, rev_kl={args.rev_kl_weight}, hid={args.hid_start}->{args.hid_end})...",
        flush=True,
    )

    with arch.ple_cache(list(range(n_layers)), *all_ids_flat):
        v0 = eval_validation()
        best_val = v0["kl_fwd"]
        best_metrics = dict(v0)
        best_snap = snapshot_params()
        ema_snap = snapshot_params()
        ema_decay = args.ema_decay

        ms_str = " ".join(f"L{m}={v0.get(f'mse_L{m}', 0):.4f}" for m in (*milestones, final_idx))
        peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        print(
            f"  [step   0/{total_updates}] BASELINE val_fwd={v0['kl_fwd']:.6f} val_rev={v0['kl_rev']:.6f} "
            f"top1={v0['top1'] * 100:.2f}% | {ms_str} | peak_vram={peak_gb:.1f} GiB",
            flush=True,
        )

        step = 0
        micro = 0
        tr_fwd_acc = 0.0
        tr_rev_acc = 0.0
        optimizer.zero_grad(set_to_none=True)
        rng = np.random.default_rng(42)

        for _ep in range(args.epochs):
            order = rng.permutation(len(train_items)).tolist()
            for idx_item in order:
                gname, row_i = train_items[idx_item]
                if gname == "long" and dev.type == "cuda":
                    torch.cuda.empty_cache()
                t_row = time.time()
                prog = min(1.0, step / max(1, total_updates))
                hid_w = args.hid_start * (1.0 - prog) + args.hid_end * prog

                loss_row, lf, lr_, _t1, _mses = forward_row(gname, row_i, use_ckpt=True, hid_weight=hid_w)

                reg = torch.zeros((), device=dev, dtype=torch.float32)
                if exact_anchors:
                    r_ex = torch.zeros((), device=dev, dtype=torch.float32)
                    for p, orig_p, lam in exact_anchors:
                        diff = p.float() - orig_p
                        r_ex = r_ex + lam * (diff.pow(2).sum() / (orig_p.pow(2).sum() + 1e-6))
                    reg = reg + r_ex / len(exact_anchors)
                if args.srow_reg > 0.0:
                    r_sr = torch.zeros((), device=dev, dtype=torch.float32)
                    n_sr = 0
                    for g in ("s_row_experts", "s_row_dense", "s_row_head"):
                        for p in param_groups_map.get(g, []):
                            r_sr = r_sr + (p - 1.0).pow(2).mean()
                            n_sr += 1
                    if n_sr:
                        reg = reg + args.srow_reg * (r_sr / n_sr)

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

                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    optimizer.step()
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
                        sym_ok = vm["kl_rev"] <= v0["kl_rev"] * 1.005
                        improved = (vm["kl_fwd"] < best_val) and sym_ok
                        if improved:
                            best_val = vm["kl_fwd"]
                            best_metrics = dict(vm)
                            best_snap = snapshot_params()
                        mark = " *BEST*" if improved else (" [SYM-HOLD]" if not sym_ok else "")
                        ms_s = " ".join(f"L{m}={vm.get(f'mse_L{m}', 0):.4f}" for m in (*milestones, final_idx))
                        print(
                            f"  [step {step:3d}/{total_updates}] mult={lr_mult:.2f} hid={hid_w:.2f} "
                            f"tr_fwd={avg_f:.5f} val_fwd={vm['kl_fwd']:.6f} "
                            f"({(vm['kl_fwd'] - v0['kl_fwd']) / v0['kl_fwd'] * 100:+.2f}%) "
                            f"val_rev={vm['kl_rev']:.6f} ({(vm['kl_rev'] - v0['kl_rev']) / v0['kl_rev'] * 100:+.2f}%) "
                            f"top1={vm['top1'] * 100:.2f}% | {ms_s}{mark} ({(time.time() - t_start) / 60:.1f}m)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [step {step:3d}/{total_updates}] mult={lr_mult:.2f} tr_fwd={avg_f:.5f} "
                            f"tr_rev={avg_r:.5f} ({time.time() - t_row:.1f}s/row)",
                            flush=True,
                        )

        load_snapshot(ema_snap)
        v_ema = eval_validation()
        print(
            f"  [EMA eval] val_fwd={v_ema['kl_fwd']:.6f} ({(v_ema['kl_fwd'] - v0['kl_fwd']) / v0['kl_fwd'] * 100:+.2f}%) "
            f"val_rev={v_ema['kl_rev']:.6f} ({(v_ema['kl_rev'] - v0['kl_rev']) / v0['kl_rev'] * 100:+.2f}%) "
            f"top1={v_ema['top1'] * 100:.2f}%",
            flush=True,
        )
        winner_kind = "best"
        if v_ema["kl_fwd"] < best_val and v_ema["kl_rev"] <= v0["kl_rev"] * 1.005:
            best_val = v_ema["kl_fwd"]
            best_metrics = dict(v_ema)
            winner_kind = "ema"
        else:
            load_snapshot(best_snap)

    print(
        f"[fitq distill] Distillation DONE (winner={winner_kind}): "
        f"val_fwd {v0['kl_fwd']:.6f} -> {best_metrics['kl_fwd']:.6f} "
        f"({(best_metrics['kl_fwd'] - v0['kl_fwd']) / v0['kl_fwd'] * 100:+.2f}%) | "
        f"val_rev {v0['kl_rev']:.6f} -> {best_metrics['kl_rev']:.6f} "
        f"({(best_metrics['kl_rev'] - v0['kl_rev']) / v0['kl_rev'] * 100:+.2f}%) | "
        f"top1 {v0['top1'] * 100:.2f}% -> {best_metrics['top1'] * 100:.2f}%",
        flush=True,
    )

    if best_metrics["kl_fwd"] >= v0["kl_fwd"] and not args.force_write:
        print("[fitq distill] Validation KL did not improve; skipping binary write.", flush=True)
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

    for tname, (alpha_p, s_orig_cpu, lo, hi, mask_cpu) in srow_tracked.items():
        if tname in expert_tnames:
            continue
        a_c = alpha_p.detach().cpu().clamp(lo, hi)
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

    del layers, arch, optimizer, exact_anchors, quant_head, best_snap, ema_snap
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    receipt = patch_fitq_model(
        src_dir,
        dst_dir,
        exact_updates=exact_out,
        srow_updates=srow_out,
        plain8_u8_updates=plain8_out,
    )
    summary = {
        "winner_ckpt": winner_kind,
        "val_before": v0,
        "val_after": best_metrics,
        "val_fwd_delta_pct": round((best_metrics["kl_fwd"] - v0["kl_fwd"]) / v0["kl_fwd"] * 100.0, 3),
        "val_rev_delta_pct": round((best_metrics["kl_rev"] - v0["kl_rev"]) / v0["kl_rev"] * 100.0, 3),
        "trainable_params_M": round(tot_params / 1e6, 2),
        "updated_exact": len(exact_out),
        "updated_srow": len(srow_out),
        "updated_plain8": len(plain8_out),
        "top_srow_shifts": [(round(s, 5), n) for s, n in srow_shifts[:15]],
        "weights_sha256": receipt["weights_sha256"],
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    (dst_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("FITQ_DISTILL_DONE " + json.dumps(summary), flush=True)
    return summary


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fitq distill",
        description="FITQ 1.0 post-quant end-to-end Walsh-Hadamard s_row + exact KL micro-distillation",
    )
    ap.add_argument("--orig", required=True, help="BF16 Hugging Face teacher model directory")
    ap.add_argument("--quant-in", required=True, help="Input verified FITQ 1.0 model folder (read-only)")
    ap.add_argument("--quant-out", required=True, help="Output patched & verified FITQ 1.0 model folder")
    ap.add_argument("--corpus", default=None, help="Multi-domain JSONL/JSONL.GZ corpus (default: bundled default_calib)")
    ap.add_argument("--device", default="cuda:0", help="Execution device (default: cuda:0)")
    ap.add_argument("--dataset-cache", default="/dev/shm/fitq_distill_dataset.pt")
    ap.add_argument("--teacher-cache", default="/dev/shm/fitq_distill_teacher.pt")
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
    ap.add_argument("--hid-start", type=float, default=0.05)
    ap.add_argument("--hid-end", type=float, default=0.0)
    ap.add_argument("--anchor-scale", type=float, default=1.0)
    ap.add_argument("--srow-reg", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.92)
    # Curvature-matched micro-distillation LRs proven on Qwen4-35B-A3B
    ap.add_argument("--lr-srow-experts", type=float, default=4e-4)
    ap.add_argument("--lr-srow-dense", type=float, default=1.5e-4)
    ap.add_argument("--lr-srow-head", type=float, default=8e-5)
    ap.add_argument("--lr-exact-control", type=float, default=2e-5)
    ap.add_argument("--lr-exact-dense", type=float, default=1.5e-5)
    ap.add_argument("--lr-plain8", type=float, default=1.5e-2)
    ap.add_argument("--plain8-lsb", type=int, default=3)
    ap.add_argument("--head-min-count", type=int, default=16)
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
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    run_distill(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
