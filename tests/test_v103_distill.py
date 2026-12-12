# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for fitq distill: Walsh-Hadamard s_row identity, plain8 QAT, symmetric KL, and FITQ 1.0 patching."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq import distill as fq_distill
from fitq import verify as fq_verify
from fitq.format import codes as fq_codes
from fitq.format import container as hx
from fitq.format.hadamard import RHT, hadamard_matrix
from fitq.format.records import ExactTensor, PackedTensor, Plain8Tensor, SignVector


def _apply_v_t(y_rot: torch.Tensor, signs: torch.Tensor, rot_out: int) -> torch.Tensor:
    H = hadamard_matrix(rot_out, y_rot.device, torch.float32)
    n_out = y_rot.shape[-1]
    lead = y_rot.shape[:-1]
    return (y_rot.float().reshape(*lead, n_out // rot_out, rot_out) @ H).reshape(*lead, n_out) * signs.float()


@pytest.mark.parametrize("rot_out", [128, 1])
def test_walsh_srow_algebraic_identity_and_grad(rot_out: int):
    """V^T (r * V (W_c(s_orig) @ a)) matches exact recomputed W_c(STE_fp16(alpha * s_orig)) @ a to < 1e-4."""
    g = torch.Generator().manual_seed(1234 + rot_out)
    B, K, N = 6, 64, 256
    q_tilde = torch.randn((N, K), generator=g, dtype=torch.float32)
    a = torch.randn((B, K), generator=g, dtype=torch.float32)
    s_orig = (torch.rand((N,), generator=g, dtype=torch.float32) * 0.2 + 0.05).to(torch.float16)
    alpha = nn.Parameter(torch.empty((N,), dtype=torch.float32).uniform_(0.88, 1.12, generator=g))
    signs = (torch.randint(0, 2, (N,), generator=g).float() * 2.0 - 1.0) if rot_out > 1 else None

    # Baseline output y0 = W_c(s_orig) @ a = V^T (diag(s_orig) Q_tilde @ a)
    y0_rot = F.linear(a, q_tilde * s_orig.float().unsqueeze(1))
    y0 = _apply_v_t(y0_rot, signs, rot_out) if signs is not None else y0_rot

    # Exact recomputed output with FP16-rounded s_new = fp16(clamp(alpha) * s_orig)
    s_new_fp16 = (s_orig.float() * alpha.detach().clamp(0.85, 1.15)).to(torch.float16).float()
    y_ref_rot = F.linear(a, q_tilde * s_new_fp16.unsqueeze(1))
    y_ref = _apply_v_t(y_ref_rot, signs, rot_out) if signs is not None else y_ref_rot

    y_walsh = fq_distill.apply_walsh_srow(y0, alpha, s_orig, signs, rot_out, lo=0.85, hi=1.15)
    max_err = float((y_walsh - y_ref).abs().max().item())
    assert max_err < 1e-4, f"Walsh s_row identity error {max_err:.2e} >= 1e-4 (rot_out={rot_out})"

    # Straight-through gradient wrt alpha flows cleanly
    y_walsh.pow(2).mean().backward()
    assert alpha.grad is not None
    assert torch.isfinite(alpha.grad).all()
    assert float(alpha.grad.abs().sum().item()) > 0.0


def test_plain8_rotated_basis_qat_exact_parity_and_lsb_clamp():
    """bind_plain8_qat_linear matches exact rotated-basis FITQ plain8 matmul to < 1e-5 and enforces LSB clamp."""
    fq_distill.install_autograd_patches()
    import fitq.convert.a8 as a8_mod

    g = torch.Generator().manual_seed(2026)
    B, K, N, rot_in, rot_out = 4, 128, 128, 128, 128
    x = torch.randn((B, K), generator=g, dtype=torch.float32)
    out_signs = torch.randint(0, 2, (N,), generator=g).float() * 2.0 - 1.0
    u_in = RHT(K, seed=2026, max_block=rot_in)

    q_orig_int = torch.randint(-60, 61, (N, K), generator=g).float()
    # Perturb q_cont beyond +/-3 LSB on half the weights to verify clamping
    delta = torch.randint(-6, 7, (N, K), generator=g).float()
    q_cont = nn.Parameter(q_orig_int + delta)
    s_orig = (torch.rand((N,), generator=g) * 0.15 + 0.02).to(torch.float16)
    alpha = nn.Parameter(torch.empty((N,)).uniform_(0.90, 1.10, generator=g))

    mod = nn.Linear(K, N, bias=True)
    with torch.no_grad():
        mod.bias.copy_(torch.randn((N,), generator=g))
    fq_distill.bind_plain8_qat_linear(
        mod, u_in, q_cont, q_orig_int, alpha, s_orig, out_signs, rot_out, lsb_clamp=3, scale_lo=0.85, scale_hi=1.15
    )

    y_qat = mod(x)

    # Exact manual FITQ plain8 forward with clamped q_int and FP16-rounded s_new
    with torch.no_grad():
        a, scale_a = a8_mod.quantize_activation_a8(x, u_in)
        # v1.0.4 sim-tp compatibility: STE patch must accept tp_ranks kwarg
        a_tp1, scale_tp1 = a8_mod.quantize_activation_a8(x, u_in, tp_ranks=1)
        assert torch.equal(a, a_tp1) and torch.equal(scale_a, scale_tp1)
        u_tp2 = RHT(K, seed=2026, max_block=64)
        a_tp2, scale_tp2 = a8_mod.quantize_activation_a8(x, u_tp2, tp_ranks=2)
        assert a_tp2.shape == x.shape and scale_tp2.shape == (B, 2, 1)
        q_clamped = torch.round(q_cont).clamp(
            (q_orig_int - 3).clamp(-127.0, 127.0), (q_orig_int + 3).clamp(-127.0, 127.0)
        )
        s_fp16 = (s_orig.float() * alpha.clamp(0.85, 1.15)).to(torch.float16).float()
        y_rot_ref = F.linear(a, q_clamped) * s_fp16 * scale_a
        y_ref = _apply_v_t(y_rot_ref, out_signs, rot_out) + mod.bias

    max_err = float((y_qat - y_ref).abs().max().item())
    assert max_err < 1e-5, f"plain8 QAT parity error {max_err:.2e} >= 1e-5"

    y_qat.pow(2).mean().backward()
    assert q_cont.grad is not None and float(q_cont.grad.abs().sum().item()) > 0.0
    assert alpha.grad is not None and float(alpha.grad.abs().sum().item()) > 0.0


def test_symmetric_topk_tail_kl_exact_match_to_full_vocab():
    """symmetric_topk_tail_kl matches exact full-vocab forward & reverse KL and top-1 match."""
    g = torch.Generator().manual_seed(99)
    T, V = 12, 64
    teacher_logits = torch.randn((T, V), generator=g, dtype=torch.float32) * 2.0
    student_logits = nn.Parameter(teacher_logits + 0.35 * torch.randn((T, V), generator=g, dtype=torch.float32))

    t_lps_full = F.log_softmax(teacher_logits, dim=-1)
    s_lps_full = F.log_softmax(student_logits.detach(), dim=-1)
    t_probs_full = t_lps_full.exp()
    s_probs_full = s_lps_full.exp()

    # Case 1: K == V (zero tail mass) -> exact match to full-vocab forward & reverse KL
    t_vals, t_ids = torch.topk(t_lps_full, k=V, dim=-1)
    t_tail = torch.zeros((T,), dtype=torch.float32)
    loss_sym, kl_fwd, kl_rev, top1 = fq_distill.symmetric_topk_tail_kl(
        student_logits, t_ids, t_vals, t_tail, rev_weight=0.15
    )
    ref_fwd = (t_probs_full * (t_lps_full - s_lps_full)).sum(dim=-1).mean()
    ref_rev = (s_probs_full * (s_lps_full - t_lps_full)).sum(dim=-1).mean()
    ref_top1 = (student_logits.detach().argmax(dim=-1) == teacher_logits.argmax(dim=-1)).float().mean()
    assert float((kl_fwd - ref_fwd).abs().item()) < 1e-5
    assert float((kl_rev - ref_rev).abs().item()) < 1e-5
    assert float((loss_sym - (0.85 * ref_fwd + 0.15 * ref_rev)).abs().item()) < 1e-5
    assert float((top1 - ref_top1).abs().item()) < 1e-6

    # Case 2: K < V -> exact match to (Top-K + collapsed tail bucket) distribution
    K = 16
    tk_vals, tk_ids = torch.topk(t_lps_full, k=K, dim=-1)
    tk_tail = (1.0 - tk_vals.exp().sum(dim=-1)).clamp_min(1e-7)
    loss_sym_k, kl_fwd_k, kl_rev_k, _ = fq_distill.symmetric_topk_tail_kl(
        student_logits, tk_ids, tk_vals, tk_tail, rev_weight=0.15
    )
    sk_lps = torch.gather(s_lps_full, dim=-1, index=tk_ids)
    sk_tail = (1.0 - sk_lps.exp().sum(dim=-1)).clamp_min(1e-7)
    p_t_col = torch.cat([tk_vals.exp(), tk_tail.unsqueeze(-1)], dim=-1)
    p_s_col = torch.cat([sk_lps.exp(), sk_tail.unsqueeze(-1)], dim=-1)
    ref_fwd_k = (p_t_col * (p_t_col.clamp_min(1e-12).log() - p_s_col.clamp_min(1e-12).log())).sum(dim=-1).mean()
    ref_rev_k = (p_s_col * (p_s_col.clamp_min(1e-12).log() - p_t_col.clamp_min(1e-12).log())).sum(dim=-1).mean()
    assert float((kl_fwd_k - ref_fwd_k).abs().item()) < 1e-5
    assert float((kl_rev_k - ref_rev_k).abs().item()) < 1e-5

    loss_sym_k.backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()


def test_patch_fitq_model_multipart_roundtrip_and_verify(tmp_path: Path):
    """patch_fitq_model patches exact data, packed s_row, and plain8 u8+s_row and passes full fitq verify."""
    src_dir = tmp_path / "src_fitq"
    dst_dir = tmp_path / "dst_fitq"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 1}), encoding="utf-8")
    (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    # Build a valid multi-kind FITQ 1.0 file: signs + exact + packed (t4) + plain8
    N, K = 32, 32
    sign_key = "L0.in.q_proj"
    sv = SignVector(key=sign_key, neg=torch.zeros(K, dtype=torch.bool), block=32)

    exact_name = "model.layers.0.input_layernorm.weight"
    exact_rec = ExactTensor(name=exact_name, tensor=torch.ones(K, dtype=torch.bfloat16), role="norms")

    packed_name = "model.layers.0.self_attn.q_proj.weight"
    cc_t4 = fq_codes.CodeChoice("t4")
    code_t4 = cc_t4.describe()
    # Zero states satisfy tail-biting trivially (stream = all-zero)
    states = torch.zeros((N // 16, K // 16, cc_t4.nsteps), dtype=torch.int64)
    s_packed_orig = torch.full((N,), 0.25, dtype=torch.float16)
    packed_rec = PackedTensor(
        name=packed_name,
        layer=0,
        shape=(N, K),
        code=code_t4,
        states=states,
        s_row=s_packed_orig,
        sign_in=sign_key,
        rot_in=32,
        out_neg=torch.zeros(N, dtype=torch.bool),
        rot_out=32,
        role="attn",
    )

    plain8_name = "model.layers.0.self_attn.o_proj.weight"
    u8_orig = torch.full((N, K), 130, dtype=torch.uint8)
    s_plain8_orig = torch.full((N,), 0.5, dtype=torch.float16)
    plain8_rec = Plain8Tensor(
        name=plain8_name,
        layer=0,
        shape=(N, K),
        u8=u8_orig,
        s_row=s_plain8_orig,
        sign_in=sign_key,
        rot_in=32,
        out_neg=torch.zeros(N, dtype=torch.bool),
        rot_out=32,
        role="attn",
    )

    names = hx.Names("model.layers.", "mlp.experts", "model.embed_tokens.weight", "lm_head.weight")
    meta = {
        "snapshot": "1.0",
        "partial": None,
        "names": names.as_dict(),
        "source_files": hx.source_files_meta(src_dir),
    }
    hx.write(src_dir / "model.fitq", [sv, exact_rec, packed_rec, plain8_rec], meta, spool_dir=tmp_path)
    src_receipt = fq_verify.verify_target(src_dir, check_payloads=True, require_folder_files=True)
    assert src_receipt["ok"] is True

    # Apply multi-part patches across all 3 tensor families
    new_exact = torch.full((K,), 1.25, dtype=torch.bfloat16)
    new_s_packed = torch.linspace(0.20, 0.30, N, dtype=torch.float32).to(torch.float16)
    new_s_plain8 = torch.linspace(0.45, 0.55, N, dtype=torch.float32).to(torch.float16)
    new_u8 = torch.full((N, K), 132, dtype=torch.uint8)

    dst_receipt = fq_distill.patch_fitq_model(
        src_dir,
        dst_dir,
        exact_updates={exact_name: new_exact},
        srow_updates={packed_name: new_s_packed, plain8_name: new_s_plain8},
        plain8_u8_updates={plain8_name: new_u8},
    )
    assert dst_receipt["ok"] is True
    assert dst_receipt["weights_sha256"] != src_receipt["weights_sha256"]

    # Read back patched tensors via HxFile and assert bit-exact round-trip
    with hx.HxFile(str(dst_dir / "model.fitq"), device="cpu") as f:
        assert torch.equal(f.exact_tensor(exact_name), new_exact)
        assert torch.equal(f._fp16(packed_name, "s_row"), new_s_packed)
        assert torch.equal(f._fp16(plain8_name, "s_row"), new_s_plain8)
        assert torch.equal(f.u8(plain8_name), new_u8)


def test_distill_cli_defaults_and_help():
    p = fq_distill.parser()
    args = p.parse_args(["--orig", "/tmp/orig", "--quant-in", "/tmp/in", "--quant-out", "/tmp/out"])
    assert args.train_plain8 is False
    assert args.lr_srow_experts == pytest.approx(4e-4)
    assert args.lr_srow_dense == pytest.approx(1.5e-4)
    assert args.lr_srow_head == pytest.approx(8e-5)
    assert args.lr_exact_control == pytest.approx(2e-5)
    assert args.lr_exact_dense == pytest.approx(1.5e-5)
    assert args.hid_start == pytest.approx(0.05)
    assert args.hid_end == pytest.approx(0.0)
    assert args.rev_kl_weight == pytest.approx(0.15)
    assert args.ema_decay == pytest.approx(0.92)

    args_p8 = p.parse_args(["--orig", "/tmp/orig", "--quant-in", "/tmp/in", "--quant-out", "/tmp/out", "--train-plain8"])
    assert args_p8.train_plain8 is True

    r = subprocess.run([sys.executable, "-m", "fitq", "distill", "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "--train-plain8" in r.stdout
    assert "heal" not in r.stdout.lower()
