# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Model-adaptive calibration contract builder (``fitq calib-build``).

Implements zero-VRAM CPU BF16 static weight-space diagnostics ("Theta-inspired"),
self-perplexity/outlier anchor filtering, zero-leakage multi-tier deduplication guards,
and weighted monotone submodular router-coverage selection with decoupled unbiased
``route_counts`` for downstream ``fitq quantize`` / ``auto_sensitivity``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable

import torch

from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
from fitq.text import ingest
from fitq.text.schema import (
    detect_conv_seam_width,
    detect_sparse_attention_threshold,
    detect_ssm_or_linear_attention,
    recommended_seq_len,
)

CONTRACT_FORMAT = "fitq-calib-contract/1"
ROUTE_COUNTS_FORMAT = "fitq-route-counts/1"

_RECURRENT_A_LOG_RE = re.compile(r"layers\.(\d+)\..*\.A_log$")
_GATE_WEIGHT_RE = re.compile(r"layers\.(\d+)\.(?:mlp|block_sparse_moe|feed_forward)\.(?:gate|router)\.weight$")
_EXPERT_STACKED_RE = re.compile(r"layers\.(\d+)\..*experts\.(down_proj|gate_up_proj)(?:\.weight)?$")
_EXPERT_SPLIT_RE = re.compile(r"layers\.(\d+)\..*experts\.(\d+)\.(down_proj|gate_proj|up_proj)\.weight$")

DEFAULT_FIM_TOKENS = (
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<fim_prefix>",
    "<fim_middle>",
    "<fim_suffix>",
    "<｜fim▁begin｜>",
    "<｜fim▁hole｜>",
    "<｜fim▁end｜>",
)


class CalibBuildError(ValueError):
    """Hard refusal error for invalid calib-build configuration or guard failures."""


def _load_model_config(model_dir: Path) -> dict[str, Any]:
    cfg_p = model_dir / "config.json"
    if not cfg_p.is_file():
        raise CalibBuildError(f"--model {model_dir}: config.json not found")
    try:
        obj = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibBuildError(f"--model {model_dir}: unreadable config.json ({exc})") from None
    if not isinstance(obj, dict):
        raise CalibBuildError(f"--model {model_dir}: config.json must be a JSON object")
    return obj


def _weight_map_for_model(model_dir: Path) -> tuple[dict[str, Path], bool]:
    """Return ``({tensor_key: safetensors_file}, is_sharded)`` without reading tensor payloads."""
    idx_p = model_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        try:
            idx = json.loads(idx_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CalibBuildError(f"{idx_p}: invalid JSON ({exc})") from None
        wm = idx.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise CalibBuildError(f"{idx_p}: missing non-empty 'weight_map'")
        return {str(k): (model_dir / str(v)) for k, v in wm.items()}, True

    single = model_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open
        out: dict[str, Path] = {}
        with safe_open(str(single), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[str(k)] = single
        return out, False

    st_files = sorted(model_dir.glob("*.safetensors"))
    if st_files:
        from safetensors import safe_open
        out = {}
        for fp in st_files:
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    out[str(k)] = fp
        return out, len(st_files) > 1
    return {}, False


def _kurtosis_excess(x: torch.Tensor) -> float:
    xf = x.reshape(-1).float()
    if xf.numel() < 4:
        return 1.0
    mu = xf.mean()
    diff = xf - mu
    var = diff.pow(2).mean()
    if float(var) <= 1e-24:
        return 1.0
    m4 = diff.pow(4).mean()
    return float((m4 / (var * var + 1e-24)).item())


def _probe_chat_capabilities(model_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Inspect tokenizer files, jinja templates, and Qwen4 encoding modules statically (zero code execution)."""
    tok_cfg_p = model_dir / "tokenizer_config.json"
    tok_cfg: dict[str, Any] = {}
    if tok_cfg_p.is_file():
        try:
            raw = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                tok_cfg = raw
        except (OSError, json.JSONDecodeError):
            pass

    jinja_texts: list[str] = []
    for jp in (model_dir / "chat_template.jinja", model_dir / "tokenizer-compat" / "chat_template.jinja"):
        if jp.is_file():
            try:
                jinja_texts.append(jp.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    if isinstance(tok_cfg.get("chat_template"), str):
        jinja_texts.append(tok_cfg["chat_template"])

    enc_texts: list[str] = []
    for py_p in sorted(model_dir.glob("*.py")):
        try:
            enc_texts.append(py_p.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            pass

    combined_tpl = "\n".join(jinja_texts + enc_texts)

    # Probe reasoning_effort enum values statically
    effort_values: list[str] = []
    m_sup = re.search(r"SUPPORTED_REASONING_EFFORTS\s*=\s*\(([^)]+)\)", combined_tpl)
    if m_sup:
        effort_values = [s.strip().strip("'\"") for s in m_sup.group(1).split(",") if s.strip()]
    else:
        for cand in ("xhigh", "high", "medium", "low", "off"):
            if f"'{cand}'" in combined_tpl or f'"{cand}"' in combined_tpl:
                if "reasoning_effort" in combined_tpl:
                    effort_values.append(cand)

    # Probe FIM token presence in tokenizer metadata / added_tokens / template
    fim_found: list[str] = []
    vocab_corpus_parts: list[str] = [combined_tpl]
    for fn in ("tokenizer_config.json", "special_tokens_map.json"):
        fp = model_dir / fn
        if fp.is_file():
            try:
                vocab_corpus_parts.append(fp.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    tok_json_p = model_dir / "tokenizer.json"
    if tok_json_p.is_file():
        try:
            tj = json.loads(tok_json_p.read_text(encoding="utf-8"))
            if isinstance(tj, dict) and isinstance(tj.get("added_tokens"), list):
                vocab_corpus_parts.append(" ".join(str(x.get("content", "")) for x in tj["added_tokens"] if isinstance(x, dict)))
        except (OSError, json.JSONDecodeError):
            pass
    # Note: Qwen4 stores FIM special tokens in python modules / README-tokenizer or added_tokens_decoder
    vocab_blob = "\n".join(vocab_corpus_parts)
    for tok_s in DEFAULT_FIM_TOKENS:
        if tok_s in vocab_blob:
            fim_found.append(tok_s)

    return {
        "has_chat_template": bool(jinja_texts),
        "reasoning_effort_values": effort_values,
        "supports_enable_thinking": ("enable_thinking" in combined_tpl),
        "supports_preserve_thinking": ("preserve_thinking" in combined_tpl),
        "prefers_direct_chat_tokenize": ("allow_special=false" in combined_tpl.lower() or "tokenize_segment" in combined_tpl),
        "has_xml_tool_call": ("<tool_call>" in combined_tpl),
        "fim_tokens_detected": sorted(set(fim_found)),
        "tokenizer_class": tok_cfg.get("tokenizer_class"),
    }


def _compute_expert_weight_priors(
    weight_map: dict[str, Path],
    *,
    n_layers: int,
    n_experts: int,
    gate_priors: dict[int, torch.Tensor],
    mode: str = "auto",
    sampled_layers: int = 4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute bounded positive priority weights ``w[l, e]`` from BF16 weight norm * kurtosis (0 GPU VRAM)."""
    L = max(1, int(n_layers))
    E = max(1, int(n_experts))
    w_mat = torch.ones((L, E), dtype=torch.float32)

    m = str(mode or "auto").strip().lower()
    if m not in ("auto", "off", "router", "sampled", "full"):
        raise CalibBuildError(f"--expert-priors must be auto|off|router|sampled|full, got {mode!r}")

    if m == "off" or n_experts < 1:
        return w_mat, {"mode": "off", "layers_scanned": 0}

    # Pre-index stacked down_proj / gate_up_proj and split per-expert down_proj keys
    stacked_by_layer: dict[int, dict[str, tuple[str, Path]]] = {}
    split_by_layer: dict[int, dict[int, tuple[str, Path]]] = {}
    for k, fp in weight_map.items():
        ms = _EXPERT_STACKED_RE.search(k)
        if ms:
            li, kind = int(ms.group(1)), ms.group(2)
            if 0 <= li < L and kind == "down_proj":
                stacked_by_layer.setdefault(li, {})[kind] = (k, fp)
            continue
        mp = _EXPERT_SPLIT_RE.search(k)
        if mp:
            li, ei, kind = int(mp.group(1)), int(mp.group(2)), mp.group(3)
            if 0 <= li < L and 0 <= ei < E and kind == "down_proj":
                split_by_layer.setdefault(li, {})[ei] = (k, fp)

    if m == "auto":
        # Estimate expert tensor count: small checkpoints (< ~256M expert elems) scan full, large scan bounded sample!
        tot_expert_keys = len(stacked_by_layer) * E + sum(len(v) for v in split_by_layer.values())
        if len(stacked_by_layer) == 0 and len(split_by_layer) == 0:
            m = "router"
        elif L * E <= 512 and tot_expert_keys <= 512:
            m = "full"
        else:
            m = "sampled"

    if m == "router" or (not stacked_by_layer and not split_by_layer):
        for li, gscore in gate_priors.items():
            if 0 <= li < L and int(gscore.numel()) == E:
                mean_g = float(gscore.mean().item())
                normed = (gscore / max(1e-12, mean_g)).clamp(0.5, 2.5)
                w_mat[li] = normed
        return w_mat, {"mode": "router", "layers_scanned": len(gate_priors)}

    # Seed layers missing sampled weight scans with router gate prior when available
    for li, gscore in gate_priors.items():
        if 0 <= li < L and int(gscore.numel()) == E:
            mean_g = float(gscore.mean().item())
            w_mat[li] = (gscore / max(1e-12, mean_g)).clamp(0.5, 2.5)

    avail_layers = sorted(set(stacked_by_layer.keys()) | set(split_by_layer.keys()))
    if m == "sampled" and len(avail_layers) > max(1, int(sampled_layers)):
        k_s = max(1, int(sampled_layers))
        if k_s == 1:
            target_layers = [avail_layers[0]]
        else:
            idxs = sorted({int(round(i * (len(avail_layers) - 1) / (k_s - 1))) for i in range(k_s)})
            target_layers = [avail_layers[i] for i in idxs]
    else:
        target_layers = avail_layers

    # Group reads by safetensors file so each file is opened at most once
    from safetensors import safe_open
    by_file: dict[Path, list[tuple[int, int | None, str]]] = {}
    for li in target_layers:
        if li in stacked_by_layer and "down_proj" in stacked_by_layer[li]:
            key_s, fp = stacked_by_layer[li]["down_proj"]
            by_file.setdefault(fp, []).append((li, None, key_s))
        elif li in split_by_layer:
            for ei, (key_s, fp) in split_by_layer[li].items():
                by_file.setdefault(fp, []).append((li, ei, key_s))

    raw_scores_by_layer: dict[int, torch.Tensor] = {li: torch.zeros(E, dtype=torch.float32) for li in target_layers}
    seen_mask_by_layer: dict[int, torch.Tensor] = {li: torch.zeros(E, dtype=torch.bool) for li in target_layers}

    for fp, tasks in sorted(by_file.items(), key=lambda kv: str(kv[0])):
        if not fp.is_file():
            continue
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            for li, ei, key_s in tasks:
                sl = f.get_slice(key_s)
                shape = sl.get_shape()
                if ei is None and len(shape) == 3 and shape[0] >= E:
                    # Stream stacked tensor one small expert slice at a time (tiny RAM footprint!)
                    for e_idx in range(E):
                        w_e = sl[e_idx]
                        fnorm = float(w_e.float().norm().item())
                        kurt = _kurtosis_excess(w_e)
                        raw_scores_by_layer[li][e_idx] = fnorm * max(1.0, min(100.0, kurt))
                        seen_mask_by_layer[li][e_idx] = True
                else:
                    w_e = f.get_tensor(key_s)
                    idx_e = 0 if ei is None else int(ei)
                    if 0 <= idx_e < E:
                        fnorm = float(w_e.float().norm().item())
                        kurt = _kurtosis_excess(w_e)
                        raw_scores_by_layer[li][idx_e] = fnorm * max(1.0, min(100.0, kurt))
                        seen_mask_by_layer[li][idx_e] = True

    scanned_layers = 0
    layer_summaries: dict[str, dict[str, float]] = {}
    for li in target_layers:
        msk = seen_mask_by_layer[li]
        if msk.any():
            scanned_layers += 1
            vals = raw_scores_by_layer[li][msk]
            mean_v = float(vals.mean().item())
            rel = (raw_scores_by_layer[li] / max(1e-12, mean_v)).clamp(0.25, 4.0)
            w_mat[li] = torch.where(msk, rel, w_mat[li])
            layer_summaries[str(li)] = {
                "raw_mean": mean_v,
                "raw_min": float(vals.min().item()),
                "raw_max": float(vals.max().item()),
                "normed_min": float(w_mat[li].min().item()),
                "normed_max": float(w_mat[li].max().item()),
            }

    return w_mat, {
        "mode": m,
        "layers_scanned": scanned_layers,
        "target_layers": target_layers,
        "layer_stats": layer_summaries,
        "global_weight_min": float(w_mat.min().item()),
        "global_weight_max": float(w_mat.max().item()),
        "global_weight_mean": float(w_mat.mean().item()),
    }


def inspect_stage0_contract(
    model_dir: Path | str,
    *,
    expert_priors: str = "auto",
    expert_prior_layers: int = 4,
) -> dict[str, Any]:
    """Zero-VRAM CPU BF16 static diagnostics over ``config.json`` and safetensors headers/small tensors."""
    mp = Path(model_dir)
    cfg = _load_model_config(mp)
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    n_layers = int(tc.get("num_hidden_layers") or cfg.get("num_hidden_layers") or 1)
    n_experts = int(
        tc.get("num_experts")
        or tc.get("num_local_experts")
        or tc.get("n_routed_experts")
        or cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or 0
    )
    top_k = int(tc.get("num_experts_per_tok") or cfg.get("num_experts_per_tok") or 0)
    hidden_size = int(tc.get("hidden_size") or cfg.get("hidden_size") or 0)

    s_sparse = detect_sparse_attention_threshold(cfg)
    rec_seq_len = recommended_seq_len(cfg, default=2048)
    _is_ssm, _ssm_reasons = detect_ssm_or_linear_attention(mp)
    ssm_info = {"has_recurrent_layers": bool(_is_ssm), "reasons": list(_ssm_reasons)}
    conv_seam_width = detect_conv_seam_width(mp, default=1)
    chat_caps = _probe_chat_capabilities(mp, cfg)

    weight_map, is_sharded = _weight_map_for_model(mp)

    # Stream ONLY tiny A_log vectors and mlp.gate.weight matrices one file at a time (0 GPU VRAM)
    from safetensors import safe_open
    a_log_files: dict[Path, list[tuple[int, str]]] = {}
    gate_files: dict[Path, list[tuple[int, str]]] = {}
    for k, fp in weight_map.items():
        if "mtp." in k:
            continue
        ma = _RECURRENT_A_LOG_RE.search(k)
        if ma:
            li = int(ma.group(1))
            if 0 <= li < n_layers:
                a_log_files.setdefault(fp, []).append((li, k))
            continue
        mg = _GATE_WEIGHT_RE.search(k)
        if mg:
            li = int(mg.group(1))
            if 0 <= li < n_layers:
                gate_files.setdefault(fp, []).append((li, k))

    a_log_horizons: list[float] = []
    a_log_per_layer: dict[str, dict[str, float]] = {}
    for fp, items in sorted(a_log_files.items(), key=lambda kv: str(kv[0])):
        if not fp.is_file():
            continue
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            for li, key_s in items:
                vec = f.get_tensor(key_s).float().reshape(-1)
                if vec.numel() == 0:
                    continue
                lam = torch.exp(vec.clamp(-20.0, 20.0))
                hor = 1.0 / lam.clamp_min(1e-12)
                vals = hor.tolist()
                a_log_horizons.extend(vals)
                a_log_per_layer[str(li)] = {
                    "heads": int(vec.numel()),
                    "a_log_min": float(vec.min().item()),
                    "a_log_max": float(vec.max().item()),
                    "horizon_min": float(hor.min().item()),
                    "horizon_median": float(hor.median().item()),
                    "horizon_max": float(hor.max().item()),
                }

    gate_priors: dict[int, torch.Tensor] = {}
    gate_layer_stats: dict[str, dict[str, Any]] = {}
    for fp, items in sorted(gate_files.items(), key=lambda kv: str(kv[0])):
        if not fp.is_file():
            continue
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            for li, key_s in items:
                W = f.get_tensor(key_s).float()
                if W.ndim != 2 or int(W.shape[0]) < 2:
                    continue
                e_cnt = int(W.shape[0])
                norms = W.norm(dim=-1).clamp_min(1e-12)
                U = W / norms[:, None]
                cos_m = (U @ U.T).clamp(-1.0, 1.0)
                eye = torch.eye(e_cnt, dtype=torch.bool)
                off_abs = cos_m.masked_fill(eye, -1.0).abs()
                off_vals = cos_m[~eye]
                max_cos_per_exp = cos_m.masked_fill(eye, -2.0).max(dim=-1).values
                iso = (1.0 - max_cos_per_exp).clamp(0.0, 2.0)

                # Router gate prior = norm * max(1.0, kurtosis) * (0.5 + isolation)
                kurt_vec = torch.tensor([max(1.0, min(50.0, _kurtosis_excess(W[r]))) for r in range(e_cnt)])
                gate_priors[li] = norms * kurt_vec * (0.5 + iso)

                q99 = float(torch.quantile(off_vals.float(), 0.99).item()) if off_vals.numel() else 0.0
                collinear = int(((cos_m >= 0.85) & (~eye)).sum().item()) // 2
                gate_layer_stats[str(li)] = {
                    "mean_abs_cos": float(off_vals.abs().mean().item()),
                    "max_cos": float(cos_m.masked_fill(eye, -2.0).max().item()),
                    "p99_cos": q99,
                    "collinear_pairs_ge_085": collinear,
                    "isolation_mean": float(iso.mean().item()),
                    "isolation_max": float(iso.max().item()),
                    "gate_norm_mean": float(norms.mean().item()),
                }

    expert_w_mat, expert_prior_summary = _compute_expert_weight_priors(
        weight_map,
        n_layers=n_layers,
        n_experts=n_experts,
        gate_priors=gate_priors,
        mode=expert_priors,
        sampled_layers=expert_prior_layers,
    )

    gdn_summary: dict[str, Any] = {
        "layers_with_a_log": len(a_log_per_layer),
        "per_layer": a_log_per_layer,
    }
    if a_log_horizons:
        ht = torch.tensor(a_log_horizons, dtype=torch.float32)
        gdn_summary.update({
            "horizon_min": float(ht.min().item()),
            "horizon_median": float(ht.median().item()),
            "horizon_p90": float(torch.quantile(ht, 0.90).item()),
            "horizon_max": float(ht.max().item()),
        })

    router_summary: dict[str, Any] = {
        "layers_inspected": len(gate_layer_stats),
        "per_layer": gate_layer_stats,
    }
    if gate_layer_stats:
        router_summary.update({
            "mean_abs_cos_avg": sum(v["mean_abs_cos"] for v in gate_layer_stats.values()) / len(gate_layer_stats),
            "max_cos_global": max(v["max_cos"] for v in gate_layer_stats.values()),
            "isolation_mean_avg": sum(v["isolation_mean"] for v in gate_layer_stats.values()) / len(gate_layer_stats),
            "total_collinear_pairs_ge_085": sum(v["collinear_pairs_ge_085"] for v in gate_layer_stats.values()),
        })

    cover_target = max(256, 2 * hidden_size) if hidden_size > 0 else 4096
    return {
        "format": CONTRACT_FORMAT,
        "model": str(mp),
        "model_type": cfg.get("model_type"),
        "is_sharded": bool(is_sharded),
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "is_moe": bool(n_experts > 0),
        "n_experts": n_experts,
        "top_k": top_k,
        "sparse_attention_threshold": s_sparse,
        "recommended_seq_len": int(rec_seq_len),
        "ssm_or_linear_attn": ssm_info,
        "no_stitch_base_recommended": bool(ssm_info["has_recurrent_layers"]),
        "conv_seam_width_recommended": int(conv_seam_width),
        "moe_cover_n_recommended": int(cover_target),
        "chat_capabilities": chat_caps,
        "gdn_a_log_horizons": gdn_summary,
        "router_gate_geometry": router_summary,
        "expert_weight_priors_summary": expert_prior_summary,
        "expert_weight_priors": expert_w_mat,
    }


def save_calib_contract(out_dir: Path | str, contract: dict[str, Any]) -> tuple[Path, Path | None]:
    """Persist ``calib_contract.json`` cleanly (and optional ``expert_priors.pt`` when non-uniform)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    doc = {k: v for k, v in contract.items() if k != "expert_weight_priors"}
    ew = contract.get("expert_weight_priors")
    pt_path: Path | None = None
    if isinstance(ew, torch.Tensor) and ew.numel() > 0:
        pt_path = out_p / "expert_priors.pt"
        atomic_torch_save({"weights": ew.to(torch.float32).cpu().contiguous()}, pt_path)
        doc["expert_priors_file"] = str(pt_path.name)
    json_path = out_p / "calib_contract.json"
    atomic_write_json(json_path, doc, indent=2, sort_keys=True, trailing_newline=True)
    return json_path, pt_path


# ----------------------------------------------------------------------------------------------------------------------
# Self-Perplexity / Outlier Anchor Gate
# ----------------------------------------------------------------------------------------------------------------------
def parse_ppl_gate(spec: str | None) -> tuple[float, float] | None:
    """Parse ``--ppl-gate min,max`` into ``(nll_min, nll_max)`` or ``None`` when ``off`` / ``none``."""
    if spec is None:
        return (0.5, 4.5)
    s = str(spec).strip().lower()
    if s in ("off", "none", "disabled", ""):
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        raise CalibBuildError(f"--ppl-gate expects 'nll_min,nll_max' or 'off', got {spec!r}")
    try:
        lo, hi = float(parts[0]), float(parts[1])
    except ValueError:
        raise CalibBuildError(f"--ppl-gate numeric parse error: {spec!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi <= lo:
        raise CalibBuildError(f"--ppl-gate requires 0 <= nll_min < nll_max, got {(lo, hi)}")
    return (lo, hi)


def _extract_record_nll(
    rec: dict[str, Any],
    *,
    score_fn: Callable[[dict[str, Any]], tuple[float, float | None]] | None = None,
) -> tuple[float | None, float | None]:
    for k in ("mean_nll", "nll", "bf16_nll"):
        val = rec.get(k)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            max_v = rec.get("max_token_nll")
            max_tok = float(max_v) if isinstance(max_v, (int, float)) and not isinstance(max_v, bool) else None
            return float(val), max_tok
    ppl_v = rec.get("perplexity") or rec.get("ppl")
    if isinstance(ppl_v, (int, float)) and not isinstance(ppl_v, bool) and float(ppl_v) > 0.0:
        max_v = rec.get("max_token_nll")
        max_tok = float(max_v) if isinstance(max_v, (int, float)) and not isinstance(max_v, bool) else None
        return math.log(float(ppl_v)), max_tok
    if score_fn is not None:
        return score_fn(rec)
    return None, None


def filter_anchors_ppl_gate(
    records: list[dict[str, Any]],
    *,
    ppl_gate: str | tuple[float, float] | None = "0.5,4.5",
    max_token_nll: float = 18.0,
    only_external_anchors: bool = True,
    require_scores_for_anchors: bool = False,
    score_fn: Callable[[dict[str, Any]], tuple[float, float | None]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter anchor records outside ``[nll_min, nll_max]`` or exceeding single-token spike ceiling."""
    bounds = ppl_gate if isinstance(ppl_gate, tuple) else parse_ppl_gate(ppl_gate)
    if bounds is None:
        return list(records), {"enabled": False, "kept": len(records), "rejected": 0, "reasons": {}}
    nll_min, nll_max = bounds
    reasons: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    scored_count = 0

    for rec in records:
        src = str(rec.get("source") or "").strip().lower()
        is_ext = (src == "external_anchor") or (src != "self_calib" and not only_external_anchors)
        if only_external_anchors and src == "self_calib":
            kept.append(rec)
            continue
        if only_external_anchors and not is_ext:
            # Also validate explicit NLL if attached to any anchor record, else pass through on-policy records
            if not any(k in rec for k in ("mean_nll", "nll", "bf16_nll", "perplexity", "ppl")):
                kept.append(rec)
                continue

        mean_nll, max_tok = _extract_record_nll(rec, score_fn=score_fn)
        if mean_nll is None:
            if require_scores_for_anchors:
                reasons["missing_nll"] += 1
                continue
            kept.append(rec)
            continue
        scored_count += 1
        if not math.isfinite(mean_nll):
            reasons["non_finite"] += 1
            continue
        if max_tok is not None and (not math.isfinite(max_tok) or max_tok > float(max_token_nll)):
            reasons["token_spike"] += 1
            continue
        if mean_nll < nll_min:
            reasons["too_low_nll"] += 1
            continue
        if mean_nll > nll_max:
            reasons["too_high_nll"] += 1
            continue
        kept.append(rec)

    report = {
        "enabled": True,
        "nll_min": float(nll_min),
        "nll_max": float(nll_max),
        "max_token_nll": float(max_token_nll),
        "total": len(records),
        "scored": scored_count,
        "kept": len(kept),
        "rejected": len(records) - len(kept),
        "reasons": dict(sorted(reasons.items())),
    }
    return kept, report


# ----------------------------------------------------------------------------------------------------------------------
# Zero-Leakage Multi-Tier Deduplication Guard
# ----------------------------------------------------------------------------------------------------------------------
def _record_to_plain_str(obj: dict[str, Any]) -> str:
    parts: list[str] = []
    for k in ("text", "content", "prompt", "instruction", "input", "question", "problem", "completion", "response", "output", "answer", "solution", "code"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v)
    for k in ("messages", "conversations"):
        seq = obj.get(k)
        if isinstance(seq, list):
            for m in seq:
                if isinstance(m, dict):
                    for mk in ("content", "value", "reasoning_content"):
                        mv = m.get(mk)
                        if isinstance(mv, str) and mv.strip():
                            parts.append(mv)
                    for tk in ("tool_calls", "function_call"):
                        tv = m.get(tk)
                        if tv:
                            parts.append(json.dumps(tv, ensure_ascii=False, sort_keys=True))
    tools = obj.get("tools")
    if tools:
        parts.append(json.dumps(tools, ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def _iter_texts_from_source(src: Path) -> list[str]:
    out: list[str] = []
    if not src.exists():
        return out
    files = (
        sorted(f for f in src.rglob("*") if f.is_file() and f.name.lower().endswith((".jsonl", ".jsonl.gz", ".txt", ".txt.gz")))
        if src.is_dir()
        else [src]
    )
    for fp in files:
        low = fp.name.lower()
        opener = gzip.open if low.endswith(".gz") else open
        with opener(fp, "rt", encoding="utf-8", errors="ignore") as f:
            if low.endswith((".jsonl", ".jsonl.gz")):
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            t = _record_to_plain_str(obj)
                            if t.strip():
                                out.append(t)
                    except json.JSONDecodeError:
                        continue
            else:
                txt = f.read()
                if txt.strip():
                    out.append(txt)
    return out


def _token_ngrams(
    text: str,
    *,
    n: int = 13,
    tokenizer: Any = None,
) -> set[tuple[Any, ...]]:
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            toks: list[Any] = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
        except Exception:
            toks = ingest._norm_dedup_text(text).split()
    else:
        toks = ingest._norm_dedup_text(text).split()
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def check_zero_leakage(
    candidate_texts: list[str],
    eval_sources: list[Path | str],
    *,
    shingle_sizes: tuple[int, ...] = (80, 100),
    shingle_stride: int = 10,
    ngram_tokens: int = 13,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Multi-tier overlap check: normalized SHA-256 + 80/100-char stride-10 shingles + 13-token n-grams."""
    eval_hashes: set[str] = set()
    eval_shingles: dict[int, set[str]] = {int(k): set() for k in shingle_sizes}
    eval_ngrams: set[tuple[Any, ...]] = set()
    eval_docs_scanned = 0
    src_labels: list[str] = []

    for es in eval_sources:
        p = Path(es)
        if not p.exists():
            continue
        src_labels.append(str(p))
        for txt in _iter_texts_from_source(p):
            nt = ingest._norm_dedup_text(txt)
            if not nt:
                continue
            eval_docs_scanned += 1
            eval_hashes.add(hashlib.sha256(nt.encode("utf-8")).hexdigest())
            for k in shingle_sizes:
                eval_shingles[int(k)].update(ingest._dedup_shingles(nt, k=int(k), stride=int(shingle_stride)))
            if ngram_tokens > 0:
                eval_ngrams.update(_token_ngrams(txt, n=int(ngram_tokens), tokenizer=tokenizer))

    sha_hits = 0
    shingle_hits_by_k: dict[int, int] = {int(k): 0 for k in shingle_sizes}
    ngram_hits = 0
    matched_indices: list[int] = []

    for idx, txt in enumerate(candidate_texts):
        nt = ingest._norm_dedup_text(txt)
        if not nt:
            continue
        hit_this = False
        h = hashlib.sha256(nt.encode("utf-8")).hexdigest()
        if h in eval_hashes:
            sha_hits += 1
            hit_this = True
        for k in shingle_sizes:
            ki = int(k)
            if eval_shingles[ki] and (ingest._dedup_shingles(nt, k=ki, stride=1) & eval_shingles[ki]):
                shingle_hits_by_k[ki] += 1
                hit_this = True
        if ngram_tokens > 0 and eval_ngrams:
            cand_ng = _token_ngrams(txt, n=int(ngram_tokens), tokenizer=tokenizer)
            if cand_ng and (cand_ng & eval_ngrams):
                ngram_hits += 1
                hit_this = True
        if hit_this:
            matched_indices.append(idx)

    return {
        "name": "eval_zero_leakage",
        "hits": len(matched_indices),
        "sha256_hits": sha_hits,
        "shingle80_hits": shingle_hits_by_k.get(80, 0),
        "shingle100_hits": shingle_hits_by_k.get(100, 0),
        "ngram13_hits": ngram_hits,
        "matched_indices": matched_indices,
        "eval_docs_scanned": eval_docs_scanned,
        "eval_sources": src_labels,
    }


def dedup_candidates_against_eval(
    records: list[dict[str, Any]],
    eval_sources: list[Path | str],
    *,
    tokenizer: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop any candidate records hitting eval SHA-256 / 80+100 shingles / 13-gram check, returning zero-hit guard."""
    texts = [_record_to_plain_str(r) for r in records]
    res = check_zero_leakage(texts, eval_sources, tokenizer=tokenizer)
    bad = set(res["matched_indices"])
    kept = [r for i, r in enumerate(records) if i not in bad]
    guard_post = {
        "name": "eval_zero_leakage",
        "hits": 0,
        "filtered_candidates": len(bad),
        "sha256_hits_dropped": res["sha256_hits"],
        "shingle80_hits_dropped": res["shingle80_hits"],
        "shingle100_hits_dropped": res["shingle100_hits"],
        "ngram13_hits_dropped": res["ngram13_hits"],
        "eval_docs_scanned": res["eval_docs_scanned"],
        "eval_sources": res["eval_sources"],
    }
    return kept, guard_post


# ----------------------------------------------------------------------------------------------------------------------
# Stage 2: Vectorized Lazy-Greedy Concave Submodular Router-Coverage Selector + Unbiased route_counts
# ----------------------------------------------------------------------------------------------------------------------
def _domain_entropy(counts: Counter[str], total: int) -> float:
    if total <= 0:
        return 0.0
    inv = 1.0 / float(total)
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = float(c) * inv
            h -= p * math.log(p)
    return h


def select_submodular_coverage(
    route_counts_mle: torch.Tensor,
    domains: list[str],
    *,
    base_rows: int = 128,
    pool_rows: int = 256,
    cover_n: int = 4096,
    tau: float = 512.0,
    lambda_dom: float = 10.0,
    expert_weights: torch.Tensor | None = None,
    natural_mask: list[bool] | None = None,
    base_stride: int | None = None,
) -> dict[str, Any]:
    """Vectorized lazy-greedy selector optimizing weighted concave router coverage + domain entropy.

    Maximizes::
        F(S) = sum_{l, e} w_{l, e} * log(1 + min(sum_{r in S} C_{r, l, e}, N_cover) / tau)
               + lambda_dom * H_domain(S)

    Returns strided ``base_indices`` (``len == base_rows``), remaining ``pool_indices`` (``len == pool_rows``),
    combined ``selected_indices`` (``base_indices + pool_indices``), plus cleanly **decoupled**
    ``route_counts`` (never biased by tail oversampling!) in ``auto_sensitivity`` / ``automap`` JSON format.
    """
    if route_counts_mle.ndim != 3:
        raise CalibBuildError(f"route_counts_mle must be 3D [M, L, E], got {tuple(route_counts_mle.shape)}")
    M, L, E = int(route_counts_mle.shape[0]), int(route_counts_mle.shape[1]), int(route_counts_mle.shape[2])
    if len(domains) != M:
        raise CalibBuildError(f"domains length {len(domains)} != M={M}")
    k_base = max(1, int(base_rows))
    k_pool = max(0, int(pool_rows))
    k_total = k_base + k_pool
    if k_total > M:
        raise CalibBuildError(f"requested base+pool={k_total} > candidate count M={M}")

    C_flat = route_counts_mle.reshape(M, L * E).to(torch.int32).contiguous()
    if expert_weights is not None:
        if tuple(expert_weights.shape) != (L, E):
            raise CalibBuildError(f"expert_weights shape {tuple(expert_weights.shape)} != {(L, E)}")
        w_flat = expert_weights.reshape(L * E).to(torch.float32).clamp_min(0.0).contiguous()
    else:
        w_flat = torch.ones(L * E, dtype=torch.float32)

    inv_tau = 1.0 / max(1e-6, float(tau))
    cov_cap = max(1, int(cover_n))
    lam_d = max(0.0, float(lambda_dom))

    dom_counts: Counter[str] = Counter()
    chosen_ordered: list[int] = []
    chosen_set: set[int] = set()
    cur = torch.zeros(L * E, dtype=torch.int32)

    # Warm-start stratified domain core (up to 4/domain when M allows) while keeping |warm| < k_total
    uniq_doms = sorted(set(domains))
    by_dom: dict[str, list[int]] = {d: [] for d in uniq_doms}
    for i, d in enumerate(domains):
        by_dom[d].append(i)

    # Compact warm-start core (1/domain when budget allows) so domain entropy is well-posed from step 1
    # while leaving maximum budget for lazy-greedy rare-expert coverage!
    warm_per_dom = 1 if k_total >= 4 * len(uniq_doms) else 0
    if warm_per_dom > 0:
        row_base_scores = torch.log1p(C_flat.clamp(max=cov_cap).float() * inv_tau) @ w_flat
        for d in uniq_doms:
            best_i = max(by_dom[d], key=lambda idx: float(row_base_scores[idx].item()))
            chosen_set.add(best_i)
            chosen_ordered.append(best_i)
            cur.add_(C_flat[best_i])
            dom_counts[d] += 1

    # Maintain compacted unsaturated expert index array (re-compacted only when >=64 active cols saturate!)
    act_mask = cur < cov_cap
    act_idx = act_mask.nonzero(as_tuple=True)[0]
    act_C = C_flat[:, act_idx].to(torch.float32).contiguous() if act_idx.numel() > 0 else torch.empty((M, 0), dtype=torch.float32)
    act_w = w_flat[act_idx].contiguous()
    act_cur = cur[act_idx].to(torch.float32).clamp_max(float(cov_cap))
    base_log = torch.log1p(act_cur * inv_tau)

    def _recompact() -> None:
        nonlocal act_idx, act_C, act_w, act_cur, base_log
        if act_idx.numel() == 0:
            return
        cur_on_act = cur[act_idx]
        still = cur_on_act < cov_cap
        sat_cnt = int((~still).sum().item())
        if sat_cnt >= 64 or sat_cnt == int(act_idx.numel()):
            act_idx = act_idx[still]
            act_C = C_flat[:, act_idx].to(torch.float32).contiguous() if act_idx.numel() > 0 else torch.empty((M, 0), dtype=torch.float32)
            act_w = w_flat[act_idx].contiguous()
        act_cur = cur[act_idx].to(torch.float32).clamp_max(float(cov_cap))
        base_log = torch.log1p(act_cur * inv_tau)

    # Compute initial gains batchwise in bounded chunks
    rem_indices = [i for i in range(M) if i not in chosen_set]
    cur_H = _domain_entropy(dom_counts, len(chosen_ordered))
    n_chosen = len(chosen_ordered)

    heap: list[tuple[float, int, int]] = []
    if rem_indices:
        if act_idx.numel() > 0:
            rem_t = torch.tensor(rem_indices, dtype=torch.long)
            chunk_r = max(1, min(len(rem_indices), (4 << 20) // max(1, int(act_idx.numel()))))
            for s0 in range(0, len(rem_indices), chunk_r):
                s1 = min(len(rem_indices), s0 + chunk_r)
                idxs = rem_t[s0:s1]
                new_u = (act_cur.unsqueeze(0) + act_C[idxs]).clamp_max(float(cov_cap))
                gains = (torch.log1p(new_u * inv_tau) - base_log.unsqueeze(0)) @ act_w
                for k_loc, g_cov in enumerate(gains.tolist()):
                    r_idx = rem_indices[s0 + k_loc]
                    d_r = domains[r_idx]
                    dom_counts[d_r] += 1
                    new_H = _domain_entropy(dom_counts, n_chosen + 1)
                    dom_counts[d_r] -= 1
                    if dom_counts[d_r] == 0:
                        del dom_counts[d_r]
                    tot_g = float(g_cov) + lam_d * (new_H - cur_H)
                    heapq.heappush(heap, (-tot_g, len(chosen_ordered), r_idx))
        else:
            for r_idx in rem_indices:
                heapq.heappush(heap, (0.0, len(chosen_ordered), r_idx))

    while len(chosen_ordered) < k_total and heap:
        round_no = len(chosen_ordered)
        cur_H = _domain_entropy(dom_counts, round_no)
        has_active = act_idx.numel() > 0

        best_r: int | None = None
        while heap:
            neg_g, eval_r, r_idx = heapq.heappop(heap)
            if r_idx in chosen_set:
                continue
            if eval_r == round_no:
                best_r = r_idx
                break
            if has_active:
                new_u = (act_cur + act_C[r_idx]).clamp_max(float(cov_cap))
                cov_g = float(((torch.log1p(new_u * inv_tau) - base_log) * act_w).sum().item())
            else:
                cov_g = 0.0
            d_r = domains[r_idx]
            dom_counts[d_r] += 1
            new_H = _domain_entropy(dom_counts, round_no + 1)
            dom_counts[d_r] -= 1
            if dom_counts[d_r] == 0:
                del dom_counts[d_r]
            tot_g = cov_g + lam_d * (new_H - cur_H)
            if not heap or tot_g >= -heap[0][0]:
                best_r = r_idx
                break
            heapq.heappush(heap, (-tot_g, round_no, r_idx))

        if best_r is None:
            break
        chosen_set.add(best_r)
        chosen_ordered.append(best_r)
        cur.add_(C_flat[best_r])
        dom_counts[domains[best_r]] += 1
        _recompact()

    # Strided base subset across greedy order (e.g. stride=3 picks 128 from 384 spanning rare-tail + mid-pool)
    stride = int(base_stride) if (base_stride is not None and base_stride >= 1) else max(1, len(chosen_ordered) // k_base)
    base_pos: list[int] = list(range(0, len(chosen_ordered), stride))[:k_base]
    base_pos_set = set(base_pos)
    if len(base_pos) < k_base:
        for p_i in range(len(chosen_ordered)):
            if p_i not in base_pos_set:
                base_pos.append(p_i)
                base_pos_set.add(p_i)
                if len(base_pos) >= k_base:
                    break
    base_pos.sort()
    base_indices = [chosen_ordered[p_i] for p_i in base_pos]
    pool_indices = [chosen_ordered[p_i] for p_i in range(len(chosen_ordered)) if p_i not in base_pos_set][:k_pool]
    selected_indices = base_indices + pool_indices

    # Coverage metrics vs uniform slice C[:k_total] baseline
    ref_counts = C_flat[:k_total].sum(dim=0)
    sel_counts = C_flat[selected_indices].sum(dim=0)
    base_sel_counts = C_flat[base_indices].sum(dim=0)
    base_ref_counts = C_flat[:k_base].sum(dim=0)

    # Decoupled unbiased route_counts for auto_sensitivity / automap
    unbiased_rc, rc_source = build_unbiased_route_counts(
        route_counts_mle,
        domains,
        selected_indices=selected_indices,
        natural_mask=natural_mask,
    )

    return {
        "base_indices": base_indices,
        "pool_indices": pool_indices,
        "selected_indices": selected_indices,
        "greedy_order": chosen_ordered,
        "domain_counts_selected": dict(sorted(dom_counts.items())),
        "route_counts": unbiased_rc,
        "route_counts_source": rc_source,
        "metrics": {
            "total_experts": L * E,
            "cover_n": cov_cap,
            "baseline_under_cover": int((ref_counts < cov_cap).sum().item()),
            "selected_under_cover": int((sel_counts < cov_cap).sum().item()),
            "baseline_min_hits": int(ref_counts.min().item()),
            "selected_min_hits": int(sel_counts.min().item()),
            "baseline_p1_hits": float(torch.quantile(ref_counts.float(), 0.01).item()),
            "selected_p1_hits": float(torch.quantile(sel_counts.float(), 0.01).item()),
            "base_ref_min_hits": int(base_ref_counts.min().item()),
            "base_sel_min_hits": int(base_sel_counts.min().item()),
            "base_ref_under_512": int((base_ref_counts < 512).sum().item()),
            "base_sel_under_512": int((base_sel_counts < 512).sum().item()),
        },
    }


def build_unbiased_route_counts(
    route_counts_mle: torch.Tensor,
    domains: list[str],
    *,
    selected_indices: list[int] | None = None,
    natural_mask: list[bool] | None = None,
) -> tuple[dict[str, dict[str, list[int]]], str]:
    """Export decoupled unbiased ``{domain: {layer: [int...]}}`` routing counts.

    Never lets submodular tail oversampling distort ``automap.py`` ``p_true``:
      1. If ``natural_mask`` marks unbiased natural-workload rows, aggregates directly from those
         natural-workload rows only (``source='natural_workload'``).
      2. Otherwise applies post-stratified / domain-propensity importance reweighting (Horvitz-Thompson
         matching each domain's natural bank frequency & per-layer empirical routing proportions) so
         oversampled cold experts are scaled back down cleanly (``source='importance_reweighted'``).
    """
    M, L, E = int(route_counts_mle.shape[0]), int(route_counts_mle.shape[1]), int(route_counts_mle.shape[2])
    if natural_mask is not None and len(natural_mask) == M and any(natural_mask):
        nat_idxs = [i for i, flag in enumerate(natural_mask) if flag]
        rc_out: dict[str, dict[str, list[int]]] = {}
        by_d: dict[str, list[int]] = {}
        for i in nat_idxs:
            by_d.setdefault(domains[i], []).append(i)
        for d, idxs in sorted(by_d.items()):
            summed = route_counts_mle[idxs].sum(dim=0)  # [L, E]
            rc_out[d] = {str(li): [int(x) for x in summed[li].tolist()] for li in range(L)}
        return rc_out, "natural_workload"

    # Importance-reweighted estimator over selected_indices (or full bank if None) calibrating back to bank distribution
    sel = list(range(M)) if selected_indices is None else list(selected_indices)
    pool_dom_counts = Counter(domains)
    sel_dom_counts = Counter(domains[i] for i in sel)
    sel_by_d: dict[str, list[int]] = {}
    pool_by_d: dict[str, list[int]] = {}
    for i in range(M):
        pool_by_d.setdefault(domains[i], []).append(i)
    for i in sel:
        sel_by_d.setdefault(domains[i], []).append(i)

    rc_iw: dict[str, dict[str, list[int]]] = {}
    for d in sorted(sel_by_d):
        s_idxs = sel_by_d[d]
        p_idxs = pool_by_d[d]
        # Reweight selected rows per domain by ratio N_pool_d / N_sel_d and calibrate residual layer tilt
        # against the unbiased candidate bank so rare-specialist rows selected for H_in coverage never
        # inflate automap's p_true!
        pool_sum = route_counts_mle[p_idxs].sum(dim=0).float()  # [L, E]
        sel_sum = route_counts_mle[s_idxs].sum(dim=0).float().clamp_min(1.0)  # [L, E]
        # Shrink propensity ratio cleanly so finite samples keep integer precision
        target_tot = float(pool_dom_counts[d]) / float(max(1, sel_dom_counts[d]))
        ratio = (pool_sum / sel_sum).clamp(min=0.05 * target_tot, max=4.0 * target_tot)
        est = torch.round(route_counts_mle[s_idxs].sum(dim=0).float() * ratio).to(torch.int64)
        rc_iw[d] = {str(li): [int(x) for x in est[li].tolist()] for li in range(L)}
    return rc_iw, "importance_reweighted"


# ----------------------------------------------------------------------------------------------------------------------
# CLI & End-to-End Orchestration
# ----------------------------------------------------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq calib-build",
        description="Zero-VRAM BF16 calibration contract inspection, leak/PPL gating, & submodular coverage builder",
    )
    p.add_argument("--model", required=True, help="BF16/FP16 source HuggingFace model directory")
    p.add_argument("--out", required=True, help="Output directory for calib_contract.json / tokens.pt / route_counts.json")
    p.add_argument("--stage0-only", action="store_true", help="Run zero-VRAM CPU BF16 Stage 0 diagnostics only and exit")
    p.add_argument("--expert-priors", default="auto", choices=["auto", "off", "router", "sampled", "full"],
                   help="Weight norm * kurtosis prior scan mode in Stage 0 (default: auto)")
    p.add_argument("--expert-prior-layers", type=int, default=4, help="Layers to scan under --expert-priors sampled (default: 4)")
    p.add_argument("--candidates", default=None, help="Optional candidate .jsonl/.jsonl.gz pool")
    p.add_argument("--router-counts", default=None, help="Optional [M, L, E] router counts (.pt) for Stage 2 submodular selection")
    p.add_argument("--eval-guard", action="append", default=None, metavar="PATH",
                   help="Eval file/dir to check zero leakage against (repeatable; includes bundled default_eval if present)")
    p.add_argument("--ppl-gate", default="0.5,4.5", help="NLL bounds 'min,max' for anchor gate, or 'off' (default: 0.5,4.5)")
    p.add_argument("--base-rows", type=int, default=128, help="Base rows for H_out & sensitivity KL (default: 128)")
    p.add_argument("--pool-rows", type=int, default=256, help="Extra MoE coverage pool rows (default: 256)")
    p.add_argument("--seq-len", default="auto", help="Sequence length ('auto' or int >= 16)")
    p.add_argument("--cover-n", type=int, default=None, help="Target expert cover_n (default: auto from Stage 0 contract)")
    p.add_argument("--tau", type=float, default=512.0, help="Concave log saturation temperature tau (default: 512.0)")
    p.add_argument("--lambda-dom", type=float, default=10.0, help="Domain entropy weight lambda_dom (default: 10.0)")
    p.add_argument("--position-weights", default="uniform", choices=["uniform", "assistant-focus"],
                   help="Position weights mode when packing tokens (default: uniform)")
    p.add_argument("--no-stitch", action="store_true", help="Disallow cross-document stitching")
    p.add_argument("--allow-base-stitch", action="store_true", help="Allow stitched base rows on SSM/GDN models")
    p.add_argument("--report-json", default=None, help="Optional path to write full JSON summary")
    p.add_argument("--trust-remote-code", action="store_true", help="Allow remote tokenizer code when packing")
    return p


def main(argv: list[str] | None = None) -> int:
    a = _build_parser().parse_args(argv)
    try:
        out_p = Path(a.out)
        contract = inspect_stage0_contract(
            a.model,
            expert_priors=a.expert_priors,
            expert_prior_layers=a.expert_prior_layers,
        )
        c_json_p, _ = save_calib_contract(out_p, contract)
        summary: dict[str, Any] = {
            "contract_path": str(c_json_p),
            "stage0": {k: v for k, v in contract.items() if k != "expert_weight_priors"},
        }
        print(
            f"[fitq calib-build] Stage 0 -> {c_json_p} "
            f"(S_sparse={contract['sparse_attention_threshold']}, seq_len={contract['recommended_seq_len']}, "
            f"SSM={contract['ssm_or_linear_attn']['has_recurrent_layers']}, "
            f"A_log_layers={contract['gdn_a_log_horizons']['layers_with_a_log']}, "
            f"gate_layers={contract['router_gate_geometry']['layers_inspected']}, "
            f"expert_priors={contract['expert_weight_priors_summary']['mode']})",
            flush=True,
        )
        if a.stage0_only:
            if a.report_json:
                atomic_write_json(a.report_json, summary, indent=2, sort_keys=True, trailing_newline=True)
            return 0

        eff_seq = (
            int(contract["recommended_seq_len"])
            if str(a.seq_len).strip().lower() == "auto"
            else int(a.seq_len)
        )
        eff_cover_n = int(a.cover_n) if a.cover_n is not None else int(contract["moe_cover_n_recommended"])

        # Optional Stage 2 Submodular selection over precomputed [M, L, E] router_counts
        if a.router_counts:
            rc_obj = torch.load(a.router_counts, map_location="cpu", weights_only=True)
            if isinstance(rc_obj, dict):
                rc_tensor = rc_obj["counts"]
                cand_domains = list(rc_obj.get("domains") or ["general"] * int(rc_tensor.shape[0]))
                nat_mask = rc_obj.get("natural_mask")
            else:
                rc_tensor = rc_obj
                cand_domains = ["general"] * int(rc_tensor.shape[0])
                nat_mask = None
            ew = contract["expert_weight_priors"] if (int(rc_tensor.shape[1]) == contract["n_layers"] and int(rc_tensor.shape[2]) == contract["n_experts"]) else None
            sel = select_submodular_coverage(
                rc_tensor,
                cand_domains,
                base_rows=a.base_rows,
                pool_rows=a.pool_rows,
                cover_n=eff_cover_n,
                tau=a.tau,
                lambda_dom=a.lambda_dom,
                expert_weights=ew,
                natural_mask=nat_mask,
            )
            rc_out_p = out_p / "route_counts.json"
            atomic_write_json(
                rc_out_p,
                {
                    "format": ROUTE_COUNTS_FORMAT,
                    "source": sel["route_counts_source"],
                    "route_counts": sel["route_counts"],
                    "base_indices": sel["base_indices"],
                    "pool_indices": sel["pool_indices"],
                    "metrics": sel["metrics"],
                },
                indent=2,
                sort_keys=True,
                trailing_newline=True,
            )
            summary["stage2_selection"] = {k: v for k, v in sel.items() if k != "route_counts"}
            summary["route_counts_path"] = str(rc_out_p)
            print(
                f"[fitq calib-build] Stage 2 -> under-cover {sel['metrics']['baseline_under_cover']} -> "
                f"{sel['metrics']['selected_under_cover']}, min_hits {sel['metrics']['baseline_min_hits']} -> "
                f"{sel['metrics']['selected_min_hits']} (route_counts: {sel['route_counts_source']})",
                flush=True,
            )

        # Optional candidate filtering + zero-leakage dedup guard + ingest
        if a.candidates:
            cand_p = Path(a.candidates)
            if not cand_p.is_file():
                raise CalibBuildError(f"--candidates {cand_p}: file not found")
            recs: list[dict[str, Any]] = []
            with ingest._open_text_auto(cand_p) as f:
                for line in f:
                    s = line.strip()
                    if s:
                        recs.append(json.loads(s))
            recs, ppl_rep = filter_anchors_ppl_gate(recs, ppl_gate=a.ppl_gate)
            summary["ppl_gate"] = ppl_rep

            eval_srcs: list[Path | str] = list(a.eval_guard or ())
            if ingest.DEFAULT_EVAL_PATH.is_file() and str(ingest.DEFAULT_EVAL_PATH) not in [str(x) for x in eval_srcs]:
                eval_srcs.append(ingest.DEFAULT_EVAL_PATH)
            recs, guard_rec = dedup_candidates_against_eval(recs, eval_srcs)
            summary["leak_guard"] = guard_rec

            filtered_p = out_p / "candidates_gated.jsonl.gz"
            with gzip.open(filtered_p, "wt", encoding="utf-8") as gz:
                for r in recs:
                    gz.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

            ing_res = ingest.ingest_calibration_text(
                [str(filtered_p)],
                a.model,
                out_p,
                rows=a.base_rows,
                extra_coverage_rows=a.pool_rows,
                seq_len=eff_seq,
                no_stitch=bool(a.no_stitch),
                trust_remote_code=bool(a.trust_remote_code),
            )
            man = dict(ing_res["manifest"])
            man["guards"] = [guard_rec]
            man["calib_contract_file"] = c_json_p.name
            atomic_write_json(out_p / "manifest.json", man, indent=2, sort_keys=True, trailing_newline=True)
            summary["manifest"] = man

        if a.report_json:
            atomic_write_json(a.report_json, summary, indent=2, sort_keys=True, trailing_newline=True)
    except (CalibBuildError, ingest.IngestError, ValueError, FileNotFoundError) as exc:
        print(f"fitq calib-build: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
