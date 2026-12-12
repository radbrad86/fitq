# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-GPU row-sharded orchestration and bit-exact shard merging for ``fitq eval``.

Partitions each evaluation pass along batch-size-aligned contiguous row boundaries so every
worker executes identical GEMM batch shapes and sequence lengths to a single-GPU run, saves
only masked active-token metric vectors per shard (compact ``.npz``), and reconstructs the
exact global 2D metric arrays for bit-exact quantiles, domain/sub-domain/position breakdowns,
per-row summaries, and Teacher BF16 noise floor.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np
import torch

from fitq.convert.runtime.subprocess_orch import (
    parse_gpus as _orch_parse_gpus,
    spawn_stage,
    terminate_procs,
)
from fitq.eval_text import EvalError

EVAL_SHARD_FORMAT = "fitq-eval-shard/1"
EVAL_SHARD_PLAN_FORMAT = "fitq-eval-shard-plan/1"
OOM_PASS2_WARNING = (
    "Skipped 16K long-context pass due to CUDA OOM; returning 4K results only "
    "(pass --no-long to skip explicitly)."
)

SCORED_ARRAY_SPECS: tuple[tuple[str, Any], ...] = (
    ("kl", np.float64),
    ("rev_kl", np.float64),
    ("top1", np.bool_),
    ("top5", np.bool_),
    ("hc_mask", np.bool_),
    ("hc_flip", np.bool_),
    ("nll_o", np.float64),
    ("nll_q", np.float64),
    ("top1_prob", np.float32),
)

TN_ARRAY_SPECS: tuple[tuple[str, Any], ...] = (
    ("kl", np.float64),
    ("rev_kl", np.float64),
    ("top1", np.bool_),
    ("top5", np.bool_),
    ("hc_mask", np.bool_),
    ("hc_flip", np.bool_),
    ("nll_o", np.float64),
    ("nll_q", np.float64),
)

FLIP_ARRAY_SPECS: tuple[tuple[str, Any], ...] = (
    ("doc_idx", np.int32),
    ("pos", np.int32),
    ("hc_threshold", np.float32),
    ("teacher_p1", np.float64),
    ("teacher_margin", np.float64),
    ("quant_margin", np.float64),
    ("kl", np.float64),
    ("rev_kl", np.float64),
    ("teacher_top1", np.int64),
    ("quant_top1", np.int64),
)

_FLOAT_ARRAY_KEYS = frozenset({"kl", "rev_kl", "nll_o", "nll_q", "top1_prob"})


def _model_dir_uses_eager_or_history(orig_dir: Path | None) -> bool:
    """Detect models using eager attention or carried attention-residual history from ``config.json``."""
    if orig_dir is None:
        return False
    cfg_p = Path(orig_dir) / "config.json"
    if not cfg_p.is_file():
        return False
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(cfg, dict):
        return False
    mt = str(cfg.get("model_type") or "").lower()
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    tmt = str(tc.get("model_type") or "").lower()
    if mt.startswith("inkling2") or tmt.startswith("inkling2"):
        return True
    if tc.get("n_layers_per_attn_res_block") or tc.get("loop_config"):
        return True
    attn_impl = str(tc.get("_attn_implementation") or cfg.get("_attn_implementation") or "").lower()
    return attn_impl == "eager"


def batch_size_from_free_bytes(
    batch_size: int | None,
    seq_len: int,
    free_bytes: int,
    *,
    eager_or_history: bool = False,
) -> int:
    """Resolve layer forward batch size from an explicit value or free VRAM bytes."""
    if batch_size is not None:
        bs = int(batch_size)
        if bs < 1:
            raise EvalError(f"--batch-size must be >= 1, got {batch_size}")
        return bs
    sl = max(1, int(seq_len))
    if eager_or_history and sl >= 8192:
        return 1
    free_gib = max(0, int(free_bytes)) / float(1 << 30)
    if free_gib >= 48.0:
        return max(1, min(16, 32768 // sl))
    if free_gib >= 24.0:
        return max(1, min(8, 16384 // sl))
    return max(1, min(4, 8192 // sl))


def resolve_single_gpu_device(gpu_id: str) -> str:
    """Map a parsed GPU identifier to its in-process PyTorch logical ``cuda:<idx>`` device."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        visible = list(dict.fromkeys(t.strip() for t in cvd.split(",") if t.strip()))
        if gpu_id in visible:
            return f"cuda:{visible.index(gpu_id)}"
    if str(gpu_id).isdigit():
        return f"cuda:{int(gpu_id)}"
    return "cuda:0"


def parse_eval_gpus(gpus: str | None, *, device: str = "auto") -> list[str]:
    """Validate and parse ``--gpus`` for ``fitq eval`` with strict device-conflict refusal."""
    if gpus is None:
        return []
    spec = str(gpus).strip()
    if not spec:
        raise EvalError(
            "--gpus cannot be empty; pass 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)"
        )

    dev_norm = str(device).strip().lower()
    if dev_norm == "cpu" or (dev_norm not in ("auto", "cuda") and not dev_norm.startswith("cuda:")):
        raise EvalError(
            f"Cannot combine --gpus {gpus!r} with --device {device!r}; omit --gpus to run on {device!r}."
        )

    gpu_ids = _orch_parse_gpus(spec, error_cls=EvalError)
    if not gpu_ids:
        raise EvalError(
            f"--gpus {gpus!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)"
        )

    if dev_norm.startswith("cuda:"):
        idx_part = dev_norm.split(":", 1)[1].strip()
        if not idx_part.isdigit():
            raise EvalError(f"Invalid --device {device!r}")
        if len(gpu_ids) > 1:
            raise EvalError(
                f"Cannot combine multi-GPU --gpus {gpus!r} with explicit single device --device {device!r}; "
                "use --device auto or --device cuda."
            )
        mapped_dev = resolve_single_gpu_device(gpu_ids[0])
        if mapped_dev != f"cuda:{int(idx_part)}":
            raise EvalError(
                f"Conflicting --gpus {gpus!r} (resolves to {mapped_dev}) and --device {device!r}."
            )
    return gpu_ids


def parse_shard_spec(spec: str) -> tuple[int, int]:
    """Parse ``K/M`` shard specification into ``(shard_idx, num_shards)`` with ``0 <= K < M``."""
    raw = str(spec).strip()
    if "/" not in raw:
        raise EvalError(f"Invalid --_shard {spec!r}: expected 'K/M' (e.g. '0/2')")
    left, right = raw.split("/", 1)
    if not left.strip().isdigit() or not right.strip().isdigit():
        raise EvalError(f"Invalid --_shard {spec!r}: K and M must be non-negative integers")
    k, m = int(left.strip()), int(right.strip())
    if m < 1 or k < 0 or k >= m:
        raise EvalError(f"Invalid --_shard {spec!r}: expected 0 <= K < M with M >= 1")
    return k, m


def parse_stagger_seconds() -> float:
    """Read optional ``FITQ_SHARD_STAGGER_S`` worker spawn delay (default ``0.0``)."""
    raw = os.environ.get("FITQ_SHARD_STAGGER_S", "").strip()
    if not raw:
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        raise EvalError(f"Invalid FITQ_SHARD_STAGGER_S={raw!r}: expected non-negative float seconds") from None
    if not math.isfinite(val) or val < 0.0:
        raise EvalError(f"Invalid FITQ_SHARD_STAGGER_S={raw!r}: expected finite value >= 0")
    return val


def query_min_free_vram_bytes(gpu_ids: list[str]) -> int:
    """Query minimum free VRAM (bytes) across ``gpu_ids`` via ``nvidia-smi`` without CUDA init."""
    if not gpu_ids:
        return 0
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode != 0:
            return 0
    except OSError:
        return 0
    lookup: dict[str, int] = {}
    for ln in r.stdout.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 3:
            continue
        try:
            free_b = int(float(parts[2])) * (1 << 20)
        except ValueError:
            continue
        lookup[parts[0]] = free_b
        lookup[parts[1]] = free_b
    found = [lookup[g] for g in gpu_ids if g in lookup]
    return min(found) if found else 0


def compute_batch_aligned_ranges(
    total_rows: int,
    n_shards: int,
    batch_size: int,
    *,
    row_lens: list[int] | None = None,
) -> list[tuple[int, int]]:
    """Partition ``[0, total_rows)`` into ``n_shards`` disjoint contiguous batch-aligned slices.

    Every non-final slice boundary is an exact multiple of ``batch_size``, preserving identical
    GEMM batch boundaries and per-batch sequence trimming to a single-GPU run without reordering
    rows. When ``row_lens`` is supplied with varying batch lengths, minimizes the maximum per-shard
    batch compute cost via contiguous painter's partition DP. Shards beyond available batches
    receive empty ranges ``(total_rows, total_rows)``.
    """
    n = int(total_rows)
    m = int(n_shards)
    bs = max(1, int(batch_size))
    if n < 0 or m < 1:
        raise EvalError(f"Invalid shard partition parameters: total_rows={n}, n_shards={m}")
    if n == 0:
        return [(0, 0)] * m
    n_batches = (n + bs - 1) // bs
    active = min(m, n_batches)
    use_weighted = False
    batch_costs: list[float] = []
    if row_lens is not None and len(row_lens) >= n and active > 1 and n_batches > active:
        for bi in range(n_batches):
            r0 = bi * bs
            r1 = min(n, r0 + bs)
            max_l = max(1, max(int(row_lens[r]) for r in range(r0, r1)))
            batch_costs.append(float(r1 - r0) * float(max_l) * (1.0 + float(max_l) / 8192.0))
        if max(batch_costs) > min(batch_costs) * 1.0001:
            use_weighted = True

    ranges: list[tuple[int, int]] = []
    if use_weighted:
        prefix = [0.0]
        for c in batch_costs:
            prefix.append(prefix[-1] + c)
        inf = float("inf")
        dp = [[inf] * (n_batches + 1) for _ in range(active + 1)]
        split = [[0] * (n_batches + 1) for _ in range(active + 1)]
        dp[0][0] = 0.0
        for k in range(1, active + 1):
            for j in range(k, n_batches - (active - k) + 1):
                best_v = inf
                best_i = k - 1
                for i in range(k - 1, j):
                    cand = max(dp[k - 1][i], prefix[j] - prefix[i])
                    if cand < best_v:
                        best_v = cand
                        best_i = i
                dp[k][j] = best_v
                split[k][j] = best_i
        bounds = [n_batches]
        cur = n_batches
        for k in range(active, 0, -1):
            cur = split[k][cur]
            bounds.append(cur)
        bounds.reverse()
        for k in range(active):
            b0, b1 = bounds[k], bounds[k + 1]
            ranges.append((min(n, b0 * bs), min(n, b1 * bs)))
    else:
        for k in range(active):
            b0 = k * n_batches // active
            b1 = (k + 1) * n_batches // active
            ranges.append((min(n, b0 * bs), min(n, b1 * bs)))
    for _ in range(active, m):
        ranges.append((n, n))
    return ranges


def row_slice_sha256(ids: torch.Tensor, row_lens: list[int], r0: int, r1: int) -> str:
    """Deterministic SHA-256 over trimmed unpadded token rows ``[r0, r1)``."""
    h = hashlib.sha256()
    arr = ids.detach().cpu().numpy()
    for r_i in range(int(r0), int(r1)):
        ln = int(row_lens[r_i])
        h.update(ln.to_bytes(8, "little"))
        h.update(arr[r_i, :ln].astype(np.int64, copy=False).tobytes())
    return h.hexdigest()


def compute_plan_signature(
    *,
    orig_model: str | Path,
    quant_model: str | Path,
    activation: str,
    dtype: str,
    score_tokens_mode: str,
    kl_mask_mode: str = "auto",
    dual_pass: bool,
    pass1_meta: dict[str, Any],
    pass2_meta: dict[str, Any] | None,
) -> str:
    """Deterministic SHA-256 signature tying all shards to identical inputs and pass settings."""
    payload = {
        "format": EVAL_SHARD_PLAN_FORMAT,
        "orig_model": str(Path(orig_model).resolve()),
        "quant_model": str(Path(quant_model).resolve()),
        "activation": str(activation),
        "dtype": str(dtype),
        "score_tokens_mode": str(score_tokens_mode),
        "kl_mask_mode": str(kl_mask_mode),
        "dual_pass": bool(dual_pass),
        "pass1": {
            "trimmed_ids_sha256": str(pass1_meta["trimmed_ids_sha256"]),
            "total_rows": int(pass1_meta["total_rows"]),
            "seq_len": int(pass1_meta["seq_len"]),
            "eff_bs": int(pass1_meta["eff_bs"]),
            "global_noise_idx": [int(x) for x in pass1_meta["global_noise_idx"]],
        },
        "pass2": (
            {
                "trimmed_ids_sha256": str(pass2_meta["trimmed_ids_sha256"]),
                "total_rows": int(pass2_meta["total_rows"]),
                "seq_len": int(pass2_meta["seq_len"]),
                "eff_bs": int(pass2_meta["eff_bs"]),
                "global_noise_idx": [int(x) for x in pass2_meta["global_noise_idx"]],
            }
            if pass2_meta is not None
            else None
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _slice_optional_list(vals: list | None, r0: int, r1: int) -> list | None:
    if not isinstance(vals, list):
        return None
    return list(vals[r0:r1])


def pack_pass_result(
    prefix: str,
    pass_res: dict[str, Any] | None,
    *,
    pass_name: str | None,
    status: str,
    total_rows: int,
    seq_len: int,
    eff_bs: int,
    trimmed_ids_sha256: str,
    r0: int,
    r1: int,
    row_token_sha256: str,
    row_lengths: list[int],
    row_categories: list[str] | None,
    row_sub_domains: list[str | None] | None,
    row_sub_langs: list[str | None] | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Serialize only masked active-token vectors for a single pass of one shard."""
    orig_rows = list(range(int(r0), int(r1)))
    meta: dict[str, Any] = {
        "pass_name": pass_name,
        "status": str(status),
        "total_rows": int(total_rows),
        "seq_len": int(seq_len),
        "eff_bs": int(eff_bs),
        "trimmed_ids_sha256": str(trimmed_ids_sha256),
        "row_range": [int(r0), int(r1)],
        "orig_row_indices": orig_rows,
        "row_token_sha256": str(row_token_sha256),
        "row_lengths": [int(x) for x in row_lengths],
        "row_categories": row_categories,
        "row_sub_domains": row_sub_domains,
        "row_sub_langs": row_sub_langs,
        "scored_tokens": 0,
        "noise_orig_indices": [],
        "noise_scored_tokens": 0,
    }
    arrays: dict[str, np.ndarray] = {}
    if status != "ok" or pass_res is None:
        return meta, arrays

    mask_2d = np.asarray(pass_res["score_mask_np"], dtype=np.bool_)
    loc_r, loc_p = np.nonzero(mask_2d)
    glob_r = (loc_r + int(r0)).astype(np.int32)
    pos_i = loc_p.astype(np.int32)
    meta["scored_tokens"] = int(glob_r.size)
    arrays[f"{prefix}_row_idx"] = glob_r
    arrays[f"{prefix}_pos_idx"] = pos_i
    scored = pass_res["scored"]
    for key, dt in SCORED_ARRAY_SPECS:
        arrays[f"{prefix}_{key}"] = np.asarray(scored[key][loc_r, loc_p], dtype=dt)

    tn_scored = pass_res.get("tn_scored")
    tn_mask_np = pass_res.get("tn_mask_np")
    local_noise_idx = [int(i) for i in (pass_res.get("noise_idx") or ())]
    if tn_scored is not None and tn_mask_np is not None and bool(np.asarray(tn_mask_np).any()):
        tn_mask_b = np.asarray(tn_mask_np, dtype=np.bool_)
        tn_loc_r, tn_loc_p = np.nonzero(tn_mask_b)
        glob_noise_rows = [int(r0) + li for li in local_noise_idx]
        tn_glob_r = np.asarray([glob_noise_rows[int(i)] for i in tn_loc_r.tolist()], dtype=np.int32)
        tn_pos_i = tn_loc_p.astype(np.int32)
        meta["noise_orig_indices"] = glob_noise_rows
        meta["noise_scored_tokens"] = int(tn_glob_r.size)
        arrays[f"{prefix}_tn_row_idx"] = tn_glob_r
        arrays[f"{prefix}_tn_pos_idx"] = tn_pos_i
        for key, dt in TN_ARRAY_SPECS:
            arrays[f"{prefix}_tn_{key}"] = np.asarray(tn_scored[key][tn_loc_r, tn_loc_p], dtype=dt)

    if "flips" in pass_res and isinstance(pass_res["flips"], list):
        flips_list = pass_res["flips"]
        meta["collect_flips"] = True
        meta["n_flips"] = len(flips_list)
        for key, dt in FLIP_ARRAY_SPECS:
            if key == "doc_idx":
                vals = [int(rec["doc_idx"]) + int(r0) for rec in flips_list]
            else:
                vals = [rec[key] for rec in flips_list]
            arrays[f"{prefix}_flip_{key}"] = np.asarray(vals, dtype=dt)
    return meta, arrays


def save_shard_payload(path: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """Atomically save a shard payload ``.npz`` (metadata JSON + active-token arrays)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    meta_bytes = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    with open(tmp, "wb") as fh:
        np.savez(fh, meta_json=meta_bytes, **arrays)
    os.replace(tmp, dst)


def load_shard_payload(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load and structurally validate a shard payload ``.npz`` (never uses pickle)."""
    p = Path(path)
    if not p.is_file():
        raise EvalError(f"Missing eval shard file: {p}")
    try:
        with np.load(p, allow_pickle=False) as zf:
            if "meta_json" not in zf.files:
                raise EvalError(f"Corrupted eval shard {p}: missing 'meta_json'")
            raw_meta = bytes(np.asarray(zf["meta_json"], dtype=np.uint8).tobytes()).decode("utf-8")
            meta = json.loads(raw_meta)
            arrays = {k: np.array(zf[k], copy=True) for k in zf.files if k != "meta_json"}
    except EvalError:
        raise
    except Exception as e:
        raise EvalError(f"Failed to read eval shard {p}: {e}") from None

    if not isinstance(meta, dict) or meta.get("format") != EVAL_SHARD_FORMAT:
        raise EvalError(
            f"Invalid eval shard format in {p}: expected {EVAL_SHARD_FORMAT!r}, got {meta.get('format') if isinstance(meta, dict) else type(meta).__name__!r}"
        )
    return meta, arrays


def _reconstruct_pass_from_shards(
    shards: list[tuple[dict[str, Any], dict[str, np.ndarray]]],
    *,
    pass_key: str,
    prefix: str,
    expected_pass: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Validate and merge one pass across all shards into exact global 2D metric arrays.

    Returns ``(pass_result_dict | None, hit_oom)``.
    """
    p_metas = []
    for meta, _arrs in shards:
        passes = meta.get("passes")
        if not isinstance(passes, dict) or pass_key not in passes or not isinstance(passes[pass_key], dict):
            raise EvalError(f"Eval shard {meta.get('shard_idx')} missing metadata for {pass_key!r}")
        p_metas.append(passes[pass_key])

    ref = p_metas[0]
    total_rows = int(ref["total_rows"])
    seq_len = int(ref["seq_len"])
    eff_bs = int(ref["eff_bs"])
    trimmed_sha = str(ref["trimmed_ids_sha256"])
    pred_len = seq_len - 1
    if total_rows < 1 or seq_len < 2 or eff_bs < 1:
        raise EvalError(f"Invalid {pass_key} dimensions in shard 0: rows={total_rows}, seq_len={seq_len}, eff_bs={eff_bs}")

    if expected_pass is not None:
        if trimmed_sha != str(expected_pass["trimmed_ids_sha256"]):
            raise EvalError(
                f"Eval shard {pass_key} trimmed_ids_sha256 mismatch: got {trimmed_sha[:16]}... "
                f"!= expected {str(expected_pass['trimmed_ids_sha256'])[:16]}..."
            )
        if total_rows != int(expected_pass["total_rows"]) or seq_len != int(expected_pass["seq_len"]):
            raise EvalError(
                f"Eval shard {pass_key} shape mismatch: got ({total_rows}, {seq_len}) "
                f"!= expected ({expected_pass['total_rows']}, {expected_pass['seq_len']})"
            )
        if eff_bs != int(expected_pass["eff_bs"]):
            raise EvalError(
                f"Eval shard {pass_key} batch_size mismatch: got {eff_bs} != expected {expected_pass['eff_bs']}"
            )

    for s_idx, pm in enumerate(p_metas):
        if str(pm.get("trimmed_ids_sha256")) != trimmed_sha:
            raise EvalError(f"Eval shard {s_idx} {pass_key} trimmed_ids_sha256 mismatch across shards")
        if int(pm.get("total_rows", -1)) != total_rows or int(pm.get("seq_len", -1)) != seq_len:
            raise EvalError(f"Eval shard {s_idx} {pass_key} total_rows/seq_len mismatch across shards")
        if int(pm.get("eff_bs", -1)) != eff_bs:
            raise EvalError(f"Eval shard {s_idx} {pass_key} eff_bs mismatch across shards")
        status = str(pm.get("status", ""))
        if status not in ("ok", "empty", "oom"):
            raise EvalError(f"Eval shard {s_idx} {pass_key} has invalid status {status!r}")
        if status == "oom" and pass_key == "pass1":
            raise EvalError(f"Eval shard {s_idx} hit OOM on primary pass ({pass_key})")

    if any(str(pm.get("status")) == "oom" for pm in p_metas):
        return None, True

    # Verify exact disjoint complete row coverage 0..total_rows-1
    covered_rows: set[int] = set()
    row_lens_full: list[int] = [0] * total_rows
    expected_row_shas = (
        expected_pass.get("row_token_sha256s") if isinstance(expected_pass, dict) else None
    )
    for s_idx, pm in enumerate(p_metas):
        orig_rows = [int(r) for r in (pm.get("orig_row_indices") or ())]
        r_lens = [int(x) for x in (pm.get("row_lengths") or ())]
        if len(r_lens) != len(orig_rows):
            raise EvalError(f"Eval shard {s_idx} {pass_key} row_lengths count mismatch")
        if expected_row_shas is not None and s_idx < len(expected_row_shas):
            if str(pm.get("row_token_sha256")) != str(expected_row_shas[s_idx]):
                raise EvalError(
                    f"Eval shard {s_idx} {pass_key} row_token_sha256 mismatch "
                    "(shard evaluated different token rows than expected)"
                )
        for r_g, r_l in zip(orig_rows, r_lens):
            if r_g < 0 or r_g >= total_rows:
                raise EvalError(f"Eval shard {s_idx} {pass_key} row index {r_g} out of range 0..{total_rows - 1}")
            if r_g in covered_rows:
                raise EvalError(f"Duplicate row index {r_g} across eval shards in {pass_key}")
            covered_rows.add(r_g)
            row_lens_full[r_g] = r_l
        if str(pm["status"]) == "empty" and orig_rows:
            raise EvalError(f"Eval shard {s_idx} {pass_key} marked 'empty' despite owning {len(orig_rows)} rows")
        if str(pm["status"]) == "ok" and not orig_rows:
            raise EvalError(f"Eval shard {s_idx} {pass_key} marked 'ok' with 0 owned rows")

    if covered_rows != set(range(total_rows)):
        missing = sorted(set(range(total_rows)) - covered_rows)[:5]
        raise EvalError(
            f"Incomplete row coverage across eval shards in {pass_key}: "
            f"covered {len(covered_rows)}/{total_rows} rows (missing e.g. {missing})"
        )

    score_mask_np = np.zeros((total_rows, pred_len), dtype=np.bool_)
    scored: dict[str, np.ndarray] = {
        key: np.zeros((total_rows, pred_len), dtype=dt) for key, dt in SCORED_ARRAY_SPECS
    }

    # Collect teacher noise metadata first so global noise indices map cleanly in sorted order
    all_noise_rows: list[int] = []
    noise_seen: set[int] = set()
    for s_idx, pm in enumerate(p_metas):
        for g_r in pm.get("noise_orig_indices") or ():
            g_ri = int(g_r)
            if g_ri in noise_seen or g_ri < 0 or g_ri >= total_rows:
                raise EvalError(f"Invalid or duplicate teacher noise row {g_ri} in shard {s_idx} {pass_key}")
            noise_seen.add(g_ri)
            all_noise_rows.append(g_ri)
    noise_idx_sorted = sorted(all_noise_rows)
    if expected_pass is not None and "global_noise_idx" in expected_pass:
        want_noise = sorted(int(x) for x in expected_pass["global_noise_idx"])
        # Note: rows with zero active scored tokens can produce empty tn_mask_np; guard against unexpected extras
        if not set(noise_idx_sorted).issubset(set(want_noise)):
            raise EvalError(
                f"Eval shard {pass_key} reported unexpected teacher noise rows outside planned subset"
            )
    noise_row_pos = {g_r: pos for pos, g_r in enumerate(noise_idx_sorted)}
    has_tn = len(noise_idx_sorted) > 0
    tn_mask_np: np.ndarray | None = np.zeros((len(noise_idx_sorted), pred_len), dtype=np.bool_) if has_tn else None
    tn_scored: dict[str, np.ndarray] | None = (
        {key: np.zeros((len(noise_idx_sorted), pred_len), dtype=dt) for key, dt in TN_ARRAY_SPECS}
        if has_tn
        else None
    )

    for s_idx, ((meta, arrs), pm) in enumerate(zip(shards, p_metas)):
        if str(pm["status"]) != "ok":
            continue
        owned_set = set(int(r) for r in pm["orig_row_indices"])
        n_tok = int(pm.get("scored_tokens", -1))
        if n_tok < 0:
            raise EvalError(f"Eval shard {s_idx} {pass_key} has invalid scored_tokens={n_tok}")

        rk_key, pk_key = f"{prefix}_row_idx", f"{prefix}_pos_idx"
        if rk_key not in arrs or pk_key not in arrs:
            raise EvalError(f"Eval shard {s_idx} {pass_key} missing coordinate arrays ({rk_key}/{pk_key})")
        r_vec = np.asarray(arrs[rk_key], dtype=np.int64).reshape(-1)
        p_vec = np.asarray(arrs[pk_key], dtype=np.int64).reshape(-1)
        if r_vec.size != n_tok or p_vec.size != n_tok:
            raise EvalError(f"Eval shard {s_idx} {pass_key} coordinate length mismatch vs scored_tokens={n_tok}")
        if n_tok > 0:
            if not set(r_vec.tolist()).issubset(owned_set):
                raise EvalError(f"Eval shard {s_idx} {pass_key} emitted row indices outside its assigned slice")
            if int(p_vec.min()) < 0 or int(p_vec.max()) >= pred_len:
                raise EvalError(f"Eval shard {s_idx} {pass_key} emitted out-of-range token positions")
            if bool(score_mask_np[r_vec, p_vec].any()):
                raise EvalError(f"Eval shard {s_idx} {pass_key} has overlapping (row, pos) coordinates")
            # Detect intra-shard duplicate (row, pos) pairs
            flat_coords = r_vec * pred_len + p_vec
            if np.unique(flat_coords).size != flat_coords.size:
                raise EvalError(f"Eval shard {s_idx} {pass_key} contains duplicate (row, pos) coordinates")
            score_mask_np[r_vec, p_vec] = True

        for key, dt in SCORED_ARRAY_SPECS:
            akey = f"{prefix}_{key}"
            if akey not in arrs:
                raise EvalError(f"Eval shard {s_idx} {pass_key} missing required array {akey!r}")
            vec = np.asarray(arrs[akey], dtype=dt).reshape(-1)
            if vec.size != n_tok:
                raise EvalError(f"Eval shard {s_idx} {pass_key} array {akey!r} length {vec.size} != {n_tok}")
            if key in _FLOAT_ARRAY_KEYS and n_tok > 0 and not bool(np.isfinite(vec).all()):
                raise EvalError(f"Eval shard {s_idx} {pass_key} contains non-finite values in {akey!r}")
            if n_tok > 0:
                scored[key][r_vec, p_vec] = vec

        n_tn_tok = int(pm.get("noise_scored_tokens", 0))
        if n_tn_tok > 0:
            assert tn_mask_np is not None and tn_scored is not None
            trk, tpk = f"{prefix}_tn_row_idx", f"{prefix}_tn_pos_idx"
            if trk not in arrs or tpk not in arrs:
                raise EvalError(f"Eval shard {s_idx} {pass_key} missing teacher noise coordinate arrays")
            tr_vec = np.asarray(arrs[trk], dtype=np.int64).reshape(-1)
            tp_vec = np.asarray(arrs[tpk], dtype=np.int64).reshape(-1)
            if tr_vec.size != n_tn_tok or tp_vec.size != n_tn_tok:
                raise EvalError(f"Eval shard {s_idx} {pass_key} teacher noise coordinate length mismatch")
            tn_owned = set(int(r) for r in pm.get("noise_orig_indices") or ())
            if not set(tr_vec.tolist()).issubset(tn_owned):
                raise EvalError(f"Eval shard {s_idx} {pass_key} teacher noise row outside assigned noise slice")
            if int(tp_vec.min()) < 0 or int(tp_vec.max()) >= pred_len:
                raise EvalError(f"Eval shard {s_idx} {pass_key} teacher noise position out of range")
            mapped_r = np.asarray([noise_row_pos[int(g)] for g in tr_vec.tolist()], dtype=np.int64)
            if bool(tn_mask_np[mapped_r, tp_vec].any()):
                raise EvalError(f"Eval shard {s_idx} {pass_key} overlapping teacher noise coordinates")
            tn_flat = mapped_r * pred_len + tp_vec
            if np.unique(tn_flat).size != tn_flat.size:
                raise EvalError(f"Eval shard {s_idx} {pass_key} duplicate teacher noise coordinates")
            tn_mask_np[mapped_r, tp_vec] = True
            for key, dt in TN_ARRAY_SPECS:
                akey = f"{prefix}_tn_{key}"
                if akey not in arrs:
                    raise EvalError(f"Eval shard {s_idx} {pass_key} missing teacher noise array {akey!r}")
                vec = np.asarray(arrs[akey], dtype=dt).reshape(-1)
                if vec.size != n_tn_tok:
                    raise EvalError(f"Eval shard {s_idx} {pass_key} array {akey!r} length {vec.size} != {n_tn_tok}")
                if key in _FLOAT_ARRAY_KEYS and not bool(np.isfinite(vec).all()):
                    raise EvalError(f"Eval shard {s_idx} {pass_key} non-finite values in {akey!r}")
                tn_scored[key][mapped_r, tp_vec] = vec

    if not bool(score_mask_np.any()):
        raise EvalError(f"Zero scored tokens evaluated after merging shards for {pass_key}")

    # Collect per-pass metadata consistent across active shards
    tensors_applied = a8_matrices = 0
    skipped_tables: list[str] = []
    any_collect_flips = any(bool(pm.get("collect_flips", False)) for pm in p_metas)
    merged_flips: list[dict[str, Any]] | None = [] if any_collect_flips else None
    for s_idx, ((meta, arrs), pm) in enumerate(zip(shards, p_metas)):
        if str(pm["status"]) == "ok":
            tensors_applied = int(meta["tensors_applied"])
            a8_matrices = int(meta["a8_matrices"])
            if merged_flips is not None and bool(pm.get("collect_flips", False)):
                n_fl = int(pm.get("n_flips", 0))
                if n_fl > 0:
                    owned_set = set(int(r) for r in pm["orig_row_indices"])
                    cols_fl: dict[str, np.ndarray] = {}
                    for key, dt in FLIP_ARRAY_SPECS:
                        akey = f"{prefix}_flip_{key}"
                        if akey not in arrs:
                            raise EvalError(f"Eval shard {s_idx} {pass_key} missing flip array {akey!r}")
                        vec = np.asarray(arrs[akey], dtype=dt).reshape(-1)
                        if vec.size != n_fl:
                            raise EvalError(
                                f"Eval shard {s_idx} {pass_key} flip array {akey!r} length {vec.size} != {n_fl}"
                            )
                        cols_fl[key] = vec
                    doc_arr = cols_fl["doc_idx"]
                    if not set(int(x) for x in doc_arr.tolist()).issubset(owned_set):
                        raise EvalError(
                            f"Eval shard {s_idx} {pass_key} emitted flip doc_idx outside its assigned slice"
                        )
                    for j in range(n_fl):
                        merged_flips.append({
                            "doc_idx": int(cols_fl["doc_idx"][j]),
                            "pos": int(cols_fl["pos"][j]),
                            "hc_threshold": float(cols_fl["hc_threshold"][j]),
                            "teacher_p1": float(cols_fl["teacher_p1"][j]),
                            "teacher_margin": float(cols_fl["teacher_margin"][j]),
                            "quant_margin": float(cols_fl["quant_margin"][j]),
                            "kl": float(cols_fl["kl"][j]),
                            "rev_kl": float(cols_fl["rev_kl"][j]),
                            "teacher_top1": int(cols_fl["teacher_top1"][j]),
                            "quant_top1": int(cols_fl["quant_top1"][j]),
                        })
        for st_name in meta.get("skipped_tables") or ():
            if st_name not in skipped_tables:
                skipped_tables.append(str(st_name))

    out_pass: dict[str, Any] = {
        "scored": scored,
        "score_mask_np": score_mask_np,
        "tn_scored": tn_scored,
        "tn_mask_np": tn_mask_np,
        "noise_idx": noise_idx_sorted,
        "eff_bs": eff_bs,
        "tensors_applied": tensors_applied,
        "a8_matrices": a8_matrices,
        "skipped_tables": skipped_tables,
        "row_lens": row_lens_full,
    }
    if merged_flips is not None:
        merged_flips.sort(key=lambda rec: (rec["doc_idx"], rec["pos"]))
        out_pass["flips"] = merged_flips
    return out_pass, False


def merge_shard_payloads(
    shard_paths: list[Path],
    *,
    plan_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[str], bool, int]:
    """Validate and merge all shard ``.npz`` payloads into exact single-GPU-equivalent pass dicts.

    Returns ``(r1, r2, merge_warnings, in_sample_warning, layers_evaluated)``.
    """
    if not shard_paths:
        raise EvalError("No eval shard files provided to merge")

    loaded = [load_shard_payload(Path(p)) for p in shard_paths]
    expected_m = int(plan_meta["num_shards"]) if isinstance(plan_meta, dict) and "num_shards" in plan_meta else int(loaded[0][0].get("num_shards", 0))
    if expected_m < 1 or len(loaded) != expected_m:
        raise EvalError(f"Eval shard count mismatch: found {len(loaded)} shard(s), expected {expected_m}")

    by_idx: dict[int, tuple[dict[str, Any], dict[str, np.ndarray]]] = {}
    for meta, arrs in loaded:
        s_idx = meta.get("shard_idx")
        s_num = meta.get("num_shards")
        if isinstance(s_idx, bool) or not isinstance(s_idx, int) or s_idx < 0 or s_idx >= expected_m:
            raise EvalError(f"Invalid shard_idx {s_idx!r} (expected 0..{expected_m - 1})")
        if isinstance(s_num, bool) or not isinstance(s_num, int) or s_num != expected_m:
            raise EvalError(f"Shard {s_idx} num_shards={s_num!r} != expected {expected_m}")
        if s_idx in by_idx:
            raise EvalError(f"Duplicate eval shard_idx {s_idx}")
        by_idx[s_idx] = (meta, arrs)

    ordered = [by_idx[i] for i in range(expected_m)]
    ref_meta = ordered[0][0]

    shared_keys = (
        "plan_signature",
        "orig_model",
        "quant_model",
        "activation",
        "dtype",
        "score_tokens_mode",
        "layers_evaluated",
        "in_sample_warning",
    )
    for key in shared_keys:
        if key not in ref_meta:
            raise EvalError(f"Eval shard 0 missing required metadata key {key!r}")
    for s_idx, (meta, _arrs) in enumerate(ordered[1:], start=1):
        for key in shared_keys:
            if meta.get(key) != ref_meta.get(key):
                raise EvalError(
                    f"Eval shard metadata mismatch on {key!r}: shard 0 has {ref_meta.get(key)!r} "
                    f"!= shard {s_idx} {meta.get(key)!r}"
                )

    if isinstance(plan_meta, dict):
        for key in ("plan_signature", "orig_model", "quant_model", "activation", "dtype", "score_tokens_mode", "kl_mask_mode"):
            if key in plan_meta and ref_meta.get(key) != plan_meta.get(key):
                raise EvalError(
                    f"Eval shard {key!r} mismatch vs plan: got {ref_meta.get(key)!r} != expected {plan_meta.get(key)!r}"
                )
    if "kl_mask_mode" in ref_meta or any("kl_mask_mode" in m for m, _ in ordered[1:]):
        ref_km = ref_meta.get("kl_mask_mode")
        for s_idx, (meta, _arrs) in enumerate(ordered[1:], start=1):
            if meta.get("kl_mask_mode") != ref_km:
                raise EvalError(
                    f"Eval shard metadata mismatch on 'kl_mask_mode': shard 0 has {ref_km!r} "
                    f"!= shard {s_idx} {meta.get('kl_mask_mode')!r}"
                )

    # Verify tensors_applied / a8_matrices match across all shards that actually executed a pass
    active_ta: tuple[int, int] | None = None
    for s_idx, (meta, _arrs) in enumerate(ordered):
        passes = meta.get("passes") or {}
        if any(isinstance(pm, dict) and pm.get("status") == "ok" for pm in passes.values()):
            pair = (int(meta["tensors_applied"]), int(meta["a8_matrices"]))
            if active_ta is None:
                active_ta = pair
            elif pair != active_ta:
                raise EvalError(
                    f"Eval shard {s_idx} (tensors_applied, a8_matrices)={pair} != {active_ta}"
                )

    exp_p1 = plan_meta.get("pass1") if isinstance(plan_meta, dict) else None
    exp_p2 = plan_meta.get("pass2") if isinstance(plan_meta, dict) else None

    r1, _p1_oom = _reconstruct_pass_from_shards(ordered, pass_key="pass1", prefix="p1", expected_pass=exp_p1)
    assert r1 is not None

    has_p2_flags = [("pass2" in (m.get("passes") or {})) for m, _ in ordered]
    if any(has_p2_flags) and not all(has_p2_flags):
        raise EvalError("Inconsistent pass2 presence across eval shards")
    want_p2 = bool(has_p2_flags[0]) or (exp_p2 is not None)

    merge_warnings: list[str] = []
    r2: dict[str, Any] | None = None
    if want_p2:
        if not has_p2_flags[0]:
            raise EvalError("Eval shards are missing expected pass2 metadata")
        r2, p2_oom = _reconstruct_pass_from_shards(ordered, pass_key="pass2", prefix="p2", expected_pass=exp_p2)
        if p2_oom:
            merge_warnings.append(OOM_PASS2_WARNING)

    return r1, r2, merge_warnings, bool(ref_meta["in_sample_warning"]), int(ref_meta["layers_evaluated"])


def _default_worker_device_and_env(gpu_id: str) -> tuple[str, dict[str, str]]:
    return "cuda", {"CUDA_VISIBLE_DEVICES": str(gpu_id)}


def save_shard_plan(
    plan_dir: Path,
    *,
    plan_meta: dict[str, Any],
    ids_1: torch.Tensor,
    score_mask_1: torch.Tensor,
    ids_2: torch.Tensor | None,
    score_mask_2: torch.Tensor | None,
) -> Path:
    """Write split JSON metadata + ``weights_only=True`` tensor file for shard workers."""
    plan_dir.mkdir(parents=True, exist_ok=True)
    tensors_path = plan_dir / "plan_tensors.pt"
    tensor_dict: dict[str, torch.Tensor] = {
        "ids_1": ids_1.detach().cpu().contiguous(),
        "score_mask_1": score_mask_1.detach().cpu().contiguous(),
    }
    if ids_2 is not None and score_mask_2 is not None:
        tensor_dict["ids_2"] = ids_2.detach().cpu().contiguous()
        tensor_dict["score_mask_2"] = score_mask_2.detach().cpu().contiguous()
    torch.save(tensor_dict, tensors_path)

    meta_path = plan_dir / "plan_meta.json"
    meta_out = {**plan_meta, "tensors_file": tensors_path.name}
    meta_path.write_text(json.dumps(meta_out, sort_keys=True), encoding="utf-8")
    return meta_path


def load_shard_plan(plan_meta_path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Load split shard plan JSON metadata and ``weights_only=True`` tensors."""
    mp = Path(plan_meta_path)
    if not mp.is_file():
        raise EvalError(f"Shard plan metadata not found: {mp}")
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise EvalError(f"Failed to read shard plan {mp}: {e}") from None
    if not isinstance(meta, dict) or meta.get("format") != EVAL_SHARD_PLAN_FORMAT:
        raise EvalError(f"Invalid shard plan format in {mp}")
    tp = mp.parent / str(meta.get("tensors_file", "plan_tensors.pt"))
    if not tp.is_file():
        raise EvalError(f"Shard plan tensors file not found: {tp}")
    tensors = torch.load(tp, weights_only=True)
    if not isinstance(tensors, dict):
        raise EvalError(f"Invalid shard plan tensors payload in {tp}")
    return meta, tensors


def run_sharded_eval(
    *,
    gpu_ids: list[str],
    orig_dir: Path,
    quant_path: Path,
    ids_1: torch.Tensor,
    score_mask_1: torch.Tensor,
    text_info_1: dict[str, Any],
    ids_2: torch.Tensor | None,
    score_mask_2: torch.Tensor | None,
    text_info_2: dict[str, Any] | None,
    dual_pass: bool,
    batch_size: int | None,
    logit_chunk: int,
    activation: str,
    sim_tp: int = 1,
    dtype: str,
    model_settings: str | Path | None,
    trust_remote_code: bool,
    teacher_noise: bool,
    teacher_noise_rows: int,
    long_teacher_noise_rows: int,
    select_noise_fn: Callable[[int, list[str] | None, int], list[int]],
    extract_row_lens_fn: Callable[[torch.Tensor, dict], list[int]],
    quiet: bool = False,
    shard_tmp_dir: str | Path | None = None,
    worker_device_env_fn: Callable[[str], tuple[str, dict[str, str]]] | None = None,
    query_free_vram_fn: Callable[[list[str]], int] | None = None,
    collect_flips: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[str], bool, int, int] | None:
    """Orchestrate multi-GPU sharded ``fitq eval`` across ``gpu_ids`` in a cleaned temp dir.

    Returns ``(r1, r2, merge_warnings, in_sample_warning, layers_evaluated, eff_shards)``,
    or ``None`` if only ``<= 1`` batch exists across all passes (so caller should run in-process).
    """
    stagger_s = parse_stagger_seconds()
    vram_fn = query_min_free_vram_bytes if query_free_vram_fn is None else query_free_vram_fn
    min_free_b = 0 if batch_size is not None else int(vram_fn(gpu_ids))
    eager_or_hist = _model_dir_uses_eager_or_history(orig_dir)

    n1 = int(ids_1.shape[0])
    s1 = int(ids_1.shape[1])
    eff_bs_1 = batch_size_from_free_bytes(batch_size, s1, min_free_b, eager_or_history=eager_or_hist)
    row_lens_1 = extract_row_lens_fn(ids_1, text_info_1)

    n2 = int(ids_2.shape[0]) if (dual_pass and ids_2 is not None) else 0
    s2 = int(ids_2.shape[1]) if (dual_pass and ids_2 is not None) else 0
    eff_bs_2 = (
        batch_size_from_free_bytes(batch_size, s2, min_free_b, eager_or_history=eager_or_hist)
        if (dual_pass and ids_2 is not None) else 0
    )
    row_lens_2 = extract_row_lens_fn(ids_2, text_info_2) if (dual_pass and ids_2 is not None and text_info_2 is not None) else []

    raw_ranges_1 = compute_batch_aligned_ranges(n1, len(gpu_ids), eff_bs_1, row_lens=row_lens_1)
    active_1 = sum(1 for a, b in raw_ranges_1 if b > a)
    raw_ranges_2 = compute_batch_aligned_ranges(n2, len(gpu_ids), eff_bs_2, row_lens=row_lens_2) if (dual_pass and ids_2 is not None) else []
    active_2 = sum(1 for a, b in raw_ranges_2 if b > a) if raw_ranges_2 else 0
    m_spawn = max(active_1, active_2)
    if m_spawn <= 1:
        return None

    use_gpus = list(gpu_ids[:m_spawn])
    ranges_1 = compute_batch_aligned_ranges(n1, m_spawn, eff_bs_1, row_lens=row_lens_1)
    ranges_2 = compute_batch_aligned_ranges(n2, m_spawn, eff_bs_2, row_lens=row_lens_2) if (dual_pass and ids_2 is not None) else None

    noise_idx_1: list[int] = []
    if bool(teacher_noise) and dtype == "bf16" and n1 >= 2 and eff_bs_1 >= 2 and int(teacher_noise_rows) > 0:
        noise_idx_1 = select_noise_fn(n1, text_info_1.get("row_categories"), int(teacher_noise_rows))

    noise_idx_2: list[int] = []
    p2_tn_rows = min(int(teacher_noise_rows), int(long_teacher_noise_rows)) if int(teacher_noise_rows) > 0 else 0
    if dual_pass and ids_2 is not None and text_info_2 is not None and bool(teacher_noise) and dtype == "bf16" and n2 >= 2 and eff_bs_2 >= 2 and p2_tn_rows > 0:
        tn_groups_2 = text_info_2.get("row_sub_domains")
        if not isinstance(tn_groups_2, list) or len(tn_groups_2) < n2 or not any(tn_groups_2):
            tn_groups_2 = text_info_2.get("row_categories")
        noise_idx_2 = select_noise_fn(n2, tn_groups_2, p2_tn_rows)

    pass1_plan: dict[str, Any] = {
        "pass_name": "standard_4k" if dual_pass else None,
        "total_rows": n1,
        "seq_len": s1,
        "eff_bs": eff_bs_1,
        "trimmed_ids_sha256": str(text_info_1["trimmed_ids_sha256"]),
        "ids_sha256": str(text_info_1.get("ids_sha256", text_info_1["trimmed_ids_sha256"])),
        "sha256": str(text_info_1["sha256"]),
        "ranges": [[int(a), int(b)] for a, b in ranges_1],
        "row_token_sha256s": [row_slice_sha256(ids_1, row_lens_1, a, b) for a, b in ranges_1],
        "row_lengths": row_lens_1,
        "row_categories": text_info_1.get("row_categories"),
        "row_sub_domains": text_info_1.get("row_sub_domains"),
        "row_sub_langs": text_info_1.get("row_sub_langs"),
        "global_noise_idx": noise_idx_1,
        "score_tokens_mode": str(text_info_1["score_tokens_mode"]),
        "unpacked_single_doc": bool(text_info_1.get("unpacked_single_doc", False)),
    }
    pass2_plan: dict[str, Any] | None = None
    if dual_pass and ids_2 is not None and text_info_2 is not None and ranges_2 is not None:
        pass2_plan = {
            "pass_name": "long_16k",
            "total_rows": n2,
            "seq_len": s2,
            "eff_bs": eff_bs_2,
            "trimmed_ids_sha256": str(text_info_2["trimmed_ids_sha256"]),
            "ids_sha256": str(text_info_2.get("ids_sha256", text_info_2["trimmed_ids_sha256"])),
            "sha256": str(text_info_2["sha256"]),
            "ranges": [[int(a), int(b)] for a, b in ranges_2],
            "row_token_sha256s": [row_slice_sha256(ids_2, row_lens_2, a, b) for a, b in ranges_2],
            "row_lengths": row_lens_2,
            "row_categories": text_info_2.get("row_categories"),
            "row_sub_domains": text_info_2.get("row_sub_domains"),
            "row_sub_langs": text_info_2.get("row_sub_langs"),
            "global_noise_idx": noise_idx_2,
            "score_tokens_mode": str(text_info_2["score_tokens_mode"]),
            "unpacked_single_doc": bool(text_info_2.get("unpacked_single_doc", False)),
        }

    kl_mask_mode_val = str(
        text_info_1.get("kl_mask_mode", "off" if str(text_info_1["score_tokens_mode"]) == "all" else "auto")
    )
    plan_sig = compute_plan_signature(
        orig_model=orig_dir,
        quant_model=quant_path,
        activation=activation,
        dtype=dtype,
        score_tokens_mode=str(text_info_1["score_tokens_mode"]),
        kl_mask_mode=kl_mask_mode_val,
        dual_pass=bool(dual_pass and pass2_plan is not None),
        pass1_meta=pass1_plan,
        pass2_meta=pass2_plan,
    )
    plan_meta: dict[str, Any] = {
        "format": EVAL_SHARD_PLAN_FORMAT,
        "plan_signature": plan_sig,
        "orig_model": str(orig_dir.resolve()),
        "quant_model": str(quant_path.resolve()),
        "activation": activation,
        "dtype": dtype,
        "score_tokens_mode": str(text_info_1["score_tokens_mode"]),
        "kl_mask_mode": kl_mask_mode_val,
        "dual_pass": bool(dual_pass and pass2_plan is not None),
        "num_shards": m_spawn,
        "pass1": pass1_plan,
        "pass2": pass2_plan,
        **({"collect_flips": True} if collect_flips else {}),
    }

    if not quiet:
        pass_desc = f"{n1}@{s1} + {n2}@{s2}" if pass2_plan is not None else f"{n1}@{s1}"
        print(
            f"[fitq eval] sharding {pass_desc} across {m_spawn} GPU(s) ({','.join(use_gpus)}), "
            f"batch_size={eff_bs_1}" + (f"/{eff_bs_2}" if pass2_plan is not None else ""),
            flush=True,
        )

    tmp_base: str | None = None
    if shard_tmp_dir is not None:
        base_p = Path(shard_tmp_dir)
        base_p.mkdir(parents=True, exist_ok=True)
        tmp_base = str(base_p)

    dev_env_fn = _default_worker_device_and_env if worker_device_env_fn is None else worker_device_env_fn

    with tempfile.TemporaryDirectory(prefix="fitq_eval_shards_", dir=tmp_base) as td:
        td_path = Path(td)
        plan_meta_path = save_shard_plan(
            td_path,
            plan_meta=plan_meta,
            ids_1=ids_1,
            score_mask_1=score_mask_1,
            ids_2=ids_2 if pass2_plan is not None else None,
            score_mask_2=score_mask_2 if pass2_plan is not None else None,
        )
        shard_paths = [td_path / f"shard_{k}_of_{m_spawn}.npz" for k in range(m_spawn)]
        procs: list[tuple[int, str, subprocess.Popen]] = []
        try:
            for k, gid in enumerate(use_gpus):
                if k > 0 and stagger_s > 0.0:
                    time.sleep(stagger_s)
                w_dev, w_env = dev_env_fn(gid)
                worker_argv = [
                    "--orig", str(orig_dir),
                    "--quant", str(quant_path),
                    "--activation", activation,
                    "--sim-tp", str(int(sim_tp)),
                    "--dtype", dtype,
                    "--logit-chunk", str(int(logit_chunk)),
                    "--device", w_dev,
                    "--_shard", f"{k}/{m_spawn}",
                    "--_shard-plan", str(plan_meta_path),
                    "--_shard-out", str(shard_paths[k]),
                ]
                if model_settings is not None:
                    worker_argv.extend(["--model-settings", str(model_settings)])
                if trust_remote_code:
                    worker_argv.append("--trust-remote-code")
                if quiet:
                    worker_argv.append("--_quiet")
                proc = spawn_stage("fitq.eval", worker_argv, extra_env=w_env)
                procs.append((k, gid, proc))

            pending = list(procs)
            while pending:
                still_running: list[tuple[int, str, subprocess.Popen]] = []
                for k, gid, proc in pending:
                    rc = proc.poll()
                    if rc is None:
                        still_running.append((k, gid, proc))
                    elif rc != 0:
                        terminate_procs([p for _, _, p in procs if p is not proc])
                        raise EvalError(
                            f"fitq eval shard {k}/{m_spawn} (gpu={gid}) failed with exit code {rc}"
                        )
                pending = still_running
                if pending:
                    try:
                        pending[0][2].wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        pass
        except BaseException:
            terminate_procs([p for _, _, p in procs])
            raise

        r1, r2, merge_warnings, in_sample_warning, layers_evaluated = merge_shard_payloads(
            shard_paths, plan_meta=plan_meta
        )
        return r1, r2, merge_warnings, in_sample_warning, layers_evaluated, m_spawn


def run_eval_shard_worker(
    *,
    shard_spec: str,
    shard_out: Path,
    shard_plan: Path | None,
    orig_dir: Path,
    quant_path: Path,
    activation: str,
    sim_tp: int = 1,
    dtype: str,
    dev: torch.device,
    dt: torch.dtype,
    dev_str: str,
    logit_chunk: int,
    model_settings: str | Path | None,
    quiet: bool,
    run_pass_fn: Callable[..., dict[str, Any]],
    check_overlap_fn: Callable[..., bool],
    free_cuda_fn: Callable[[torch.device], None],
    run_passes_fn: Callable[..., list[dict[str, Any] | None]] | None = None,
    standalone_plan: tuple[dict[str, Any], dict[str, torch.Tensor]] | None = None,
) -> Path:
    """Execute one shard worker (Pass 1 + optional Pass 2) and save its compact ``.npz`` payload."""
    import inspect
    from fitq.convert.arch import load_arch
    from fitq.format.container import HxFile

    k, m = parse_shard_spec(shard_spec)
    if shard_plan is not None:
        plan_meta, plan_tensors = load_shard_plan(shard_plan)
    elif standalone_plan is not None:
        plan_meta, plan_tensors = standalone_plan
    else:
        raise EvalError("Shard worker requires --_shard-plan or standalone plan data")

    if int(plan_meta.get("num_shards", -1)) != m:
        raise EvalError(
            f"Shard worker num_shards mismatch: --_shard {shard_spec!r} vs plan num_shards={plan_meta.get('num_shards')}"
        )
    if str(orig_dir.resolve()) != str(plan_meta.get("orig_model")):
        raise EvalError(f"Shard worker orig_model mismatch: {orig_dir.resolve()} != {plan_meta.get('orig_model')}")
    if str(quant_path.resolve()) != str(plan_meta.get("quant_model")):
        raise EvalError(f"Shard worker quant_model mismatch: {quant_path.resolve()} != {plan_meta.get('quant_model')}")
    if activation != str(plan_meta.get("activation")):
        raise EvalError(f"Shard worker activation mismatch: {activation!r} != {plan_meta.get('activation')!r}")
    if dtype != str(plan_meta.get("dtype")):
        raise EvalError(f"Shard worker dtype mismatch: {dtype!r} != {plan_meta.get('dtype')!r}")

    p1_plan = plan_meta["pass1"]
    p2_plan = plan_meta.get("pass2") if plan_meta.get("dual_pass") else None
    collect_flips = bool(plan_meta.get("collect_flips", False))
    ids_1 = plan_tensors["ids_1"]
    score_mask_1 = plan_tensors["score_mask_1"]
    ids_2 = plan_tensors.get("ids_2") if p2_plan is not None else None
    score_mask_2 = plan_tensors.get("score_mask_2") if p2_plan is not None else None

    arch = load_arch(orig_dir, device=dev, dtype=dt, settings=model_settings)
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    schedule = list(getattr(arch, "schedule", [(l, 0) for l in range(arch.n_layers)]))

    def _run_slice(
        hx,
        lin_names,
        p_plan: dict[str, Any],
        p_ids: torch.Tensor,
        p_mask: torch.Tensor,
        *,
        allow_oom: bool,
    ) -> tuple[dict[str, Any] | None, str, int, int]:
        r0, r1 = int(p_plan["ranges"][k][0]), int(p_plan["ranges"][k][1])
        if r1 <= r0:
            return None, "empty", r0, r1
        ids_s = p_ids[r0:r1].contiguous()
        mask_s = p_mask[r0:r1].contiguous()
        row_lens_s = [int(x) for x in p_plan["row_lengths"][r0:r1]]
        ti_s = {
            "rows": r1 - r0,
            "seq_len": int(p_plan["seq_len"]),
            "scored_tokens": int(mask_s.sum().item()),
            "total_valid_tokens": int(sum(max(0, ln - 1) for ln in row_lens_s)),
            "score_tokens_mode": str(p_plan["score_tokens_mode"]),
            "unpacked_single_doc": bool(p_plan["unpacked_single_doc"]),
            "row_lengths": row_lens_s,
            "row_categories": _slice_optional_list(p_plan.get("row_categories"), r0, r1),
            "row_sub_domains": _slice_optional_list(p_plan.get("row_sub_domains"), r0, r1),
        }
        loc_noise = [int(g) - r0 for g in p_plan["global_noise_idx"] if r0 <= int(g) < r1]
        base_pname = p_plan.get("pass_name")
        pname_tag = f"{base_pname}:shard{k}/{m}" if base_pname else f"shard{k}/{m}"
        try:
            pass_extra = {}
            run_pass_params = inspect.signature(run_pass_fn).parameters
            if "num_shards" in run_pass_params:
                pass_extra["num_shards"] = m
            if "sim_tp" in run_pass_params:
                pass_extra["sim_tp"] = int(sim_tp)
            if collect_flips and "collect_flips" in run_pass_params:
                pass_extra["collect_flips"] = True
            res = run_pass_fn(
                arch,
                hx,
                lin_names,
                takes_app=takes_app,
                schedule=schedule,
                ids=ids_s,
                score_mask=mask_s,
                text_info=ti_s,
                batch_size=int(p_plan["eff_bs"]),
                logit_chunk=logit_chunk,
                activation=activation,
                dev=dev,
                dt=dt,
                dtype=dtype,
                teacher_noise=bool(loc_noise),
                teacher_noise_rows=len(loc_noise),
                pass_name=pname_tag,
                orig_name=orig_dir.name,
                quant_name=quant_path.name,
                dev_str=dev_str,
                quiet=quiet,
                noise_idx_override=loc_noise,
                **pass_extra,
            )
            return res, "ok", r0, r1
        except torch.cuda.OutOfMemoryError:
            if not allow_oom:
                raise
            free_cuda_fn(dev)
            return None, "oom", r0, r1

    with HxFile(quant_path, device=dev) as hx:
        in_sample_warning = check_overlap_fn(
            quant_path,
            str(p1_plan["sha256"]),
            ids_sha256=p1_plan.get("ids_sha256"),
            trimmed_ids_sha256=p1_plan.get("trimmed_ids_sha256"),
            hx_meta=hx.header.get("meta"),
        )
        lin_names = hx.linear_names()
        r0_1, r1_1 = int(p1_plan["ranges"][k][0]), int(p1_plan["ranges"][k][1])
        r0_2 = r1_2 = 0
        if p2_plan is not None:
            r0_2, r1_2 = int(p2_plan["ranges"][k][0]), int(p2_plan["ranges"][k][1])
        has_p1_slice = r1_1 > r0_1
        has_p2_slice = bool(p2_plan is not None and ids_2 is not None and score_mask_2 is not None and r1_2 > r0_2)

        if run_passes_fn is not None and (has_p1_slice or has_p2_slice):
            def _make_spec(p_plan: dict[str, Any], p_ids: torch.Tensor, p_mask: torch.Tensor, r0: int, r1: int, allow_oom: bool) -> dict[str, Any]:
                ids_s = p_ids[r0:r1].contiguous()
                mask_s = p_mask[r0:r1].contiguous()
                row_lens_s = [int(x) for x in p_plan["row_lengths"][r0:r1]]
                ti_s = {
                    "rows": r1 - r0,
                    "seq_len": int(p_plan["seq_len"]),
                    "scored_tokens": int(mask_s.sum().item()),
                    "total_valid_tokens": int(sum(max(0, ln - 1) for ln in row_lens_s)),
                    "score_tokens_mode": str(p_plan["score_tokens_mode"]),
                    "unpacked_single_doc": bool(p_plan["unpacked_single_doc"]),
                    "row_lengths": row_lens_s,
                    "row_categories": _slice_optional_list(p_plan.get("row_categories"), r0, r1),
                    "row_sub_domains": _slice_optional_list(p_plan.get("row_sub_domains"), r0, r1),
                }
                loc_noise = [int(g) - r0 for g in p_plan["global_noise_idx"] if r0 <= int(g) < r1]
                base_pname = p_plan.get("pass_name")
                pname_tag = f"{base_pname}:shard{k}/{m}" if base_pname else f"shard{k}/{m}"
                return {
                    "ids": ids_s,
                    "score_mask": mask_s,
                    "text_info": ti_s,
                    "batch_size": int(p_plan["eff_bs"]),
                    "teacher_noise": bool(loc_noise),
                    "teacher_noise_rows": len(loc_noise),
                    "pass_name": pname_tag,
                    "noise_idx_override": loc_noise,
                    "allow_oom": allow_oom,
                }

            fused_specs: list[dict[str, Any]] = []
            idx_p1 = idx_p2 = -1
            if has_p1_slice:
                idx_p1 = len(fused_specs)
                fused_specs.append(_make_spec(p1_plan, ids_1, score_mask_1, r0_1, r1_1, allow_oom=False))
            if has_p2_slice:
                assert p2_plan is not None and ids_2 is not None and score_mask_2 is not None
                idx_p2 = len(fused_specs)
                fused_specs.append(_make_spec(p2_plan, ids_2, score_mask_2, r0_2, r1_2, allow_oom=True))
            passes_extra = {}
            run_passes_params = inspect.signature(run_passes_fn).parameters
            if "num_shards" in run_passes_params:
                passes_extra["num_shards"] = m
            if "sim_tp" in run_passes_params:
                passes_extra["sim_tp"] = int(sim_tp)
            if collect_flips and "collect_flips" in run_passes_params:
                passes_extra["collect_flips"] = True
            fused_res = run_passes_fn(
                arch, hx, lin_names,
                pass_specs=fused_specs,
                takes_app=takes_app, schedule=schedule,
                logit_chunk=logit_chunk, activation=activation,
                dev=dev, dt=dt, dtype=dtype,
                orig_name=orig_dir.name, quant_name=quant_path.name, dev_str=dev_str, quiet=quiet,
                release_untied_embed=True,
                **passes_extra,
            )
            r1_res = fused_res[idx_p1] if idx_p1 >= 0 else None
            p1_status = "ok" if r1_res is not None else "empty"
            if idx_p2 >= 0:
                r2_res = fused_res[idx_p2]
                p2_status = "ok" if r2_res is not None else "oom"
            else:
                r2_res, p2_status = None, "empty"
        else:
            r1_res, p1_status, r0_1, r1_1 = _run_slice(hx, lin_names, p1_plan, ids_1, score_mask_1, allow_oom=False)
            r2_res = None
            p2_status = "empty"
            r0_2 = r1_2 = 0
            if p2_plan is not None and ids_2 is not None and score_mask_2 is not None:
                r2_res, p2_status, r0_2, r1_2 = _run_slice(hx, lin_names, p2_plan, ids_2, score_mask_2, allow_oom=True)

    passes_meta: dict[str, Any] = {}
    all_arrays: dict[str, np.ndarray] = {}

    p1_meta_out, p1_arrs = pack_pass_result(
        "p1",
        r1_res,
        pass_name=p1_plan.get("pass_name"),
        status=p1_status,
        total_rows=int(p1_plan["total_rows"]),
        seq_len=int(p1_plan["seq_len"]),
        eff_bs=int(p1_plan["eff_bs"]),
        trimmed_ids_sha256=str(p1_plan["trimmed_ids_sha256"]),
        r0=r0_1,
        r1=r1_1,
        row_token_sha256=str(p1_plan["row_token_sha256s"][k]),
        row_lengths=[int(x) for x in p1_plan["row_lengths"][r0_1:r1_1]],
        row_categories=_slice_optional_list(p1_plan.get("row_categories"), r0_1, r1_1),
        row_sub_domains=_slice_optional_list(p1_plan.get("row_sub_domains"), r0_1, r1_1),
        row_sub_langs=_slice_optional_list(p1_plan.get("row_sub_langs"), r0_1, r1_1),
    )
    passes_meta["pass1"] = p1_meta_out
    all_arrays.update(p1_arrs)

    if p2_plan is not None:
        p2_meta_out, p2_arrs = pack_pass_result(
            "p2",
            r2_res,
            pass_name=p2_plan.get("pass_name"),
            status=p2_status,
            total_rows=int(p2_plan["total_rows"]),
            seq_len=int(p2_plan["seq_len"]),
            eff_bs=int(p2_plan["eff_bs"]),
            trimmed_ids_sha256=str(p2_plan["trimmed_ids_sha256"]),
            r0=r0_2,
            r1=r1_2,
            row_token_sha256=str(p2_plan["row_token_sha256s"][k]),
            row_lengths=[int(x) for x in p2_plan["row_lengths"][r0_2:r1_2]],
            row_categories=_slice_optional_list(p2_plan.get("row_categories"), r0_2, r1_2),
            row_sub_domains=_slice_optional_list(p2_plan.get("row_sub_domains"), r0_2, r1_2),
            row_sub_langs=_slice_optional_list(p2_plan.get("row_sub_langs"), r0_2, r1_2),
        )
        passes_meta["pass2"] = p2_meta_out
        all_arrays.update(p2_arrs)

    tensors_applied = int(r1_res["tensors_applied"]) if r1_res is not None else (int(r2_res["tensors_applied"]) if r2_res is not None else 0)
    a8_matrices = int(r1_res["a8_matrices"]) if r1_res is not None else (int(r2_res["a8_matrices"]) if r2_res is not None else 0)
    skipped_tables: list[str] = []
    for res_p in (r1_res, r2_res):
        if res_p is not None:
            for st_name in res_p.get("skipped_tables") or ():
                if st_name not in skipped_tables:
                    skipped_tables.append(str(st_name))

    shard_meta: dict[str, Any] = {
        "format": EVAL_SHARD_FORMAT,
        "shard_idx": k,
        "num_shards": m,
        "plan_signature": str(plan_meta["plan_signature"]),
        "orig_model": str(orig_dir.resolve()),
        "quant_model": str(quant_path.resolve()),
        "activation": activation,
        "dtype": dtype,
        "score_tokens_mode": str(plan_meta["score_tokens_mode"]),
        "kl_mask_mode": str(
            plan_meta.get("kl_mask_mode", "off" if str(plan_meta["score_tokens_mode"]) == "all" else "auto")
        ),
        "layers_evaluated": len(schedule),
        "tensors_applied": tensors_applied,
        "a8_matrices": a8_matrices,
        "skipped_tables": skipped_tables,
        "in_sample_warning": bool(in_sample_warning),
        "warnings": [],
        "passes": passes_meta,
    }
    save_shard_payload(shard_out, shard_meta, all_arrays)
    return shard_out

