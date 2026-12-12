# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for fitq calib-build on top of v1.0.4."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

from fitq.text import calib_build as fq_cb


def test_calib_build_stage0_ppl_leak_guard_and_submodular_selection(tmp_path: Path):
    # Synthetic MoE + linear_attention model for zero-VRAM Stage 0 diagnostics
    mdir = tmp_path / "synth_moe"
    mdir.mkdir()
    (mdir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "num_hidden_layers": 2,
                    "hidden_size": 32,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 16,
                    "indexer_budget": 2048,
                    "indexer_compress_ratio": 4,
                    "layer_types": ["linear_attention", "qwen_sparse_attention"],
                    "ple_conv_kernel_size": 4,
                },
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.language_model.layers.0.linear_attn.A_log": np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float32),
            "model.language_model.layers.0.mlp.gate.weight": np.random.RandomState(0).randn(4, 32).astype(np.float32),
            "model.language_model.layers.1.mlp.gate.weight": np.random.RandomState(1).randn(4, 32).astype(np.float32),
        },
        str(mdir / "model.safetensors"),
    )

    contract = fq_cb.inspect_stage0_contract(mdir)
    assert contract["sparse_attention_threshold"] == 2051
    assert contract["recommended_seq_len"] == 4096
    assert contract["ssm_or_linear_attn"]["has_recurrent_layers"] is True
    assert contract["conv_seam_width_recommended"] == 4
    assert contract["gdn_a_log_horizons"]["layers_with_a_log"] == 1
    assert contract["router_gate_geometry"]["layers_inspected"] == 2

    # Leak guard catches exact & shingle overlap against eval file
    eval_p = tmp_path / "eval.jsonl"
    leaked_txt = " ".join(f"tok{i}" for i in range(40))
    clean_txt = " ".join(f"clean{i}" for i in range(40))
    eval_p.write_text(json.dumps({"text": leaked_txt}) + "\n", encoding="utf-8")
    kept, guard = fq_cb.dedup_candidates_against_eval(
        [{"text": leaked_txt, "category": "code"}, {"text": clean_txt, "category": "code"}],
        [eval_p],
    )
    assert len(kept) == 1 and kept[0]["text"] == clean_txt
    assert guard["filtered_candidates"] == 1
    assert guard["hits"] == 0

    # PPL gate parsing + submodular router-coverage selector
    assert fq_cb.parse_ppl_gate("0.5,4.5") == (0.5, 4.5)
    assert fq_cb.parse_ppl_gate("off") is None
    rc = torch.zeros((6, 2, 4), dtype=torch.int32)
    for i in range(6):
        rc[i, :, i % 4] = 100
    sel = fq_cb.select_submodular_coverage(
        rc,
        ["code", "stem", "chat", "agentic", "long_context", "structured"],
        base_rows=2,
        pool_rows=2,
        cover_n=200,
    )
    assert len(sel["base_indices"]) == 2
    assert len(sel["pool_indices"]) == 2
    assert len(set(sel["selected_indices"])) == 4

    # CLI dispatch `python -m fitq calib-build --stage0-only`
    out_dir = tmp_path / "cb_out"
    r = subprocess.run(
        [sys.executable, "-m", "fitq", "calib-build", "--model", str(mdir), "--out", str(out_dir), "--stage0-only"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"
    assert (out_dir / "calib_contract.json").is_file()
