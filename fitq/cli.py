# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unified ``fitq`` command-line interface.

Usage:
    fitq plan [args...]             Preview size, VRAM, KV cache, and bit breakdown (no GPU)
    fitq self-calib [args...]       Generate on-policy calibration text via an OpenAI-compatible API
    fitq calib-build [args...]      Build model-adaptive calibration contracts & gated corpora
    fitq quantize [args...]         End-to-end FITQ quantization (single or multi-GPU)
    fitq distill [args...]          Post-quant Walsh-Hadamard s_row + exact KL micro-distillation
    fitq eval [args...]             Measure KL divergence, top-1 match, and perplexity vs. original
    fitq eval-compare A B [args...] Paired statistical comparison of two fitq eval JSON reports
    fitq drafter [args...]          Convert a speculative drafter to FITQ
    fitq verify DIR [args...]       Verify integrity, SHA-256, format compliance, and TP safety
"""
from __future__ import annotations

import runpy
import sys


def _dispatch_module(modname: str, argv: list[str]) -> int:
    old = sys.argv
    sys.argv = [modname, *argv]
    try:
        try:
            runpy.run_module(modname, run_name="__main__", alter_sys=True)
        except SystemExit as exc:
            code = exc.code
            if code is None:
                return 0
            if isinstance(code, int) and not isinstance(code, bool):
                return int(code)
            msg = str(code).strip()
            if msg:
                print(msg, file=sys.stderr)
            return 1
        return 0
    finally:
        sys.argv = old


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if args[0] in ("-V", "--version"):
        from fitq import __version__
        print(f"fitq {__version__}")
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "plan":
        return _dispatch_module("fitq.plan", rest)
    if cmd == "self-calib":
        return _dispatch_module("fitq.text.self_calib", rest)
    if cmd == "calib-build":
        return _dispatch_module("fitq.text.calib_build", rest)
    if cmd == "quantize":
        return _dispatch_module("fitq.quantize", rest)
    if cmd == "distill":
        return _dispatch_module("fitq.distill", rest)
    if cmd == "eval":
        return _dispatch_module("fitq.eval", rest)
    if cmd == "eval-compare":
        return _dispatch_module("fitq.eval_compare", rest)
    if cmd == "drafter":
        return _dispatch_module("fitq.convert.drafter", rest)
    if cmd == "verify":
        return _dispatch_module("fitq.verify", rest)
    if cmd == "patch-header":
        return _dispatch_module("fitq.format.patch_header", rest)
    # Internal / advanced module dispatch aliases (intentionally omitted from top-level --help)
    if cmd == "convert":
        return _dispatch_module("fitq.convert.driver", rest)
    if cmd == "hout":
        return _dispatch_module("fitq.convert.hout", rest)
    print(f"fitq: unknown subcommand {cmd!r}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
