# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Post-distillation evaluation, paired comparison, and Promote-vs-Hold gating for ``fitq distill``."""
from __future__ import annotations

import json
import math
import shlex
from pathlib import Path
from typing import Any

from fitq.eval_compare import EvalCompareError, compare_eval_reports, compare_flip_dumps, format_compare_report


def _is_finite_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def load_baseline_eval_json(path: str | Path) -> dict[str, Any]:
    """Load and validate an existing ``fitq eval`` JSON report for paired promotion gating."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Baseline eval report not found: {p}")
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse baseline eval JSON ({p}): {exc}") from None
    if not isinstance(obj, dict) or not isinstance(obj.get("per_row"), list) or len(obj["per_row"]) == 0:
        raise ValueError(f"Baseline eval JSON ({p}) is missing a non-empty 'per_row' list")
    return obj


def parse_distill_eval_options(
    *,
    orig_model: str | Path,
    quant_model: str | Path,
    default_device: str,
    eval_preset: str | None = None,
    eval_text: list[str] | None = None,
    eval_gpus: str | None = None,
    eval_args: str | None = None,
) -> tuple[Any, list[str]]:
    """Parse combined ``fitq distill`` post-eval options via ``fitq.eval.build_parser()``."""
    from fitq import eval as fq_eval
    from fitq.text.ingest import default_eval_source

    argv: list[str] = ["--orig", str(orig_model), "--quant", str(quant_model)]
    extra = shlex.split(eval_args) if eval_args else []
    has_dev_flag = any(tok == "--device" or tok.startswith("--device=") for tok in extra)
    has_gpus_flag = any(tok == "--gpus" or tok.startswith("--gpus=") for tok in extra)
    if eval_gpus:
        argv.extend(["--gpus", str(eval_gpus)])
    elif not has_dev_flag and not has_gpus_flag:
        argv.extend(["--device", str(default_device)])
    if eval_preset:
        argv.extend(["--preset", str(eval_preset)])
    if eval_text:
        for spec in eval_text:
            argv.extend(["--text", str(spec)])
    argv.extend(extra)

    parsed = fq_eval.build_parser().parse_args(argv)
    text_specs = parsed.text
    if not text_specs:
        def_ev = default_eval_source()
        text_specs = [def_ev] if def_ev is not None else []
    return parsed, text_specs


def run_eval_for_promotion(
    *,
    orig_model: str | Path,
    quant_model: str | Path,
    default_device: str,
    eval_preset: str | None = None,
    eval_text: list[str] | None = None,
    eval_gpus: str | None = None,
    eval_args: str | None = None,
    out_json: Path | None = None,
    dump_flips: Path | None = None,
) -> dict[str, Any]:
    """Run ``fitq.eval.evaluate_checkpoint`` with the configured post-eval flags and save outputs."""
    from fitq import eval as fq_eval

    a, text_specs = parse_distill_eval_options(
        orig_model=orig_model,
        quant_model=quant_model,
        default_device=default_device,
        eval_preset=eval_preset,
        eval_text=eval_text,
        eval_gpus=eval_gpus,
        eval_args=eval_args,
    )
    eff_dump = Path(a.dump_flips) if a.dump_flips else dump_flips
    report = fq_eval.evaluate_checkpoint(
        a.orig,
        a.quant,
        text_specs,
        rows=a.rows,
        preset=a.preset,
        seq_len=a.seq_len,
        no_long=bool(a.no_long),
        batch_size=a.batch_size,
        logit_chunk=a.logit_chunk,
        domain_weights=a.domain_weights,
        score_tokens=a.score_tokens,
        kl_mask=a.kl_mask,
        activation=a.activation,
        sim_tp=int(a.sim_tp),
        device=a.device,
        gpus=a.gpus,
        dtype=a.dtype,
        model_settings=a.model_settings,
        trust_remote_code=a.trust_remote_code,
        teacher_noise=not bool(a.no_teacher_noise),
        teacher_noise_rows=a.teacher_noise_rows,
        quiet=bool(a.json),
        shard_tmp_dir=(out_json.parent if out_json is not None else None),
        dump_flips=eff_dump,
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def evaluate_promotion_gate(
    *,
    verify_receipt: dict[str, Any],
    compare_report: dict[str, Any],
    baseline_eval: dict[str, Any] | None = None,
    candidate_eval: dict[str, Any] | None = None,
    max_rev_kl_regress_pct: float = 0.5,
    require_flip_nonregress: bool = True,
    max_flip_delta: int = 0,
    require_pooled_kl_improve: bool = True,
    max_kl_p99_regress_pct: float | None = None,
    flip_lifecycle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate strict Promote vs. Hold criteria on verified checkpoint + paired eval comparison."""
    checks: list[dict[str, Any]] = []

    # 1. Mandatory fitq verify PASS
    v_ok = bool(isinstance(verify_receipt, dict) and verify_receipt.get("ok") is True)
    checks.append({
        "name": "verify_pass",
        "passed": v_ok,
        "value": v_ok,
        "detail": "fitq verify --check-payloads PASSED" if v_ok else "fitq verify FAILED or missing",
    })

    # 2. Pooled forward KL strictly improved (< 0%)
    pooled = compare_report.get("pooled") if isinstance(compare_report.get("pooled"), dict) else {}
    p_dpct = pooled.get("delta_pct")
    if require_pooled_kl_improve:
        kl_ok = _is_finite_num(p_dpct) and float(p_dpct) < 0.0
        checks.append({
            "name": "pooled_kl_improved",
            "passed": kl_ok,
            "value": float(p_dpct) if _is_finite_num(p_dpct) else None,
            "detail": (
                f"pooled KL delta={float(p_dpct):+.2f}% (< 0%)"
                if _is_finite_num(p_dpct)
                else "pooled KL delta_pct unavailable"
            ),
        })

    # 3. Reverse KL non-regressed within tolerance
    rkl_block = compare_report.get("rev_kl") if isinstance(compare_report.get("rev_kl"), dict) else None
    rkl_pooled = rkl_block.get("pooled") if isinstance(rkl_block, dict) and isinstance(rkl_block.get("pooled"), dict) else None
    r_dpct = rkl_pooled.get("delta_pct") if isinstance(rkl_pooled, dict) else None
    if _is_finite_num(r_dpct):
        r_ok = float(r_dpct) <= float(max_rev_kl_regress_pct) + 1e-12
        checks.append({
            "name": "rev_kl_nonregressed",
            "passed": r_ok,
            "value": float(r_dpct),
            "threshold": float(max_rev_kl_regress_pct),
            "detail": f"reverse KL delta={float(r_dpct):+.2f}% (limit <= +{float(max_rev_kl_regress_pct):.2f}%)",
        })

    # 4. High-confidence flips reduced or non-regressed
    hcf = compare_report.get("hc_flips") if isinstance(compare_report.get("hc_flips"), dict) else None
    if hcf is None and isinstance(baseline_eval, dict) and isinstance(candidate_eval, dict):
        bm = baseline_eval.get("metrics") if isinstance(baseline_eval.get("metrics"), dict) else {}
        cm = candidate_eval.get("metrics") if isinstance(candidate_eval.get("metrics"), dict) else {}
        if _is_finite_num(bm.get("hc_flips")) and _is_finite_num(cm.get("hc_flips")):
            hcf = {
                "base_flips": int(bm["hc_flips"]),
                "cand_flips": int(cm["hc_flips"]),
                "delta_flips": int(cm["hc_flips"]) - int(bm["hc_flips"]),
                "base_rate": float(bm.get("hc_flip_rate", 0.0)),
                "cand_rate": float(cm.get("hc_flip_rate", 0.0)),
            }
    if require_flip_nonregress:
        if isinstance(hcf, dict) and _is_finite_num(hcf.get("delta_flips")):
            d_fl = int(hcf["delta_flips"])
            fl_ok = d_fl <= int(max_flip_delta)
            checks.append({
                "name": "hc_flips_nonregressed",
                "passed": fl_ok,
                "value": d_fl,
                "threshold": int(max_flip_delta),
                "detail": (
                    f"hc_flips {int(hcf['base_flips'])} -> {int(hcf['cand_flips'])} "
                    f"(delta={d_fl:+d}, limit <= {int(max_flip_delta):+d})"
                ),
            })
        else:
            checks.append({
                "name": "hc_flips_nonregressed",
                "passed": False,
                "value": None,
                "threshold": int(max_flip_delta),
                "detail": "hc_flips metrics missing from paired eval reports",
            })

    # 5. Optional tail KL p99 cap
    tail = compare_report.get("tail_kl") if isinstance(compare_report.get("tail_kl"), dict) else None
    p99_dpct = tail["kl_p99"]["delta_pct"] if (isinstance(tail, dict) and isinstance(tail.get("kl_p99"), dict)) else None
    max_dpct = tail["kl_max"]["delta_pct"] if (isinstance(tail, dict) and isinstance(tail.get("kl_max"), dict)) else None
    if max_kl_p99_regress_pct is not None and _is_finite_num(p99_dpct):
        p99_ok = float(p99_dpct) <= float(max_kl_p99_regress_pct) + 1e-12
        checks.append({
            "name": "kl_p99_nonregressed",
            "passed": p99_ok,
            "value": float(p99_dpct),
            "threshold": float(max_kl_p99_regress_pct),
            "detail": f"kl_p99 delta={float(p99_dpct):+.2f}% (limit <= +{float(max_kl_p99_regress_pct):.2f}%)",
        })

    failed = [c["name"] for c in checks if not c["passed"]]
    promote = len(failed) == 0
    decision = "PROMOTE" if promote else "HOLD"

    summary: dict[str, Any] = {
        "pooled_kl_base": pooled.get("base_mean"),
        "pooled_kl_cand": pooled.get("cand_mean"),
        "pooled_kl_delta_pct": p_dpct,
        "rev_kl_delta_pct": r_dpct,
        "hc_flips_base": hcf.get("base_flips") if isinstance(hcf, dict) else None,
        "hc_flips_cand": hcf.get("cand_flips") if isinstance(hcf, dict) else None,
        "hc_flips_delta": hcf.get("delta_flips") if isinstance(hcf, dict) else None,
        "kl_p99_delta_pct": p99_dpct,
        "kl_max_delta_pct": max_dpct,
    }
    out_report: dict[str, Any] = {
        "format": "fitq-distill-promotion/1",
        "decision": decision,
        "promote": promote,
        "failed_checks": failed,
        "checks": checks,
        "summary": summary,
        "weights_sha256": verify_receipt.get("weights_sha256") if isinstance(verify_receipt, dict) else None,
        "compare": compare_report,
    }
    if flip_lifecycle is not None:
        out_report["flip_lifecycle"] = flip_lifecycle
    return out_report


def format_promotion_report(report: dict[str, Any]) -> str:
    """Render a crisp terminal summary for a Promote vs. Hold decision."""
    dec = str(report.get("decision", "HOLD"))
    s = report.get("summary") or {}
    lines = [
        "=" * 78,
        f"FITQ Post-Conversion Promotion Decision:  {dec}",
        "=" * 78,
    ]
    if _is_finite_num(s.get("pooled_kl_base")) and _is_finite_num(s.get("pooled_kl_cand")):
        dp = f"{float(s['pooled_kl_delta_pct']):+.2f}%" if _is_finite_num(s.get("pooled_kl_delta_pct")) else "n/a"
        lines.append(f"  Pooled KL:    {float(s['pooled_kl_base']):.6f} -> {float(s['pooled_kl_cand']):.6f}  ({dp})")
    if _is_finite_num(s.get("rev_kl_delta_pct")):
        lines.append(f"  Reverse KL:   delta={float(s['rev_kl_delta_pct']):+.2f}%")
    if s.get("hc_flips_base") is not None and s.get("hc_flips_cand") is not None:
        lines.append(
            f"  HC Flips:     {int(s['hc_flips_base'])} -> {int(s['hc_flips_cand'])} "
            f"({int(s['hc_flips_delta']):+d})"
        )
    if _is_finite_num(s.get("kl_p99_delta_pct")):
        lines.append(f"  Tail KL p99:  delta={float(s['kl_p99_delta_pct']):+.2f}%")
    if _is_finite_num(s.get("kl_max_delta_pct")):
        lines.append(f"  Tail KL max:  delta={float(s['kl_max_delta_pct']):+.2f}%")
    lines.append("-" * 78)
    lines.append("  Gate Checks:")
    for chk in report.get("checks") or ():
        tag = "PASS" if chk.get("passed") else "FAIL"
        lines.append(f"    [{tag}] {chk['name']}: {chk['detail']}")
    flc = report.get("flip_lifecycle")
    if isinstance(flc, dict):
        lines.append("-" * 78)
        m_del = flc.get("persisted_mean_margin_delta")
        m_s = f"  persisted_dMargin={float(m_del):+.4f}" if _is_finite_num(m_del) else ""
        lines.append(
            f"  Flip Lifecycle:  resolved={int(flc['resolved_flips'])}  "
            f"persisted={int(flc['persisted_flips'])}  "
            f"introduced={int(flc['introduced_flips'])}  "
            f"(net={int(flc['net_delta']):+d}){m_s}"
        )
        fl_dom = flc.get("by_domain")
        if isinstance(fl_dom, dict) and fl_dom:
            dom_parts = [
                f"{dk}:{dv['base']}->{dv['cand']} (res={dv['resolved']},intro={dv['introduced']})"
                for dk, dv in fl_dom.items()
            ]
            lines.append("    Domains: " + " | ".join(dom_parts))
    lines.append("=" * 78)
    return "\n".join(lines)


def run_post_distill_promotion(
    *,
    orig_model: str | Path,
    quant_in: str | Path,
    quant_out: Path,
    verify_receipt: dict[str, Any],
    default_device: str,
    baseline_eval_path: str | Path | None = None,
    baseline_flips_path: str | Path | None = None,
    eval_preset: str | None = None,
    eval_text: list[str] | None = None,
    eval_gpus: str | None = None,
    eval_args: str | None = None,
    promote_out: str | Path | None = None,
    max_rev_kl_regress_pct: float = 0.5,
    require_flip_nonregress: bool = True,
) -> dict[str, Any]:
    """Run paired baseline/candidate ``fitq eval`` + ``fitq eval-compare`` and write ``promotion_report.json``."""
    base_flips_resolved: Path | None = Path(baseline_flips_path) if baseline_flips_path is not None else None
    if baseline_eval_path is not None:
        base_eval = load_baseline_eval_json(baseline_eval_path)
        base_label = str(baseline_eval_path)
    else:
        base_json_path = quant_out / "eval_baseline.json"
        base_flips_resolved = quant_out / "flips_baseline.jsonl"
        print(f"[fitq distill] Evaluating baseline checkpoint {quant_in}...", flush=True)
        base_eval = run_eval_for_promotion(
            orig_model=orig_model,
            quant_model=quant_in,
            default_device=default_device,
            eval_preset=eval_preset,
            eval_text=eval_text,
            eval_gpus=eval_gpus,
            eval_args=eval_args,
            out_json=base_json_path,
            dump_flips=base_flips_resolved,
        )
        base_label = str(base_json_path)

    cand_json_path = quant_out / "eval_candidate.json"
    cand_flips_path = quant_out / "flips_candidate.jsonl"
    print(f"[fitq distill] Evaluating refined checkpoint {quant_out}...", flush=True)
    cand_eval = run_eval_for_promotion(
        orig_model=orig_model,
        quant_model=quant_out,
        default_device=default_device,
        eval_preset=eval_preset,
        eval_text=eval_text,
        eval_gpus=eval_gpus,
        eval_args=eval_args,
        out_json=cand_json_path,
        dump_flips=cand_flips_path,
    )

    cmp_report = compare_eval_reports(
        base_eval,
        cand_eval,
        base_label=base_label,
        cand_label=str(cand_json_path),
    )
    flip_lifecycle: dict[str, Any] | None = None
    if base_flips_resolved is not None and base_flips_resolved.is_file() and cand_flips_path.is_file():
        flip_lifecycle = compare_flip_dumps(base_flips_resolved, cand_flips_path)
        cmp_report["flip_lifecycle"] = flip_lifecycle

    cmp_path = quant_out / "eval_compare.json"
    cmp_path.write_text(json.dumps(cmp_report, indent=2) + "\n", encoding="utf-8")
    print(format_compare_report(cmp_report), flush=True)

    promo = evaluate_promotion_gate(
        verify_receipt=verify_receipt,
        compare_report=cmp_report,
        baseline_eval=base_eval,
        candidate_eval=cand_eval,
        max_rev_kl_regress_pct=max_rev_kl_regress_pct,
        require_flip_nonregress=require_flip_nonregress,
        flip_lifecycle=flip_lifecycle,
    )
    promo_path = Path(promote_out) if promote_out else (quant_out / "promotion_report.json")
    promo_path.parent.mkdir(parents=True, exist_ok=True)
    promo_path.write_text(json.dumps(promo, indent=2) + "\n", encoding="utf-8")
    print(format_promotion_report(promo), flush=True)
    return promo
