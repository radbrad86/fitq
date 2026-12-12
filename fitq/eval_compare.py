# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Paired statistical comparison of two ``fitq eval`` JSON reports (``fitq eval-compare``).

Compares a candidate FITQ evaluation report against a baseline report evaluated on the
exact same document set, refusing loudly on any missing ``per_row`` records, document-count
mismatch, row/domain/token mismatch, or ``trimmed_ids_sha256`` mismatch.

Reported statistics:
  - Pooled (token-weighted) and equal-row macro forward KL delta (%) and ratio (cand / base)
  - Deterministic paired 95% row-bootstrap confidence intervals on pooled and macro delta KL
  - Exact paired two-sided Wilcoxon signed-rank p-value (pure numpy/stdlib)
  - Document win/loss/tie counts, paired median ratio, and worst-3 regressed documents
  - Reverse KL delta (%) when present in both reports
  - Per-domain breakdown of pooled/macro delta KL and win/loss counts
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from fitq.text.schema import canonical_compare_domain

DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 0
EXACT_WILCOXON_MAX_N = 50


class EvalCompareError(ValueError):
    """Raised when eval-compare inputs are malformed or do not share an exact paired doc set."""


def _safe_delta_pct(base_val: float, cand_val: float) -> float | None:
    if not (math.isfinite(base_val) and math.isfinite(cand_val)):
        return None
    if base_val > 0.0:
        return 100.0 * (cand_val - base_val) / base_val
    if base_val == 0.0 and cand_val == 0.0:
        return 0.0
    return None


def _safe_ratio(base_val: float, cand_val: float) -> float | None:
    if not (math.isfinite(base_val) and math.isfinite(cand_val)):
        return None
    if base_val > 0.0:
        return cand_val / base_val
    if base_val == 0.0 and cand_val == 0.0:
        return 1.0
    return None


def _is_finite_nonneg(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    fv = float(v)
    return math.isfinite(fv) and fv >= 0.0


def _row_id(entry: dict[str, Any], label: str, idx: int) -> int | str:
    for key in ("doc_id", "id", "row"):
        if key in entry and entry[key] is not None:
            val = entry[key]
            if isinstance(val, bool) or not isinstance(val, (int, str)):
                raise EvalCompareError(f"{label} per_row[{idx}][{key!r}] has invalid ID type: {type(val).__name__}")
            return val
    raise EvalCompareError(f"{label} per_row[{idx}] is missing a row/document ID ('row', 'doc_id', or 'id')")


def _extract_sha(report: dict[str, Any]) -> str | None:
    txt = report.get("text")
    if isinstance(txt, dict):
        sha = txt.get("trimmed_ids_sha256")
        if isinstance(sha, str) and sha.strip():
            return sha.strip()
    return None


def _extract_score_mode(report: dict[str, Any]) -> str | None:
    m = report.get("score_tokens_mode")
    if isinstance(m, str) and m.strip():
        return m.strip().lower()
    txt = report.get("text")
    if isinstance(txt, dict):
        tm = txt.get("score_tokens_mode")
        if isinstance(tm, str) and tm.strip():
            return tm.strip().lower()
    return None


def _extract_kl_mask_mode(report: dict[str, Any]) -> str | None:
    km = report.get("kl_mask_mode")
    if isinstance(km, str) and km.strip():
        return km.strip().lower()
    txt = report.get("text")
    if isinstance(txt, dict):
        tkm = txt.get("kl_mask_mode")
        if isinstance(tkm, str) and tkm.strip():
            return tkm.strip().lower()
    sm = _extract_score_mode(report)
    if sm == "all":
        return "off"
    if sm in ("auto", "assistant"):
        return "auto"
    return None


def _validate_and_align(
    base: dict[str, Any],
    cand: dict[str, Any],
) -> tuple[
    list[int | str],
    list[str | None],
    list[str | None],
    bool,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Validate paired reports strictly (no silent fallbacks) and return aligned arrays."""
    if not isinstance(base, dict) or not isinstance(cand, dict):
        raise EvalCompareError("Both base and candidate inputs must be JSON objects")

    b_rows = base.get("per_row")
    c_rows = cand.get("per_row")
    if not isinstance(b_rows, list) or len(b_rows) == 0:
        raise EvalCompareError("Baseline report is missing a non-empty 'per_row' list")
    if not isinstance(c_rows, list) or len(c_rows) == 0:
        raise EvalCompareError("Candidate report is missing a non-empty 'per_row' list")

    b_sha = _extract_sha(base)
    c_sha = _extract_sha(cand)
    if (b_sha is None) != (c_sha is None):
        raise EvalCompareError(
            f"trimmed_ids_sha256 mismatch: base={b_sha!r} vs cand={c_sha!r} "
            "(one report lacks trimmed_ids_sha256)"
        )
    if b_sha is not None and c_sha is not None and b_sha != c_sha:
        raise EvalCompareError(
            f"trimmed_ids_sha256 mismatch: base={b_sha[:16]}... != cand={c_sha[:16]}... "
            "(reports were evaluated on different token sets)"
        )

    b_mode = _extract_score_mode(base)
    c_mode = _extract_score_mode(cand)
    if b_mode is not None and c_mode is not None and b_mode != c_mode:
        raise EvalCompareError(
            f"score_tokens_mode mismatch: base={b_mode!r} != cand={c_mode!r}"
        )
    b_km = _extract_kl_mask_mode(base)
    c_km = _extract_kl_mask_mode(cand)
    if b_km is not None and c_km is not None and b_km != c_km:
        raise EvalCompareError(
            f"kl_mask_mode mismatch: base={b_km!r} != cand={c_km!r}"
        )

    if len(b_rows) != len(c_rows):
        raise EvalCompareError(
            f"Document count mismatch in per_row: base has {len(b_rows)} rows, cand has {len(c_rows)} rows"
        )

    b_map: dict[int | str, dict[str, Any]] = {}
    b_order: list[int | str] = []
    for i, entry in enumerate(b_rows):
        if not isinstance(entry, dict):
            raise EvalCompareError(f"base per_row[{i}] is not a JSON object")
        rid = _row_id(entry, "base", i)
        if rid in b_map:
            raise EvalCompareError(f"Duplicate document ID {rid!r} in base per_row")
        b_map[rid] = entry
        b_order.append(rid)

    c_map: dict[int | str, dict[str, Any]] = {}
    for i, entry in enumerate(c_rows):
        if not isinstance(entry, dict):
            raise EvalCompareError(f"cand per_row[{i}] is not a JSON object")
        rid = _row_id(entry, "cand", i)
        if rid in c_map:
            raise EvalCompareError(f"Duplicate document ID {rid!r} in cand per_row")
        c_map[rid] = entry

    if set(b_map.keys()) != set(c_map.keys()):
        only_b = sorted(set(b_map.keys()) - set(c_map.keys()), key=str)[:5]
        only_c = sorted(set(c_map.keys()) - set(b_map.keys()), key=str)[:5]
        raise EvalCompareError(
            f"Document ID set mismatch between base and cand (only_in_base={only_b}, only_in_cand={only_c})"
        )

    row_ids: list[int | str] = []
    domains: list[str | None] = []
    sub_domains: list[str | None] = []
    domain_alias_mapped = False
    tokens_l: list[int] = []
    base_kl_l: list[float] = []
    cand_kl_l: list[float] = []
    b_rev_present = 0
    c_rev_present = 0
    base_rkl_l: list[float] = []
    cand_rkl_l: list[float] = []

    for rid in b_order:
        br = b_map[rid]
        cr = c_map[rid]

        bt = br.get("tokens")
        ct = cr.get("tokens")
        if isinstance(bt, bool) or not isinstance(bt, int) or bt <= 0:
            raise EvalCompareError(f"base per_row[{rid!r}] has invalid 'tokens': {bt!r}")
        if isinstance(ct, bool) or not isinstance(ct, int) or ct <= 0:
            raise EvalCompareError(f"cand per_row[{rid!r}] has invalid 'tokens': {ct!r}")
        if bt != ct:
            raise EvalCompareError(
                f"Token count mismatch on document {rid!r}: base={bt} != cand={ct}"
            )

        b_dom = br.get("domain")
        c_dom = cr.get("domain")
        if b_dom is not None and not isinstance(b_dom, str):
            raise EvalCompareError(f"Invalid non-string domain on document {rid!r}: {b_dom!r}")
        if c_dom is not None and not isinstance(c_dom, str):
            raise EvalCompareError(f"Invalid non-string domain on document {rid!r}: {c_dom!r}")
        if b_dom == c_dom:
            eff_dom = b_dom
        else:
            b_can = canonical_compare_domain(b_dom)
            c_can = canonical_compare_domain(c_dom)
            if b_can is not None and b_can == c_can:
                eff_dom = b_can
                domain_alias_mapped = True
            else:
                raise EvalCompareError(
                    f"Domain mismatch on document {rid!r}: base={b_dom!r} != cand={c_dom!r}"
                )

        b_sd = br.get("sub_domain")
        c_sd = cr.get("sub_domain")
        if b_sd is not None and not isinstance(b_sd, str):
            raise EvalCompareError(f"Invalid non-string sub_domain on document {rid!r}: {b_sd!r}")
        if c_sd is not None and not isinstance(c_sd, str):
            raise EvalCompareError(f"Invalid non-string sub_domain on document {rid!r}: {c_sd!r}")
        if b_sd is not None and c_sd is not None and b_sd != c_sd:
            raise EvalCompareError(
                f"Sub-domain mismatch on document {rid!r}: base={b_sd!r} != cand={c_sd!r}"
            )
        eff_sd = b_sd if b_sd is not None else c_sd

        b_kl = br.get("kl_mean")
        c_kl = cr.get("kl_mean")
        if not _is_finite_nonneg(b_kl):
            raise EvalCompareError(f"base per_row[{rid!r}] has invalid 'kl_mean': {b_kl!r}")
        if not _is_finite_nonneg(c_kl):
            raise EvalCompareError(f"cand per_row[{rid!r}] has invalid 'kl_mean': {c_kl!r}")

        row_ids.append(rid)
        domains.append(eff_dom)
        sub_domains.append(eff_sd)
        tokens_l.append(bt)
        base_kl_l.append(float(b_kl))
        cand_kl_l.append(float(c_kl))

        if "rev_kl" in br and br["rev_kl"] is not None:
            if not _is_finite_nonneg(br["rev_kl"]):
                raise EvalCompareError(f"base per_row[{rid!r}] has invalid 'rev_kl': {br['rev_kl']!r}")
            b_rev_present += 1
            base_rkl_l.append(float(br["rev_kl"]))
        if "rev_kl" in cr and cr["rev_kl"] is not None:
            if not _is_finite_nonneg(cr["rev_kl"]):
                raise EvalCompareError(f"cand per_row[{rid!r}] has invalid 'rev_kl': {cr['rev_kl']!r}")
            c_rev_present += 1
            cand_rkl_l.append(float(cr["rev_kl"]))

    if domain_alias_mapped:
        domains = [canonical_compare_domain(d) for d in domains]

    n = len(row_ids)
    if 0 < b_rev_present < n:
        raise EvalCompareError(f"base per_row has partial 'rev_kl' ({b_rev_present}/{n} rows)")
    if 0 < c_rev_present < n:
        raise EvalCompareError(f"cand per_row has partial 'rev_kl' ({c_rev_present}/{n} rows)")

    has_both_rev = b_rev_present == n and c_rev_present == n
    return (
        row_ids,
        domains,
        sub_domains,
        domain_alias_mapped,
        np.asarray(tokens_l, dtype=np.float64),
        np.asarray(base_kl_l, dtype=np.float64),
        np.asarray(cand_kl_l, dtype=np.float64),
        np.asarray(base_rkl_l, dtype=np.float64) if has_both_rev else None,
        np.asarray(cand_rkl_l, dtype=np.float64) if has_both_rev else None,
    )


def wilcoxon_signed_rank(diffs: np.ndarray) -> dict[str, Any]:
    """Exact paired two-sided Wilcoxon signed-rank test (pure numpy + stdlib).

    Drops exact zero differences (standard Wilcoxon zero-method). Uses exact subset-sum DP
    over doubled average ranks for ``n_nonzero <= 50`` (exact even in the presence of ties),
    and tie-corrected normal approximation with continuity correction for ``n_nonzero > 50``.
    """
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    nz = d[d != 0.0]
    n = int(nz.size)
    if n == 0:
        return {
            "statistic": 0.0,
            "w_pos": 0.0,
            "w_neg": 0.0,
            "p_value": 1.0,
            "n_nonzero": 0,
            "method": "exact",
        }

    abs_d = np.abs(nz)
    order = np.argsort(abs_d, kind="mergesort")
    sorted_abs = abs_d[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    tie_sizes: list[int] = []

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted

    w_pos = float(ranks[nz > 0.0].sum())
    w_neg = float(ranks[nz < 0.0].sum())
    w_min = min(w_pos, w_neg)

    if n <= EXACT_WILCOXON_MAX_N:
        # Exact conditional sign-permutation distribution over doubled integer ranks (2 * r_i).
        r2 = [int(round(2.0 * float(r))) for r in ranks_sorted]
        w_min_2 = int(round(2.0 * w_min))
        dp = [0] * (w_min_2 + 1)
        dp[0] = 1
        cur_max = 0
        for rk in r2:
            hi = min(w_min_2, cur_max + rk)
            for s in range(hi, rk - 1, -1):
                dp[s] += dp[s - rk]
            cur_max = min(w_min_2, cur_max + rk)
        tail_count = sum(dp[: w_min_2 + 1])
        p_val = min(1.0, 2.0 * float(tail_count) / float(1 << n))
        method = "exact"
    else:
        mu = n * (n + 1) / 4.0
        tie_corr = sum(t * t * t - t for t in tie_sizes) / 48.0
        var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr
        if var <= 0.0:
            p_val = 1.0
        else:
            sd = math.sqrt(var)
            z = max(0.0, abs(w_min - mu) - 0.5) / sd
            p_val = min(1.0, math.erfc(z / math.sqrt(2.0)))
        method = "normal_approx"

    return {
        "statistic": w_min,
        "w_pos": w_pos,
        "w_neg": w_neg,
        "p_value": float(p_val),
        "n_nonzero": n,
        "method": method,
    }


def _paired_bootstrap_ci(
    base: np.ndarray,
    cand: np.ndarray,
    tokens: np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, list[float] | None]:
    """Deterministic paired row-bootstrap 95% CIs for pooled and equal-row macro delta KL."""
    n = int(base.size)
    if n < 1 or n_boot < 1:
        return {
            "pooled_delta_ci95": None,
            "pooled_delta_pct_ci95": None,
            "macro_delta_ci95": None,
            "macro_delta_pct_ci95": None,
        }

    rng = np.random.default_rng(int(seed))
    b_wt = base * tokens
    c_wt = cand * tokens

    p_delta = np.empty(n_boot, dtype=np.float64)
    p_pct = np.empty(n_boot, dtype=np.float64)
    m_delta = np.empty(n_boot, dtype=np.float64)
    m_pct = np.empty(n_boot, dtype=np.float64)
    p_pct_ok = True
    m_pct_ok = True

    chunk = min(n_boot, max(1, 2_000_000 // max(1, n)))
    for s0 in range(0, n_boot, chunk):
        s1 = min(n_boot, s0 + chunk)
        k = s1 - s0
        idx = rng.integers(0, n, size=(k, n))

        t_sum = tokens[idx].sum(axis=1)
        bp = b_wt[idx].sum(axis=1) / t_sum
        cp = c_wt[idx].sum(axis=1) / t_sum
        pd = cp - bp
        p_delta[s0:s1] = pd
        if np.any((bp == 0.0) & (cp != 0.0)):
            p_pct_ok = False
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                p_pct[s0:s1] = np.where(bp > 0.0, 100.0 * pd / bp, 0.0)

        bm = base[idx].mean(axis=1)
        cm = cand[idx].mean(axis=1)
        md = cm - bm
        m_delta[s0:s1] = md
        if np.any((bm == 0.0) & (cm != 0.0)):
            m_pct_ok = False
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                m_pct[s0:s1] = np.where(bm > 0.0, 100.0 * md / bm, 0.0)

    def _ci(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {
        "pooled_delta_ci95": _ci(p_delta),
        "pooled_delta_pct_ci95": _ci(p_pct) if p_pct_ok else None,
        "macro_delta_ci95": _ci(m_delta),
        "macro_delta_pct_ci95": _ci(m_pct) if m_pct_ok else None,
    }


def _paired_median_ratio(base: np.ndarray, cand: np.ndarray) -> float | None:
    ratios = np.empty(base.size, dtype=np.float64)
    for i in range(base.size):
        b = float(base[i])
        c = float(cand[i])
        if b > 0.0:
            ratios[i] = c / b
        elif c == 0.0:
            ratios[i] = 1.0
        else:
            ratios[i] = float("inf")
    med = float(np.median(ratios))
    return med if math.isfinite(med) else None


def _summarize_metric_pair(
    base: np.ndarray,
    cand: np.ndarray,
    tokens: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    include_ci: bool = True,
) -> dict[str, Any]:
    t_sum = float(tokens.sum())
    b_pool = float(np.dot(base, tokens) / t_sum)
    c_pool = float(np.dot(cand, tokens) / t_sum)
    b_mac = float(base.mean())
    c_mac = float(cand.mean())

    pooled: dict[str, Any] = {
        "base_mean": b_pool,
        "cand_mean": c_pool,
        "delta": c_pool - b_pool,
        "delta_pct": _safe_delta_pct(b_pool, c_pool),
        "ratio": _safe_ratio(b_pool, c_pool),
    }
    macro: dict[str, Any] = {
        "base_mean": b_mac,
        "cand_mean": c_mac,
        "delta": c_mac - b_mac,
        "delta_pct": _safe_delta_pct(b_mac, c_mac),
        "ratio": _safe_ratio(b_mac, c_mac),
    }
    if include_ci:
        ci = _paired_bootstrap_ci(base, cand, tokens, n_boot=n_boot, seed=seed)
        pooled["delta_ci95"] = ci["pooled_delta_ci95"]
        pooled["delta_pct_ci95"] = ci["pooled_delta_pct_ci95"]
        macro["delta_ci95"] = ci["macro_delta_ci95"]
        macro["delta_pct_ci95"] = ci["macro_delta_pct_ci95"]

    return {"pooled": pooled, "macro": macro}


def _compare_hc_flips_pair(b_obj: Any, c_obj: Any) -> dict[str, Any] | None:
    if not isinstance(b_obj, dict) or not isinstance(c_obj, dict):
        return None
    bf, cf = b_obj.get("hc_flips"), c_obj.get("hc_flips")
    bt, ct = b_obj.get("hc_total"), c_obj.get("hc_total")
    if not (_is_finite_nonneg(bf) and _is_finite_nonneg(cf) and _is_finite_nonneg(bt) and _is_finite_nonneg(ct)):
        return None
    bf_i, cf_i, bt_i, ct_i = int(bf), int(cf), int(bt), int(ct)
    br = float(b_obj["hc_flip_rate"]) if _is_finite_nonneg(b_obj.get("hc_flip_rate")) else (bf_i / bt_i if bt_i > 0 else 0.0)
    cr = float(c_obj["hc_flip_rate"]) if _is_finite_nonneg(c_obj.get("hc_flip_rate")) else (cf_i / ct_i if ct_i > 0 else 0.0)
    out: dict[str, Any] = {
        "base_flips": bf_i,
        "cand_flips": cf_i,
        "delta_flips": cf_i - bf_i,
        "delta_flips_pct": _safe_delta_pct(float(bf_i), float(cf_i)),
        "base_total": bt_i,
        "cand_total": ct_i,
        "base_rate": br,
        "cand_rate": cr,
        "delta_rate": cr - br,
        "delta_rate_pct": _safe_delta_pct(br, cr),
    }
    b_thr = b_obj.get("hc_threshold")
    if _is_finite_nonneg(b_thr):
        out["hc_threshold"] = float(b_thr)
    return out


def _compare_tail_kl_pair(b_obj: Any, c_obj: Any) -> dict[str, Any] | None:
    if not isinstance(b_obj, dict) or not isinstance(c_obj, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("kl_p99", "kl_max", "rev_kl_p99", "rev_kl_max"):
        bv, cv = b_obj.get(key), c_obj.get(key)
        if _is_finite_nonneg(bv) and _is_finite_nonneg(cv):
            bf, cf = float(bv), float(cv)
            out[key] = {
                "base": bf,
                "cand": cf,
                "delta": cf - bf,
                "delta_pct": _safe_delta_pct(bf, cf),
                "ratio": _safe_ratio(bf, cf),
            }
    return out if out else None


def _lookup_group_metrics(
    group_map: Any,
    key: str,
    *,
    canonicalize: bool = False,
) -> dict[str, Any] | None:
    if not isinstance(group_map, dict):
        return None
    direct = group_map.get(key)
    if isinstance(direct, dict):
        return direct
    if canonicalize:
        for raw_k, raw_v in group_map.items():
            if isinstance(raw_k, str) and isinstance(raw_v, dict) and canonical_compare_domain(raw_k) == key:
                return raw_v
    return None


def _summarize_group_breakdown(
    labels: list[str | None],
    tokens: np.ndarray,
    b_kl: np.ndarray,
    c_kl: np.ndarray,
    b_rkl: np.ndarray | None,
    c_rkl: np.ndarray | None,
    *,
    n_boot: int,
    seed: int,
    parent_domains: list[str | None] | None = None,
) -> dict[str, dict[str, Any]]:
    unique_keys = sorted({g for g in labels if isinstance(g, str) and g})
    out: dict[str, dict[str, Any]] = {}
    for key in unique_keys:
        idx = np.array([i for i, g in enumerate(labels) if g == key], dtype=np.int64)
        d_tok = tokens[idx]
        d_b = b_kl[idx]
        d_c = c_kl[idx]
        d_pair = _summarize_metric_pair(d_b, d_c, d_tok, n_boot=n_boot, seed=seed, include_ci=False)
        entry: dict[str, Any] = {
            "doc_count": int(idx.size),
            "tokens_evaluated": int(d_tok.sum()),
            "pooled": d_pair["pooled"],
            "macro": d_pair["macro"],
            "improved": int(np.sum(d_c < d_b)),
            "regressed": int(np.sum(d_c > d_b)),
            "tied": int(np.sum(d_c == d_b)),
            "total": int(idx.size),
            "paired_median_ratio": _paired_median_ratio(d_b, d_c),
        }
        if parent_domains is not None:
            pdoms = sorted({str(parent_domains[i]) for i in idx.tolist() if parent_domains[i] is not None})
            if pdoms:
                entry["domain"] = pdoms[0] if len(pdoms) == 1 else ",".join(pdoms)
        if b_rkl is not None and c_rkl is not None:
            entry["rev_kl"] = _summarize_metric_pair(
                b_rkl[idx], c_rkl[idx], d_tok, n_boot=n_boot, seed=seed, include_ci=False
            )
        out[key] = entry
    return out


def compare_eval_reports(
    base: dict[str, Any],
    cand: dict[str, Any],
    *,
    base_label: str = "base",
    cand_label: str = "cand",
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Perform strict paired statistical comparison of two ``fitq eval`` JSON dicts."""
    if int(n_boot) < 1:
        raise EvalCompareError(f"--bootstrap must be >= 1, got {n_boot}")

    row_ids, domains, sub_domains, domain_alias_mapped, tokens, b_kl, c_kl, b_rkl, c_rkl = _validate_and_align(
        base, cand
    )
    n_docs = len(row_ids)
    n_tokens = int(tokens.sum())

    kl_pair = _summarize_metric_pair(b_kl, c_kl, tokens, n_boot=int(n_boot), seed=int(seed), include_ci=True)
    diffs = c_kl - b_kl
    wilcoxon = wilcoxon_signed_rank(diffs)

    improved = int(np.sum(c_kl < b_kl))
    regressed = int(np.sum(c_kl > b_kl))
    tied = int(np.sum(c_kl == b_kl))
    med_ratio = _paired_median_ratio(b_kl, c_kl)

    # Worst-3 regressed documents (strictly cand_kl > base_kl, sorted by delta_kl descending)
    reg_entries: list[dict[str, Any]] = []
    for i in range(n_docs):
        dk = float(c_kl[i] - b_kl[i])
        if dk > 0.0:
            item: dict[str, Any] = {
                "row": row_ids[i],
                "tokens": int(tokens[i]),
                "base_kl": float(b_kl[i]),
                "cand_kl": float(c_kl[i]),
                "delta_kl": dk,
                "delta_pct": _safe_delta_pct(float(b_kl[i]), float(c_kl[i])),
                "ratio": _safe_ratio(float(b_kl[i]), float(c_kl[i])),
            }
            if domains[i] is not None:
                item["domain"] = domains[i]
            if sub_domains[i] is not None:
                item["sub_domain"] = sub_domains[i]
            reg_entries.append(item)
    reg_entries.sort(
        key=lambda e: (
            -e["delta_kl"],
            -(e["delta_pct"] if e["delta_pct"] is not None else float("inf")),
            str(e["row"]),
        )
    )
    worst_regressed = reg_entries[:3]

    # Reverse KL comparison (full paired when per_row rev_kl is present in both, else metrics fallback if both have it)
    rev_kl_report: dict[str, Any] | None = None
    if b_rkl is not None and c_rkl is not None:
        rkl_pair = _summarize_metric_pair(b_rkl, c_rkl, tokens, n_boot=int(n_boot), seed=int(seed), include_ci=True)
        rev_kl_report = {
            **rkl_pair,
            "wilcoxon": wilcoxon_signed_rank(c_rkl - b_rkl),
            "improved": int(np.sum(c_rkl < b_rkl)),
            "regressed": int(np.sum(c_rkl > b_rkl)),
            "tied": int(np.sum(c_rkl == b_rkl)),
            "total": n_docs,
        }
    else:
        bm = base.get("metrics") if isinstance(base.get("metrics"), dict) else {}
        cm = cand.get("metrics") if isinstance(cand.get("metrics"), dict) else {}
        if _is_finite_nonneg(bm.get("rev_kl_mean")) and _is_finite_nonneg(cm.get("rev_kl_mean")):
            bv = float(bm["rev_kl_mean"])
            cv = float(cm["rev_kl_mean"])
            rev_kl_report = {
                "pooled": {
                    "base_mean": bv,
                    "cand_mean": cv,
                    "delta": cv - bv,
                    "delta_pct": _safe_delta_pct(bv, cv),
                    "ratio": _safe_ratio(bv, cv),
                }
            }

    # High-confidence flips and tail KL deltas (from report metrics when present in both)
    bm_top = base.get("metrics") if isinstance(base.get("metrics"), dict) else None
    cm_top = cand.get("metrics") if isinstance(cand.get("metrics"), dict) else None
    hc_flips_report = _compare_hc_flips_pair(bm_top, cm_top)
    tail_kl_report = _compare_tail_kl_pair(bm_top, cm_top)

    # Per-domain and per-sub-domain breakdowns
    by_domain: dict[str, dict[str, Any]] | None = None
    if all(d is not None for d in domains):
        by_domain = _summarize_group_breakdown(
            domains, tokens, b_kl, c_kl, b_rkl, c_rkl, n_boot=int(n_boot), seed=int(seed)
        )
        b_dom_src = base.get("by_domain")
        c_dom_src = cand.get("by_domain")
        if isinstance(b_dom_src, dict) and isinstance(c_dom_src, dict):
            for dom_k, dom_entry in by_domain.items():
                b_dm = _lookup_group_metrics(b_dom_src, dom_k, canonicalize=domain_alias_mapped)
                c_dm = _lookup_group_metrics(c_dom_src, dom_k, canonicalize=domain_alias_mapped)
                dm_flips = _compare_hc_flips_pair(b_dm, c_dm)
                if dm_flips is not None:
                    dom_entry["hc_flips"] = dm_flips
                dm_tail = _compare_tail_kl_pair(b_dm, c_dm)
                if dm_tail is not None:
                    dom_entry["tail_kl"] = dm_tail
    by_sub_domain: dict[str, dict[str, Any]] | None = None
    if any(sd is not None for sd in sub_domains):
        by_sub_domain = _summarize_group_breakdown(
            sub_domains,
            tokens,
            b_kl,
            c_kl,
            b_rkl,
            c_rkl,
            n_boot=int(n_boot),
            seed=int(seed),
            parent_domains=domains,
        )
        b_sd_src = base.get("by_sub_domain")
        c_sd_src = cand.get("by_sub_domain")
        if isinstance(b_sd_src, dict) and isinstance(c_sd_src, dict):
            for sd_k, sd_entry in by_sub_domain.items():
                b_sdm = _lookup_group_metrics(b_sd_src, sd_k)
                c_sdm = _lookup_group_metrics(c_sd_src, sd_k)
                sd_flips = _compare_hc_flips_pair(b_sdm, c_sdm)
                if sd_flips is not None:
                    sd_entry["hc_flips"] = sd_flips
                sd_tail = _compare_tail_kl_pair(b_sdm, c_sdm)
                if sd_tail is not None:
                    sd_entry["tail_kl"] = sd_tail

    report: dict[str, Any] = {
        "format": "fitq-eval-compare/1",
        "base": base_label,
        "cand": cand_label,
        "trimmed_ids_sha256": _extract_sha(base),
        "doc_count": n_docs,
        "tokens_evaluated": n_tokens,
        "bootstrap_resamples": int(n_boot),
        "bootstrap_seed": int(seed),
        "pooled": kl_pair["pooled"],
        "macro": kl_pair["macro"],
        "wilcoxon": wilcoxon,
        "docs": {
            "improved": improved,
            "regressed": regressed,
            "tied": tied,
            "total": n_docs,
            "paired_median_ratio": med_ratio,
        },
        "worst_regressed": worst_regressed,
    }
    if domain_alias_mapped:
        report["domain_alias_mapped"] = True
    if rev_kl_report is not None:
        report["rev_kl"] = rev_kl_report
    if tail_kl_report is not None:
        report["tail_kl"] = tail_kl_report
    if hc_flips_report is not None:
        report["hc_flips"] = hc_flips_report
    if by_domain is not None:
        report["by_domain"] = by_domain
    if by_sub_domain is not None:
        report["by_sub_domain"] = by_sub_domain
    return report


_FLIP_POS_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0-2K", 0, 2048),
    ("2K-4K", 2048, 4096),
    ("4K-8K", 4096, 8192),
    ("8K-16K", 8192, 16384),
    ("16K+", 16384, 1 << 60),
)


def _flip_pos_bucket(pos: int) -> str:
    for label, lo, hi in _FLIP_POS_BUCKETS:
        if lo <= pos < hi:
            return label
    return "16K+"


def _load_flips_jsonl(path: Path, label: str) -> dict[tuple[int, int], dict[str, Any]]:
    if not path.is_file():
        raise EvalCompareError(f"{label} flips JSONL file not found: {path}")
    out: dict[tuple[int, int], dict[str, Any]] = {}
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvalCompareError(f"Failed to read {label} flips JSONL ({path}): {exc}") from None
    for ln_no, ln in enumerate(raw_lines, start=1):
        s = ln.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception as exc:
            raise EvalCompareError(f"Failed to parse {label} flips JSONL line {ln_no} ({path}): {exc}") from None
        if not isinstance(rec, dict) or "doc_idx" not in rec or "pos" not in rec:
            raise EvalCompareError(f"{label} flips JSONL line {ln_no} missing 'doc_idx' or 'pos'")
        key = (int(rec["doc_idx"]), int(rec["pos"]))
        out[key] = rec
    return out


def compare_flip_dumps(
    base_flips_path: str | Path,
    cand_flips_path: str | Path,
) -> dict[str, Any]:
    """Join two ``fitq eval --dump-flips`` JSONL files on ``(doc_idx, pos)`` and report flip lifecycle."""
    b_map = _load_flips_jsonl(Path(base_flips_path), "base")
    c_map = _load_flips_jsonl(Path(cand_flips_path), "cand")

    b_keys = set(b_map.keys())
    c_keys = set(c_map.keys())
    resolved_keys = b_keys - c_keys
    persisted_keys = b_keys & c_keys
    introduced_keys = c_keys - b_keys

    margin_deltas: list[float] = []
    kl_deltas: list[float] = []
    for k in sorted(persisted_keys):
        br, cr = b_map[k], c_map[k]
        bm, cm = br.get("quant_margin"), cr.get("quant_margin")
        if isinstance(bm, (int, float)) and isinstance(cm, (int, float)) and not isinstance(bm, bool) and not isinstance(cm, bool):
            if math.isfinite(float(bm)) and math.isfinite(float(cm)):
                margin_deltas.append(float(cm) - float(bm))
        bk, ck = br.get("kl"), cr.get("kl")
        if isinstance(bk, (int, float)) and isinstance(ck, (int, float)) and not isinstance(bk, bool) and not isinstance(ck, bool):
            if math.isfinite(float(bk)) and math.isfinite(float(ck)):
                kl_deltas.append(float(ck) - float(bk))

    def _rec_dom(rec: dict[str, Any]) -> str:
        d = canonical_compare_domain(rec.get("domain"))
        return d if d else "unknown"

    by_domain: dict[str, dict[str, int]] = {}
    by_position: dict[str, dict[str, int]] = {}

    def _bump(bucket_map: dict[str, dict[str, int]], key_name: str, field: str) -> None:
        ent = bucket_map.setdefault(
            key_name, {"base": 0, "cand": 0, "resolved": 0, "persisted": 0, "introduced": 0, "net_delta": 0}
        )
        ent[field] += 1

    for k in resolved_keys:
        rec = b_map[k]
        dom = _rec_dom(rec)
        pb = _flip_pos_bucket(k[1])
        _bump(by_domain, dom, "base")
        _bump(by_domain, dom, "resolved")
        _bump(by_position, pb, "base")
        _bump(by_position, pb, "resolved")

    for k in persisted_keys:
        rec = b_map[k]
        dom = _rec_dom(rec)
        pb = _flip_pos_bucket(k[1])
        _bump(by_domain, dom, "base")
        _bump(by_domain, dom, "cand")
        _bump(by_domain, dom, "persisted")
        _bump(by_position, pb, "base")
        _bump(by_position, pb, "cand")
        _bump(by_position, pb, "persisted")

    for k in introduced_keys:
        rec = c_map[k]
        dom = _rec_dom(rec)
        pb = _flip_pos_bucket(k[1])
        _bump(by_domain, dom, "cand")
        _bump(by_domain, dom, "introduced")
        _bump(by_position, pb, "cand")
        _bump(by_position, pb, "introduced")

    for ent in by_domain.values():
        ent["net_delta"] = ent["cand"] - ent["base"]
    for ent in by_position.values():
        ent["net_delta"] = ent["cand"] - ent["base"]

    ordered_pos = {lbl: by_position[lbl] for lbl, _, _ in _FLIP_POS_BUCKETS if lbl in by_position}
    return {
        "base_count": len(b_keys),
        "cand_count": len(c_keys),
        "net_delta": len(c_keys) - len(b_keys),
        "resolved_flips": len(resolved_keys),
        "persisted_flips": len(persisted_keys),
        "introduced_flips": len(introduced_keys),
        "persisted_mean_margin_delta": (float(np.mean(margin_deltas)) if margin_deltas else None),
        "persisted_mean_kl_delta": (float(np.mean(kl_deltas)) if kl_deltas else None),
        "by_domain": {k: by_domain[k] for k in sorted(by_domain)},
        "by_position": ordered_pos,
    }


def _fmt_pct(v: float | None) -> str:
    return f"{v:+.2f}%" if isinstance(v, (int, float)) and math.isfinite(v) else "n/a"


def _fmt_ratio(v: float | None) -> str:
    return f"{v:.4f}x" if isinstance(v, (int, float)) and math.isfinite(v) else "n/a"


def _fmt_ci_pct(ci: list[float] | None) -> str:
    if isinstance(ci, list) and len(ci) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in ci):
        return f"[{ci[0]:+.2f}%, {ci[1]:+.2f}%]"
    return "[n/a]"


def format_compare_report(r: dict[str, Any]) -> str:
    p = r["pooled"]
    m = r["macro"]
    w = r["wilcoxon"]
    docs = r["docs"]
    lines = [
        "FITQ Paired Evaluation Comparison",
        "=" * 78,
        f"  Base:         {r['base']}",
        f"  Candidate:    {r['cand']}",
        f"  Paired set:   {r['doc_count']} docs ({r['tokens_evaluated']:,} scored tokens)"
        + (f"  sha256={r['trimmed_ids_sha256'][:12]}..." if r.get("trimmed_ids_sha256") else ""),
        "-" * 78,
        f"  Pooled KL:    {p['base_mean']:.6f} -> {p['cand_mean']:.6f}  "
        f"dKL={_fmt_pct(p['delta_pct'])} ({_fmt_ratio(p['ratio'])})  "
        f"95% CI {_fmt_ci_pct(p.get('delta_pct_ci95'))}",
        f"  Macro KL:     {m['base_mean']:.6f} -> {m['cand_mean']:.6f}  "
        f"dKL={_fmt_pct(m['delta_pct'])} ({_fmt_ratio(m['ratio'])})  "
        f"95% CI {_fmt_ci_pct(m.get('delta_pct_ci95'))}",
    ]
    rkl = r.get("rev_kl")
    if isinstance(rkl, dict) and isinstance(rkl.get("pooled"), dict):
        rp = rkl["pooled"]
        rm = rkl.get("macro")
        ci_s = f"  95% CI {_fmt_ci_pct(rp.get('delta_pct_ci95'))}" if "delta_pct_ci95" in rp else ""
        lines.append(
            f"  Reverse KL:   {rp['base_mean']:.6f} -> {rp['cand_mean']:.6f}  "
            f"dRevKL={_fmt_pct(rp['delta_pct'])} ({_fmt_ratio(rp['ratio'])}){ci_s}"
        )
        if isinstance(rm, dict):
            lines.append(
                f"  RevKL macro:  {rm['base_mean']:.6f} -> {rm['cand_mean']:.6f}  "
                f"dRevKL={_fmt_pct(rm['delta_pct'])} ({_fmt_ratio(rm['ratio'])})  "
                f"95% CI {_fmt_ci_pct(rm.get('delta_pct_ci95'))}"
            )
    tail = r.get("tail_kl")
    if isinstance(tail, dict):
        if isinstance(tail.get("kl_p99"), dict):
            t99 = tail["kl_p99"]
            lines.append(
                f"  Tail KL p99:  {t99['base']:.6f} -> {t99['cand']:.6f}  "
                f"dKL={_fmt_pct(t99['delta_pct'])} ({_fmt_ratio(t99['ratio'])})"
            )
        if isinstance(tail.get("kl_max"), dict):
            tmax = tail["kl_max"]
            lines.append(
                f"  Tail KL max:  {tmax['base']:.6f} -> {tmax['cand']:.6f}  "
                f"dKL={_fmt_pct(tmax['delta_pct'])} ({_fmt_ratio(tmax['ratio'])})"
            )
    hcf = r.get("hc_flips")
    if isinstance(hcf, dict):
        thr_s = f" [p>={hcf['hc_threshold']:.2f}]" if isinstance(hcf.get("hc_threshold"), (int, float)) else ""
        d_fl = int(hcf["delta_flips"])
        d_pp = float(hcf["delta_rate"]) * 100.0
        lines.append(
            f"  HC Flips:     {int(hcf['base_flips'])} -> {int(hcf['cand_flips'])} "
            f"({d_fl:+d}, {_fmt_pct(hcf.get('delta_flips_pct'))})  "
            f"rate={float(hcf['base_rate']) * 100.0:.4f}% -> {float(hcf['cand_rate']) * 100.0:.4f}% "
            f"({d_pp:+.4f}pp){thr_s}"
        )
    lines.extend([
        f"  Wilcoxon:     W={w['statistic']:.1f}, p={w['p_value']:.4g} "
        f"(two-sided {w['method']}, n_nonzero={w['n_nonzero']})",
        f"  Documents:    improved={docs['improved']}/{docs['total']}  "
        f"regressed={docs['regressed']}/{docs['total']}  "
        f"tied={docs['tied']}/{docs['total']}  "
        f"median_ratio={_fmt_ratio(docs['paired_median_ratio'])}",
    ])

    def _fmt_hc_cell(entry: dict[str, Any]) -> str:
        hf_d = entry.get("hc_flips")
        if not isinstance(hf_d, dict):
            return "-"
        return f"{int(hf_d['base_flips'])}->{int(hf_d['cand_flips'])} ({int(hf_d['delta_flips']):+d})"

    by_dom = r.get("by_domain")
    if isinstance(by_dom, dict) and by_dom:
        has_dom_rev = any(isinstance(v.get("rev_kl"), dict) for v in by_dom.values())
        has_dom_hc = any(isinstance(v.get("hc_flips"), dict) for v in by_dom.values())
        lines.append("-" * 78)
        lines.append("  By Domain:")
        hdr = f"  {'Domain':<13s} {'Docs':>4s} {'Base KL':>9s} {'Cand KL':>9s} {'dKL%':>8s} {'Macro dKL%':>10s}"
        if has_dom_rev:
            hdr += f" {'dRevKL%':>8s}"
        hdr += f" {'Win/Loss':>9s}"
        if has_dom_hc:
            hdr += f" {'HC Flips':>14s}"
        lines.append(hdr)
        for dom, dm in by_dom.items():
            dp = dm["pooled"]
            dmac = dm["macro"]
            wl = f"{dm['improved']}/{dm['regressed']}"
            row_s = (
                f"  {dom:<13s} {dm['doc_count']:>4d} {dp['base_mean']:>9.5f} {dp['cand_mean']:>9.5f} "
                f"{_fmt_pct(dp['delta_pct']):>8s} {_fmt_pct(dmac['delta_pct']):>10s}"
            )
            if has_dom_rev:
                dr = dm.get("rev_kl", {}).get("pooled", {}).get("delta_pct") if isinstance(dm.get("rev_kl"), dict) else None
                row_s += f" {_fmt_pct(dr):>8s}"
            row_s += f" {wl:>9s}"
            if has_dom_hc:
                row_s += f" {_fmt_hc_cell(dm):>14s}"
            lines.append(row_s)

    by_sub = r.get("by_sub_domain")
    if isinstance(by_sub, dict) and by_sub:
        has_sub_rev = any(isinstance(v.get("rev_kl"), dict) for v in by_sub.values())
        has_sub_hc = any(isinstance(v.get("hc_flips"), dict) for v in by_sub.values())
        lines.append("-" * 78)
        lines.append("  By Sub-Domain:")
        hdr = (
            f"  {'Sub-Domain':<22s} {'Domain':<12s} {'Docs':>4s} {'Base KL':>9s} {'Cand KL':>9s} "
            f"{'dKL%':>8s} {'Macro dKL%':>10s}"
        )
        if has_sub_rev:
            hdr += f" {'dRevKL%':>8s}"
        hdr += f" {'Win/Loss':>9s}"
        if has_sub_hc:
            hdr += f" {'HC Flips':>14s}"
        lines.append(hdr)
        for sd, sm in by_sub.items():
            sp = sm["pooled"]
            smac = sm["macro"]
            dom_s = str(sm.get("domain", "-"))
            wl = f"{sm['improved']}/{sm['regressed']}"
            row_s = (
                f"  {sd:<22s} {dom_s:<12s} {sm['doc_count']:>4d} {sp['base_mean']:>9.5f} {sp['cand_mean']:>9.5f} "
                f"{_fmt_pct(sp['delta_pct']):>8s} {_fmt_pct(smac['delta_pct']):>10s}"
            )
            if has_sub_rev:
                dr = sm.get("rev_kl", {}).get("pooled", {}).get("delta_pct") if isinstance(sm.get("rev_kl"), dict) else None
                row_s += f" {_fmt_pct(dr):>8s}"
            row_s += f" {wl:>9s}"
            if has_sub_hc:
                row_s += f" {_fmt_hc_cell(sm):>14s}"
            lines.append(row_s)

    worst = r.get("worst_regressed") or []
    lines.append("-" * 78)
    if worst:
        lines.append("  Worst Regressed Docs (up to 3):")
        for item in worst:
            if "domain" in item and "sub_domain" in item:
                dom_tag = f" [{item['domain']}/{item['sub_domain']}]"
            elif "domain" in item:
                dom_tag = f" [{item['domain']}]"
            elif "sub_domain" in item:
                dom_tag = f" [{item['sub_domain']}]"
            else:
                dom_tag = ""
            lines.append(
                f"    row={item['row']}{dom_tag} ({item['tokens']} tok): "
                f"{item['base_kl']:.6f} -> {item['cand_kl']:.6f} "
                f"({item['delta_kl']:+.6f} / {_fmt_pct(item['delta_pct'])})"
            )
    else:
        lines.append("  Worst Regressed Docs: (none — 0 regressed docs)")

    flc = r.get("flip_lifecycle")
    if isinstance(flc, dict):
        lines.append("-" * 78)
        m_del = flc.get("persisted_mean_margin_delta")
        m_s = f"  persisted_dMargin={m_del:+.4f}" if isinstance(m_del, (int, float)) and math.isfinite(m_del) else ""
        lines.append(
            f"  Flip Lifecycle:  base={int(flc['base_count'])} -> cand={int(flc['cand_count'])} "
            f"(net={int(flc['net_delta']):+d}) | resolved={int(flc['resolved_flips'])} "
            f"persisted={int(flc['persisted_flips'])} introduced={int(flc['introduced_flips'])}{m_s}"
        )
        fl_dom = flc.get("by_domain")
        if isinstance(fl_dom, dict) and fl_dom:
            lines.append(
                f"    {'Domain':<14s} {'Base':>5s} {'Cand':>5s} {'Resolved':>8s} {'Persist':>7s} {'Intro':>6s} {'Net':>5s}"
            )
            for dk, dv in fl_dom.items():
                lines.append(
                    f"    {dk:<14s} {dv['base']:>5d} {dv['cand']:>5d} {dv['resolved']:>8d} "
                    f"{dv['persisted']:>7d} {dv['introduced']:>6d} {dv['net_delta']:>+5d}"
                )
        fl_pos = flc.get("by_position")
        if isinstance(fl_pos, dict) and fl_pos:
            lines.append(
                f"    {'Pos Bucket':<14s} {'Base':>5s} {'Cand':>5s} {'Resolved':>8s} {'Persist':>7s} {'Intro':>6s} {'Net':>5s}"
            )
            for pk, pv in fl_pos.items():
                lines.append(
                    f"    {pk:<14s} {pv['base']:>5d} {pv['cand']:>5d} {pv['resolved']:>8d} "
                    f"{pv['persisted']:>7d} {pv['introduced']:>6d} {pv['net_delta']:>+5d}"
                )

    lines.append("=" * 78)
    return "\n".join(lines)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise EvalCompareError(f"{label} report file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise EvalCompareError(f"Failed to parse {label} JSON ({path}): {exc}") from None
    if not isinstance(data, dict):
        raise EvalCompareError(f"{label} JSON ({path}) must be an object")
    return data


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq eval-compare",
        description="Paired statistical comparison of two fitq eval JSON reports on the exact same document set.",
    )
    p.add_argument("base", help="Baseline fitq eval JSON report path")
    p.add_argument("cand", help="Candidate fitq eval JSON report path")
    p.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"Number of paired row-bootstrap resamples for 95%% CIs (default: {DEFAULT_BOOTSTRAP_RESAMPLES})",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Deterministic RNG seed for paired bootstrap (default: {DEFAULT_BOOTSTRAP_SEED})",
    )
    p.add_argument(
        "--flips-base",
        default=None,
        metavar="BASE_FLIPS.jsonl",
        help="Optional baseline fitq eval --dump-flips JSONL for paired flip lifecycle diff",
    )
    p.add_argument(
        "--flips-cand",
        default=None,
        metavar="CAND_FLIPS.jsonl",
        help="Optional candidate fitq eval --dump-flips JSONL for paired flip lifecycle diff",
    )
    p.add_argument(
        "--json-out",
        default=None,
        metavar="REPORT.json",
        help="Optional path to write structured JSON comparison report",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON comparison report to stdout instead of formatted table",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    base_p = Path(a.base)
    cand_p = Path(a.cand)
    try:
        base_obj = _load_json(base_p, "base")
        cand_obj = _load_json(cand_p, "cand")
        report = compare_eval_reports(
            base_obj,
            cand_obj,
            base_label=str(base_p),
            cand_label=str(cand_p),
            n_boot=a.bootstrap,
            seed=a.seed,
        )
        if (a.flips_base is None) != (a.flips_cand is None):
            raise EvalCompareError("--flips-base and --flips-cand must be supplied together")
        if a.flips_base is not None and a.flips_cand is not None:
            report["flip_lifecycle"] = compare_flip_dumps(a.flips_base, a.flips_cand)
    except (EvalCompareError, OSError, ValueError) as e:
        print(f"fitq eval-compare: error: {e}", file=sys.stderr)
        return 2

    if a.json_out:
        out_path = Path(a.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if a.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_compare_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
