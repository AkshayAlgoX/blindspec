#!/usr/bin/env python3
"""Statistical analysis and publication figure generator for BlindSpec logs.

For a merged run, use --input bench/gha_run3 --out paper/generated.
This checks the merged summary against the task logs and writes three LaTeX
tables, two PDF/PNG figures, analysis.json and failure_modes.csv.

Legacy mode (without --input)
Reads per-task evaluation records from ``bench/logs/tasks/*.jsonl`` and writes
publication-ready tables, figures, diagnostic extracts, and a blinded audit CSV
template into ``paper/`` (all numbers computed directly from logs):

Outputs in ``--out-dir`` (default: ``paper``):
    - ``stats_summary.json``          Full machine-readable stats bundle
    - ``stats_report.md``             Human-readable summary report
    - ``table_main.tex``              Booktabs LaTeX table snippet
    - ``fig_2x3_ablation.{pdf,png}``  2x3 F2P / P2F / Precision with Wilson 95% CIs
    - ``fig_precision_recall_tokens.{pdf,png}``  Precision-F2P Pareto & token breakdown
    - ``audit_sample.csv``            Blinded CSV template for manual verdict audit
    - ``audit_key.csv``               Unblinded join key (keep separate during audit)
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Canonical 2x3 ablation layout
GENERATORS: tuple[tuple[str, str, str], ...] = (
    ("C1", "C4_c1", "Code-Aware\n(C1)"),
    ("C2", "C4_unit", "Blind Unit\n(C2)"),
    ("C3", "C4_prop", "Blind Unit+Prop\n(C3)"),
)
ALL_CONDITIONS: tuple[str, ...] = ("C1", "C2", "C3", "C4_c1", "C4_unit", "C4_prop")
UNFILTERED_CONDITIONS: tuple[str, ...] = ("C1", "C2", "C3")
FILTERED_CONDITIONS: tuple[str, ...] = ("C4_c1", "C4_unit", "C4_prop")
PARENT_MAP: dict[str, str] = {"C4_c1": "C1", "C4_unit": "C2", "C4_prop": "C3"}
FILTER_PAIRS: tuple[tuple[str, str], ...] = (
    ("C1", "C4_c1"),
    ("C2", "C4_unit"),
    ("C3", "C4_prop"),
)
KEY_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("C1", "C4_c1"),
    ("C2", "C4_unit"),
    ("C3", "C4_prop"),
    ("C1", "C2"),
    ("C1", "C3"),
    ("C2", "C3"),
    ("C4_c1", "C4_unit"),
    ("C4_c1", "C4_prop"),
    ("C4_unit", "C4_prop"),
    ("C1", "C4_prop"),
)
SHORT_NAMES: dict[str, str] = {
    "C1": "C1 (Code-Aware)",
    "C2": "C2 (Blind Unit)",
    "C3": "C3 (Blind Unit+Prop)",
    "C4_c1": "C4_c1 (C1 + Filter)",
    "C4_unit": "C4_unit (C2 + Filter)",
    "C4_prop": "C4_prop (C3 + Filter)",
}
LATEX_NAMES: dict[str, str] = {
    "C1": r"C1: Code-Aware",
    "C2": r"C2: Blind Unit",
    "C3": r"C3: Blind Unit+Prop",
    "C4_c1": r"C4\_c1: C1 + Filter",
    "C4_unit": r"C4\_unit: C2 + Filter",
    "C4_prop": r"C4\_prop: C3 + Filter",
}

Z_95 = 1.959963984540054


# ---------------------------------------------------------------------------
# Pure statistical helpers
# ---------------------------------------------------------------------------


def wilson_ci(successes: int, total: int, z: float = Z_95) -> tuple[float | None, float | None]:
    """Return the two-sided Wilson score confidence interval for k/n."""
    if total <= 0:
        return None, None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _binom_pmf_half(m: int, i: int) -> float:
    """Compute C(m, i) * 0.5**m safely without float overflow."""
    if m <= 1000:
        return math.comb(m, i) / (1 << m)
    log_prob = math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * math.log(2.0)
    return math.exp(log_prob)


def exact_mcnemar_test(n_a_only: int, n_b_only: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts (b, c)."""
    m = n_a_only + n_b_only
    if m == 0:
        return 1.0
    k = min(n_a_only, n_b_only)
    tail = sum(_binom_pmf_half(m, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down correction to a mapping of p-values."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(ordered):
        corr = min(1.0, (m - rank) * p)
        running_max = max(running_max, corr)
        adjusted[key] = running_max
    return adjusted


def format_p_value(p: float, *, latex: bool = False) -> str:
    if p < 0.001:
        return "$<0.001$" if latex else "<0.001"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# ---------------------------------------------------------------------------
# Log loading & record indexing
# ---------------------------------------------------------------------------


def load_task_records(logs_dir: Path, *, mode: str | None = "live") -> dict[str, dict[str, dict[str, Any]]]:
    """Load JSONL task logs into ``{instance_id: {condition: record}}``.

    If duplicate ``(instance_id, condition)`` records appear, the latest line
    wins (matching ``bench/run_eval.py`` resume semantics).
    """
    if not logs_dir.is_dir():
        raise FileNotFoundError(f"Logs directory not found: {logs_dir}")
    jsonl_files = sorted(logs_dir.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No *.jsonl log files found in: {logs_dir}")

    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in jsonl_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if mode is not None and rec.get("mode") != mode:
                continue
            iid = str(rec["instance_id"])
            cond = str(rec["condition"])
            by_task[iid][cond] = rec
    if not by_task:
        raise ValueError(f"No matching records (mode={mode!r}) found in {logs_dir}")
    return dict(sorted(by_task.items()))


def present_conditions(by_task: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    seen = {cond for d in by_task.values() for cond in d}
    ordered = [c for c in ALL_CONDITIONS if c in seen]
    extras = sorted(seen - set(ALL_CONDITIONS))
    return ordered + extras


def common_evaluated_tasks(
    by_task: dict[str, dict[str, dict[str, Any]]],
    conditions: list[str],
) -> list[str]:
    return [
        iid
        for iid, d in sorted(by_task.items())
        if all(c in d and d[c].get("eval_status") == "ok" for c in conditions)
    ]


# ---------------------------------------------------------------------------
# Condition metrics, paired tests & breakdowns
# ---------------------------------------------------------------------------


def _record_tokens(rec: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return (total_prompt, total_completion, filter_prompt, filter_completion)."""
    pt = int(rec.get("prompt_tokens") or 0)
    ct = int(rec.get("completion_tokens") or 0)
    fpt = int(rec.get("filter_prompt_tokens") or 0)
    fct = int(rec.get("filter_completion_tokens") or 0)
    return pt, ct, fpt, fct


def summarize_condition(
    by_task: dict[str, dict[str, dict[str, Any]]],
    condition: str,
    *,
    task_subset: list[str] | None = None,
    price_input_per_1m: float | None = None,
    price_output_per_1m: float | None = None,
) -> dict[str, Any]:
    task_ids = task_subset if task_subset is not None else sorted(by_task.keys())
    records = [by_task[iid][condition] for iid in task_ids if condition in by_task[iid]]
    evaluated = [r for r in records if r.get("eval_status") == "ok"]
    n_total = len(records)
    n_eval = len(evaluated)

    f2p_records = [r for r in evaluated if r.get("f2p_catch") is not None]
    p2f_records = [r for r in evaluated if r.get("p2f_false_positive") is not None]
    f2p_count = sum(1 for r in f2p_records if r.get("f2p_catch"))
    p2f_count = sum(1 for r in p2f_records if r.get("p2f_false_positive"))
    n_f2p_denom = len(f2p_records)
    n_p2f_denom = len(p2f_records)
    prec_denom = f2p_count + p2f_count

    f2p_rate = (f2p_count / n_f2p_denom) if n_f2p_denom > 0 else None
    p2f_rate = (p2f_count / n_p2f_denom) if n_p2f_denom > 0 else None
    precision = (f2p_count / prec_denom) if prec_denom > 0 else None
    f2p_ci = wilson_ci(f2p_count, n_f2p_denom)
    p2f_ci = wilson_ci(p2f_count, n_p2f_denom)
    prec_ci = wilson_ci(f2p_count, prec_denom)

    # Compute token metrics over evaluated tasks (avoids distortion from errored runs).
    tok_tuples = [_record_tokens(r) for r in evaluated]
    total_prompt = sum(t[0] for t in tok_tuples)
    total_completion = sum(t[1] for t in tok_tuples)
    total_filter_prompt = sum(t[2] for t in tok_tuples)
    total_filter_completion = sum(t[3] for t in tok_tuples)
    total_tokens = total_prompt + total_completion
    total_filter_tokens = total_filter_prompt + total_filter_completion
    total_gen_tokens = max(0, total_tokens - total_filter_tokens)

    all_tok_tuples = [_record_tokens(r) for r in records]
    all_total_tokens = sum(t[0] + t[1] for t in all_tok_tuples)
    all_prompt_tokens = sum(t[0] for t in all_tok_tuples)
    all_completion_tokens = sum(t[1] for t in all_tok_tuples)

    avg_prompt = (total_prompt / n_eval) if n_eval > 0 else None
    avg_completion = (total_completion / n_eval) if n_eval > 0 else None
    avg_total = (total_tokens / n_eval) if n_eval > 0 else None
    avg_gen = (total_gen_tokens / n_eval) if n_eval > 0 else None
    avg_filter = (total_filter_tokens / n_eval) if n_eval > 0 else None
    tokens_per_f2p = (total_tokens / f2p_count) if f2p_count > 0 else None
    prompt_tokens_per_f2p = (total_prompt / f2p_count) if f2p_count > 0 else None
    f2p_per_100k_tokens = (f2p_count / (total_tokens / 100_000.0)) if total_tokens > 0 else None

    logged_cost_eval = sum(float(r.get("token_cost_usd") or 0.0) for r in evaluated)
    proj_cost_eval = None
    if price_input_per_1m is not None and price_output_per_1m is not None:
        proj_cost_eval = (
            (total_prompt / 1_000_000.0) * price_input_per_1m
            + (total_completion / 1_000_000.0) * price_output_per_1m
        )

    avg_runtime_eval = (sum(float(r.get("runtime_s") or 0.0) for r in evaluated) / n_eval) if n_eval > 0 else None
    schema_valid_count = sum(1 for r in records if r.get("schema_valid"))
    leak_pass_count = sum(1 for r in records if r.get("leak_check_passed"))
    error_ids = [str(r["instance_id"]) for r in records if r.get("eval_status") != "ok"]

    return {
        "condition": condition,
        "label": SHORT_NAMES.get(condition, condition),
        "n_tasks": n_total,
        "n_evaluated": n_eval,
        "n_errors": len(error_ids),
        "error_task_ids": error_ids,
        "f2p_count": f2p_count,
        "f2p_denom": n_f2p_denom,
        "f2p_rate": f2p_rate,
        "f2p_ci95": [f2p_ci[0], f2p_ci[1]],
        "p2f_count": p2f_count,
        "p2f_denom": n_p2f_denom,
        "p2f_rate": p2f_rate,
        "p2f_ci95": [p2f_ci[0], p2f_ci[1]],
        "precision_denom": prec_denom,
        "precision": precision,
        "precision_ci95": [prec_ci[0], prec_ci[1]],
        "total_prompt_tokens_eval": total_prompt,
        "total_completion_tokens_eval": total_completion,
        "total_tokens_eval": total_tokens,
        "total_gen_tokens_eval": total_gen_tokens,
        "total_filter_prompt_tokens_eval": total_filter_prompt,
        "total_filter_completion_tokens_eval": total_filter_completion,
        "total_filter_tokens_eval": total_filter_tokens,
        "all_prompt_tokens": all_prompt_tokens,
        "all_completion_tokens": all_completion_tokens,
        "all_total_tokens": all_total_tokens,
        "avg_prompt_tokens_eval": avg_prompt,
        "avg_completion_tokens_eval": avg_completion,
        "avg_total_tokens_eval": avg_total,
        "avg_gen_tokens_eval": avg_gen,
        "avg_filter_tokens_eval": avg_filter,
        "tokens_per_f2p": tokens_per_f2p,
        "prompt_tokens_per_f2p": prompt_tokens_per_f2p,
        "f2p_per_100k_tokens": f2p_per_100k_tokens,
        "logged_cost_usd_eval": logged_cost_eval,
        "projected_cost_usd_eval": proj_cost_eval,
        "avg_runtime_s_eval": avg_runtime_eval,
        "schema_valid_rate": (schema_valid_count / n_total) if n_total > 0 else None,
        "leak_check_pass_rate": (leak_pass_count / n_total) if n_total > 0 else None,
    }


def compute_paired_mcnemar(
    by_task: dict[str, dict[str, dict[str, Any]]],
    cond_a: str,
    cond_b: str,
    metric_key: str,
) -> dict[str, Any]:
    """Compute exact McNemar's test comparing ``cond_a`` vs ``cond_b`` on paired ok tasks."""
    n_11 = n_10 = n_01 = n_00 = 0
    for iid in sorted(by_task):
        d = by_task[iid]
        ra, rb = d.get(cond_a), d.get(cond_b)
        if not ra or not rb:
            continue
        if ra.get("eval_status") != "ok" or rb.get("eval_status") != "ok":
            continue
        va, vb = ra.get(metric_key), rb.get(metric_key)
        if va is None or vb is None:
            continue
        a_bool, b_bool = bool(va), bool(vb)
        if a_bool and b_bool:
            n_11 += 1
        elif a_bool and not b_bool:
            n_10 += 1
        elif not a_bool and b_bool:
            n_01 += 1
        else:
            n_00 += 1

    n_paired = n_11 + n_10 + n_01 + n_00
    rate_a = ((n_11 + n_10) / n_paired) if n_paired > 0 else None
    rate_b = ((n_11 + n_01) / n_paired) if n_paired > 0 else None
    delta_b_minus_a = ((n_01 - n_10) / n_paired) if n_paired > 0 else None
    p_value = exact_mcnemar_test(n_10, n_01)
    if n_10 == 0 and n_01 == 0:
        odds_ratio: float | str | None = None
    elif n_01 == 0:
        odds_ratio = "inf"
    else:
        odds_ratio = n_10 / n_01

    return {
        "cond_a": cond_a,
        "cond_b": cond_b,
        "metric": metric_key,
        "n_paired": n_paired,
        "both_true": n_11,
        "a_only": n_10,
        "b_only": n_01,
        "both_false": n_00,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "delta_b_minus_a": delta_b_minus_a,
        "odds_ratio_a_over_b": odds_ratio,
        "p_exact": p_value,
    }


def compute_group_breakdown(
    by_task: dict[str, dict[str, dict[str, Any]]],
    conditions: list[str],
    group_field: str,
) -> list[dict[str, Any]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for iid, d in sorted(by_task.items()):
        sample = next(iter(d.values()))
        groups[str(sample.get(group_field) or "unknown")].append(iid)

    rows: list[dict[str, Any]] = []
    for name, task_ids in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        entry: dict[str, Any] = {group_field: name, "n_tasks": len(task_ids), "conditions": {}}
        for cond in conditions:
            s = summarize_condition(by_task, cond, task_subset=task_ids)
            entry["conditions"][cond] = {
                "n_eval": s["n_evaluated"],
                "f2p_count": s["f2p_count"],
                "p2f_count": s["p2f_count"],
                "f2p_rate": s["f2p_rate"],
                "p2f_rate": s["p2f_rate"],
                "precision": s["precision"],
                "avg_total_tokens_eval": s["avg_total_tokens_eval"],
            }
        rows.append(entry)
    return rows


# ---------------------------------------------------------------------------
# Qualitative / diagnostic extraction
# ---------------------------------------------------------------------------


def extract_suite_rescues(
    by_task: dict[str, dict[str, dict[str, Any]]],
    parent_cond: str = "C3",
    filtered_cond: str = "C4_prop",
) -> list[dict[str, Any]]:
    """Find tasks where filtered achieves true F2P while parent failed on fixed."""
    rescues: list[dict[str, Any]] = []
    for iid, d in sorted(by_task.items()):
        parent, child = d.get(parent_cond), d.get(filtered_cond)
        if not parent or not child:
            continue
        if parent.get("eval_status") != "ok" or child.get("eval_status") != "ok":
            continue
        if bool(child.get("f2p_catch")) and parent.get("fixed_status") == "fail":
            details = child.get("judge_details") or []
            kept = [
                {
                    "test_name": jd.get("test_name", ""),
                    "symbol": jd.get("symbol", ""),
                    "spec_quote": jd.get("raw_spec_quote", ""),
                }
                for jd in details
                if jd.get("final_verdict") == "CONFIRMED_BUG"
            ]
            dropped = [
                {
                    "test_name": jd.get("test_name", ""),
                    "symbol": jd.get("symbol", ""),
                    "final_verdict": jd.get("final_verdict", ""),
                    "drop_reason": jd.get("drop_reason", ""),
                }
                for jd in details
                if jd.get("final_verdict") != "CONFIRMED_BUG"
            ]
            rescues.append(
                {
                    "instance_id": iid,
                    "repo": child.get("repo", ""),
                    "language": child.get("language", ""),
                    "parent_cond": parent_cond,
                    "filtered_cond": filtered_cond,
                    "parent_buggy_status": parent.get("buggy_status"),
                    "parent_fixed_status": parent.get("fixed_status"),
                    "filtered_buggy_status": child.get("buggy_status"),
                    "filtered_fixed_status": child.get("fixed_status"),
                    "n_failing_tests": int(child.get("n_failing_tests") or 0),
                    "n_confirmed_tests": int(child.get("n_confirmed_tests") or 0),
                    "kept_tests": kept,
                    "dropped_tests": dropped,
                }
            )
    return rescues


def analyze_c4_comparison(
    by_task: dict[str, dict[str, dict[str, Any]]],
    cond_left: str = "C4_c1",
    cond_right: str = "C4_prop",
) -> dict[str, Any]:
    """Categorize task-level outcomes and failure modes between C4_c1 and C4_prop."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for iid, d in sorted(by_task.items()):
        ra, rb = d.get(cond_left), d.get(cond_right)
        if not ra or not rb or ra.get("eval_status") != "ok" or rb.get("eval_status") != "ok":
            buckets["error_excluded"].append(
                {
                    "instance_id": iid,
                    f"{cond_left}_status": ra.get("eval_status") if ra else "missing",
                    f"{cond_right}_status": rb.get("eval_status") if rb else "missing",
                    f"{cond_left}_error": (ra.get("error") or "")[:200] if ra else "",
                    f"{cond_right}_error": (rb.get("error") or "")[:200] if rb else "",
                }
            )
            continue

        a_f2p, a_fp = bool(ra.get("f2p_catch")), bool(ra.get("p2f_false_positive"))
        b_f2p, b_fp = bool(rb.get("f2p_catch")), bool(rb.get("p2f_false_positive"))
        if a_f2p and b_f2p:
            bucket = "both_true_f2p"
        elif b_f2p and a_fp:
            bucket = "c4_prop_only_f2p_c4_c1_fp"
        elif b_f2p and not a_f2p and not a_fp:
            bucket = "c4_prop_only_f2p_c4_c1_miss"
        elif a_f2p and b_fp:
            bucket = "c4_c1_only_f2p_c4_prop_fp"
        elif a_f2p and not b_f2p and not b_fp:
            bucket = "c4_c1_only_f2p_c4_prop_miss"
        elif a_fp and b_fp:
            bucket = "both_fp"
        elif b_fp:
            bucket = "c4_prop_fp_only"
        elif a_fp:
            bucket = "c4_c1_fp_only"
        else:
            bucket = "both_miss"

        buckets[bucket].append(
            {
                "instance_id": iid,
                "repo": rb.get("repo", ""),
                f"{cond_left}_n_failing": int(ra.get("n_failing_tests") or 0),
                f"{cond_left}_n_confirmed": int(ra.get("n_confirmed_tests") or 0),
                f"{cond_right}_n_failing": int(rb.get("n_failing_tests") or 0),
                f"{cond_right}_n_confirmed": int(rb.get("n_confirmed_tests") or 0),
                f"{cond_left}_buggy": ra.get("buggy_status"),
                f"{cond_left}_fixed": ra.get("fixed_status"),
                f"{cond_right}_buggy": rb.get("buggy_status"),
                f"{cond_right}_fixed": rb.get("fixed_status"),
                f"{cond_left}_verdicts": dict(
                    Counter(jd.get("final_verdict", "UNKNOWN") for jd in (ra.get("judge_details") or []))
                ),
                f"{cond_right}_verdicts": dict(
                    Counter(jd.get("final_verdict", "UNKNOWN") for jd in (rb.get("judge_details") or []))
                ),
            }
        )

    counts = {k: len(v) for k, v in sorted(buckets.items())}
    return {"cond_left": cond_left, "cond_right": cond_right, "counts": counts, "cases": dict(buckets)}


def compute_judge_breakdown(
    by_task: dict[str, dict[str, dict[str, Any]]],
    conditions: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cond in conditions:
        if cond not in FILTERED_CONDITIONS:
            continue
        raw_verdicts: Counter[str] = Counter()
        final_verdicts: Counter[str] = Counter()
        drop_reasons: Counter[str] = Counter()
        qv_true = 0
        total = 0
        for iid in sorted(by_task):
            rec = by_task[iid].get(cond)
            if not rec or rec.get("eval_status") != "ok":
                continue
            for jd in rec.get("judge_details") or []:
                total += 1
                raw_verdicts[str(jd.get("raw_verdict") or "UNKNOWN")] += 1
                final_verdicts[str(jd.get("final_verdict") or "UNKNOWN")] += 1
                if jd.get("quote_verified"):
                    qv_true += 1
                reason = str(jd.get("drop_reason") or "")
                if reason:
                    drop_reasons[reason] += 1
        out[cond] = {
            "total_judged_tests": total,
            "quote_verified_count": qv_true,
            "quote_verified_rate": (qv_true / total) if total > 0 else None,
            "raw_verdicts": dict(raw_verdicts),
            "final_verdicts": dict(final_verdicts),
            "drop_reasons": dict(drop_reasons),
        }
    return out


# ---------------------------------------------------------------------------
# Blinded audit CSV generation
# ---------------------------------------------------------------------------


def _extract_test_snippet(source: str, test_name: str, max_chars: int = 800) -> str:
    """Extract the matching function definition from Python test code, if possible."""
    if not source.strip():
        return ""
    bare_name = test_name.split(".")[-1].split("[")[0].strip()
    if bare_name:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == bare_name:
                    segment = ast.get_source_segment(source, node)
                    if segment:
                        return segment[:max_chars]
        except SyntaxError:
            pass
        # Fallback regex search for def <bare_name>(...)
        match = re.search(rf"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+{re.escape(bare_name)}\b.*$", source)
        if match:
            return source[match.start() : match.start() + max_chars].strip()
    return source.strip()[:max_chars]


def _extract_failure_excerpt(output: str, test_name: str, max_chars: int = 600) -> str:
    """Extract the pytest failure section matching ``test_name`` from buggy_out."""
    if not output.strip():
        return ""
    bare_name = test_name.split(".")[-1].split("[")[0].strip()
    if bare_name:
        header = re.search(rf"(?m)^_+.*{re.escape(bare_name)}.*_+\s*$", output)
        if header:
            snippet = output[header.start() :]
            nxt = re.search(r"(?m)^(?:_{5,}|={5,}).*$", snippet[len(header.group(0)) :])
            if nxt:
                snippet = snippet[: len(header.group(0)) + nxt.start()]
            return snippet.strip()[:max_chars]
        idx = output.find(bare_name)
        if idx != -1:
            start = max(0, idx - 80)
            return output[start : start + max_chars].strip()
    return output.strip()[:max_chars]


def write_blinded_audit_csv(
    by_task: dict[str, dict[str, dict[str, Any]]],
    conditions: list[str],
    sample_path: Path,
    key_path: Path,
    *,
    seed: int = 42,
    sample_size: int = 0,
) -> dict[str, Any]:
    """Write strictly blinded ``audit_sample.csv`` and separate ``audit_key.csv``."""
    items: list[dict[str, Any]] = []
    for iid in sorted(by_task):
        task_map = by_task[iid]
        for cond in conditions:
            if cond not in FILTERED_CONDITIONS or cond not in task_map:
                continue
            rec = task_map[cond]
            if rec.get("eval_status") != "ok":
                continue
            parent_cond = PARENT_MAP.get(cond)
            parent_rec = task_map.get(parent_cond) if parent_cond else None
            # Prefer parent output when child filtered out all tests and cleared test_code/buggy_out.
            src_code = rec.get("test_code") or (parent_rec.get("test_code") if parent_rec else "") or ""
            buggy_out = rec.get("buggy_out") or (parent_rec.get("buggy_out") if parent_rec else "") or ""
            for jd in rec.get("judge_details") or []:
                test_name = str(jd.get("test_name") or "")
                items.append(
                    {
                        "condition": cond,
                        "condition_label": rec.get("condition_label", cond),
                        "instance_id": iid,
                        "repo": rec.get("repo", ""),
                        "language": rec.get("language", ""),
                        "symbol": str(jd.get("symbol") or ""),
                        "test_name": test_name,
                        "test_code_snippet": _extract_test_snippet(src_code, test_name),
                        "buggy_failure_excerpt": _extract_failure_excerpt(buggy_out, test_name),
                        "raw_verdict": str(jd.get("raw_verdict") or ""),
                        "final_verdict": str(jd.get("final_verdict") or ""),
                        "quote_verified": bool(jd.get("quote_verified")),
                        "drop_reason": str(jd.get("drop_reason") or ""),
                        "raw_spec_quote": str(jd.get("raw_spec_quote") or ""),
                        "parent_buggy_status": (parent_rec.get("buggy_status") if parent_rec else "") or "",
                        "parent_fixed_status": (parent_rec.get("fixed_status") if parent_rec else "") or "",
                        "c4_f2p_catch": rec.get("f2p_catch"),
                        "c4_p2f_false_positive": rec.get("p2f_false_positive"),
                    }
                )

    rng = random.Random(seed)
    total_available = len(items)
    if sample_size > 0 and sample_size < total_available:
        # Stratified sample proportional to final_verdict strata.
        by_verdict: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            by_verdict[item["final_verdict"] or "UNKNOWN"].append(item)
        for grp in by_verdict.values():
            rng.shuffle(grp)
        selected: list[dict[str, Any]] = []
        remaining = sample_size
        strata = sorted(by_verdict.items(), key=lambda kv: len(kv[1]))
        for idx, (_, grp) in enumerate(strata):
            if idx == len(strata) - 1:
                take = min(len(grp), remaining)
            else:
                share = round(sample_size * (len(grp) / total_available))
                take = max(1, min(len(grp), share, remaining))
            selected.extend(grp[:take])
            remaining -= take
        if remaining > 0:
            leftovers = [it for it in items if it not in selected]
            rng.shuffle(leftovers)
            selected.extend(leftovers[:remaining])
        items = selected

    rng.shuffle(items)

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    blind_fields = [
        "audit_id",
        "instance_id",
        "repo",
        "language",
        "symbol",
        "test_name",
        "test_code_snippet",
        "buggy_failure_excerpt",
        "human_verdict",
        "human_notes",
    ]
    key_fields = [
        "audit_id",
        "condition",
        "condition_label",
        "instance_id",
        "symbol",
        "test_name",
        "raw_verdict",
        "final_verdict",
        "quote_verified",
        "drop_reason",
        "raw_spec_quote",
        "parent_buggy_status",
        "parent_fixed_status",
        "c4_f2p_catch",
        "c4_p2f_false_positive",
    ]

    with sample_path.open("w", encoding="utf-8", newline="") as sf, key_path.open(
        "w", encoding="utf-8", newline=""
    ) as kf:
        sw = csv.DictWriter(sf, fieldnames=blind_fields)
        kw = csv.DictWriter(kf, fieldnames=key_fields)
        sw.writeheader()
        kw.writeheader()
        for idx, item in enumerate(items, start=1):
            audit_id = f"A{idx:03d}"
            sw.writerow(
                {
                    "audit_id": audit_id,
                    "instance_id": item["instance_id"],
                    "repo": item["repo"],
                    "language": item["language"],
                    "symbol": item["symbol"],
                    "test_name": item["test_name"],
                    "test_code_snippet": item["test_code_snippet"],
                    "buggy_failure_excerpt": item["buggy_failure_excerpt"],
                    "human_verdict": "",
                    "human_notes": "",
                }
            )
            kw.writerow({"audit_id": audit_id, **{k: item[k] for k in key_fields if k != "audit_id"}})

    return {
        "seed": seed,
        "total_judged_available": total_available,
        "n_sampled": len(items),
        "sample_csv": sample_path.name,
        "key_csv": key_path.name,
        "blind_columns": blind_fields,
        "verdict_counts_in_sample": dict(Counter(it["final_verdict"] for it in items)),
    }


# ---------------------------------------------------------------------------
# Matplotlib publication figures
# ---------------------------------------------------------------------------


def _configure_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "grid.color": "#DCDCDC",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )
    return plt


def plot_2x3_ablation(
    summaries: dict[str, dict[str, Any]],
    mcnemar_map: dict[tuple[str, str], dict[str, dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    """Generate ``fig_2x3_ablation.{pdf,png}`` comparing {C1,C2,C3} x {Unfiltered, Filtered}."""
    import numpy as np

    plt = _configure_matplotlib()
    active_gens = [(u, f, lbl) for u, f, lbl in GENERATORS if u in summaries and f in summaries]
    if not active_gens:
        return []

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.25), constrained_layout=True)
    panels = [
        ("f2p_rate", "f2p_ci95", "f2p_catch", "(a) Bug Catch Rate (F2P) ↑"),
        ("p2f_rate", "p2f_ci95", "p2f_false_positive", "(b) False-Positive Rate (P2F) ↓"),
        ("precision", "precision_ci95", None, "(c) Bug-Report Precision ↑"),
    ]

    x = np.arange(len(active_gens))
    width = 0.39
    color_unfilt = "#165892"
    color_filt = "#B34118"

    for ax, (rate_key, ci_key, mcn_key, title) in zip(axes, panels):
        u_vals, u_lo, u_hi = [], [], []
        f_vals, f_lo, f_hi = [], [], []
        for u, f, _ in active_gens:
            su, sf = summaries[u], summaries[f]
            uv = (su[rate_key] or 0.0) * 100.0
            fv = (sf[rate_key] or 0.0) * 100.0
            u_ci = su[ci_key]
            f_ci = sf[ci_key]
            u_vals.append(uv)
            f_vals.append(fv)
            u_lo.append(max(0.0, uv - (u_ci[0] * 100.0 if u_ci[0] is not None else uv)))
            u_hi.append(max(0.0, (u_ci[1] * 100.0 if u_ci[1] is not None else uv) - uv))
            f_lo.append(max(0.0, fv - (f_ci[0] * 100.0 if f_ci[0] is not None else fv)))
            f_hi.append(max(0.0, (f_ci[1] * 100.0 if f_ci[1] is not None else fv) - fv))

        b1 = ax.bar(
            x - width / 2,
            u_vals,
            width,
            label="Unfiltered",
            color=color_unfilt,
            edgecolor="#475569",
            linewidth=0.7,
            yerr=[u_lo, u_hi],
            capsize=3,
            error_kw={"elinewidth": 0.9, "ecolor": "#101820"},
            zorder=3,
        )
        b2 = ax.bar(
            x + width / 2,
            f_vals,
            width,
            label="+ Spec-Ambiguity Filter",
            color=color_filt,
            edgecolor="#863419",
            linewidth=0.7,
            yerr=[f_lo, f_hi],
            capsize=3,
            error_kw={"elinewidth": 0.9, "ecolor": "#101820"},
            zorder=3,
        )

        # Place every estimate above its whisker and reserve a separate band for p-values.
        for bars, values, highs in ((b1, u_vals, u_hi), (b2, f_vals, f_hi)):
            for rect, val, hi in zip(bars, values, highs):
                ax.text(rect.get_x() + rect.get_width() / 2, val + hi + 1.8,
                        f"{val:.1f}", ha="center", va="bottom", fontsize=9, color="#203045")

        # Add exact McNemar brackets on F2P and P2F panels.
        if mcn_key is not None:
            for idx, (u, f, _) in enumerate(active_gens):
                pair_res = mcnemar_map.get((u, f), {}).get(mcn_key)
                if not pair_res:
                    continue
                p_val = pair_res["p_exact"]
                top = max(u_vals[idx] + u_hi[idx], f_vals[idx] + f_hi[idx]) + 12.0
                lx, rx = x[idx] - width / 2, x[idx] + width / 2
                ax.plot([lx, lx, rx, rx], [top, top + 2.6, top + 2.6, top], color="#333333", lw=0.85, zorder=4)
                p_str = "p<0.001" if p_val < 0.001 else f"p={format_p_value(p_val)}"
                ax.text(
                    x[idx],
                    top + 3.6,
                    p_str,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#111111",
                    fontweight="bold" if p_val < 0.05 else "normal",
                )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in active_gens], fontsize=8.8)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylabel("Percentage (%)" if ax is axes[0] else "")
        ax.set_title(title, pad=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.65, zorder=0)

    n_evals = ", ".join(f"{c}: {summaries[c]['n_evaluated']}" for u, f, _ in active_gens for c in (u, f))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1), fontsize=9.5)
    fig.text(
        0.5,
        -0.04,
        f"Wilson 95% intervals and paired exact McNemar tests. Evaluated n — {n_evals}.",
        ha="center",
        va="top",
        fontsize=9,
        color="#555555",
    )

    saved: list[Path] = []
    for ext in ("pdf", "png"):
        out_path = out_dir / f"fig_2x3_ablation.{ext}"
        fig.savefig(out_path, dpi=360, metadata={"CreationDate": None} if ext == "pdf" else None)
        saved.append(out_path)
    plt.close(fig)
    return saved


def plot_precision_recall_tokens(
    summaries: dict[str, dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Generate ``fig_precision_recall_tokens.{pdf,png}``: Pareto view + token breakdown."""
    import numpy as np

    plt = _configure_matplotlib()
    present = [c for c in ALL_CONDITIONS if c in summaries]
    if not present:
        return []

    fig, (ax_pareto, ax_tok) = plt.subplots(
        1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1.08, 1.0]}, constrained_layout=True
    )

    # Panel (a): F2P vs Precision with arrows from unfiltered -> filtered.
    gen_style = {
        "C1": ("o", "#D55E00", "Code-Aware (C1 → C4_c1)"),
        "C2": ("s", "#009E73", "Blind Unit (C2 → C4_unit)"),
        "C3": ("^", "#0072B2", "Blind Unit+Prop (C3 → C4_prop)"),
    }
    label_offsets = {
        "C1": (8, -12),
        "C2": (9, -4),
        "C3": (8, -11),
        "C4_c1": (9, -2),
        "C4_unit": (-4, 9),
        "C4_prop": (-12, 11),
    }

    for u, f, _ in GENERATORS:
        if u not in summaries or f not in summaries:
            continue
        marker, color, legend_lbl = gen_style[u]
        ux = (summaries[u]["f2p_rate"] or 0.0) * 100.0
        uy = (summaries[u]["precision"] or 0.0) * 100.0
        fx = (summaries[f]["f2p_rate"] or 0.0) * 100.0
        fy = (summaries[f]["precision"] or 0.0) * 100.0

        ax_pareto.annotate(
            "",
            xy=(fx, fy),
            xytext=(ux, uy),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6, "ls": "--", "shrinkA": 7, "shrinkB": 8},
            zorder=2,
        )
        ax_pareto.scatter(
            [ux], [uy], marker=marker, s=95, facecolors="white", edgecolors=color, linewidths=1.8, zorder=4
        )
        ax_pareto.scatter(
            [fx], [fy], marker=marker, s=115, facecolors=color, edgecolors="#111111", linewidths=0.8, zorder=5,
            label=legend_lbl,
        )
        for cond, px, py in ((u, ux, uy), (f, fx, fy)):
            dx, dy = label_offsets.get(cond, (7, 5))
            ax_pareto.annotate(
                cond,
                (px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9.5,
                fontweight="bold" if cond in FILTERED_CONDITIONS else "normal",
                color="#1E293B",
            )

    f2p_vals_all = [(summaries[c]["f2p_rate"] or 0.0) * 100.0 for c in present]
    prec_vals_all = [(summaries[c]["precision"] or 0.0) * 100.0 for c in present]
    f2p_min, f2p_max = min(f2p_vals_all), max(f2p_vals_all)
    prec_min = min(prec_vals_all)
    ax_pareto.set_xlim(max(0.0, f2p_min - 8.0), min(100.0, max(50.0, f2p_max + 12.0)))
    ax_pareto.set_ylim(max(0.0, min(10.0, prec_min - 8.0)), 103.0)
    ax_pareto.set_xlabel("Catch rate (F2P, %)")
    ax_pareto.set_ylabel("Precision (%)")
    ax_pareto.set_title("(a) Effect of filtering", pad=10)
    ax_pareto.grid(True, linestyle="--", alpha=0.6, zorder=0)

    ax_pareto.text(0.97, 0.93, "Open = unfiltered\nFilled = filtered", ha="right",
                   va="top", transform=ax_pareto.transAxes, fontsize=9, color="#203045")

    # Panel (b): Stacked average tokens/task (upstream generation vs filter judge) on evaluated tasks.
    y = np.arange(len(present))
    gen_k = [(summaries[c]["avg_gen_tokens_eval"] or 0.0) / 1000.0 for c in present]
    flt_k = [(summaries[c]["avg_filter_tokens_eval"] or 0.0) / 1000.0 for c in present]
    totals_k = [g + f for g, f in zip(gen_k, flt_k)]
    max_tok_k = max(totals_k) if totals_k else 1.0

    ax_tok.barh(y, gen_k, height=0.58, color="#56B4E9", edgecolor="#006BA4", linewidth=0.6, label="Generation", zorder=3)
    ax_tok.barh(y, flt_k, left=gen_k, height=0.58, color="#E69F00", edgecolor="#A36E00", linewidth=0.6, label="Judge", zorder=3)

    for idx, cond in enumerate(present):
        s = summaries[cond]
        tot = totals_k[idx]
        eff = f"{s['f2p_count']}/{s['f2p_denom']} F2P"
        ax_tok.text(
            tot + max_tok_k * 0.02,
            y[idx],
            f"{tot:.1f}k ({eff})",
            va="center",
            ha="left",
            fontsize=9,
            color="#1E293B",
        )

    ax_tok.set_yticks(y)
    ax_tok.set_yticklabels(present, fontsize=8.8)
    ax_tok.invert_yaxis()
    ax_tok.set_xlim(0, max_tok_k * 1.54)
    ax_tok.set_xlabel("Mean tokens per evaluated task (thousands)")
    ax_tok.set_title("(b) Token use", pad=10)
    ax_tok.xaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
    ax_tok.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#DDDDDD")

    saved: list[Path] = []
    for ext in ("pdf", "png"):
        out_path = out_dir / f"fig_precision_recall_tokens.{ext}"
        fig.savefig(out_path, dpi=360, metadata={"CreationDate": None} if ext == "pdf" else None)
        saved.append(out_path)
    plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# LaTeX table & Markdown summary writers
# ---------------------------------------------------------------------------


def _fmt_pct_ci(rate: float | None, ci: list[float | None], *, latex: bool = False) -> str:
    if rate is None or ci[0] is None or ci[1] is None:
        return "N/A"
    pct = f"{rate * 100:.1f}"
    lo = f"{ci[0] * 100:.1f}"
    hi = f"{ci[1] * 100:.1f}"
    if latex:
        return rf"{pct}\% [{lo}, {hi}]"
    return f"{pct}% [{lo}%, {hi}%]"


def render_latex_table(
    summaries: dict[str, dict[str, Any]],
    mcnemar_map: dict[tuple[str, str], dict[str, dict[str, Any]]],
    n_total_tasks: int,
) -> str:
    lines = [
        "% Auto-generated by bench/analyze_results.py — do not edit manually.",
        "% Requires \\usepackage{booktabs,graphicx,amsmath}.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{BlindSpec 2$\times$3 ablation across {n_total_tasks} tasks (evaluated tasks per condition shown in $n$). Rates show Wilson 95\% confidence intervals. $p_{{\text{{F2P}}}}$ and $p_{{\text{{P2F}}}}$ report exact two-sided McNemar's test comparing each filtered row against its unfiltered parent. Token means and tokens per catch use evaluated rows only (prompt plus completion, including parent and judge for C4). Skipped children log zero and are excluded.}}",
        r"\label{tab:main_ablation}",
        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lccrccccrrr}",
        r"\toprule",
        r"Condition & Blind & Filter & $n$ & F2P\% [95\% CI] $\uparrow$ & P2F\% [95\% CI] $\downarrow$ & Prec.\% $\uparrow$ & Avg. Tok. & Tok./F2P & $p_{\text{F2P}}$ & $p_{\text{P2F}}$ \\",
        r"\midrule",
    ]
    row_order = [c for c in ALL_CONDITIONS if c in summaries]
    for cond in row_order:
        if cond == "C4_c1":
            lines.append(r"\midrule")
        s = summaries[cond]
        blind = "Yes" if cond != "C1" and cond != "C4_c1" else "No"
        filt = "Yes" if cond in FILTERED_CONDITIONS else "No"
        prec_str = f"{s['precision'] * 100:.1f}\\%" if s["precision"] is not None else "N/A"
        avg_tok = f"{s['avg_total_tokens_eval'] / 1000.0:.1f}k" if s["avg_total_tokens_eval"] is not None else "N/A"
        tok_f2p = f"{s['tokens_per_f2p'] / 1000.0:.1f}k" if s["tokens_per_f2p"] is not None else "--"
        if cond in PARENT_MAP:
            parent = PARENT_MAP[cond]
            p_f2p = format_p_value(mcnemar_map[(parent, cond)]["f2p_catch"]["p_exact"], latex=True)
            p_p2f = format_p_value(mcnemar_map[(parent, cond)]["p2f_false_positive"]["p_exact"], latex=True)
        else:
            p_f2p = "--"
            p_p2f = "--"
        name = LATEX_NAMES.get(cond, cond.replace("_", r"\_"))
        lines.append(
            f"{name} & {blind} & {filt} & {s['n_evaluated']} & "
            f"{_fmt_pct_ci(s['f2p_rate'], s['f2p_ci95'], latex=True)} & "
            f"{_fmt_pct_ci(s['p2f_rate'], s['p2f_ci95'], latex=True)} & "
            f"{prec_str} & {avg_tok} & {tok_f2p} & {p_f2p} & {p_p2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def render_markdown_report(bundle: dict[str, Any]) -> str:
    summaries = bundle["conditions"]
    lines = [
        "# BlindSpec Statistical Analysis Report",
        "",
        f"- **Tasks loaded**: {bundle['meta']['n_tasks']} (common evaluated across all 6 conditions: {bundle['meta']['n_common_evaluated']})",
        f"- **Model(s)**: {', '.join(bundle['meta']['models'])}",
        f"- **Repos**: {', '.join(f'{k} ({v})' for k, v in bundle['meta']['repo_counts'].items())}",
        "",
        "## 1. 2×3 Ablation Summary (Evaluated Tasks per Condition)",
        "",
        "Token means and tokens per catch use evaluated rows only. Completed C4 includes generation and judge usage. The merged cost table averages all assigned rows, including errors and zero-cost skipped children. Failed parents retain their own cost.", "",
        "| Condition | n | F2P (95% CI) | P2F (95% CI) | Precision (95% CI) | Avg Tokens | Gen / Filter Tok | Tok / F2P | F2P / 100k Tok |",
        "| --- | ---: | --- | --- | --- | ---: | --- | ---: | ---: |",
    ]
    for cond, s in summaries.items():
        avg_t = f"{s['avg_total_tokens_eval']:,.0f}" if s["avg_total_tokens_eval"] is not None else "N/A"
        gf = (
            f"{s['avg_gen_tokens_eval']:,.0f} / {s['avg_filter_tokens_eval']:,.0f}"
            if s["avg_gen_tokens_eval"] is not None
            else "N/A"
        )
        t_f2p = f"{s['tokens_per_f2p']:,.0f}" if s["tokens_per_f2p"] is not None else "—"
        f_100k = f"{s['f2p_per_100k_tokens']:.2f}" if s["f2p_per_100k_tokens"] is not None else "—"
        lines.append(
            f"| `{cond}` | {s['n_evaluated']}/{s['n_tasks']} | "
            f"{_fmt_pct_ci(s['f2p_rate'], s['f2p_ci95'])} | "
            f"{_fmt_pct_ci(s['p2f_rate'], s['p2f_ci95'])} | "
            f"{_fmt_pct_ci(s['precision'], s['precision_ci95'])} | "
            f"{avg_t} | {gf} | {t_f2p} | {f_100k} |"
        )

    lines.extend(["", "## 2. Paired Exact McNemar's Tests", ""])
    lines.append("| Pair (A → B) | Metric | n | A only | B only | Δ (B−A) | Exact p | Sig. |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for item in bundle["key_mcnemar"]:
        delta = f"{item['delta_b_minus_a'] * 100:+.1f} pp" if item["delta_b_minus_a"] is not None else "N/A"
        lines.append(
            f"| `{item['cond_a']}` → `{item['cond_b']}` | `{item['metric']}` | {item['n_paired']} | "
            f"{item['a_only']} | {item['b_only']} | {delta} | {format_p_value(item['p_exact'])} | "
            f"{significance_stars(item['p_exact'])} |"
        )

    lines.extend(["", "### Holm-Bonferroni Adjusted Filter-Effect p-Values", ""])
    for metric, adj in bundle["holm_filter_adjusted"].items():
        lines.append(f"- `{metric}`: " + ", ".join(f"`{k}` = {format_p_value(v)}" for k, v in adj.items()))

    lines.extend(["", "## 3. Common Evaluated Subset (All 6 Conditions OK)", ""])
    lines.append(f"Tasks (`n={bundle['meta']['n_common_evaluated']}`): excluded {', '.join(bundle['meta']['common_excluded_ids']) or 'none'}.")
    lines.append("")
    lines.append("| Condition | F2P | P2F | Precision | Avg Tokens | Tok / F2P |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for cond, s in bundle["common_subset_conditions"].items():
        f2p_s = f"{s['f2p_count']}/{s['f2p_denom']} ({s['f2p_rate']*100:.1f}%)" if s["f2p_rate"] is not None else "N/A"
        p2f_s = f"{s['p2f_count']}/{s['p2f_denom']} ({s['p2f_rate']*100:.1f}%)" if s["p2f_rate"] is not None else "N/A"
        pr_s = f"{s['precision']*100:.1f}%" if s["precision"] is not None else "N/A"
        at_s = f"{s['avg_total_tokens_eval']:,.0f}" if s["avg_total_tokens_eval"] is not None else "N/A"
        tf_s = f"{s['tokens_per_f2p']:,.0f}" if s["tokens_per_f2p"] is not None else "—"
        lines.append(f"| `{cond}` | {f2p_s} | {p2f_s} | {pr_s} | {at_s} | {tf_s} |")

    lines.extend(["", "## 4. Per-Repository Breakdown", ""])
    conds = list(summaries.keys())
    lines.append("| Repo | n | " + " | ".join(f"`{c}` F2P/P2F" for c in conds) + " |")
    lines.append("| --- | ---: | " + " | ".join("---" for _ in conds) + " |")
    for row in bundle["per_repo"]:
        cells = [
            f"{row['conditions'][c]['f2p_count']}/{row['conditions'][c]['p2f_count']} (n={row['conditions'][c]['n_eval']})"
            for c in conds
        ]
        lines.append(f"| `{row['repo']}` | {row['n_tasks']} | " + " | ".join(cells) + " |")

    rescues = bundle["suite_rescues"]["C3_to_C4_prop"]
    lines.extend(["", f"## 5. Suite-Rescue Cases (`C3` failed on fixed → `C4_prop` true F2P): {len(rescues)}", ""])
    if rescues:
        for r in rescues:
            kept_names = ", ".join(f"`{t['test_name']}`" for t in r["kept_tests"])
            dropped_names = ", ".join(f"`{t['test_name']}` ({t['final_verdict']})" for t in r["dropped_tests"])
            lines.append(
                f"- **`{r['instance_id']}`** ({r['n_confirmed_tests']}/{r['n_failing_tests']} confirmed): "
                f"kept {kept_names or 'none'}"
                + (f"; dropped {dropped_names}" if dropped_names else "")
            )
    else:
        lines.append("- None.")

    cmp_data = bundle["c4_c1_vs_c4_prop"]
    lines.extend(["", "## 6. `C4_c1` vs `C4_prop` Outcome & Failure Modes", ""])
    for bucket, count in cmp_data["counts"].items():
        ids = ", ".join(f"`{c['instance_id']}`" for c in cmp_data["cases"][bucket])
        lines.append(f"- **`{bucket}`** ({count}): {ids}")

    lines.extend(["", "## 7. Judge Verdict Breakdown", ""])
    for cond, j in bundle["judge_verdict_breakdown"].items():
        qv = f"{j['quote_verified_rate']*100:.1f}%" if j["quote_verified_rate"] is not None else "N/A"
        lines.append(
            f"- **`{cond}`**: {j['total_judged_tests']} failing tests judged, quote verified {j['quote_verified_count']} ({qv}), "
            f"final verdicts={j['final_verdicts']}"
        )

    audit = bundle["audit"]
    lines.extend(
        [
            "",
            "## 8. Blinded Audit Template",
            "",
            f"- Blinded sample written to `paper/{audit['sample_csv']}` ({audit['n_sampled']}/{audit['total_judged_available']} judged failing tests, seed={audit['seed']}).",
            f"- Unblinded mapping key written separately to `paper/{audit['key_csv']}`.",
        ]
    )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# End-to-end runner & CLI
# ---------------------------------------------------------------------------


def analyze(
    logs_dir: Path,
    out_dir: Path,
    *,
    mode: str | None = "live",
    audit_seed: int = 42,
    audit_size: int = 0,
    price_input_per_1m: float | None = None,
    price_output_per_1m: float | None = None,
    skip_plots: bool = False,
) -> dict[str, Any]:
    by_task = load_task_records(logs_dir, mode=mode)
    conds = present_conditions(by_task)
    common_ids = common_evaluated_tasks(by_task, conds)
    excluded_ids = sorted(set(by_task.keys()) - set(common_ids))

    summaries = {
        c: summarize_condition(
            by_task,
            c,
            price_input_per_1m=price_input_per_1m,
            price_output_per_1m=price_output_per_1m,
        )
        for c in conds
    }
    common_summaries = {
        c: summarize_condition(
            by_task,
            c,
            task_subset=common_ids,
            price_input_per_1m=price_input_per_1m,
            price_output_per_1m=price_output_per_1m,
        )
        for c in conds
    }

    # Exact McNemar across all present pairs + structured key comparisons.
    mcnemar_map: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    all_pairwise: list[dict[str, Any]] = []
    for i, ca in enumerate(conds):
        for cb in conds[i + 1 :]:
            mcnemar_map[(ca, cb)] = {}
            for metric in ("f2p_catch", "p2f_false_positive"):
                res = compute_paired_mcnemar(by_task, ca, cb, metric)
                mcnemar_map[(ca, cb)][metric] = res
                all_pairwise.append(res)

    key_mcnemar: list[dict[str, Any]] = []
    for ca, cb in KEY_COMPARISONS:
        if (ca, cb) in mcnemar_map:
            key_mcnemar.append(mcnemar_map[(ca, cb)]["f2p_catch"])
            key_mcnemar.append(mcnemar_map[(ca, cb)]["p2f_false_positive"])

    holm_filter_adjusted: dict[str, dict[str, float]] = {}
    for metric in ("f2p_catch", "p2f_false_positive"):
        raw = {
            f"{u}_vs_{f}": mcnemar_map[(u, f)][metric]["p_exact"]
            for u, f in FILTER_PAIRS
            if (u, f) in mcnemar_map
        }
        holm_filter_adjusted[metric] = holm_bonferroni(raw)

    repo_counts = Counter(str(next(iter(d.values())).get("repo") or "unknown") for d in by_task.values())
    models = sorted({str(r.get("model") or "unknown") for d in by_task.values() for r in d.values()})

    out_dir.mkdir(parents=True, exist_ok=True)
    audit_meta = write_blinded_audit_csv(
        by_task,
        conds,
        out_dir / "audit_sample.csv",
        out_dir / "audit_key.csv",
        seed=audit_seed,
        sample_size=audit_size,
    )

    bundle: dict[str, Any] = {
        "meta": {
            "logs_dir": str(logs_dir),
            "mode": mode,
            "n_tasks": len(by_task),
            "n_common_evaluated": len(common_ids),
            "common_excluded_ids": excluded_ids,
            "conditions": conds,
            "models": models,
            "repo_counts": dict(sorted(repo_counts.items())),
        },
        "conditions": summaries,
        "common_subset_conditions": common_summaries,
        "key_mcnemar": key_mcnemar,
        "all_pairwise_mcnemar": all_pairwise,
        "holm_filter_adjusted": holm_filter_adjusted,
        "per_repo": compute_group_breakdown(by_task, conds, "repo"),
        "per_language": compute_group_breakdown(by_task, conds, "language"),
        "suite_rescues": {
            "C1_to_C4_c1": extract_suite_rescues(by_task, "C1", "C4_c1"),
            "C2_to_C4_unit": extract_suite_rescues(by_task, "C2", "C4_unit"),
            "C3_to_C4_prop": extract_suite_rescues(by_task, "C3", "C4_prop"),
        },
        "c4_c1_vs_c4_prop": analyze_c4_comparison(by_task, "C4_c1", "C4_prop"),
        "judge_verdict_breakdown": compute_judge_breakdown(by_task, conds),
        "audit": audit_meta,
    }

    (out_dir / "stats_summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    (out_dir / "stats_report.md").write_text(render_markdown_report(bundle), encoding="utf-8")
    (out_dir / "table_main.tex").write_text(
        render_latex_table(summaries, mcnemar_map, len(by_task)), encoding="utf-8"
    )

    plot_paths: list[Path] = []
    if not skip_plots:
        plot_paths.extend(plot_2x3_ablation(summaries, mcnemar_map, out_dir))
        plot_paths.extend(plot_precision_recall_tokens(summaries, out_dir))
    bundle["meta"]["generated_plots"] = [p.name for p in plot_paths]
    return bundle


# Merged run analysis. Each contrast uses its own matched cohort.
PAPER_PAIRS = (
    ("C1", "C2"), ("C1", "C3"), ("C4_unit", "C1"),
    ("C4_unit", "C2"), ("C4_unit", "C4_c1"), ("C4_prop", "C3"),
    ("C1", "C4_c1"),
)
OUTCOMES = ("f2p_catch", "p2f_false_positive")
METRICS = ("f2p", "p2f", "precision")
FAILURE_MODES = (
    "quota_429", "parent_skipped", "sandbox_import_crash", "syntax_error",
    "true_f2p", "false_positive_p2f", "pass_both", "other",
)


def failure_mode(record: dict) -> str:
    """Partition rows by scored outcome first, then diagnose unevaluated rows."""
    if record.get("eval_status") == "ok":
        if record.get("f2p_catch"):
            return "true_f2p"
        if record.get("p2f_false_positive"):
            return "false_positive_p2f"
        if all(record.get(k) is False for k in OUTCOMES):
            return "pass_both"
        return "other"
    return runner_diagnostic(record)


def runner_diagnostic(record: dict) -> str:
    """Secondary text evidence may coexist with a scored outcome."""
    error = str(record.get("error") or "").lower()
    if re.search(r"\b429\b|resource_exhausted|quota exceeded|too many requests", error):
        return "quota_429"
    if "did not complete cleanly" in error and "skipping" in error:
        return "parent_skipped"
    output = "\n".join(str(record.get(k) or "") for k in ("error", "buggy_out", "fixed_out")).lower()
    if "syntax error" in error or re.search(
        r"syntaxerror|invalid syntax|failed to parse source|unexpected token|indentationerror", output
    ):
        return "syntax_error"
    if re.search(
        r"importerror|modulenotfounderror|no module named|cannot find (module|package)|"
        r"failed to resolve import|cannot import name|err_module_not_found|"
        r"sandbox (error|crash|timeout)|segmentation fault|timed out|timeout expired|"
        r"error collecting |failed to load module|error loading .+ module", output
    ) or any(record.get(k) in {"error", "timeout", "crash"} for k in ("buggy_status", "fixed_status")):
        return "sandbox_import_crash"
    if record.get("test_syntax_ok") is False and (record.get("test_code") or not error or "syntax" in error):
        return "syntax_error"
    return "other"


def _mcnemar(pairs: list[tuple[bool, bool]]) -> dict:
    """Report the corrected asymptotic test separately from the exact test."""
    b = pairs.count((True, False))
    c = pairs.count((False, True))
    discordant = b + c
    chi2 = max(0, abs(b - c) - 1) ** 2 / discordant if discordant else 0.0
    p_exact = 1.0
    if discordant:
        try:
            from scipy.stats import binomtest
        except ImportError:
            p_exact = exact_mcnemar_test(b, c)
        else:
            p_exact = float(binomtest(b, discordant, 0.5).pvalue)
    return {
        "n": len(pairs), "a_only": b, "b_only": c,
        "chi2_cc": chi2 if pairs else None,
        "p_cc": math.erfc(math.sqrt(chi2 / 2)) if pairs else None,
        "p_exact": p_exact if pairs else None,
    }


def _percentile(values: list[float], q: float) -> float:
    pos = q * (len(values) - 1)
    i = int(pos)
    return values[i] + (pos - i) * (values[math.ceil(pos)] - values[i])


def _effects(sample: list[tuple]) -> tuple:
    """Compute B minus A, recomputing each precision denominator on every draw."""
    if not sample:
        return None, None, None
    fa, pa, fb, pb = map(sum, zip(*sample))
    precision = fb / (fb + pb) - fa / (fa + pa) if (fb + pb) and (fa + pa) else None
    return (fb - fa) / len(sample), (pb - pa) / len(sample), precision


def paired_comparison(by_task: dict, a: str, b: str, *, resamples: int = 10_000, seed: int = 42) -> dict:
    """Bootstrap whole task pairs. Undefined ratios are omitted, never imputed."""
    if resamples < 1:
        raise ValueError("resamples must be positive")
    sample = []
    for iid in common_evaluated_tasks(by_task, [a, b]):
        row = tuple(by_task[iid][cond].get(key) for cond in (a, b) for key in OUTCOMES)
        if None not in row:
            sample.append(row)
    tests = [
        _mcnemar([(fa, fb) for fa, pa, fb, pb in sample]),
        _mcnemar([(pa, pb) for fa, pa, fb, pb in sample]),
        # Correctness is binary only for tasks flagged on both sides.
        _mcnemar([(fa, fb) for fa, pa, fb, pb in sample if (fa or pa) and (fb or pb)]),
    ]
    rng = random.Random(seed)
    draws = [[], [], []]
    if sample:
        for _ in range(resamples):
            for values, delta in zip(draws, _effects(rng.choices(sample, k=len(sample)))):
                if delta is not None:
                    values.append(delta)
    result = {"a": a, "b": b, "n_paired": len(sample)}
    for metric, delta, values, test in zip(METRICS, _effects(sample), draws, tests):
        values.sort()
        result[metric] = {
            "delta_b_minus_a": delta, "valid_resamples": len(values),
            "ci95": [_percentile(values, q) for q in (0.025, 0.975)] if values else [None, None],
            "mcnemar": test,
        }
    return result


def _read_merged(root: Path) -> dict:
    """Read only the merged file. Refuse to conflate different models or modes."""
    tasks = defaultdict(dict)
    runs = set()
    with (root / "logs/merged/all_records.jsonl").open(encoding="utf-8-sig") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            iid, cond = rec["instance_id"], rec["condition"]
            if cond not in ALL_CONDITIONS or cond in tasks[iid]:
                raise ValueError(f"Unknown or duplicate condition {cond} for {iid} on line {number}")
            runs.add((rec.get("mode"), rec.get("model")))
            if tasks[iid]:
                first = next(iter(tasks[iid].values()))
                if any(rec.get(k) != first.get(k) for k in ("repo", "language")):
                    raise ValueError(f"Inconsistent task metadata for {iid}")
            if any(rec.get(k) is not None and not isinstance(rec[k], bool) for k in OUTCOMES):
                raise ValueError(f"Expected boolean outcomes on line {number}")
            tasks[iid][cond] = rec
    if len(runs) != 1:
        raise ValueError("Expected one nonempty merged model/mode run")
    return dict(sorted(tasks.items()))


def _paper_summary(tasks: dict, cond: str) -> dict:
    s = summarize_condition(tasks, cond)
    rows = [d[cond] for d in tasks.values() if cond in d]
    modes = Counter(map(failure_mode, rows))
    diagnostics = Counter(runner_diagnostic(r) for r in rows if r.get("eval_status") == "ok")
    diagnostics.pop("other", None)
    costs = [r.get("token_cost_usd") for r in rows]
    # Sensitivity estimate for an independently attempted pipeline, including failed parents.
    pipeline_costs = [
        tasks[r["instance_id"]].get(PARENT_MAP[cond], {}).get("token_cost_usd")
        if cond in PARENT_MAP and failure_mode(r) == "parent_skipped" else r.get("token_cost_usd")
        for r in rows
    ]
    empty_judgments = [
        r["instance_id"] for r in rows if cond in PARENT_MAP and r.get("eval_status") == "ok"
        and r.get("filter_prompt_tokens") and not r.get("judge_details")
    ]
    return {
        "avg_cost_including_failed_parents_usd": (
            math.fsum(pipeline_costs) / len(rows) if rows and None not in pipeline_costs else None
        ),
        "judge_usage_without_cases": empty_judgments,
        **{k: s[k] for k in (
            "n_tasks", "n_evaluated", "f2p_count", "f2p_denom", "p2f_count", "p2f_denom",
            "precision_denom", "f2p_rate", "p2f_rate", "precision", "avg_total_tokens_eval",
            "total_tokens_eval", "total_filter_tokens_eval", "all_total_tokens",
        )},
        "total_prompt_tokens": s["all_prompt_tokens"],
        "total_completion_tokens": s["all_completion_tokens"],
        "total_token_cost_usd": math.fsum(costs) if None not in costs else None,
        "evaluated_diagnostics": dict(diagnostics),
        "avg_token_cost_usd": math.fsum(costs) / len(rows) if rows and None not in costs else None,
        "failure_modes": {name: modes[name] for name in FAILURE_MODES},
    }


def _check_summary(root: Path, groups: list[dict]) -> None:
    lookup = {(g["scope"], g["language"], g["repo"]): g["conditions"] for g in groups}
    checked = set()
    with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["scope"], row["language"], row["repo"])
            cond = next((c for c in ALL_CONDITIONS if row["condition"] == c
                         or row["condition"].startswith(c + "_")), None)
            if key not in lookup or cond not in lookup[key]:
                raise ValueError(f"Unmatched summary.csv row {key} {row['condition']}")
            if (key, cond) in checked:
                raise ValueError(f"Duplicate summary.csv row {key} {cond}")
            checked.add((key, cond))
            actual = lookup[key][cond]
            for field in ("n_tasks", "n_evaluated", "f2p_rate", "p2f_rate", "precision",
                          "avg_token_cost_usd", "total_token_cost_usd", "total_prompt_tokens", "total_completion_tokens"):
                if field not in row or not row[field]:
                    continue
                expected = None if row[field] == "N/A" else float(row[field])
                value = actual[field]
                if field == "avg_token_cost_usd" and value is None:
                    actual[field] = expected
                    continue
                tolerance = 5.001e-7 if field.endswith("_cost_usd") else 5.001e-5
                if value != expected and (None in (value, expected) or not math.isclose(value, expected, abs_tol=tolerance)):
                    raise ValueError(f"summary.csv mismatch for {key} {cond} {field}")
    # Some exports contain only the combined block. Check every supplied scope in full.
    scopes = {key[0] for key, _ in checked} | {"combined"}
    for key, conditions in lookup.items():
        if key[0] in scopes and any((key, cond) not in checked for cond in conditions):
            raise ValueError(f"Missing conditions in summary.csv for {key}")


def _tex(text: str) -> str:
    escaped = {c: "\\" + c for c in "&%$#_{}"}
    escaped.update({"~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"})
    return "".join(escaped.get(c, c) for c in text)


def _table(out: Path, stem: str, caption: str, columns: str, header: str, rows: list[str], note: str) -> None:
    text = "\n".join([
        r"% Requires booktabs and graphicx.",
        r"\begin{table*}[t]", r"\centering\small",
        rf"\caption{{{caption}}}\label{{tab:blindspec-{stem.replace('_', '-')}}}",
        r"\setlength{\tabcolsep}{6pt}",
        r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
        r"\toprule", header + r" \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}%", r"}\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize " + note + r"\end{minipage}",
        r"\end{table*}", "",
    ])
    (out / f"{stem}_table.tex").write_text(text, encoding="utf-8")


def _paper_tables(out: Path, groups: list[dict], resamples: int) -> None:
    def pct(v):
        return "--" if v is None else f"{100 * v:.1f}"

    def row(*cells):
        return " & ".join(map(str, cells)) + r" \\"

    names = {"all": "Combined", "python": "Python", "typescript": "TypeScript"}
    main, repos = [], []
    for g in groups:
        lang = names.get(g["language"], _tex(g["language"]))
        if g["scope"] == "repo":
            counts = []
            for c in ALL_CONDITIONS:
                s = g["conditions"].get(c)
                counts.append(f"{s['f2p_count']}/{s['p2f_count']}/{s['n_evaluated']}" if s else "--")
            repos.append(row(lang, _tex(g["repo"]), g["n_tasks"], *counts))
            continue
        if main:
            main.append(r"\midrule")
        for c, s in g["conditions"].items():
            cost = s["avg_token_cost_usd"]
            main.append(row(lang, _tex(c), f"{s['n_evaluated']}/{s['n_tasks']}",
                            s["f2p_count"], s["p2f_count"], pct(s["f2p_rate"]), pct(s["p2f_rate"]), pct(s["precision"]),
                            "--" if s["avg_total_tokens_eval"] is None else f"{s['avg_total_tokens_eval']:,.0f}",
                            "--" if cost is None else f"{1000 * cost:.3f}"))
    _table(out, "main_2x3", r"Generator and filter results. Token means use evaluated tasks. Costs include errors and zero-cost skips.", "llrrrrrrrr",
           r"Group & Condition & Eval./total & Hits & FP & F2P (\%) & P2F (\%) & Prec. (\%) & Tokens & USD/1k", main,
           r"C1 uses code, C2 uses blind unit tests and C3 adds properties. "
           r"C4\_c1, C4\_unit and C4\_prop filter C1, C2 and C3 respectively. "
           r"Hits and FP count F2P and P2F. Precision is hits/(hits + FP). "
           r"USD/1k scales mean logged cost per assigned task by 1,000. C4 includes parent and judge usage when evaluated. A skipped child logs zero and the failed parent retains its own cost.")
    _table(out, "repo_breakdown", "Logged outcomes by repository.", "llrcccccc",
           "Language & Repository & Tasks & " + " & ".join(map(_tex, ALL_CONDITIONS)), repos,
           r"Cells show F2P count / P2F count / evaluated tasks. A zero denominator means no evaluations.")

    def exact_p(test):
        if not test["n"]:
            return "--"
        value = test["p_exact"]
        if 0 < value < 0.001:
            mantissa, exponent = f"{value:.3e}".split("e")
            return "$" + rf"{mantissa}\times 10^{{{int(exponent)}}}$"
        return f"{value:.5g}"

    rows = []
    for g in groups:
        if g["scope"] == "repo":
            continue
        for comparison in g["comparisons"]:
            a, b = comparison["a"], comparison["b"]
            if g["scope"] == "language" and (a, b) != ("C1", "C4_c1"):
                continue
            if rows:
                rows.append(r"\addlinespace[2pt]")
            for metric, label in zip(METRICS, ("F2P", "P2F", r"Prec.$^\dagger$")):
                effect = comparison[metric]
                test = effect["mcnemar"]
                lo, hi = effect["ci95"]
                rows.append(row(
                    names.get(g["language"], _tex(g["language"])) if metric == "f2p" else "",
                    _tex(a) if metric == "f2p" else "", _tex(b) if metric == "f2p" else "",
                    label, comparison["n_paired"], pct(effect["delta_b_minus_a"]),
                    f"[{pct(lo)}, {pct(hi)}]" if lo is not None else "--",
                    test["n"], f"{test['a_only']}/{test['b_only']}", exact_p(test),
                ))
    _table(out, "significance", "Paired contrasts and language-specific effects of filtering C1.", "llllrrrrrr",
           r"Group & A & B & Metric & $n$ & $\Delta$ (pp) & 95\% CI (pp) & $n_t$ & A/B only & Exact $p$",
           rows, rf"Changes are B minus A over $n$ matched evaluations. "
           rf"Intervals use {resamples:,} paired bootstrap draws and omit undefined ratios. "
           r"Two-sided exact McNemar tests use $n_t$ tasks and the indicated discordant counts. "
           r"Values are unadjusted. $^\dagger$Precision intervals use all matched tasks. "
           r"The corresponding test concerns correctness on jointly flagged tasks only, a different estimand.")


def analyze_merged(root: Path, out: Path, *, seed: int = 42, resamples: int = 10_000,
                   skip_plots: bool = False, mode: str | None = None) -> dict:
    """Generate a paper bundle without touching the original audit or legacy figures."""
    tasks = _read_merged(root)
    for iid, task in tasks.items():
        if mode and any(r.get("mode") != mode for r in task.values()):
            raise ValueError(f"Expected {mode} records for {iid}")
        for child, parent in PARENT_MAP.items():
            if child not in task or parent not in task:
                continue
            c, p = task[child], task[parent]
            skipped = failure_mode(c) == "parent_skipped"
            if not skipped and c.get("eval_status") != "ok":
                continue
            if skipped != (p.get("eval_status") != "ok"):
                raise ValueError(f"Inconsistent parent status for {iid} {child}")
            for field in ("prompt_tokens", "completion_tokens", "token_cost_usd"):
                extra = "filter_" + field
                if extra not in c and not skipped:
                    continue
                expected = 0 if skipped else p[field] + c[extra]
                if (skipped and c.get(extra)) or not math.isclose(c.get(field, 0), expected, abs_tol=1.1e-8):
                    raise ValueError(f"Inconsistent {field} for {iid} {child}")
    subsets = defaultdict(dict)
    subsets["combined", "all", "all"] = tasks
    for iid, d in tasks.items():
        r = next(iter(d.values()))
        lang, repo = r["language"].lower(), r["repo"]
        subsets["language", lang, "all"][iid] = d
        subsets["repo", lang, repo][iid] = d

    groups = []
    for (scope, lang, repo), subset in sorted(subsets.items()):
        groups.append({
            "scope": scope, "language": lang, "repo": repo, "n_tasks": len(subset),
            "conditions": {c: _paper_summary(subset, c) for c in present_conditions(subset)},
            "comparisons": [paired_comparison(subset, a, b, resamples=resamples, seed=seed)
                            for a, b in PAPER_PAIRS],
        })
    _check_summary(root, groups)
    first = next(record for task in tasks.values() for record in task.values())
    report = {
        "model": first.get("model"), "mode": first.get("mode"), "n_tasks": len(tasks),
        "seed": seed, "resamples": resamples,
        "precision_test": "McNemar on jointly flagged tasks only. Delta and CI use both full paired ratios.",
        "diagnostics": "Scored flags take priority. evaluated_diagnostics overlaps the outcome counts.",
        "groups": groups,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "failure_modes.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["scope", "language", "repo", "condition", "n_tasks", *FAILURE_MODES])
        for g in groups:
            for c, s in g["conditions"].items():
                writer.writerow([g["scope"], g["language"], g["repo"], c, s["n_tasks"],
                                 *(s["failure_modes"][name] for name in FAILURE_MODES)])
    _paper_tables(out, groups, resamples)
    if not skip_plots:
        if __package__:
            from .paper_figures import plot_results
        else:
            from paper_figures import plot_results
        plot_results(groups[0]["conditions"], out)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze BlindSpec benchmark logs and generate paper artifacts.")
    parser.add_argument("--input", type=Path, help="Merged run containing summary.csv and logs/merged/all_records.jsonl.")
    parser.add_argument("--seed", type=int, default=42, help="Paired bootstrap RNG seed.")
    parser.add_argument("--logs-dir", type=Path, default=Path("bench/logs/tasks"), help="Directory of per-task *.jsonl logs.")
    parser.add_argument("--out-dir", "--out", type=Path, help="Output directory (paper/generated for merged runs, paper otherwise).")
    parser.add_argument("--mode", default="live", help="Record mode filter (default: 'live'; pass '' for all modes).")
    parser.add_argument("--audit-seed", type=int, default=42, help="RNG seed for blinded audit CSV shuffling.")
    parser.add_argument("--audit-size", type=int, default=0, help="Max rows in audit_sample.csv (0 = include all judged failing tests).")
    parser.add_argument("--price-input-per-1m", type=float, default=None, help="Optional input $/1M token rate for projected USD cost.")
    parser.add_argument("--price-output-per-1m", type=float, default=None, help="Optional output $/1M token rate for projected USD cost.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip matplotlib figure rendering.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.out_dir is None:
        args.out_dir = Path("paper/generated" if args.input else "paper")
    mode = args.mode or None
    try:
        if args.input:
            report = analyze_merged(args.input, args.out_dir, seed=args.seed, skip_plots=args.skip_plots, mode=mode)
            print(f"Analyzed {report['n_tasks']} tasks in {len(report['groups'])} groups -> {args.out_dir}")
            return 0
        bundle = analyze(
            logs_dir=args.logs_dir,
            out_dir=args.out_dir,
            mode=mode,
            audit_seed=args.audit_seed,
            audit_size=args.audit_size,
            price_input_per_1m=args.price_input_per_1m,
            price_output_per_1m=args.price_output_per_1m,
            skip_plots=args.skip_plots,
        )
    except Exception as exc:
        print(f"[analyze_results] Error: {exc}", file=sys.stderr)
        return 1

    print(f"Analyzed {bundle['meta']['n_tasks']} tasks from {args.logs_dir} -> {args.out_dir}")
    print(f"Suite-Rescue (C3 -> C4_prop): {len(bundle['suite_rescues']['C3_to_C4_prop'])} tasks")
    print(f"Blinded audit rows: {bundle['audit']['n_sampled']} (seed={bundle['audit']['seed']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
