#!/usr/bin/env python3
"""Evaluate four test-generation conditions on BlindSpec's Python & TypeScript slices.

Conditions (all evaluated on the same --model):
  - C1: Code-Aware (full buggy patch + spec)
  - C2: Blind Unit (MaskedContract only; no implementation bodies)
  - C3: Blind Unit + Property (MaskedContract + Hypothesis / fast-check)
  - C4: C3 + Spec-Ambiguity Filter (paired ablation reusing C3 candidate tests,
        emitting VerifiedFailure objects validated against contracts/schema.json
        with verbatim spec_quote verification; only CONFIRMED_BUG is reported)

Metrics logged per task in bench/logs/tasks/<instance_id>.jsonl and aggregated in
bench/summary.csv:
  - F2P (bug catch rate): fraction of evaluated tasks where at least one reported
    test fails on the buggy commit (base_commit).
  - P2F (false-positive rate): fraction of evaluated tasks where at least one
    reported test falsely fails on the fixed commit (base_commit + gold patch).
  - avg_runtime_s: mean wall-clock seconds per task-condition evaluation.
  - token cost: prompt/completion token counts and USD cost using configured rates.

In --dry-run mode, no LLM API calls or sandbox executions occur. The runner still
loads real tasks, builds real tree-sitter MaskedContracts, validates every
MaskedContract and VerifiedFailure against contracts/schema.json, audits prompts
for leakage, estimates prompt token counts, syntax-checks stub tests, logs per-task
JSONL, and writes bench/summary.csv with F2P/P2F explicitly marked N/A.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow running both as `python bench/run_eval.py` and as a module.
BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import filter as bs_filter  # noqa: E402
from src import generator as bs_generator  # noqa: E402
from masking import (  # noqa: E402
    MaskResult,
    audit_prompt_leakage,
    build_masked_contracts,
    check_generated_syntax,
    extract_first_spec_quote,
    load_schema,
    reverse_unified_diff,
    validate_masked_contract,
    validate_verified_failure,
    verify_spec_quote,
)
from constants import (  # noqa: E402
    ALL_CONDITIONS,
    C4_CONDITIONS,
    C4_PARENT,
    CONDITION_ALIASES,
    CONDITION_LABELS,
    SUMMARY_COLUMNS,
)
from sandbox_runner import DEFAULT_CACHE_DIR, read_files_from_cache  # noqa: E402

DEFAULT_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
}

CODE_FENCE_RE = re.compile(r"```(?:python|py|typescript|ts|tsx|json)?\s*\n(.*?)```", re.DOTALL)
_PYTEST_FAIL_LINE_RE = re.compile(
    r"^(?:FAILED|ERROR)\s+(?:\S+?::)?([A-Za-z_][A-Za-z0-9_.:[\]-]*)"
)
_PYTEST_HEADER_RE = re.compile(r"^_{3,}\s+([A-Za-z_][A-Za-z0-9_.]*)(?:\[[^\]]*\])?\s+_{3,}$")
_PARAM_SUFFIX_RE = re.compile(r"\[.*\]$")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4) if text else 0


def compute_cost(
    prompt_tokens: int,
    completion_tokens: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> float:
    return (
        (prompt_tokens / 1_000_000.0) * input_price_per_1m
        + (completion_tokens / 1_000_000.0) * output_price_per_1m
    )


def load_task_ids_file(path: Path) -> list[str]:
    """Read newline-delimited instance_ids, ignoring blank lines and # comments."""
    ids: list[str] = []
    seen: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line not in seen:
            seen.add(line)
            ids.append(line)
    return ids


def load_tasks(
    data_dir: Path,
    languages: list[str],
    limit: int | None,
    task_ids_file: Path | None = None,
) -> list[dict[str, Any]]:
    by_lang: dict[str, list[dict[str, Any]]] = {}
    file_map = {
        "python": data_dir / "python_slice.jsonl",
        "typescript": data_dir / "typescript_slice.jsonl",
    }
    for lang in languages:
        path = file_map.get(lang)
        if path is None or not path.exists():
            raise FileNotFoundError(
                f"Missing dataset slice for '{lang}': {path}. Run bench/download_data.py first."
            )
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        by_lang[lang] = rows

    # Interleave across requested languages so small --limit exercises all selected languages.
    interleaved: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_lang.values()), default=0)
    for idx in range(max_len):
        for lang in languages:
            if idx < len(by_lang[lang]):
                interleaved.append(by_lang[lang][idx])

    if task_ids_file is not None:
        ordered_ids = load_task_ids_file(task_ids_file)
        by_id = {str(task["instance_id"]): task for task in interleaved}
        interleaved = [by_id[iid] for iid in ordered_ids if iid in by_id]

    if limit is not None:
        return interleaved[: max(0, limit)]
    return interleaved


def shard_tasks(
    tasks: list[dict[str, Any]],
    shard_index: int,
    num_shards: int,
) -> list[dict[str, Any]]:
    """Deterministically partition tasks across `num_shards` balancing languages and repos.

    Groups by language (preserving order) and deals round-robin with a running
    shard cursor so even shard counts (e.g. 10) never collide with 2-language
    interleaving and total shard sizes differ by at most 1.
    """
    if num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {num_shards}.")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(
            f"--shard-index must satisfy 0 <= shard_index < {num_shards}, got {shard_index}."
        )
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        lang = str(task.get("language") or "unknown").lower()
        by_lang.setdefault(lang, []).append(task)

    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    cursor = 0
    for lang_tasks in by_lang.values():
        for task in lang_tasks:
            buckets[cursor % num_shards].append(task)
            cursor += 1
    return buckets[shard_index]


def build_prompt_for_condition(
    condition: str,
    task: dict[str, Any],
    mask_results: list[MaskResult],
    c3_test_code: str = "",
    c3_failure_summary: str = "",
    full_sources: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for the given condition."""
    language = task["language"]
    contracts = [mr.contract for mr in mask_results]
    spec_text = str(task.get("problem_statement") or "").strip()
    ts_note = (
        " Import { describe, it, expect } from 'vitest'. Use repository-root relative imports. "
        + bs_generator.TS_REACT_GUIDANCE
        if language == "typescript" else ""
    )

    if condition == "C1":
        framework = "pytest" if language == "python" else "vitest"
        norm_sources = (
            {k.replace("\\", "/").lstrip("/"): v for k, v in full_sources.items()}
            if full_sources
            else {}
        )
        matched_files = [
            (c["file_path"], norm_sources[c["file_path"]])
            for c in contracts
            if c["file_path"] in norm_sources
        ]
        if matched_files:
            # Fair scope parity with C2/C3: full unmasked buggy source files, not a localized diff hunk.
            system = (
                "You are a software testing engineer. Write executable regression unit tests "
                "that expose the bug described by the specification using the provided full source file(s)."
            )
            file_blocks = "\n\n".join(
                f"### `{fp}`\n```{language}\n{src}\n```" for fp, src in matched_files
            )
            symbols = [s for c in contracts for s in c["changed_symbols"]]
            symbols_line = f"Changed symbols: {', '.join(symbols)}\n\n" if symbols else ""
            ts_root_note = (
                "The test file runs from the repository root, so keep all relative imports "
                "repo-root relative (e.g., './src/...' or './packages/...').\n\n"
                if language == "typescript"
                else ""
            )
            user = (
                f"Language: {language} ({framework})\n"
                f"Task ID: {task['instance_id']}\n"
                f"Repository: {task['repo']}\n\n"
                f"{symbols_line}"
                f"{ts_root_note}"
                f"## Specification\n{spec_text}\n\n"
                f"## Full Buggy Source Files\n{file_blocks}\n\n"
                "Return ONLY a single runnable test file inside a fenced code block."
            )
            return system + ts_note, user

        buggy_diff = reverse_unified_diff(str(task.get("patch") or ""))
        system = (
            "You are a software testing engineer. Write executable regression unit tests "
            "that expose the bug described by the specification using the provided buggy diff."
        )
        user = (
            f"Language: {language} ({framework})\n"
            f"Task ID: {task['instance_id']}\n"
            f"Repository: {task['repo']}\n\n"
            f"## Specification\n{spec_text}\n\n"
            f"## Buggy Unified Diff\n```diff\n{buggy_diff}\n```\n\n"
            "Return ONLY a single runnable test file inside a fenced code block."
        )
        return system + ts_note, user

    if condition in ("C2", "C3"):
        mode = "unit" if condition == "C2" else "property"
        if contracts:
            system, gen_user = bs_generator.build_generation_prompts(contracts[0], mode=mode)
            if len(contracts) == 1:
                user = f"Task ID: {task['instance_id']}\n{gen_user}"
            else:
                user = (
                    f"Language: {language}\n"
                    f"Task ID: {task['instance_id']}\n\n"
                    f"## MaskedContract JSON\n```json\n{json.dumps(contracts, indent=2)}\n```\n\n"
                    f"Return ONLY a single runnable {language} test file inside a fenced code block."
                )
            return system, user
        framework = "pytest" if language == "python" else "vitest"
        pbt_note = (
            "unit tests ONLY; no property-based libraries"
            if mode == "unit"
            else ("Hypothesis (@given, strategies)" if language == "python" else "fast-check (import * as fc, await fc.assert(fc.property(...)))")
        )
        system = (
            "You are a specification-based (blind) testing engineer. You do NOT have access "
            "to implementation bodies. Using ONLY the MaskedContract JSON below, write "
            f"tests ({pbt_note}) verifying the specification."
        )
        user = (
            f"Language: {language} ({framework})\n"
            f"Task ID: {task['instance_id']}\n\n"
            f"## MaskedContract JSON\n```json\n{json.dumps(contracts, indent=2)}\n```\n\n"
            "Return ONLY a single runnable test file inside a fenced code block."
        )
        return system + ts_note, user

    if condition in C4_CONDITIONS:
        masked_joined = "\n\n".join(c.get("masked_source", "") for c in contracts)
        system, user = bs_filter.build_judge_prompts(
            spec_text,
            masked_joined,
            c3_test_code,
            c3_failure_summary,
        )
        return system, user

    raise ValueError(f"Unsupported condition: {condition}")


def extract_code_block(text: str, language: str = "python") -> str:
    return bs_generator.extract_code_block(text, language)


def call_llm(
    provider: str,
    api_base: str | None,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: int = 120,
) -> tuple[str, int, int]:
    """Delegate LLM invocation with token accounting to src.generator."""
    return bs_generator.call_llm_with_usage(
        system_prompt,
        user_prompt,
        provider=provider,
        model=model,
        api_base=api_base,
        temperature=0.0,
        timeout=float(timeout),
    )


def _is_pytest_fixture(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr == "fixture":
            return True
        if isinstance(dec, ast.Name) and dec.id == "fixture":
            return True
        if isinstance(dec, ast.Call):
            func = dec.func
            if (isinstance(func, ast.Attribute) and func.attr == "fixture") or (
                isinstance(func, ast.Name) and func.id == "fixture"
            ):
                return True
    return False


def _defined_python_test_names(test_code: str) -> dict[str, str]:
    """Map test identifier keys ('test_foo', 'TestCls.test_bar', 'test_bar') to canonical names."""
    mapping: dict[str, str] = {}
    if not test_code.strip():
        return mapping
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return mapping
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_") and not _is_pytest_fixture(node):
                mapping[node.name] = node.name
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for child in node.body:
                if (
                    isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.name.startswith("test_")
                    and not _is_pytest_fixture(child)
                ):
                    qual = f"{node.name}.{child.name}"
                    mapping[qual] = qual
                    mapping.setdefault(child.name, qual)
    return mapping


def parse_failing_test_cases(
    buggy_out: str,
    test_code: str,
    changed_symbols: list[str],
    language: str = "python",
) -> list[bs_filter.TestCaseFailure]:
    """Parse per-test failures from sandbox output and hydrate symbol/test_code/counterexample."""
    cases: list[bs_filter.TestCaseFailure] = []
    if language == "python":
        defined = _defined_python_test_names(test_code)
        # Split pytest FAILURES section headers so each test gets its own traceback snippet.
        sections: dict[str, str] = {}
        current_name: str | None = None
        current_lines: list[str] = []
        for raw_line in (buggy_out or "").splitlines():
            hm = _PYTEST_HEADER_RE.match(raw_line.strip())
            if hm:
                if current_name is not None:
                    sections.setdefault(current_name, "\n".join(current_lines))
                current_name = _PARAM_SUFFIX_RE.sub("", hm.group(1)).replace("::", ".")
                current_lines = []
                continue
            if raw_line.startswith("=== ") and current_name is not None:
                sections.setdefault(current_name, "\n".join(current_lines))
                current_name = None
                current_lines = []
                continue
            if current_name is not None:
                current_lines.append(raw_line)
        if current_name is not None:
            sections.setdefault(current_name, "\n".join(current_lines))

        ordered_names: list[tuple[str, str]] = []  # (raw_name_with_param, canonical_name)
        seen_canon: set[str] = set()
        for raw_line in (buggy_out or "").splitlines():
            fm = _PYTEST_FAIL_LINE_RE.match(raw_line.strip())
            if not fm:
                continue
            raw_node = fm.group(1).replace("::", ".")
            base_node = _PARAM_SUFFIX_RE.sub("", raw_node)
            canon = defined.get(base_node) or defined.get(base_node.split(".")[-1])
            if canon and canon not in seen_canon:
                seen_canon.add(canon)
                ordered_names.append((raw_node, canon))

        if not ordered_names:
            for sec_name in sections:
                canon = defined.get(sec_name) or defined.get(sec_name.split(".")[-1])
                if canon and canon not in seen_canon:
                    seen_canon.add(canon)
                    ordered_names.append((sec_name, canon))

        if not ordered_names and defined:
            # Fallback: if sandbox output didn't list individual nodes cleanly, include whole file once.
            default_sym = changed_symbols[0] if changed_symbols else "unknown"
            ce = bs_filter.extract_counterexample(buggy_out, language="python")
            return [
                bs_filter.TestCaseFailure(
                    test_name="<suite>",
                    symbol=default_sym,
                    failing_test=test_code,
                    shrunk_counterexample=ce,
                    error_kind="failure",
                    raw_message=(buggy_out or "")[:1000],
                )
            ]

        for raw_node, canon in ordered_names:
            snippet = bs_filter.extract_failing_test_source(test_code, canon, language="python")
            sec_text = (
                sections.get(canon)
                or sections.get(canon.split(".")[-1])
                or buggy_out
            )
            ce = bs_filter.extract_counterexample(
                sec_text,
                language="python",
                test_name=raw_node,
                failing_test=snippet,
            )
            sym = bs_filter.infer_symbol(canon, snippet, changed_symbols)
            cases.append(
                bs_filter.TestCaseFailure(
                    test_name=canon,
                    symbol=sym,
                    failing_test=snippet,
                    shrunk_counterexample=ce,
                    error_kind="failure",
                    raw_message=sec_text[:1000],
                )
            )
        return cases

    # TypeScript fallback: single suite-level failure case.
    default_sym = changed_symbols[0] if changed_symbols else "unknown"
    ce = bs_filter.extract_counterexample(buggy_out, language="typescript")
    return [
        bs_filter.TestCaseFailure(
            test_name="<suite>",
            symbol=default_sym,
            failing_test=test_code,
            shrunk_counterexample=ce,
            error_kind="failure",
            raw_message=(buggy_out or "")[:1000],
        )
    ]


def filter_python_test_file(test_code: str, keep_names: set[str]) -> str:
    """Build a runnable Python test file keeping ONLY test functions/methods in keep_names.

    Preserves all imports, constants, helpers, models, and fixtures verbatim.
    """
    if not keep_names:
        return ""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return test_code

    lines = test_code.splitlines(keepends=True)
    drop_ranges: list[tuple[int, int]] = []  # 1-based inclusive line numbers

    def node_span(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> tuple[int, int]:
        start = node.lineno
        if node.decorator_list:
            start = min(start, *(d.lineno for d in node.decorator_list))
        end = getattr(node, "end_lineno", None) or node.lineno
        return start, end

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_") and not _is_pytest_fixture(node):
                if node.name not in keep_names:
                    drop_ranges.append(node_span(node))
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            test_methods = [
                c
                for c in node.body
                if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))
                and c.name.startswith("test_")
                and not _is_pytest_fixture(c)
            ]
            kept_methods = [
                m
                for m in test_methods
                if f"{node.name}.{m.name}" in keep_names or m.name in keep_names
            ]
            if test_methods and not kept_methods:
                drop_ranges.append(node_span(node))
            else:
                for m in test_methods:
                    if m not in kept_methods:
                        drop_ranges.append(node_span(m))

    if not drop_ranges:
        return test_code

    drop_lines: set[int] = set()
    for start, end in drop_ranges:
        drop_lines.update(range(start, end + 1))

    filtered = "".join(line for idx, line in enumerate(lines, start=1) if idx not in drop_lines)
    try:
        ast.parse(filtered)
    except SyntaxError:
        return test_code
    return filtered


def compute_f2p_p2f(buggy_status: str, fixed_status: str) -> tuple[bool, bool]:
    """Return (true_f2p, fp): true bug catch requires buggy==fail AND fixed==pass."""
    true_f2p = (buggy_status == "fail") and (fixed_status == "pass")
    fp = fixed_status == "fail"
    return true_f2p, fp


def build_dry_run_stub_test(condition: str, task: dict[str, Any], symbol: str) -> str:
    """Synthesize a syntax-valid placeholder test stub for --dry-run verification only."""
    safe_sym = re.sub(r"[^A-Za-z0-9_]", "_", symbol) or "target"
    if task["language"] == "python":
        if condition in ("C3", "C4_prop"):
            return (
                "from hypothesis import given, strategies as st\n\n"
                f"def test_{safe_sym}_unit_stub():\n"
                "    # Dry-run stub: no LLM call or repo execution performed.\n"
                "    assert True\n\n"
                "@given(st.text())\n"
                f"def test_{safe_sym}_property_stub(value):\n"
                "    assert isinstance(value, str)\n"
            )
        return (
            f"def test_{safe_sym}_unit_stub():\n"
            "    # Dry-run stub: no LLM call or repo execution performed.\n"
            "    assert True\n"
        )
    if condition in ("C3", "C4_prop"):
        return (
            'import fc from "fast-check";\n'
            f'test("{safe_sym} unit stub", () => {{\n'
            "  // Dry-run stub: no LLM call or repo execution performed.\n"
            "  expect(true).toBe(true);\n"
            "});\n"
            f'test("{safe_sym} property stub", () => {{\n'
            "  fc.assert(fc.property(fc.string(), (value) => typeof value === \"string\"));\n"
            "});\n"
        )
    return (
        f'test("{safe_sym} unit stub", () => {{\n'
        "  // Dry-run stub: no LLM call or repo execution performed.\n"
        "  expect(true).toBe(true);\n"
        "});\n"
    )


def run_sandbox_check(
    sandbox_cmd: str,
    task: dict[str, Any],
    test_code: str,
    side: str,
) -> tuple[str, str]:
    """Execute generated test code against buggy or fixed commit via --sandbox-cmd.

    Parses structured JSON stdout `{status: "pass"|"fail"|"error", stdout, stderr, runtime_s}`
    when emitted by `bench/sandbox_runner.py`, falling back to exit codes for custom runners
    (0=pass, 1=fail, other=error).
    """
    ext = ".py" if task["language"] == "python" else ".test.ts"
    with tempfile.TemporaryDirectory(prefix="blindspec_eval_") as tmp:
        tmp_path = Path(tmp)
        task_json = tmp_path / "task.json"
        test_file = tmp_path / f"generated{ext}"
        task_json.write_text(json.dumps(task), encoding="utf-8")
        test_file.write_text(test_code, encoding="utf-8")
        cmd = sandbox_cmd.format(
            task_json=str(task_json),
            test_file=str(test_file),
            side=side,
            language=task["language"],
        )
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        raw_stdout = (proc.stdout or "").strip()
        raw_stderr = (proc.stderr or "").strip()
        try:
            payload = json.loads(raw_stdout.splitlines()[-1]) if raw_stdout else None
        except json.JSONDecodeError:
            payload = None

        if isinstance(payload, dict) and payload.get("status") in {"pass", "fail", "error"}:
            status = str(payload["status"])
            combined = "\n".join(
                part for part in (str(payload.get("stdout", "")), str(payload.get("stderr", ""))) if part
            ).strip()
            return status, combined[:4000]

        output = (raw_stdout + "\n" + raw_stderr).strip()
        if proc.returncode == 0:
            return "pass", output[:4000]
        if proc.returncode == 1:
            return "fail", output[:4000]
        return "error", output[:4000]


def load_completed_keys(log_dir: Path, *, mode: str = "live") -> set[tuple[str, str]]:
    """Return (instance_id, condition) pairs already completed in the SAME mode.

    Never reuses `dry_run` entries when running in `live` mode.
    """
    completed: set[tuple[str, str]] = set()
    tasks_dir = log_dir / "tasks"
    if not tasks_dir.exists():
        return completed
    expected_status = "ok" if mode == "live" else "dry_run"
    for path in tasks_dir.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("mode") == mode and rec.get("eval_status") == expected_status:
                completed.add((str(rec.get("instance_id")), str(rec.get("condition"))))
    return completed


def _is_repairable_error(error_text: str) -> bool:
    """Return True if a sandbox error looks like a test syntax/import/collection mistake."""
    if not error_text:
        return False
    markers = (
        "SyntaxError",
        "IndentationError",
        "ImportError",
        "ModuleNotFoundError",
        "Failed to resolve import",
        "Cannot find module",
        "Cannot find package",
        "Failed to parse source for import analysis",
        "NameError",
        "ERROR collecting",
        "AttributeError",
        "TypeError",
        "ImproperlyConfigured",
    )
    return any(marker in error_text for marker in markers)


def _generate_with_repair(
    *,
    condition: str,
    provider: str,
    api_base: str | None,
    model: str,
    sys_prompt: str,
    user_prompt: str,
    task: dict[str, Any],
    contracts: list[dict[str, Any]],
    lang: str,
    is_tsx: bool,
    sandbox_cmd: str,
    max_retries: int = 2,
) -> tuple[str, bool, str, str, str, str, int, int, int]:
    """Generate test code, auto-repairing syntax/import/collection errors up to max_retries.

    Returns (test_code, syntax_ok, buggy_status, buggy_out, fixed_status, fixed_out,
             prompt_tokens, completion_tokens, repair_attempts).
    """
    total_pt = 0
    total_ct = 0
    repair_attempts = 0
    cur_sys = sys_prompt
    cur_user = user_prompt
    test_code = ""
    test_syntax_ok = False
    buggy_status = "error"
    buggy_out = ""
    fixed_status = "error"
    fixed_out = ""

    for attempt in range(max_retries + 1):
        raw_resp, pt, ct = call_llm(provider, api_base, model, cur_sys, cur_user)
        total_pt += pt
        total_ct += ct
        test_code = extract_code_block(raw_resp, lang)
        test_syntax_ok = check_generated_syntax(test_code, lang, is_tsx=is_tsx)

        if not test_syntax_ok:
            err_msg = f"SyntaxError: generated {lang} test failed tree-sitter syntax validation."
            if lang == "python":
                try:
                    compile(test_code, "<generated_test>", "exec")
                except SyntaxError as exc:
                    err_msg = f"SyntaxError: {exc.msg} (line {exc.lineno}, col {exc.offset})"
            if attempt >= max_retries:
                buggy_status, buggy_out = "error", err_msg
                fixed_status, fixed_out = "error", err_msg
                break
            repair_attempts += 1
            cur_sys = (
                f"{sys_prompt}\n\n"
                "Repair ONLY the syntax or import error in the previous test file while "
                "preserving all assertions and coverage. Return ONLY a single code block."
            )
            cur_user = (
                f"{user_prompt}\n\n"
                f"Previous generated tests:\n```{lang}\n{test_code}\n```\n\n"
                f"Error to fix:\n{err_msg}"
            )
            continue

        buggy_status, buggy_out = run_sandbox_check(sandbox_cmd, task, test_code, side="buggy")
        fixed_status, fixed_out = run_sandbox_check(sandbox_cmd, task, test_code, side="fixed")

        if buggy_status != "error" and fixed_status != "error":
            break

        combined_err = buggy_out if buggy_status == "error" else fixed_out
        if attempt >= max_retries or not _is_repairable_error(combined_err):
            break

        repair_attempts += 1
        safe_err = combined_err[:2000]
        if condition in ("C2", "C3") and contracts:
            cur_sys, cur_user = bs_generator.build_repair_prompts(
                contracts[0],
                test_code,
                safe_err,
                mode="unit" if condition == "C2" else "property",
            )
        else:
            cur_sys = (
                f"{sys_prompt}\n\n"
                "Repair ONLY the syntax, import, or setup error in the previous test file "
                "while preserving assertions. Return ONLY a single code block."
            )
            cur_user = (
                f"{user_prompt}\n\n"
                f"Previous generated tests:\n```{lang}\n{test_code}\n```\n\n"
                f"Error to fix:\n{safe_err}"
            )

    return (
        test_code,
        test_syntax_ok,
        buggy_status,
        buggy_out,
        fixed_status,
        fixed_out,
        total_pt,
        total_ct,
        repair_attempts,
    )


def load_upstream_state(
    log_dir: Path,
    instance_id: str,
    parent_cond: str,
    *,
    mode: str = "live",
) -> tuple[dict[str, Any] | None, str]:
    """Load persisted upstream parent state (C1 for C4_c1, C2 for C4_unit, C3 for C4_prop) from JSONL logs.

    Returns (state_dict_or_None, error_reason).
    """
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", instance_id)
    path = log_dir / "tasks" / f"{safe_id}.jsonl"
    if not path.is_file():
        return None, f"No log file found for {instance_id} to reuse {parent_cond}."

    latest_rec: dict[str, Any] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            rec.get("condition") == parent_cond
            and rec.get("mode") == mode
            and rec.get("eval_status") == "ok"
        ):
            latest_rec = rec

    if latest_rec is None:
        return None, f"No completed {mode} {parent_cond} record found for {instance_id}."

    buggy_status = latest_rec.get("buggy_status")
    fixed_status = latest_rec.get("fixed_status")
    if buggy_status not in ("pass", "fail") or fixed_status not in ("pass", "fail"):
        return None, f"Upstream {parent_cond} record for {instance_id} lacks valid buggy_status/fixed_status."

    test_code = latest_rec.get("test_code")
    buggy_out = latest_rec.get("buggy_out")
    if buggy_status == "fail" and (not isinstance(test_code, str) or not test_code.strip() or not isinstance(buggy_out, str)):
        return (
            None,
            f"Upstream {parent_cond} record for {instance_id} lacks persisted test_code/buggy_out; "
            f"re-run {parent_cond} once with the updated runner to enable --reuse-upstream.",
        )

    return (
        {
            "test_code": test_code if isinstance(test_code, str) else "",
            "buggy_status": buggy_status,
            "fixed_status": fixed_status,
            "buggy_out": buggy_out if isinstance(buggy_out, str) else "",
            "fixed_out": str(latest_rec.get("fixed_out") or ""),
            "failure_summary": (
                str(buggy_out or "")
                if buggy_status == "fail"
                else (str(latest_rec.get("fixed_out") or "") if fixed_status == "fail" else "ALL_PASSED")
            ),
            "prompt_tokens": int(latest_rec.get("prompt_tokens", 0)),
            "completion_tokens": int(latest_rec.get("completion_tokens", 0)),
            "est_prompt_tokens": int(latest_rec.get("estimated_prompt_tokens", 0)),
        },
        "",
    )


def append_task_log(log_dir: Path, instance_id: str, record: dict[str, Any]) -> Path:
    tasks_dir = log_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", instance_id)
    path = tasks_dir / f"{safe_id}.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def collect_latest_records(
    log_dir: Path,
    task_ids: set[str],
    conditions: list[str],
    *,
    mode: str | None = None,
) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    tasks_dir = log_dir / "tasks"
    if not tasks_dir.exists():
        return []
    cond_set = set(conditions)
    for path in sorted(tasks_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if mode is not None and rec.get("mode") != mode:
                continue
            key = (str(rec.get("instance_id")), str(rec.get("condition")))
            if key[0] in task_ids and key[1] in cond_set:
                latest[key] = rec
    return list(latest.values())


def write_summary_csv(
    summary_path: Path,
    records: list[dict[str, Any]],
    conditions: list[str],
    mode: str,
    model: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cond in conditions:
        group = [r for r in records if r.get("condition") == cond]
        if not group:
            continue
        evaluated = [r for r in group if r.get("eval_status") == "ok"]
        n_tasks = len(group)
        n_eval = len(evaluated)
        if n_eval > 0:
            f2p_vals = [1.0 if r.get("f2p_catch") else 0.0 for r in evaluated if r.get("f2p_catch") is not None]
            p2f_vals = [
                1.0 if r.get("p2f_false_positive") else 0.0
                for r in evaluated
                if r.get("p2f_false_positive") is not None
            ]
            f2p_count = sum(f2p_vals)
            fp_count = sum(p2f_vals)
            f2p_rate = f"{f2p_count / len(f2p_vals):.4f}" if f2p_vals else "N/A"
            p2f_rate = f"{fp_count / len(p2f_vals):.4f}" if p2f_vals else "N/A"
            precision = (
                f"{f2p_count / (f2p_count + fp_count):.4f}"
                if (f2p_count + fp_count) > 0
                else "N/A"
            )
        else:
            f2p_rate = "N/A"
            p2f_rate = "N/A"
            precision = "N/A"

        avg_runtime = sum(float(r.get("runtime_s", 0.0)) for r in group) / n_tasks
        total_pt = sum(int(r.get("prompt_tokens", 0)) for r in group)
        total_ct = sum(int(r.get("completion_tokens", 0)) for r in group)
        avg_est_pt = sum(int(r.get("estimated_prompt_tokens", 0)) for r in group) / n_tasks
        total_cost = sum(float(r.get("token_cost_usd", 0.0)) for r in group)
        avg_cost = total_cost / n_tasks
        schema_valid = sum(1 for r in group if r.get("schema_valid")) / n_tasks
        leak_pass = sum(1 for r in group if r.get("leak_check_passed")) / n_tasks

        rows.append(
            {
                "condition": CONDITION_LABELS[cond],
                "mode": mode,
                "model": model,
                "n_tasks": n_tasks,
                "n_evaluated": n_eval,
                "f2p_rate": f2p_rate,
                "p2f_rate": p2f_rate,
                "precision": precision,
                "avg_runtime_s": f"{avg_runtime:.4f}",
                "total_prompt_tokens": total_pt,
                "total_completion_tokens": total_ct,
                "avg_estimated_prompt_tokens": f"{avg_est_pt:.1f}",
                "avg_token_cost_usd": f"{avg_cost:.6f}",
                "total_token_cost_usd": f"{total_cost:.6f}",
                "schema_valid_rate": f"{schema_valid:.4f}",
                "leak_check_pass_rate": f"{leak_pass:.4f}",
            }
        )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run BlindSpec 4-condition benchmark evaluation (C1-C4)."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N interleaved tasks across selected languages.",
    )
    parser.add_argument(
        "--task-ids-file",
        type=Path,
        default=None,
        help="Optional path to a newline-delimited list of instance_ids to evaluate.",
    )
    parser.add_argument(
        "--languages",
        type=str,
        default="python,typescript",
        help="Comma-separated languages to evaluate (default: python,typescript).",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default="C1,C2,C3,C4_c1,C4_unit,C4_prop",
        help="Comma-separated conditions to evaluate (default: C1,C2,C3,C4_c1,C4_unit,C4_prop).",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="0-based shard index K (requires --num-shards N, with 0 <= K < N).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=None,
        help="Total number of parallel shards N to split loaded tasks across.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model ID shared across all conditions (default: 'dry-run' in --dry-run else provider default).",
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "openai", "anthropic", "openai-compatible", "groq", "openrouter", "deepseek"),
        default=None,
        help=(
            "LLM API provider (gemini, openai, anthropic, or OpenAI-compatible: "
            "openai-compatible/groq/openrouter/deepseek via OPENAI_BASE_URL or provider *_BASE_URL)."
        ),
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="Base URL for LLM API (default: provider standard endpoint or OPENAI_BASE_URL).",
    )
    parser.add_argument(
        "--input-price-per-1m",
        type=float,
        default=None,
        help="USD per 1M prompt tokens (overrides default table).",
    )
    parser.add_argument(
        "--output-price-per-1m",
        type=float,
        default=None,
        help="USD per 1M completion tokens (overrides default table).",
    )
    parser.add_argument(
        "--sandbox-cmd",
        type=str,
        default=None,
        help=(
            "Command template executing generated test code against buggy/fixed repo checkouts. "
            "Placeholders: {task_json}, {test_file}, {side}, {language}. Exit 0=PASS, non-zero=FAIL."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=BENCH_DIR / "data",
        help="Directory containing python_slice.jsonl and typescript_slice.jsonl.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=BENCH_DIR / "logs",
        help="Directory for per-task JSONL logs.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=BENCH_DIR / "summary.csv",
        help="Output CSV summary path.",
    )
    parser.add_argument(
        "--schema-path",
        type=Path,
        default=repo_root / "contracts" / "schema.json",
        help="Path to contracts/schema.json.",
    )
    parser.add_argument(
        "--repo-cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Bare git repo cache directory for full-file AST masking (default: bench/.repo_cache).",
    )
    parser.add_argument(
        "--clone-for-masking",
        action="store_true",
        help="Clone missing repos into --repo-cache-dir before masking (auto-enabled in live mode).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run full masking, schema validation, prompt construction, leakage audit, and "
            "syntax checks without calling any LLM API or sandbox (F2P/P2F logged as N/A)."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (instance_id, condition) pairs already logged in --log-dir.",
    )
    parser.add_argument(
        "--reuse-upstream",
        action="store_true",
        help=(
            "Reuse existing live C1/C2/C3 records from --log-dir when running C4_c1/C4_unit/C4_prop "
            "without re-calling the LLM for C1/C2/C3, preserving other conditions in summary.csv."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    languages = [x.strip().lower() for x in args.languages.split(",") if x.strip()]
    raw_conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    conditions: list[str] = []
    for cond in raw_conditions:
        upper = cond.upper()
        canonical = CONDITION_ALIASES.get(upper)
        if canonical is None:
            for ac in ALL_CONDITIONS:
                if ac.upper() == upper:
                    canonical = ac
                    break
        if canonical is None:
            print(f"Error: invalid condition '{cond}'. Choose from {ALL_CONDITIONS}.", file=sys.stderr)
            return 2
        if canonical not in conditions:
            conditions.append(canonical)

    if not args.reuse_upstream:
        for c4_cond, parent_cond in C4_PARENT.items():
            if c4_cond in conditions and parent_cond not in conditions:
                print(
                    f"Error: {c4_cond} is a paired ablation over {parent_cond}; include {parent_cond} in --conditions (or pass --reuse-upstream).",
                    file=sys.stderr,
                )
                return 2

    if (args.shard_index is None) != (args.num_shards is None):
        print(
            "Error: --shard-index and --num-shards must be specified together.",
            file=sys.stderr,
        )
        return 2
    if args.shard_index is not None and args.num_shards is not None:
        if args.num_shards < 1 or args.shard_index < 0 or args.shard_index >= args.num_shards:
            print(
                f"Error: invalid shard specification --shard-index {args.shard_index} "
                f"--num-shards {args.num_shards} (require 0 <= K < N and N >= 1).",
                file=sys.stderr,
            )
            return 2

    mode = "dry_run" if args.dry_run else "live"
    provider = args.provider or os.environ.get("BLINDSPEC_PROVIDER", "").strip().lower()
    if not provider:
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            provider = "gemini"
        elif os.environ.get("GROQ_API_KEY"):
            provider = "groq"
        elif os.environ.get("OPENROUTER_API_KEY"):
            provider = "openrouter"
        elif os.environ.get("DEEPSEEK_API_KEY"):
            provider = "deepseek"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        else:
            provider = "openai"
    model = args.model or (
        "dry-run" if args.dry_run else bs_generator.DEFAULT_MODELS.get(provider, "gpt-4o-mini")
    )
    api_base = args.api_base

    default_in, default_out = DEFAULT_PRICES_PER_1M.get(model, (0.0, 0.0))
    in_price = 0.0 if args.dry_run else (args.input_price_per_1m if args.input_price_per_1m is not None else default_in)
    out_price = 0.0 if args.dry_run else (args.output_price_per_1m if args.output_price_per_1m is not None else default_out)

    if not args.dry_run:
        try:
            bs_generator.resolve_llm_config(provider=provider, model=model)
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if not args.sandbox_cmd:
            print(
                "Error: live mode requires --sandbox-cmd to measure real F2P/P2F (or pass --dry-run).",
                file=sys.stderr,
            )
            return 2

    schema = load_schema(args.schema_path)
    tasks = load_tasks(
        args.data_dir,
        languages=languages,
        limit=args.limit,
        task_ids_file=args.task_ids_file,
    )
    total_before_shard = len(tasks)
    if args.shard_index is not None and args.num_shards is not None:
        tasks = shard_tasks(tasks, args.shard_index, args.num_shards)
        if not tasks:
            print(
                f"Shard {args.shard_index}/{args.num_shards} received 0 of {total_before_shard} tasks; "
                "writing empty summary and exiting cleanly."
            )
            write_summary_csv(args.summary_csv, [], conditions, mode=mode, model=model)
            return 0
    if not tasks:
        print("Error: no tasks loaded.", file=sys.stderr)
        return 1

    # Fresh run overwrites stale task logs for selected tasks only if not resuming or reusing upstream.
    completed = load_completed_keys(args.log_dir, mode=mode) if args.resume else set()
    if not args.resume and not args.reuse_upstream:
        tasks_dir = args.log_dir / "tasks"
        if tasks_dir.exists():
            for task in tasks:
                safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", task["instance_id"])
                p = tasks_dir / f"{safe_id}.jsonl"
                if p.exists():
                    p.unlink()

    shard_label = (
        f", shard={args.shard_index}/{args.num_shards} ({len(tasks)}/{total_before_shard})"
        if args.shard_index is not None and args.num_shards is not None
        else ""
    )
    print(
        f"Running BlindSpec eval: mode={mode}, provider={provider}, model={model}, tasks={len(tasks)}"
        f"{shard_label}, languages={languages}, conditions={conditions}"
    )

    for task in tasks:
        iid = task["instance_id"]
        lang = task["language"]
        spec_text = str(task.get("problem_statement") or "")
        t_mask0 = time.perf_counter()
        target_files = list(task.get("source_files") or [])
        full_sources: dict[str, str] = {}
        if target_files and task.get("repo") and task.get("base_commit"):
            try:
                full_sources = read_files_from_cache(
                    str(task["repo"]),
                    str(task["base_commit"]),
                    target_files,
                    cache_dir=args.repo_cache_dir,
                    clone_if_missing=(args.clone_for_masking or not args.dry_run),
                )
            except Exception as exc:
                print(
                    f"[warn] Could not read full checked-out files for {iid}: {exc}; falling back to hunk masking.",
                    file=sys.stderr,
                )
        mask_results = build_masked_contracts(task, schema, full_sources=full_sources or None)
        mask_time_s = time.perf_counter() - t_mask0
        contracts = [mr.contract for mr in mask_results]
        primary_symbol = contracts[0]["changed_symbols"][0] if contracts[0]["changed_symbols"] else "target"
        mask_modes = sorted({mr.mask_mode for mr in mask_results})

        all_contracts_valid = all(
            len(validate_masked_contract(c, schema)) == 0 for c in contracts
        )
        is_tsx = any(c["file_path"].endswith(".tsx") for c in contracts)

        # Store C1, C2, and C3 artifacts for paired C4_c1 / C4_unit / C4_prop ablations.
        parent_states: dict[str, dict[str, Any]] = {}

        for cond in conditions:
            # In live resume mode, still run parent (C1/C2/C3) if its paired C4 ablation is incomplete.
            skip_for_resume = args.resume and (iid, cond) in completed
            if skip_for_resume:
                for c4_cond, p_cond in C4_PARENT.items():
                    if cond == p_cond and c4_cond in conditions and (iid, c4_cond) not in completed:
                        skip_for_resume = False
                        break
            if skip_for_resume:
                continue

            t0 = time.perf_counter()
            is_blind = cond in ("C2", "C3", *C4_CONDITIONS)
            parent_cond = C4_PARENT.get(cond)
            upstream_err = ""
            if parent_cond:
                if parent_cond not in parent_states and args.reuse_upstream:
                    loaded_state, upstream_err = load_upstream_state(
                        args.log_dir, iid, parent_cond, mode=mode
                    )
                    if loaded_state is not None:
                        parent_states[parent_cond] = loaded_state
                p_state = parent_states.get(parent_cond, {})
            else:
                p_state = {}
            sys_prompt, user_prompt = build_prompt_for_condition(
                cond,
                task,
                mask_results,
                c3_test_code=p_state.get("test_code", ""),
                c3_failure_summary=p_state.get("failure_summary", ""),
                full_sources=full_sources or None,
            )
            full_prompt = sys_prompt + "\n\n" + user_prompt
            est_prompt_tokens = estimate_tokens(full_prompt)
            # For C4 judge prompts, audit only the contract/spec/context inputs —
            # never flag lines from the model's own blind-generated test as test_patch leaks.
            if cond in C4_CONDITIONS:
                masked_joined_audit = "\n\n".join(c.get("masked_source", "") for c in contracts)
                audit_prompt = sys_prompt + "\n\n" + spec_text + "\n\n" + masked_joined_audit
                leak_ok, leak_findings = audit_prompt_leakage(
                    audit_prompt, task, contracts, is_blind=True
                )
            else:
                leak_ok, leak_findings = audit_prompt_leakage(
                    full_prompt, task, contracts, is_blind=is_blind
                )

            schema_errors: list[str] = []
            if not all_contracts_valid:
                schema_errors.append("MaskedContract validation failed")

            verdict: str | None = None
            quote_verified: bool | None = None
            test_syntax_ok = False
            prompt_tokens = 0
            completion_tokens = 0
            filter_prompt_tokens = 0
            filter_completion_tokens = 0
            buggy_status_out: str | None = None
            fixed_status_out: str | None = None
            f2p_catch: bool | None = None
            p2f_fp: bool | None = None
            eval_status = "dry_run" if args.dry_run else "ok"
            error_msg = ""
            test_code = ""
            buggy_out_saved = ""
            fixed_out_saved = ""
            repair_attempts = 0
            n_failing_tests = 0
            n_confirmed_tests = 0
            judge_details: list[dict[str, Any]] = []
            verified_failure_obj: dict[str, Any] | None = None

            if args.dry_run:
                if cond in ("C1", "C2", "C3"):
                    test_code = build_dry_run_stub_test(cond, task, primary_symbol)
                    test_syntax_ok = check_generated_syntax(test_code, lang, is_tsx=is_tsx)
                    if cond in ("C1", "C2", "C3"):
                        parent_states[cond] = {
                            "test_code": test_code,
                            "failure_summary": "DRY_RUN_NO_EXECUTION",
                            "est_prompt_tokens": est_prompt_tokens,
                        }
                else:  # C4_c1 / C4_unit / C4_prop paired dry-run check of VerifiedFailure schema + quote check
                    test_code = p_state.get("test_code", "")
                    test_syntax_ok = check_generated_syntax(test_code, lang, is_tsx=is_tsx)
                    est_prompt_tokens += int(p_state.get("est_prompt_tokens", 0))
                    masked_joined = "\n\n".join(c["masked_source"] for c in contracts)
                    quote = extract_first_spec_quote(spec_text, masked_joined, language=lang)
                    quote_verified = verify_spec_quote(quote, spec_text, masked_joined, language=lang)
                    verified_failure_obj = {
                        "symbol": primary_symbol,
                        "test_code": test_code,
                        "minimal_counterexample": "DRY_RUN_PLACEHOLDER",
                        "verdict": "CONFIRMED_BUG" if quote_verified else "AMBIGUOUS_SPEC",
                        "spec_quote": quote,
                    }
                    vf_errors = validate_verified_failure(verified_failure_obj, schema)
                    schema_errors.extend(vf_errors)
                    verdict = verified_failure_obj["verdict"]
            else:
                try:
                    if cond in ("C1", "C2", "C3"):
                        (
                            test_code,
                            test_syntax_ok,
                            buggy_status,
                            buggy_out,
                            fixed_status,
                            fixed_out,
                            prompt_tokens,
                            completion_tokens,
                            repair_attempts,
                        ) = _generate_with_repair(
                            condition=cond,
                            provider=provider,
                            api_base=api_base,
                            model=model,
                            sys_prompt=sys_prompt,
                            user_prompt=user_prompt,
                            task=task,
                            contracts=contracts,
                            lang=lang,
                            is_tsx=is_tsx,
                            sandbox_cmd=args.sandbox_cmd,
                            max_retries=2,
                        )
                        if buggy_status == "error" or fixed_status == "error":
                            eval_status = "error"
                            buggy_status_out = buggy_status
                            fixed_status_out = fixed_status
                            error_msg = f"sandbox error (buggy={buggy_status}, fixed={fixed_status}): {buggy_out or fixed_out}"[:1000]
                        else:
                            buggy_status_out = buggy_status
                            fixed_status_out = fixed_status
                            buggy_out_saved = buggy_out[:8000]
                            fixed_out_saved = fixed_out[:8000]
                            f2p_catch, p2f_fp = compute_f2p_p2f(buggy_status, fixed_status)
                            if cond in ("C1", "C2", "C3"):
                                parent_states[cond] = {
                                    "test_code": test_code,
                                    "buggy_status": buggy_status,
                                    "fixed_status": fixed_status,
                                    "buggy_out": buggy_out,
                                    "fixed_out": fixed_out,
                                    "failure_summary": (
                                        buggy_out if buggy_status == "fail" else (fixed_out if fixed_status == "fail" else "ALL_PASSED")
                                    ),
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "est_prompt_tokens": est_prompt_tokens,
                                }
                    else:  # C4_c1 / C4_unit / C4_prop: per-test Spec-Ambiguity Filter + filtered re-execution
                        test_code = p_state.get("test_code", "")
                        test_syntax_ok = check_generated_syntax(test_code, lang, is_tsx=is_tsx)
                        prompt_tokens = int(p_state.get("prompt_tokens", 0))
                        completion_tokens = int(p_state.get("completion_tokens", 0))
                        est_prompt_tokens += int(p_state.get("est_prompt_tokens", 0))
                        if not p_state or "buggy_status" not in p_state:
                            eval_status = "error"
                            error_msg = upstream_err or f"{parent_cond} did not complete cleanly; skipping {cond} filter."
                        elif p_state["buggy_status"] == "pass":
                            # No failing test on buggy commit -> nothing reported as a bug.
                            buggy_status_out = "pass"
                            fixed_status_out = "pass"
                            f2p_catch = False
                            p2f_fp = False
                            verdict = None
                        else:
                            all_symbols = [s for c in contracts for s in c["changed_symbols"]]
                            masked_joined = "\n\n".join(c["masked_source"] for c in contracts)
                            failing_cases = parse_failing_test_cases(
                                str(p_state.get("buggy_out", "")),
                                test_code,
                                all_symbols,
                                language=lang,
                            )
                            n_failing_tests = len(failing_cases)
                            judge_sys, judge_usr = bs_filter.build_batch_judge_prompts(
                                spec_text, masked_joined, failing_cases
                            )
                            # Re-audit judge prompt excluding generated test code.
                            audit_judge = judge_sys + "\n\n" + spec_text + "\n\n" + masked_joined
                            leak_ok, leak_findings = audit_prompt_leakage(
                                audit_judge, task, contracts, is_blind=True
                            )
                            est_prompt_tokens = int(p_state.get("est_prompt_tokens", 0)) + estimate_tokens(
                                judge_sys + "\n\n" + judge_usr
                            )
                            raw_resp, filter_prompt_tokens, filter_completion_tokens = call_llm(
                                provider, api_base, model, judge_sys, judge_usr
                            )
                            prompt_tokens += filter_prompt_tokens
                            completion_tokens += filter_completion_tokens
                            parsed_by_id = bs_filter._parse_batch_judge_response(
                                raw_resp, len(failing_cases)
                            )

                            confirmed_names: set[str] = set()
                            verdicts_seen: list[str] = []
                            quotes_ok: list[bool] = []
                            for idx, case in enumerate(failing_cases):
                                in_response = idx in parsed_by_id
                                raw_verdict, raw_quote = parsed_by_id.get(idx, ("AMBIGUOUS_SPEC", ""))
                                q_ok = verify_spec_quote(
                                    raw_quote, spec_text, masked_joined, language=lang
                                )
                                final_verdict = raw_verdict
                                final_quote = " ".join(raw_quote.split()) if q_ok else ""
                                drop_reason = ""
                                if not in_response:
                                    final_verdict = "AMBIGUOUS_SPEC"
                                    final_quote = ""
                                    drop_reason = "missing_from_judge_response"
                                elif final_verdict not in ("CONFIRMED_BUG", "AMBIGUOUS_SPEC", "TEST_ERROR"):
                                    final_verdict = "AMBIGUOUS_SPEC"
                                    final_quote = ""
                                    drop_reason = f"invalid_verdict:{raw_verdict}"
                                elif final_verdict == "CONFIRMED_BUG" and not q_ok:
                                    final_verdict = "AMBIGUOUS_SPEC"
                                    final_quote = ""
                                    drop_reason = "quote_failed_verification"
                                elif final_verdict == "AMBIGUOUS_SPEC":
                                    drop_reason = "judge_said_AMBIGUOUS_SPEC"
                                elif final_verdict == "TEST_ERROR":
                                    drop_reason = "judge_said_TEST_ERROR"
                                # Deterministic hydration of symbol, test_code, and minimal_counterexample.
                                hydrated_vf = {
                                    "symbol": case.symbol,
                                    "test_code": case.failing_test,
                                    "minimal_counterexample": case.shrunk_counterexample,
                                    "verdict": final_verdict,
                                    "spec_quote": final_quote,
                                }
                                vf_errors = validate_verified_failure(hydrated_vf, schema)
                                schema_errors.extend(vf_errors)
                                verdicts_seen.append(hydrated_vf["verdict"])
                                quotes_ok.append(q_ok)
                                judge_details.append(
                                    {
                                        "id": idx,
                                        "test_name": case.test_name,
                                        "symbol": case.symbol,
                                        "raw_verdict": raw_verdict,
                                        "raw_spec_quote": raw_quote,
                                        "quote_verified": q_ok,
                                        "final_verdict": hydrated_vf["verdict"],
                                        "drop_reason": drop_reason,
                                    }
                                )
                                if hydrated_vf["verdict"] == "CONFIRMED_BUG":
                                    confirmed_names.add(case.test_name)

                            n_confirmed_tests = len(confirmed_names)
                            if "CONFIRMED_BUG" in verdicts_seen:
                                verdict = "CONFIRMED_BUG"
                            elif "AMBIGUOUS_SPEC" in verdicts_seen:
                                verdict = "AMBIGUOUS_SPEC"
                            elif verdicts_seen:
                                verdict = "TEST_ERROR"
                            else:
                                verdict = None
                            quote_verified = any(quotes_ok) if quotes_ok else None

                            if not confirmed_names:
                                buggy_status_out = "pass"
                                fixed_status_out = "pass"
                                f2p_catch = False
                                p2f_fp = False
                            else:
                                if lang == "python" and "<suite>" not in confirmed_names:
                                    filtered_code = filter_python_test_file(test_code, confirmed_names)
                                else:
                                    filtered_code = test_code
                                if not filtered_code.strip():
                                    buggy_status_out = "pass"
                                    fixed_status_out = "pass"
                                    f2p_catch = False
                                    p2f_fp = False
                                else:
                                    fb_st, fb_out = run_sandbox_check(
                                        args.sandbox_cmd, task, filtered_code, side="buggy"
                                    )
                                    ff_st, ff_out = run_sandbox_check(
                                        args.sandbox_cmd, task, filtered_code, side="fixed"
                                    )
                                    if fb_st == "error" or ff_st == "error":
                                        eval_status = "error"
                                        buggy_status_out = fb_st
                                        fixed_status_out = ff_st
                                        error_msg = f"filtered sandbox error (buggy={fb_st}, fixed={ff_st}): {fb_out or ff_out}"[:1000]
                                    else:
                                        buggy_status_out = fb_st
                                        fixed_status_out = ff_st
                                        f2p_catch, p2f_fp = compute_f2p_p2f(fb_st, ff_st)
                except Exception as exc:
                    eval_status = "error"
                    error_msg = str(exc)

            runtime_s = mask_time_s + (time.perf_counter() - t0)
            token_cost = compute_cost(prompt_tokens, completion_tokens, in_price, out_price)
            filter_cost = compute_cost(
                filter_prompt_tokens, filter_completion_tokens, in_price, out_price
            )

            log_record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "instance_id": iid,
                "repo": task["repo"],
                "language": lang,
                "condition": cond,
                "condition_label": CONDITION_LABELS[cond],
                "mode": mode,
                "provider": provider,
                "model": model,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "eval_status": eval_status,
                "error": error_msg,
                "is_blind": is_blind,
                "mask_modes": mask_modes,
                "n_contracts": len(contracts),
                "changed_symbols": [s for c in contracts for s in c["changed_symbols"]],
                "schema_valid": len(schema_errors) == 0,
                "schema_errors": schema_errors,
                "leak_check_passed": leak_ok,
                "leak_findings": leak_findings,
                "test_syntax_ok": test_syntax_ok,
                "repair_attempts": repair_attempts,
                "buggy_status": buggy_status_out,
                "fixed_status": fixed_status_out,
                "n_failing_tests": n_failing_tests,
                "n_confirmed_tests": n_confirmed_tests,
                "f2p_catch": f2p_catch,
                "p2f_false_positive": p2f_fp,
                "verdict": verdict,
                "quote_verified": quote_verified,
                "judge_details": judge_details,
                "test_code": test_code[:16000] if cond in ("C1", "C2", "C3") else "",
                "buggy_out": buggy_out_saved if cond in ("C1", "C2", "C3") else "",
                "fixed_out": fixed_out_saved if cond in ("C1", "C2", "C3") else "",
                "runtime_s": round(runtime_s, 6),
                "estimated_prompt_tokens": est_prompt_tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "filter_prompt_tokens": filter_prompt_tokens,
                "filter_completion_tokens": filter_completion_tokens,
                "token_cost_usd": round(token_cost, 8),
                "filter_token_cost_usd": round(filter_cost, 8),
            }
            append_task_log(args.log_dir, iid, log_record)

    task_ids = {t["instance_id"] for t in tasks}
    summary_conditions = list(ALL_CONDITIONS) if args.reuse_upstream else conditions
    all_records = collect_latest_records(args.log_dir, task_ids, summary_conditions, mode=mode)
    rows = write_summary_csv(
        args.summary_csv, all_records, summary_conditions, mode=mode, model=model
    )

    print(f"\nSummary written to {args.summary_csv}:")
    for row in rows:
        print(
            f"  {row['condition']}: n={row['n_tasks']} eval={row['n_evaluated']} "
            f"F2P={row['f2p_rate']} P2F={row['p2f_rate']} Prec={row['precision']} "
            f"avg_rt={row['avg_runtime_s']}s est_pt={row['avg_estimated_prompt_tokens']} "
            f"cost=${row['total_token_cost_usd']} "
            f"schema={row['schema_valid_rate']} leak_ok={row['leak_check_pass_rate']}"
        )

    bad_schema = [r for r in all_records if not r.get("schema_valid")]
    bad_leak = [r for r in all_records if not r.get("leak_check_passed")]
    bad_syntax = [r for r in all_records if r.get("eval_status") != "error" and not r.get("test_syntax_ok")]
    if bad_schema or bad_leak or bad_syntax:
        print(
            f"\nChecks failed: schema_invalid={len(bad_schema)}, "
            f"leak_failures={len(bad_leak)}, syntax_failures={len(bad_syntax)}",
            file=sys.stderr,
        )
        for r in bad_leak[:5]:
            print(f"  LEAK {r['instance_id']} {r['condition']}: {r['leak_findings']}", file=sys.stderr)
        for r in bad_schema[:5]:
            print(f"  SCHEMA {r['instance_id']} {r['condition']}: {r['schema_errors']}", file=sys.stderr)
        for r in bad_syntax[:5]:
            print(f"  SYNTAX {r['instance_id']} {r['condition']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
