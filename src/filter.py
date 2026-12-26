"""BlindSpec execution runner and Spec-Ambiguity Judge.

Runs generated tests against the target repository in a subprocess (15s timeout
by default), then runs a strict Spec-Ambiguity Judge that sees ONLY
(spec_text, masked_source, failing_test, shrunk_counterexample) and rejects any
failure lacking a verbatim sentence quote from spec_text or docstring as
AMBIGUOUS_SPEC.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Literal, TypedDict
import uuid
import xml.etree.ElementTree as ET

try:
    from src.generator import (
        LLMFn,
        call_llm,
        validate_masked_contract,
        validate_verified_failure,
    )
except ImportError:  # pragma: no cover - direct src/ import fallback
    from generator import (  # type: ignore[no-redef]
        LLMFn,
        call_llm,
        validate_masked_contract,
        validate_verified_failure,
    )


Verdict = Literal["CONFIRMED_BUG", "AMBIGUOUS_SPEC", "TEST_ERROR"]

_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSDOC_RE = re.compile(r"/\*\*([\s\S]*?)\*/")
_HYPOTHESIS_EXAMPLE_RE = re.compile(
    r"(Falsifying example|Failing test case):\s*(.+?)(?=\n\s*\n|\nExplanation:|\nYou can reproduce|\Z)",
    re.DOTALL,
)
_FAST_CHECK_CE_RE = re.compile(r"Counterexample:\s*\[")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SHRUNK_COUNT_RE = re.compile(r"Shrunk\s+\d+\s+time\(s\)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•]\s+|\d+[.)]\s+)")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_PARAM_SUFFIX_RE = re.compile(r"\[.*\]$")


class VerifiedFailure(TypedDict):
    """Schema-compliant VerifiedFailure output dictionary."""

    symbol: str
    test_code: str
    minimal_counterexample: Any
    verdict: Verdict
    spec_quote: str


@dataclass(frozen=True)
class TestCaseFailure:
    """Structured failure extracted from a subprocess test run."""

    __test__ = False

    test_name: str
    symbol: str
    failing_test: str
    shrunk_counterexample: str
    error_kind: Literal["failure", "error"]
    raw_message: str


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _clean_jsdoc(block: str) -> str:
    lines: list[str] = []
    for raw_line in block.splitlines():
        cleaned = raw_line.strip()
        if cleaned.startswith("*"):
            cleaned = cleaned[1:].strip()
        lines.append(cleaned)
    return "\n".join(lines).strip()


def extract_allowed_spec_texts(
    spec_text: str,
    masked_source: str,
    language: str = "python",
) -> list[str]:
    """Extract verbatim-quotable sources: spec_text and AST docstrings / JSDoc."""
    sources: list[str] = []
    if spec_text.strip():
        sources.append(spec_text)

    if language == "python" and masked_source.strip():
        try:
            tree = ast.parse(masked_source)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if not isinstance(
                    node,
                    (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                ):
                    continue
                cleaned = ast.get_docstring(node, clean=True)
                if cleaned:
                    sources.append(cleaned)
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    raw_doc = node.body[0].value.value
                    if raw_doc.strip() and raw_doc != cleaned:
                        sources.append(raw_doc)
    elif language == "typescript" and masked_source.strip():
        for match in _JSDOC_RE.finditer(masked_source):
            cleaned = _clean_jsdoc(match.group(1))
            if cleaned:
                sources.append(cleaned)

    return sources


_MD_LINE_PREFIX_RE = re.compile(r"^(?:>\s*)*(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+)?")
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__)")


def _normalize_md_for_quote(text: str) -> str:
    """Normalize whitespace and lightweight markdown formatting while keeping exact wording."""
    cleaned_lines = [
        _MD_LINE_PREFIX_RE.sub("", line.strip())
        for line in (text or "").splitlines()
        if line.strip()
    ]
    joined = " ".join(cleaned_lines)
    joined = joined.replace("`", "")
    joined = _MD_EMPHASIS_RE.sub("", joined)
    return _normalize_ws(joined)


def _candidate_sentences(source: str) -> list[str]:
    """Split a spec or docstring into sentence units preserving exact wording."""
    sentences: list[str] = []

    def add_block(block: str) -> None:
        normalized = _normalize_ws(block)
        if not normalized:
            return
        parts = [_normalize_ws(p) for p in _SENTENCE_SPLIT_RE.split(normalized)]
        for part in parts:
            if not part:
                continue
            sentences.append(part)
            md_norm = _normalize_md_for_quote(part)
            if md_norm:
                sentences.append(md_norm)
            stripped = _BULLET_PREFIX_RE.sub("", part).strip()
            if stripped and stripped != part:
                sentences.append(stripped)

    # Paragraph-level split preserves sentences wrapped across single newlines.
    for paragraph in re.split(r"\r?\n\s*\r?\n", source):
        raw_lines = [
            re.sub(r"^(?:>\s*)+", "", line.strip())
            for line in paragraph.splitlines()
            if line.strip()
        ]
        if not raw_lines:
            continue
        if any(_BULLET_PREFIX_RE.match(line) for line in raw_lines):
            current: list[str] = []
            for line in raw_lines:
                if _BULLET_PREFIX_RE.match(line) and current:
                    add_block(" ".join(current))
                    current = [line]
                else:
                    current.append(line)
            if current:
                add_block(" ".join(current))
        else:
            add_block(" ".join(raw_lines))

        # Also support unpunctuated line-delimited docstrings/specs.
        for line in raw_lines:
            add_block(line)

    return sentences


def _sentence_spans_from_paragraph(paragraph: str) -> list[str]:
    lines = [
        re.sub(r"^(?:>\s*)+", "", line.strip())
        for line in paragraph.splitlines()
        if line.strip()
    ]
    if not lines:
        return []
    groups: list[str] = []
    if any(_BULLET_PREFIX_RE.match(line) for line in lines):
        cur: list[str] = []
        for line in lines:
            if _BULLET_PREFIX_RE.match(line) and cur:
                groups.append(" ".join(cur))
                cur = [line]
            else:
                cur.append(line)
        if cur:
            groups.append(" ".join(cur))
    else:
        groups.append(" ".join(lines))

    spans: list[str] = []
    for grp in groups:
        parts = [
            _normalize_ws(p)
            for p in _SENTENCE_SPLIT_RE.split(_normalize_ws(grp))
            if _normalize_ws(p)
        ]
        cleaned_parts = [_BULLET_PREFIX_RE.sub("", p).strip() for p in parts]
        md_parts = [_normalize_md_for_quote(p) for p in parts]
        for start in range(len(parts)):
            for end in range(start + 1, len(parts) + 1):
                spans.append(" ".join(parts[start:end]))
                spans.append(_normalize_ws(" ".join(md_parts[start:end])))
                if cleaned_parts[start] != parts[start]:
                    spans.append(" ".join(cleaned_parts[start:end]))
    return spans


def is_exact_spec_quote(
    quote: str,
    spec_text: str,
    masked_source: str,
    language: str = "python",
) -> bool:
    """Return True iff quote matches one or more complete verbatim sentences.

    Quotes must come from spec_text or docstrings/JSDoc in masked_source.
    Normalizes whitespace and lightweight markdown formatting (backticks,
    bullet/blockquote/heading prefixes, bold/italic markers, wrapped lines)
    while still rejecting paraphrases, invented quotes, empty strings, and
    mid-sentence fragments.
    """
    if not isinstance(quote, str):
        return False
    norm_quote = _normalize_ws(quote)
    md_quote = _normalize_md_for_quote(quote)
    if not norm_quote or not md_quote:
        return False

    sources = extract_allowed_spec_texts(spec_text, masked_source, language=language)
    if not sources:
        return False

    word_count = len(_WORD_RE.findall(md_quote))
    for source in sources:
        norm_source = _normalize_ws(source)
        md_source = _normalize_md_for_quote(source)
        # Allow exact full-source match even for a very short single-line docstring.
        if (norm_quote == norm_source or md_quote == md_source) and word_count >= 1:
            return True
        if word_count < 2:
            continue
        if norm_quote not in norm_source and md_quote not in md_source:
            continue

        valid_sentences = set(_candidate_sentences(source))
        if norm_quote in valid_sentences or md_quote in valid_sentences:
            return True
        for paragraph in re.split(r"\r?\n\s*\r?\n", source):
            spans = _sentence_spans_from_paragraph(paragraph)
            if norm_quote in spans or md_quote in spans:
                return True

    return False


def infer_symbol(
    test_name: str,
    failing_test: str,
    changed_symbols: list[str],
) -> str:
    """Infer the most likely target symbol for a failing test case."""
    clean_name = _PARAM_SUFFIX_RE.sub("", test_name.split("::")[-1]).lower()
    ordered = sorted((s for s in changed_symbols if s), key=len, reverse=True)
    for sym in ordered:
        leaf = sym.split(".")[-1].lower()
        if leaf and leaf in clean_name:
            return sym
    lower_test = failing_test.lower()
    for sym in ordered:
        leaf = sym.split(".")[-1].lower()
        if leaf and leaf in lower_test:
            return sym
    if ordered:
        return ordered[0]
    return _PARAM_SUFFIX_RE.sub("", test_name.split("::")[-1]) or "unknown"


def extract_failing_test_source(
    test_code: str,
    test_name: str,
    language: str = "python",
) -> str:
    """Extract the source snippet (with decorators) of a single failing test."""
    base_name = _PARAM_SUFFIX_RE.sub("", test_name.split("::")[-1]).split(".")[-1]
    if language == "python" and test_code.strip():
        try:
            tree = ast.parse(test_code)
        except SyntaxError:
            return test_code
        lines = test_code.splitlines()
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == base_name
            ):
                start_line = node.lineno
                if node.decorator_list:
                    start_line = min(start_line, *(d.lineno for d in node.decorator_list))
                end_line = getattr(node, "end_lineno", None) or node.lineno
                return "\n".join(lines[start_line - 1 : end_line])
        return test_code

    if language == "typescript" and test_code.strip() and base_name:
        escaped = re.escape(base_name)
        match = re.search(
            rf"""(?:it|test)\s*\(\s*['"`]{escaped}['"`][\s\S]*?(?=\n\s*(?:it|test|describe)\s*\(|\Z)""",
            test_code,
        )
        if match:
            return match.group(0).strip()
    return test_code


def _extract_fast_check_counterexample(text: str) -> str | None:
    """Extract a balanced fast-check Counterexample: [...] array, including nested arrays."""
    match = _FAST_CHECK_CE_RE.search(text)
    if not match:
        return None
    start = match.end() - 1
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in {"'", '"', "`"}:
            in_quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return _normalize_ws(text[start : idx + 1])
    line_end = text.find("\n", start)
    raw = text[start:] if line_end == -1 else text[start:line_end]
    return _normalize_ws(raw) or None


def _is_repo_source_frame(line: str, repo_path: Path | None, test_file: str = "") -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if test_file and test_file in stripped:
        return False
    if repo_path is not None:
        repo_str = str(repo_path.resolve()).replace("\\", "/").lower()
        norm_line = stripped.replace("\\", "/").lower()
        if repo_str in norm_line:
            return True
    if re.match(r"^(?:File\s+\"|[A-Za-z]:\\|/)", stripped) and ".py:" in stripped:
        return True
    return False


def _extract_single_parametrize_arg(failing_test: str) -> str | None:
    """Return the parameter name if the test has a single-arg @pytest.mark.parametrize."""
    if not failing_test.strip():
        return None
    try:
        tree = ast.parse(failing_test)
    except SyntaxError:
        return None
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            func = dec.func
            if isinstance(func, ast.Attribute) and func.attr == "parametrize" and dec.args:
                argnames = dec.args[0]
                if isinstance(argnames, ast.Constant) and isinstance(argnames.value, str):
                    names = [n.strip() for n in argnames.value.split(",") if n.strip()]
                    if len(names) == 1:
                        found.append(names[0])
                elif isinstance(argnames, (ast.Tuple, ast.List)) and len(argnames.elts) == 1:
                    elt = argnames.elts[0]
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        found.append(elt.value.strip())
    return found[0] if len(found) == 1 else None


def _format_pytest_case_context(
    test_name: str,
    failing_test: str,
    extracted_text: str,
) -> str | None:
    """Include pytest node/parametrize case when the traceback omits concrete inputs."""
    leaf = test_name.split("::")[-1].strip() if test_name else ""
    if not leaf:
        return None
    param_match = re.search(r"\[(.+)\]$", leaf)
    if param_match:
        param_val = param_match.group(1)
        if param_val in extracted_text:
            return None
        single_arg = _extract_single_parametrize_arg(failing_test)
        if single_arg and "=" not in param_val:
            return f"Case: {leaf} ({single_arg}={param_val})"
        return f"Case: {leaf}"
    if "DID NOT RAISE" in extracted_text:
        return f"Test case: {leaf}"
    return None


def extract_counterexample(
    failure_text: str,
    *,
    language: str = "python",
    repo_path: str | Path | None = None,
    message_hint: str = "",
    test_name: str = "",
    failing_test: str = "",
) -> str:
    """Extract a shrunk counterexample without leaking implementation source lines."""
    repo = Path(repo_path).resolve() if repo_path is not None else None
    text = failure_text or ""

    if language == "python":
        raw_error_lines: list[str] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("E   ") or stripped.startswith("E\t"):
                err = stripped[1:].strip()
                if err and not _is_repo_source_frame(err, repo):
                    raw_error_lines.append(err)

        hyp_block: str | None = None
        non_hyp_errors: list[str] = []
        idx = 0
        while idx < len(raw_error_lines):
            line = raw_error_lines[idx]
            if hyp_block is None and line.startswith(
                ("Falsifying example:", "Failing test case:")
            ):
                collected = [line]
                depth = line.count("(") - line.count(")")
                idx += 1
                while idx < len(raw_error_lines) and (
                    depth > 0
                    or (
                        not line.endswith(")")
                        and raw_error_lines[idx].startswith((")", "    "))
                    )
                ):
                    nxt = raw_error_lines[idx]
                    if nxt.startswith(("Explanation:", "You can reproduce")):
                        break
                    collected.append(nxt)
                    depth += nxt.count("(") - nxt.count(")")
                    idx += 1
                    if depth <= 0:
                        break
                hyp_block = _normalize_ws(" ".join(collected))
                continue
            if line.startswith(("Explanation:", "You can reproduce")):
                idx += 1
                continue
            non_hyp_errors.append(line)
            idx += 1

        if hyp_block is None:
            hyp_match = _HYPOTHESIS_EXAMPLE_RE.search(text)
            if hyp_match:
                label = hyp_match.group(1)
                body_lines = [
                    re.sub(r"^E\s+", "", ln.strip())
                    for ln in hyp_match.group(2).splitlines()
                ]
                hyp_block = f"{label}: {_normalize_ws(' '.join(body_lines))}"

        parts: list[str] = []
        if hyp_block:
            parts.append(hyp_block)
        if non_hyp_errors:
            deduped = list(dict.fromkeys(non_hyp_errors))
            parts.append("\n".join(deduped[:5]))
        elif message_hint.strip() and not _is_repo_source_frame(message_hint, repo):
            parts.append(message_hint.strip())

        if parts:
            extracted = "\n".join(parts)
            if hyp_block is None:
                case_ctx = _format_pytest_case_context(test_name, failing_test, extracted)
                if case_ctx:
                    return f"{case_ctx}\n{extracted}"
            return extracted

        safe_lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
            and not line.lstrip().startswith(">")
            and not _is_repo_source_frame(line, repo)
        ]
        fallback = safe_lines[-1] if safe_lines else (message_hint.strip() or "test failed")
        case_ctx = _format_pytest_case_context(test_name, failing_test, fallback)
        return f"{case_ctx}\n{fallback}" if case_ctx else fallback

    # TypeScript / fast-check
    clean_text = _ANSI_RE.sub("", text)
    ts_parts: list[str] = []
    fc_ce = _extract_fast_check_counterexample(clean_text)
    if fc_ce:
        ts_parts.append(f"Counterexample: {fc_ce}")
        shrunk_match = _SHRUNK_COUNT_RE.search(clean_text)
        if shrunk_match:
            ts_parts.append(shrunk_match.group(0))
    for raw_line in clean_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("at ") or stripped.startswith("❯"):
            continue
        if any(
            marker in stripped
            for marker in ("AssertionError", "TypeError:", "Error:", "Expected", "Received")
        ):
            if not _is_repo_source_frame(stripped, repo):
                ts_parts.append(stripped)
    if ts_parts:
        extracted = "\n".join(list(dict.fromkeys(ts_parts))[:6])
        if fc_ce is None and test_name and test_name not in extracted and "did not" in extracted.lower():
            return f"Case: {test_name}\n{extracted}"
        return extracted
    return message_hint.strip() or "test failed"


def _parse_pytest_junit(
    xml_path: Path,
    test_code: str,
    changed_symbols: list[str],
    repo_root: Path,
) -> list[TestCaseFailure]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    failures: list[TestCaseFailure] = []

    for testcase in root.iter("testcase"):
        name = testcase.attrib.get("name", "unknown")
        classname = testcase.attrib.get("classname", "")
        full_name = f"{classname}::{name}" if classname else name

        fail_el = testcase.find("failure")
        err_el = testcase.find("error")
        if fail_el is None and err_el is None:
            continue

        el = fail_el if fail_el is not None else err_el
        assert el is not None
        kind: Literal["failure", "error"] = "failure" if fail_el is not None else "error"
        message_hint = el.attrib.get("message", "")
        body_text = el.text or ""

        failing_src = extract_failing_test_source(test_code, full_name, language="python")
        counterexample = extract_counterexample(
            body_text,
            language="python",
            repo_path=repo_root,
            message_hint=message_hint,
            test_name=name,
            failing_test=failing_src,
        )
        symbol = infer_symbol(full_name, failing_src, changed_symbols)
        failures.append(
            TestCaseFailure(
                test_name=full_name,
                symbol=symbol,
                failing_test=failing_src,
                shrunk_counterexample=counterexample,
                error_kind=kind,
                raw_message=message_hint or body_text[:1000],
            )
        )
    return failures


def _run_python_tests(
    repo_root: Path,
    valid_contract: dict[str, Any],
    test_code: str,
    *,
    timeout: float,
    python_executable: str | None,
) -> list[TestCaseFailure]:
    exe = python_executable or sys.executable
    env = os.environ.copy()
    repo_str = str(repo_root)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    changed_symbols = valid_contract["changed_symbols"]
    default_symbol = changed_symbols[0] if changed_symbols else valid_contract["file_path"]

    with tempfile.TemporaryDirectory(prefix="blindspec_run_") as tmpdir:
        tmp_path = Path(tmpdir)
        test_file = tmp_path / "test_blindspec_generated.py"
        xml_path = tmp_path / "junit.xml"
        env["HYPOTHESIS_DATABASE_DIRECTORY"] = str(tmp_path / ".hypothesis")
        test_file.write_text(test_code, encoding="utf-8")

        try:
            proc = subprocess.run(
                [
                    exe,
                    "-m",
                    "pytest",
                    str(test_file),
                    "-v",
                    "--tb=short",
                    "--no-header",
                    "-p",
                    "no:cacheprovider",
                    "-o",
                    "addopts=",
                    f"--junitxml={xml_path}",
                ],
                cwd=repo_str,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            msg = f"Timeout after {timeout:.1f}s"
            return [
                TestCaseFailure(
                    test_name="<timeout>",
                    symbol=default_symbol,
                    failing_test=test_code,
                    shrunk_counterexample=msg,
                    error_kind="error",
                    raw_message=msg,
                )
            ]

        if xml_path.is_file():
            parsed = _parse_pytest_junit(xml_path, test_code, changed_symbols, repo_root)
            if parsed:
                return parsed

        if proc.returncode == 0:
            return []

        raw_out = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode == 5:
            msg = "No tests were collected."
        else:
            msg = extract_counterexample(raw_out, language="python", repo_path=repo_root)
        return [
            TestCaseFailure(
                test_name="<collection_error>",
                symbol=default_symbol,
                failing_test=test_code,
                shrunk_counterexample=msg,
                error_kind="error",
                raw_message=raw_out[:2000],
            )
        ]


def _run_typescript_tests(
    repo_root: Path,
    valid_contract: dict[str, Any],
    test_code: str,
    *,
    timeout: float,
) -> list[TestCaseFailure]:
    changed_symbols = valid_contract["changed_symbols"]
    default_symbol = changed_symbols[0] if changed_symbols else valid_contract["file_path"]
    npx_bin = shutil.which("npx")
    local_vitest = repo_root / "node_modules" / ".bin" / (
        "vitest.cmd" if os.name == "nt" else "vitest"
    )
    if local_vitest.is_file():
        base_cmd = [str(local_vitest)]
    elif npx_bin:
        base_cmd = [npx_bin, "--no-install", "vitest"]
    else:
        msg = "vitest is not available in PATH or repo node_modules."
        return [
            TestCaseFailure(
                test_name="<runner_error>",
                symbol=default_symbol,
                failing_test=test_code,
                shrunk_counterexample=msg,
                error_kind="error",
                raw_message=msg,
            )
        ]

    ext = ".test.tsx" if valid_contract["file_path"].endswith(".tsx") else ".test.ts"
    test_file = repo_root / f"blindspec_tmp_{uuid.uuid4().hex[:8]}{ext}"
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    env["FORCE_COLOR"] = "0"

    with tempfile.TemporaryDirectory(prefix="blindspec_ts_") as tmpdir:
        report_path = Path(tmpdir) / "vitest-report.json"
        try:
            test_file.write_text(test_code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [
                        *base_cmd,
                        "run",
                        "--reporter=json",
                        f"--outputFile={report_path}",
                        test_file.name,
                    ],
                    cwd=str(repo_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                msg = f"Timeout after {timeout:.1f}s"
                return [
                    TestCaseFailure(
                        test_name="<timeout>",
                        symbol=default_symbol,
                        failing_test=test_code,
                        shrunk_counterexample=msg,
                        error_kind="error",
                        raw_message=msg,
                    )
                ]

            if report_path.is_file():
                data = json.loads(report_path.read_text(encoding="utf-8"))
                failures: list[TestCaseFailure] = []
                for suite in data.get("testResults") or []:
                    assertions = suite.get("assertionResults") or []
                    if not assertions and suite.get("status") == "failed":
                        msg = extract_counterexample(
                            suite.get("message", ""),
                            language="typescript",
                            repo_path=repo_root,
                        )
                        failures.append(
                            TestCaseFailure(
                                test_name="<suite_error>",
                                symbol=default_symbol,
                                failing_test=test_code,
                                shrunk_counterexample=msg,
                                error_kind="error",
                                raw_message=suite.get("message", "")[:2000],
                            )
                        )
                        continue
                    for res in assertions:
                        if res.get("status") != "failed":
                            continue
                        name = res.get("title") or res.get("fullName") or "unknown"
                        joined = "\n".join(res.get("failureMessages") or [])
                        failing_src = extract_failing_test_source(
                            test_code, name, language="typescript"
                        )
                        ce = extract_counterexample(
                            joined,
                            language="typescript",
                            repo_path=repo_root,
                            test_name=name,
                            failing_test=failing_src,
                        )
                        sym = infer_symbol(name, failing_src, changed_symbols)
                        failures.append(
                            TestCaseFailure(
                                test_name=name,
                                symbol=sym,
                                failing_test=failing_src,
                                shrunk_counterexample=ce,
                                error_kind="failure",
                                raw_message=joined[:2000],
                            )
                        )
                if failures:
                    return failures

            if proc.returncode == 0:
                return []

            raw_out = (proc.stdout + "\n" + proc.stderr).strip()
            msg = extract_counterexample(
                raw_out, language="typescript", repo_path=repo_root
            )
            return [
                TestCaseFailure(
                    test_name="<runner_error>",
                    symbol=default_symbol,
                    failing_test=test_code,
                    shrunk_counterexample=msg,
                    error_kind="error",
                    raw_message=raw_out[:2000],
                )
            ]
        finally:
            if test_file.exists():
                test_file.unlink()


def run_generated_tests(
    repo_path: str | Path,
    contract: Mapping[str, Any],
    test_code: str,
    *,
    timeout: float = 15.0,
    python_executable: str | None = None,
) -> list[TestCaseFailure]:
    """Execute generated tests against repo_path in a subprocess with timeout."""
    valid = validate_masked_contract(contract)
    repo_root = Path(repo_path).resolve()
    if not repo_root.is_dir():
        raise FileNotFoundError(f"Repository path does not exist: {repo_root}")

    if valid["language"] == "python":
        return _run_python_tests(
            repo_root,
            valid,
            test_code,
            timeout=timeout,
            python_executable=python_executable,
        )
    return _run_typescript_tests(repo_root, valid, test_code, timeout=timeout)


def build_judge_prompts(
    spec_text: str,
    masked_source: str,
    failing_test: str,
    shrunk_counterexample: str,
) -> tuple[str, str]:
    """Build strict Judge prompts containing ONLY the 4 allowed blind inputs."""
    system_prompt = (
        "You are BlindSpec's strict Spec-Ambiguity Judge.\n"
        "You see ONLY: (spec_text, masked_source, failing_test, shrunk_counterexample).\n"
        "Note that `spec_text` is often an informal GitHub issue, bug report, or PR "
        "description rather than a formal RFC specification.\n"
        "Classify the failure into EXACTLY one verdict:\n"
        "- CONFIRMED_BUG: If an exact verbatim sentence from `spec_text` or from a "
        "docstring/JSDoc in `masked_source` states the expected behavior, bug report, "
        "or requested fix, and `shrunk_counterexample` violates it. Explicit informal "
        "wording counts as valid specification — e.g. 'Expected X / Actual Y', "
        "'It would be helpful if ...', 'should raise/return ...', bug titles requesting "
        "behavior, or concrete reproduction expectations do NOT require formal 'MUST' wording.\n"
        "- AMBIGUOUS_SPEC: If the spec/docstring is genuinely silent, unmentioned, or "
        "underspecified about the tested edge case or expectation (e.g., asserting behavior "
        "for unrelated inputs or stricter invariants than the issue asks for).\n"
        "- TEST_ERROR: If the test itself is buggy, malformed, has broken test setup, "
        "imports, mocks, or fixtures, or violates stated preconditions.\n\n"
        "Strict rules:\n"
        "- For CONFIRMED_BUG, `spec_quote` MUST be copied verbatim (exact sentence, exact "
        "spelling and punctuation) from `spec_text` or a docstring/JSDoc in `masked_source`.\n"
        "- Do NOT paraphrase, summarize, or invent quotes. If you cannot copy an exact "
        "supporting sentence, output `verdict: \"AMBIGUOUS_SPEC\"` and `spec_quote: \"\"`.\n"
        "- Respond ONLY with a JSON object:\n"
        '  {"verdict": "CONFIRMED_BUG" | "AMBIGUOUS_SPEC" | "TEST_ERROR", "spec_quote": "..."}'
    )
    user_prompt = (
        f"spec_text:\n{spec_text}\n\n"
        f"masked_source:\n{masked_source}\n\n"
        f"failing_test:\n{failing_test}\n\n"
        f"shrunk_counterexample:\n{shrunk_counterexample}"
    )
    return system_prompt, user_prompt


def _parse_judge_response(raw: str) -> tuple[str, str]:
    text = raw.strip()
    fence_match = _FENCE_JSON_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return "AMBIGUOUS_SPEC", ""
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return "AMBIGUOUS_SPEC", ""

    if not isinstance(parsed, dict):
        return "AMBIGUOUS_SPEC", ""
    verdict = parsed.get("verdict")
    quote = parsed.get("spec_quote")
    if not isinstance(verdict, str):
        return "AMBIGUOUS_SPEC", ""
    if not isinstance(quote, str):
        quote = ""
    return verdict.strip(), quote


def build_batch_judge_prompts(
    spec_text: str,
    masked_source: str,
    failures: list[TestCaseFailure],
) -> tuple[str, str]:
    """Build one strict Judge prompt batching all failing tests for a MaskedContract."""
    system_prompt = (
        "You are BlindSpec's strict Spec-Ambiguity Judge.\n"
        "You see ONLY: (spec_text, masked_source, and for each failure id: failing_test, shrunk_counterexample).\n"
        "Note that `spec_text` is often an informal GitHub issue, bug report, or PR "
        "description rather than a formal RFC specification.\n"
        "For EACH failure id, classify it into EXACTLY one verdict:\n"
        "- CONFIRMED_BUG: If an exact verbatim sentence from `spec_text` or from a "
        "docstring/JSDoc in `masked_source` states the expected behavior, bug report, "
        "or requested fix, and `shrunk_counterexample` violates it. Explicit informal "
        "wording counts as valid specification — e.g. 'Expected X / Actual Y', "
        "'It would be helpful if ...', 'should raise/return ...', bug titles requesting "
        "behavior, or concrete reproduction expectations do NOT require formal 'MUST' wording.\n"
        "- AMBIGUOUS_SPEC: If the spec/docstring is genuinely silent, unmentioned, or "
        "underspecified about the tested edge case or expectation (e.g., asserting behavior "
        "for unrelated inputs or stricter invariants than the issue asks for).\n"
        "- TEST_ERROR: If the test itself is buggy, malformed, has broken test setup, "
        "imports, mocks, or fixtures, or violates stated preconditions.\n\n"
        "Strict rules:\n"
        "- For CONFIRMED_BUG, `spec_quote` MUST be copied verbatim (exact sentence, exact "
        "spelling and punctuation) from `spec_text` or a docstring/JSDoc in `masked_source`.\n"
        "- Do NOT paraphrase, summarize, or invent quotes. If you cannot copy an exact "
        "supporting sentence, output `verdict: \"AMBIGUOUS_SPEC\"` and `spec_quote: \"\"`.\n"
        "- Respond ONLY with a JSON array containing one object per failure id:\n"
        '  [{"id": 0, "verdict": "CONFIRMED_BUG" | "AMBIGUOUS_SPEC" | "TEST_ERROR", "spec_quote": "..."}]'
    )
    failure_blocks = [
        (
            f"### Failure id={idx}\n"
            f"failing_test:\n{fail.failing_test}\n\n"
            f"shrunk_counterexample:\n{fail.shrunk_counterexample}"
        )
        for idx, fail in enumerate(failures)
    ]
    user_prompt = (
        f"spec_text:\n{spec_text}\n\n"
        f"masked_source:\n{masked_source}\n\n"
        + "\n\n".join(failure_blocks)
    )
    return system_prompt, user_prompt


def _parse_batch_judge_response(raw: str, expected_count: int) -> dict[int, tuple[str, str]]:
    text = raw.strip()
    fence_match = _FENCE_JSON_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        arr_start = text.find("[")
        arr_end = text.rfind("]")
        if arr_start != -1 and arr_end > arr_start:
            try:
                parsed = json.loads(text[arr_start : arr_end + 1])
            except json.JSONDecodeError:
                parsed = None
        if parsed is None:
            obj_start = text.find("{")
            obj_end = text.rfind("}")
            if obj_start != -1 and obj_end > obj_start:
                try:
                    parsed = json.loads(text[obj_start : obj_end + 1])
                except json.JSONDecodeError:
                    return {}

    # Accept a single JSON object gracefully when judging exactly one failure.
    if isinstance(parsed, dict) and expected_count == 1:
        parsed = [parsed]

    if not isinstance(parsed, list):
        return {}

    results: dict[int, tuple[str, str]] = {}
    for pos, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        item_id = item.get("id")
        if isinstance(item_id, int) and not isinstance(item_id, bool):
            idx = item_id
        elif len(parsed) == expected_count:
            idx = pos
        else:
            continue
        if not (0 <= idx < expected_count):
            continue
        verdict = item.get("verdict")
        quote = item.get("spec_quote")
        if not isinstance(verdict, str):
            results[idx] = ("AMBIGUOUS_SPEC", "")
            continue
        if not isinstance(quote, str):
            quote = ""
        results[idx] = (verdict.strip(), quote)
    return results


def _build_verified_failure(
    *,
    symbol: str,
    failing_test: str,
    shrunk_counterexample: Any,
    raw_verdict: str,
    raw_quote: str,
    spec_text: str,
    masked_source: str,
    language: str,
) -> VerifiedFailure:
    quote_valid = is_exact_spec_quote(
        raw_quote,
        spec_text,
        masked_source,
        language=language,
    )

    if raw_verdict == "CONFIRMED_BUG":
        if quote_valid:
            verdict: Verdict = "CONFIRMED_BUG"
            spec_quote = _normalize_ws(raw_quote)
        else:
            verdict = "AMBIGUOUS_SPEC"
            spec_quote = ""
    elif raw_verdict == "TEST_ERROR":
        verdict = "TEST_ERROR"
        spec_quote = _normalize_ws(raw_quote) if quote_valid else ""
    else:
        verdict = "AMBIGUOUS_SPEC"
        spec_quote = _normalize_ws(raw_quote) if quote_valid else ""

    result = validate_verified_failure(
        {
            "symbol": symbol,
            "test_code": failing_test,
            "minimal_counterexample": shrunk_counterexample,
            "verdict": verdict,
            "spec_quote": spec_quote,
        }
    )
    return result  # type: ignore[return-value]


def judge_failure(
    spec_text: str,
    masked_source: str,
    failing_test: str,
    shrunk_counterexample: Any,
    *,
    symbol: str,
    language: str = "python",
    llm_fn: LLMFn | None = None,
    provider: str | None = None,
    model: str | None = None,
    timeout: float = 60.0,
) -> VerifiedFailure:
    """Judge a single failing test strictly from the 4 blind inputs."""
    counterexample_str = (
        shrunk_counterexample
        if isinstance(shrunk_counterexample, str)
        else json.dumps(shrunk_counterexample)
    )
    sys_prompt, usr_prompt = build_judge_prompts(
        spec_text,
        masked_source,
        failing_test,
        counterexample_str,
    )
    invoke_llm: LLMFn = llm_fn or (
        lambda sp, up: call_llm(sp, up, provider=provider, model=model, timeout=timeout)
    )
    raw = invoke_llm(sys_prompt, usr_prompt)
    raw_verdict, raw_quote = _parse_judge_response(raw)
    return _build_verified_failure(
        symbol=symbol,
        failing_test=failing_test,
        shrunk_counterexample=shrunk_counterexample,
        raw_verdict=raw_verdict,
        raw_quote=raw_quote,
        spec_text=spec_text,
        masked_source=masked_source,
        language=language,
    )


def judge_failures_batch(
    spec_text: str,
    masked_source: str,
    failures: list[TestCaseFailure],
    *,
    language: str = "python",
    llm_fn: LLMFn | None = None,
    provider: str | None = None,
    model: str | None = None,
    timeout: float = 60.0,
) -> list[VerifiedFailure]:
    """Judge all failing tests for one MaskedContract in a single LLM call."""
    if not failures:
        return []
    sys_prompt, usr_prompt = build_batch_judge_prompts(spec_text, masked_source, failures)
    invoke_llm: LLMFn = llm_fn or (
        lambda sp, up: call_llm(sp, up, provider=provider, model=model, timeout=timeout)
    )
    raw = invoke_llm(sys_prompt, usr_prompt)
    parsed_by_id = _parse_batch_judge_response(raw, len(failures))

    results: list[VerifiedFailure] = []
    for idx, fail in enumerate(failures):
        raw_verdict, raw_quote = parsed_by_id.get(idx, ("AMBIGUOUS_SPEC", ""))
        results.append(
            _build_verified_failure(
                symbol=fail.symbol,
                failing_test=fail.failing_test,
                shrunk_counterexample=fail.shrunk_counterexample,
                raw_verdict=raw_verdict,
                raw_quote=raw_quote,
                spec_text=spec_text,
                masked_source=masked_source,
                language=language,
            )
        )
    return results


def run_and_filter(
    repo_path: str | Path,
    contract: Mapping[str, Any],
    test_code: str,
    *,
    timeout: float = 15.0,
    python_executable: str | None = None,
    llm_fn: LLMFn | None = None,
    provider: str | None = None,
    model: str | None = None,
    judge_timeout: float = 60.0,
) -> list[VerifiedFailure]:
    """Run generated tests against repo_path and classify all failures in one batched Judge call."""
    valid = validate_masked_contract(contract)
    raw_failures = run_generated_tests(
        repo_path,
        valid,
        test_code,
        timeout=timeout,
        python_executable=python_executable,
    )

    verified_slots: list[VerifiedFailure | None] = [None] * len(raw_failures)
    judge_indices: list[int] = []
    to_judge: list[TestCaseFailure] = []

    for idx, fail in enumerate(raw_failures):
        if fail.error_kind == "error":
            item = validate_verified_failure(
                {
                    "symbol": fail.symbol,
                    "test_code": fail.failing_test,
                    "minimal_counterexample": fail.shrunk_counterexample,
                    "verdict": "TEST_ERROR",
                    "spec_quote": "",
                }
            )
            verified_slots[idx] = item  # type: ignore[assignment]
        else:
            judge_indices.append(idx)
            to_judge.append(fail)

    if to_judge:
        judged_batch = judge_failures_batch(
            valid["spec_text"],
            valid["masked_source"],
            to_judge,
            language=valid["language"],
            llm_fn=llm_fn,
            provider=provider,
            model=model,
            timeout=judge_timeout,
        )
        for slot_idx, judged_item in zip(judge_indices, judged_batch, strict=True):
            verified_slots[slot_idx] = judged_item

    return [item for item in verified_slots if item is not None]


def filter_confirmed_bugs(failures: list[VerifiedFailure]) -> list[VerifiedFailure]:
    """Return only failures verified as CONFIRMED_BUG."""
    return [f for f in failures if f["verdict"] == "CONFIRMED_BUG"]
