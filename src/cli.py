#!/usr/bin/env python3
"""BlindSpec CLI and GitHub Action entrypoint.

Pulls specification text (PR title, body, linked issues) and changed
``.py``/``.ts``/``.tsx`` files from either the GitHub API or a local git diff,
runs ``src.masker`` -> ``src.generator`` -> ``src.filter``, and outputs a single
Markdown report showing only ``CONFIRMED_BUG`` findings.

Exit codes:
    0 - No ``CONFIRMED_BUG`` findings.
    1 - At least one ``CONFIRMED_BUG`` finding exists.
    2 - Configuration, I/O, Git, GitHub API, LLM, or schema validation error.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

# Ensure the repository root is importable regardless of cwd or invocation style.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import filter as bs_filter  # noqa: E402
from src import generator as bs_generator  # noqa: E402
from src import masker as bs_masker  # noqa: E402

SUPPORTED_EXTENSIONS = {".py", ".ts", ".tsx"}
VALID_MODES = ("unit", "property")
DEFAULT_MODE = "property"
REPORT_MARKER = "<!-- blindspec-report -->"
MAX_LINKED_ISSUES = 20

# Match GitHub issue references (closing keywords, common ref keywords, or URLs).
_ISSUE_REF_PATTERN = re.compile(
    r"(?i)(?:\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?|refs?|references?|"
    r"relates?\s+to|issue)(?::\s*|\s+))"
    r"(?:(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#(?P<num>\d+)|"
    r"https?://github\.com/(?P<url_repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/(?P<url_num>\d+))"
)
_DIFF_HEADER_PATTERN = re.compile(r"^diff --git a/(.+?) b/(.+)$")


class BlindSpecError(RuntimeError):
    """Raised on operational, configuration, API, or contract errors."""


# ---------------------------------------------------------------------------
# Language & schema helpers
# ---------------------------------------------------------------------------


def normalize_posix_path(path: str) -> str:
    """Return a repository-relative POSIX path without leading './'."""
    normalized = path.replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.lstrip("/")


def language_for_path(file_path: str) -> str | None:
    """Map supported file extensions to schema language names."""
    suffix = PurePosixPath(file_path).suffix
    if suffix == ".py":
        return "python"
    if suffix in {".ts", ".tsx"}:
        return "typescript"
    return None


def validate_masked_contract(obj: Any) -> dict[str, Any]:
    """Validate a MaskedContract object against contracts/schema.json."""
    try:
        return bs_generator.validate_masked_contract(obj)
    except bs_generator.ContractValidationError as exc:
        raise BlindSpecError(str(exc)) from exc


def validate_verified_failure(obj: Any) -> dict[str, Any]:
    """Validate a VerifiedFailure object against contracts/schema.json."""
    try:
        return bs_generator.validate_verified_failure(obj)
    except bs_generator.ContractValidationError as exc:
        raise BlindSpecError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Real pipeline: src.masker -> src.generator -> src.filter
# ---------------------------------------------------------------------------


def run_masker(
    file_path: str,
    source: str,
    patch: str,
    spec_text: str,
    language: str,
) -> list[dict[str, Any]]:
    """Mask a changed file via src.masker and validate each MaskedContract."""
    norm_path = normalize_posix_path(file_path)
    contracts = bs_masker.mask_from_diff(patch, spec_text, {norm_path: source})
    if not contracts and language_for_path(norm_path) is not None:
        # Fallback when a diff patch lacks a +++ header (e.g., synthetic snippet).
        contracts = [
            {
                "file_path": norm_path,
                "language": language,
                "spec_text": spec_text,
                "masked_source": bs_masker.mask_source(source, language, norm_path),
                "changed_symbols": bs_masker.extract_changed_symbols(
                    source, set(range(1, len(source.splitlines()) + 1)), language, norm_path
                ),
            }
        ]
    return [validate_masked_contract(item) for item in contracts]


def resolve_mode(explicit_mode: str | None) -> str:
    """Resolve test-generation mode (defaults to 'property' = C4_prop)."""
    raw = explicit_mode if explicit_mode is not None else os.environ.get("INPUT_MODE", "")
    mode = raw.strip().lower() or DEFAULT_MODE
    if mode not in VALID_MODES:
        raise BlindSpecError(
            f"Invalid mode '{raw}'. Expected one of: {', '.join(VALID_MODES)}."
        )
    return mode


def run_generator(
    contract: dict[str, Any],
    workspace_path: Path,
    *,
    mode: str = DEFAULT_MODE,
) -> str:
    """Generate validated tests strictly from a MaskedContract via src.generator."""
    # BlindSpec invariant: the generator receives ONLY the MaskedContract (plus repo_root for import checks).
    try:
        if mode == DEFAULT_MODE:
            return bs_generator.generate_tests(contract, repo_root=workspace_path)
        return bs_generator.generate_tests(contract, repo_root=workspace_path, mode=mode)
    except RuntimeError as exc:
        if isinstance(exc, bs_generator.TestGenerationError):
            raise
        raise BlindSpecError(str(exc)) from exc


def run_filter(
    contract: dict[str, Any],
    test_code: str,
    workspace_path: Path,
) -> list[dict[str, Any]]:
    """Execute generated tests and judge failures via src.filter."""
    try:
        raw_results = bs_filter.run_and_filter(
            repo_path=workspace_path,
            contract=contract,
            test_code=test_code,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        raise BlindSpecError(str(exc)) from exc
    return [validate_verified_failure(item) for item in raw_results]


def run_pipeline(
    changed_files: list[dict[str, str]],
    spec_text: str,
    workspace_path: Path,
    *,
    mask_only: bool = False,
    mode: str = DEFAULT_MODE,
) -> list[tuple[str, dict[str, Any]]]:
    """Execute masker -> generator -> filter (C4_prop by default) across changed files."""
    if not changed_files:
        return []

    resolved_mode = resolve_mode(mode)
    findings: list[tuple[str, dict[str, Any]]] = []
    for entry in changed_files:
        file_path = normalize_posix_path(entry["file_path"])
        language = language_for_path(file_path)
        if language is None:
            continue
        contracts = run_masker(
            file_path=file_path,
            source=entry.get("source", ""),
            patch=entry.get("patch", ""),
            spec_text=spec_text,
            language=language,
        )
        if mask_only:
            continue
        for contract in contracts:
            try:
                test_code = run_generator(contract, workspace_path, mode=resolved_mode)
            except bs_generator.TestGenerationError as exc:
                print(
                    f"[blindspec] Warning: test generation failed for {contract['file_path']}: {exc}",
                    file=sys.stderr,
                )
                symbol = contract["changed_symbols"][0] if contract["changed_symbols"] else contract["file_path"]
                findings.append(
                    (
                        contract["file_path"],
                        validate_verified_failure(
                            {
                                "symbol": symbol,
                                "test_code": exc.last_code,
                                "minimal_counterexample": exc.last_error or str(exc),
                                "verdict": "TEST_ERROR",
                                "spec_quote": "",
                            }
                        ),
                    )
                )
                continue
            verified = run_filter(contract, test_code, workspace_path)
            for failure in verified:
                findings.append((contract["file_path"], failure))
    return findings


# ---------------------------------------------------------------------------
# Spec & Markdown rendering
# ---------------------------------------------------------------------------


def extract_linked_issue_numbers(text: str, current_repo: str) -> list[int]:
    """Extract unique same-repo linked issue numbers in order of appearance."""
    seen: set[int] = set()
    numbers: list[int] = []
    repo_lower = current_repo.lower()
    for match in _ISSUE_REF_PATTERN.finditer(text or ""):
        ref_repo = match.group("repo") or match.group("url_repo")
        if ref_repo and ref_repo.lower() != repo_lower:
            continue
        num_str = match.group("num") or match.group("url_num")
        if not num_str:
            continue
        num = int(num_str)
        if num not in seen:
            seen.add(num)
            numbers.append(num)
            if len(numbers) >= MAX_LINKED_ISSUES:
                break
    return numbers


def build_spec_text(
    pr_title: str,
    pr_body: str,
    linked_issues: list[tuple[int, str, str]],
) -> str:
    """Combine PR title, body, and linked issue texts into a unified spec."""
    sections: list[str] = []
    if pr_title.strip():
        sections.append(f"# PR Title: {pr_title.strip()}")
    if pr_body.strip():
        sections.append(pr_body.strip())
    for num, title, body in linked_issues:
        issue_header = f"## Linked Issue #{num}: {title.strip()}" if title.strip() else f"## Linked Issue #{num}"
        issue_block = f"{issue_header}\n\n{body.strip()}" if body.strip() else issue_header
        sections.append(issue_block)
    return "\n\n---\n\n".join(sections)


def _markdown_fence(content: str, lang: str = "") -> str:
    """Wrap content in a fenced code block resilient to embedded backticks."""
    longest = 0
    for match in re.finditer(r"`+", content):
        longest = max(longest, len(match.group(0)))
    fence = "`" * max(3, longest + 1)
    return f"{fence}{lang}\n{content}\n{fence}"


def _format_counterexample(value: Any) -> tuple[str, str]:
    if isinstance(value, str):
        return value, "text"
    return json.dumps(value, indent=2, ensure_ascii=False), "json"


def _format_blockquote(text: str) -> str:
    lines = text.splitlines() or [""]
    return "\n".join(f"> {line}" if line else ">" for line in lines)


_SHRUNK_MARKERS = ("Falsifying example:", "Failing test case:", "Counterexample:")


def _normalize_spec_quote(text: str) -> str:
    return " ".join((text or "").split()).casefold()


def _counterexample_rank(bug: dict[str, Any]) -> tuple[int, int]:
    """Rank counterexamples preferring Hypothesis/fast-check shrunk inputs, then shortest."""
    ce = bug.get("minimal_counterexample")
    ce_str = ce if isinstance(ce, str) else json.dumps(ce, ensure_ascii=False)
    is_shrunk = 0 if any(marker in ce_str for marker in _SHRUNK_MARKERS) else 1
    return (is_shrunk, len(ce_str.strip()))


def deduplicate_confirmed_bugs(
    findings: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any], int]]:
    """Group CONFIRMED_BUG findings by (file_path, symbol, normalized spec_quote).

    Returns (file_path, best_bug_dict, total_failing_test_cases), keeping the
    shortest counterexample while preferring Hypothesis/fast-check shrunk inputs.
    """
    groups: dict[tuple[str, str, str], tuple[str, dict[str, Any], int]] = {}
    order: list[tuple[str, str, str]] = []

    for file_path, item in findings:
        if item.get("verdict") != "CONFIRMED_BUG":
            continue
        norm_path = normalize_posix_path(file_path)
        key = (
            norm_path,
            str(item.get("symbol", "")),
            _normalize_spec_quote(str(item.get("spec_quote", ""))),
        )
        if key not in groups:
            groups[key] = (norm_path, item, 1)
            order.append(key)
        else:
            prev_path, prev_bug, count = groups[key]
            best_bug = item if _counterexample_rank(item) < _counterexample_rank(prev_bug) else prev_bug
            groups[key] = (prev_path, best_bug, count + 1)

    return [groups[key] for key in order]


def filter_confirmed_bugs(
    findings: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    """Keep strictly deduplicated CONFIRMED_BUG items."""
    return [(path, item) for path, item, _ in deduplicate_confirmed_bugs(findings)]


def render_markdown_report(
    confirmed_bugs: list[tuple[str, dict[str, Any]]],
    failure_counts: dict[tuple[str, str, str], int] | None = None,
) -> str:
    """Render one clean Markdown PR comment containing ONLY deduplicated CONFIRMED_BUG items."""
    lines = [REPORT_MARKER, "## BlindSpec Verification Report", ""]
    deduped = deduplicate_confirmed_bugs(confirmed_bugs)
    if not deduped:
        lines.append("No confirmed bugs found.")
        return "\n".join(lines) + "\n"

    noun = "bug" if len(deduped) == 1 else "bugs"
    lines.append(f"Found **{len(deduped)}** confirmed {noun}.")
    lines.append("")

    for idx, (file_path, bug, local_count) in enumerate(deduped, start=1):
        symbol = bug["symbol"]
        key = (
            normalize_posix_path(file_path),
            str(symbol),
            _normalize_spec_quote(str(bug.get("spec_quote", ""))),
        )
        total_count = failure_counts.get(key, local_count) if failure_counts else local_count
        count_suffix = f" ({total_count} failing test cases)" if total_count > 1 else ""
        ce_text, ce_lang = _format_counterexample(bug["minimal_counterexample"])
        spec_quote = bug["spec_quote"].strip()
        test_code = bug["test_code"].strip()

        lines.append(f"### {idx}. `CONFIRMED_BUG` — `{file_path}` :: `{symbol}`{count_suffix}")
        lines.append("")
        lines.append("**Shrunk Counterexample:**")
        lines.append(_markdown_fence(ce_text, ce_lang))
        lines.append("")
        lines.append("**Spec Quote:**")
        lines.append(_format_blockquote(spec_quote))
        if test_code:
            lang = "python" if language_for_path(file_path) == "python" else "typescript"
            lines.append("")
            lines.append("<details>")
            lines.append("<summary>Reproducing test</summary>")
            lines.append("")
            lines.append(_markdown_fence(test_code, lang))
            lines.append("")
            lines.append("</details>")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# GitHub API client (stdlib only)
# ---------------------------------------------------------------------------


class GitHubClient:
    """Minimal GitHub REST API client using Python stdlib ``urllib``."""

    def __init__(self, api_url: str, token: str, repository: str) -> None:
        self.api_url = api_url.rstrip("/")
        self.token = token
        self.repository = repository
        if "/" not in repository:
            raise BlindSpecError(f"Repository must be in 'owner/repo' format, got '{repository}'.")

    def _request(
        self,
        method: str,
        path: str,
        *,
        data: dict[str, Any] | None = None,
        accept: str = "application/vnd.github+json",
    ) -> tuple[bytes, dict[str, str]]:
        url = f"{self.api_url}{path}"
        headers = {
            "Accept": accept,
            "User-Agent": "blindspec-action",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        body_bytes = None
        if data is not None:
            body_bytes = json.dumps(data).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.read(), resp_headers
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise BlindSpecError(f"GitHub API {method} {path} failed with HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise BlindSpecError(f"GitHub API {method} {path} network error: {exc.reason}") from exc

    def get_json(self, path: str) -> tuple[Any, dict[str, str]]:
        raw, headers = self._request("GET", path)
        return json.loads(raw.decode("utf-8")), headers

    def get_paginated(self, path: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        page = 1
        sep = "&" if "?" in path else "?"
        while True:
            payload, headers = self.get_json(f"{path}{sep}per_page=100&page={page}")
            if not isinstance(payload, list):
                raise BlindSpecError(f"Expected list response from GitHub API {path}.")
            results.extend(payload)
            link = headers.get("link", "")
            if len(payload) < 100 and 'rel="next"' not in link:
                break
            if link and 'rel="next"' not in link:
                break
            page += 1
        return results

    def fetch_pull_request(self, pr_number: int) -> dict[str, Any]:
        data, _ = self.get_json(f"/repos/{self.repository}/pulls/{pr_number}")
        return data

    def fetch_issue(self, issue_number: int) -> dict[str, Any] | None:
        try:
            data, _ = self.get_json(f"/repos/{self.repository}/issues/{issue_number}")
        except BlindSpecError as exc:
            print(f"[blindspec] Warning: could not fetch issue #{issue_number}: {exc}", file=sys.stderr)
            return None
        if isinstance(data, dict) and "pull_request" in data:
            return None
        return data

    def fetch_pr_files(self, pr_number: int, head_sha: str) -> list[dict[str, str]]:
        raw_files = self.get_paginated(f"/repos/{self.repository}/pulls/{pr_number}/files")
        changed: list[dict[str, str]] = []
        for entry in raw_files:
            filename = normalize_posix_path(entry.get("filename", ""))
            status = entry.get("status", "")
            if status == "removed" or language_for_path(filename) is None:
                continue
            source = self.fetch_file_content(filename, head_sha)
            changed.append(
                {
                    "file_path": filename,
                    "source": source,
                    "patch": entry.get("patch") or "",
                }
            )
        return changed

    def fetch_file_content(self, file_path: str, ref: str) -> str:
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in file_path.split("/"))
        encoded_ref = urllib.parse.quote(ref, safe="")
        path = f"/repos/{self.repository}/contents/{encoded_path}?ref={encoded_ref}"
        raw, headers = self._request("GET", path, accept="application/vnd.github.raw+json")
        content_type = headers.get("content-type", "").lower()
        text = raw.decode("utf-8", errors="replace")
        if "application/json" in content_type:
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                return text
            if isinstance(payload, dict) and payload.get("encoding") == "base64":
                decoded = base64.b64decode(payload.get("content", ""))
                return decoded.decode("utf-8", errors="replace")
        return text

    def upsert_pr_comment(self, pr_number: int, body: str) -> str:
        comments = self.get_paginated(f"/repos/{self.repository}/issues/{pr_number}/comments")
        existing_id = None
        for comment in comments:
            if REPORT_MARKER in (comment.get("body") or ""):
                existing_id = comment.get("id")
                break
        if existing_id is not None:
            self._request(
                "PATCH",
                f"/repos/{self.repository}/issues/comments/{existing_id}",
                data={"body": body},
            )
            return f"updated:{existing_id}"
        raw, _ = self._request(
            "POST",
            f"/repos/{self.repository}/issues/{pr_number}/comments",
            data={"body": body},
        )
        created = json.loads(raw.decode("utf-8"))
        return f"created:{created.get('id', 'unknown')}"


def resolve_pr_number(explicit_pr: int | None, event_path: str | None) -> int:
    if explicit_pr is not None:
        return explicit_pr
    env_input = os.environ.get("INPUT_PR_NUMBER", "").strip()
    if env_input:
        try:
            return int(env_input)
        except ValueError as exc:
            raise BlindSpecError(f"Invalid INPUT_PR_NUMBER value: '{env_input}'.") from exc
    resolved_event_path = event_path or os.environ.get("GITHUB_EVENT_PATH", "").strip()
    if not resolved_event_path:
        raise BlindSpecError("Missing PR number. Pass --pr or run with GITHUB_EVENT_PATH set.")
    path = Path(resolved_event_path)
    if not path.is_file():
        raise BlindSpecError(f"GitHub event payload not found at '{path}'.")
    event = json.loads(path.read_text(encoding="utf-8"))
    pr_obj = event.get("pull_request")
    if isinstance(pr_obj, dict) and isinstance(pr_obj.get("number"), int):
        return pr_obj["number"]
    if isinstance(event.get("number"), int):
        return event["number"]
    raise BlindSpecError(f"Could not determine pull request number from '{path}'.")


# ---------------------------------------------------------------------------
# Local git diff loading (--local-diff)
# ---------------------------------------------------------------------------


def _run_git(repo_path: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise BlindSpecError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def parse_unified_diff(diff_text: str) -> list[dict[str, str]]:
    """Split a unified git diff into per-file patch entries, skipping deletions."""
    entries: list[dict[str, str]] = []
    current_path: str | None = None
    current_lines: list[str] = []
    is_deleted = False

    def flush() -> None:
        if current_path and not is_deleted and language_for_path(current_path) is not None:
            entries.append({"file_path": normalize_posix_path(current_path), "patch": "\n".join(current_lines)})

    for line in diff_text.splitlines():
        header = _DIFF_HEADER_PATTERN.match(line)
        if header:
            flush()
            current_path = header.group(2)
            current_lines = [line]
            is_deleted = False
            continue
        if current_path is None:
            continue
        if line.startswith("deleted file mode") or line == "+++ /dev/null":
            is_deleted = True
        elif line.startswith("+++ b/"):
            current_path = line[6:]
        current_lines.append(line)
    flush()
    return entries


def _target_end_ref(target: str) -> str | None:
    if "..." in target:
        end = target.split("...", 1)[1].strip()
        return end or "HEAD"
    if ".." in target:
        end = target.split("..", 1)[1].strip()
        return end or "HEAD"
    return None


def _load_local_source(repo_path: Path, rel_path: str, end_ref: str | None, staged: bool) -> str:
    if end_ref:
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=false", "show", f"{end_ref}:{rel_path}"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    if staged:
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=false", "show", f":{rel_path}"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    file_path = repo_path / rel_path
    if file_path.is_file():
        return file_path.read_text(encoding="utf-8", errors="replace")
    return ""


def load_local_diff(
    diff_target: str,
    repo_path: Path,
    spec_override: str | None,
) -> tuple[list[dict[str, str]], str]:
    """Load changed files and spec text from a local git diff or patch file."""
    target_path = Path(diff_target)
    staged = diff_target in {"staged", "cached", "--cached", "--staged"}
    end_ref: str | None = None

    if target_path.is_file():
        diff_text = target_path.read_text(encoding="utf-8", errors="replace")
    elif staged:
        diff_text = _run_git(repo_path, ["diff", "--no-color", "--no-ext-diff", "--cached", "-U3"])
    else:
        end_ref = _target_end_ref(diff_target)
        diff_text = _run_git(repo_path, ["diff", "--no-color", "--no-ext-diff", "-U3", diff_target])

    parsed = parse_unified_diff(diff_text)
    changed_files = [
        {
            "file_path": item["file_path"],
            "patch": item["patch"],
            "source": _load_local_source(repo_path, item["file_path"], end_ref, staged),
        }
        for item in parsed
    ]

    if spec_override is not None:
        spec_text = spec_override
    elif target_path.is_file() or staged:
        spec_text = ""
    elif ".." in diff_target:
        spec_text = _run_git(repo_path, ["log", "--format=%B", diff_target]).strip()
    else:
        proc = subprocess.run(
            ["git", "log", "-1", "--format=%B"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        spec_text = proc.stdout.strip() if proc.returncode == 0 else ""

    return changed_files, spec_text


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _write_github_output(confirmed_count: int, report_path: str) -> None:
    output_file = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not output_file:
        return
    with open(output_file, "a", encoding="utf-8") as fh:
        fh.write(f"confirmed-bugs={confirmed_count}\n")
        fh.write(f"report-path={report_path}\n")


def _parse_bool_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blindspec",
        description="Run BlindSpec verification against a GitHub PR or local git diff.",
    )
    parser.add_argument(
        "--local-diff",
        nargs="?",
        const="HEAD",
        default=None,
        metavar="TARGET",
        help="Analyze a local git diff (e.g. HEAD, staged, main...HEAD, or a .patch file) without GitHub.",
    )
    parser.add_argument("--spec", default=None, help="Specification text override for --local-diff.")
    parser.add_argument("--spec-file", default=None, help="Path to specification text file for --local-diff.")
    parser.add_argument("--repo-path", default=".", help="Path to the local git repository (default: '.').")
    parser.add_argument("--repo", default=None, help="GitHub repository in 'owner/repo' format.")
    parser.add_argument("--pr", type=int, default=None, help="Pull request number.")
    parser.add_argument("--token", default=None, help="GitHub API token (defaults to GITHUB_TOKEN).")
    parser.add_argument("--event-path", default=None, help="Path to GitHub event JSON payload.")
    parser.add_argument(
        "--api-url",
        default=None,
        help="GitHub API base URL (defaults to GITHUB_API_URL or https://api.github.com).",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Repository workspace directory for test execution (defaults to GITHUB_WORKSPACE or --repo-path).",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=None,
        help=(
            "Test generation mode (default: 'property', i.e. C4_prop: blind property-based "
            "tests + Spec-Ambiguity Filter; 'unit' runs C4_unit: blind unit tests + filter)."
        ),
    )
    parser.add_argument("--output", default=None, help="Optional path to write the rendered Markdown report.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip posting PR comments; with --local-diff, mask and validate contracts without calling an LLM.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.spec is not None and args.spec_file is not None:
            raise BlindSpecError("Pass either --spec or --spec-file, not both.")

        spec_override = args.spec
        if args.spec_file is not None:
            spec_path = Path(args.spec_file)
            if not spec_path.is_file():
                raise BlindSpecError(f"Spec file not found: '{spec_path}'.")
            spec_override = spec_path.read_text(encoding="utf-8")

        dry_run = args.dry_run or _parse_bool_env("INPUT_DRY_RUN")
        mode = resolve_mode(args.mode)
        workspace_path = Path(args.workspace or os.environ.get("GITHUB_WORKSPACE") or args.repo_path).resolve()

        if args.local_diff is not None:
            repo_path = Path(args.repo_path).resolve()
            changed_files, spec_text = load_local_diff(args.local_diff, repo_path, spec_override)
            findings = run_pipeline(
                changed_files, spec_text, workspace_path, mask_only=dry_run, mode=mode
            )
            deduped = deduplicate_confirmed_bugs(findings)
            confirmed = [(p, b) for p, b, _ in deduped]
            counts = {
                (normalize_posix_path(p), str(b["symbol"]), _normalize_spec_quote(b["spec_quote"])): c
                for p, b, c in deduped
            }
            report = render_markdown_report(confirmed, failure_counts=counts)
            sys.stdout.write(report)
        else:
            repository = (
                args.repo
                or os.environ.get("INPUT_REPOSITORY", "").strip()
                or os.environ.get("GITHUB_REPOSITORY", "").strip()
            )
            if not repository:
                raise BlindSpecError("Missing repository. Pass --repo or set GITHUB_REPOSITORY.")
            token = args.token or os.environ.get("GITHUB_TOKEN", "").strip()
            api_url = (
                args.api_url
                or os.environ.get("GITHUB_API_URL", "").strip()
                or "https://api.github.com"
            )
            pr_number = resolve_pr_number(args.pr, args.event_path)

            client = GitHubClient(api_url=api_url, token=token, repository=repository)
            pr = client.fetch_pull_request(pr_number)
            pr_title = pr.get("title") or ""
            pr_body = pr.get("body") or ""
            head_sha = (pr.get("head") or {}).get("sha") or ""
            if not head_sha:
                raise BlindSpecError(f"PR #{pr_number} response is missing head.sha.")

            issue_numbers = extract_linked_issue_numbers(f"{pr_title}\n{pr_body}", repository)
            linked_issues: list[tuple[int, str, str]] = []
            for num in issue_numbers:
                issue = client.fetch_issue(num)
                if issue is not None:
                    linked_issues.append((num, issue.get("title") or "", issue.get("body") or ""))

            spec_text = build_spec_text(pr_title, pr_body, linked_issues)
            changed_files = client.fetch_pr_files(pr_number, head_sha)
            findings = run_pipeline(changed_files, spec_text, workspace_path, mode=mode)
            deduped = deduplicate_confirmed_bugs(findings)
            confirmed = [(p, b) for p, b, _ in deduped]
            counts = {
                (normalize_posix_path(p), str(b["symbol"]), _normalize_spec_quote(b["spec_quote"])): c
                for p, b, c in deduped
            }
            report = render_markdown_report(confirmed, failure_counts=counts)

            if dry_run:
                sys.stdout.write(report)
            else:
                status = client.upsert_pr_comment(pr_number, report)
                print(f"[blindspec] PR #{pr_number} comment {status}.", file=sys.stderr)

        report_path_str = ""
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(report, encoding="utf-8")
            report_path_str = str(output_path)

        _write_github_output(len(confirmed), report_path_str)
        return 1 if confirmed else 0
    except BlindSpecError as exc:
        print(f"[blindspec] Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
