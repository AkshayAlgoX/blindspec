"""Dry-run and integration tests for src/cli.py, action.yml, and Dockerfile."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_PATH = REPO_ROOT / "src" / "cli.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import cli  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout


def _init_sample_repo(tmp_path: Path) -> Path:
    """Create a temporary git repo with base commit and modified .py/.ts/.tsx/.md files."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.email", "test@blindspec.local")
    _git(tmp_path, "config", "user.name", "BlindSpec Test")

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "discount.py").write_text(
        "def apply_discount(price: float, pct: float) -> float:\n"
        "    return price * (1.0 - pct / 100.0)\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "format.ts").write_text(
        "export function formatTotal(amount: number): string {\n"
        "  return `$${amount.toFixed(2)}`;\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "obsolete.py").write_text(
        "def removed_fn():\n"
        "    return 1\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# Sample\n", encoding="utf-8")

    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "Initial commit")

    # Modify .py, .ts, add .tsx, delete obsolete.py, and modify ignored README.md.
    (tmp_path / "pkg" / "discount.py").write_text(
        "def apply_discount(price: float, pct: float) -> float:\n"
        "    if pct < 0:\n"
        "        return price\n"
        "    return price - price * (pct / 100.0)\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "format.ts").write_text(
        "export function formatTotal(amount: number): string {\n"
        "  return `$${Math.max(0, amount).toFixed(2)}`;\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "Badge.tsx").write_text(
        "export function Badge(label: string) {\n"
        "  return <span>{label}</span>;\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "obsolete.py").unlink()
    (tmp_path / "README.md").write_text("# Updated Sample\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-m", "Apply discount cap spec\n\nDiscount must never exceed 50%.")
    return tmp_path


class _MockGitHubState:
    def __init__(self, files: list[dict[str, Any]], contents: dict[str, str], comments: list[dict[str, Any]]):
        self.files = files
        self.contents = contents
        self.comments = list(comments)
        self.posted_comments: list[dict[str, Any]] = []
        self.patched_comments: list[tuple[int, dict[str, Any]]] = []
        self.requests: list[tuple[str, str]] = []


def _start_mock_github(state: _MockGitHubState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if headers:
                for k, v in headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            state.requests.append(("GET", self.path))

            if path == "/repos/acme/demo/pulls/42":
                self._send_json(
                    200,
                    {
                        "number": 42,
                        "title": "Enforce discount bounds",
                        "body": "Updates pricing logic. Fixes #7 and refs: #99 (missing) and other/repo#8.",
                        "head": {"sha": "abc123def"},
                        "base": {"sha": "000111222"},
                    },
                )
                return

            if path == "/repos/acme/demo/issues/7":
                self._send_json(
                    200,
                    {
                        "number": 7,
                        "title": "Cap discounts at 50%",
                        "body": "Discount percentage must never exceed 50 for any non-negative price.",
                    },
                )
                return

            if path == "/repos/acme/demo/issues/99":
                self._send_json(404, {"message": "Not Found"})
                return

            if path == "/repos/acme/demo/pulls/42/files":
                page = int(qs.get("page", ["1"])[0])
                if page == 1:
                    self._send_json(200, state.files)
                else:
                    self._send_json(200, [])
                return

            if path.startswith("/repos/acme/demo/contents/"):
                rel = path[len("/repos/acme/demo/contents/") :]
                if rel in state.contents:
                    accept = self.headers.get("Accept", "")
                    if "raw" in accept and rel.endswith(".py"):
                        body = state.contents[rel].encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        encoded = base64.b64encode(state.contents[rel].encode("utf-8")).decode("ascii")
                        self._send_json(200, {"encoding": "base64", "content": encoded})
                    return
                self._send_json(404, {"message": "File Not Found"})
                return

            if path == "/repos/acme/demo/issues/42/comments":
                page = int(qs.get("page", ["1"])[0])
                self._send_json(200, state.comments if page == 1 else [])
                return

            self._send_json(404, {"message": f"Unhandled GET {path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.requests.append(("POST", self.path))
            if self.path == "/repos/acme/demo/issues/42/comments":
                new_id = 500 + len(state.posted_comments)
                state.posted_comments.append(body)
                self._send_json(201, {"id": new_id, "body": body["body"]})
                return
            self._send_json(404, {"message": f"Unhandled POST {self.path}"})

        def do_PATCH(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.requests.append(("PATCH", self.path))
            prefix = "/repos/acme/demo/issues/comments/"
            if self.path.startswith(prefix):
                comment_id = int(self.path[len(prefix) :])
                state.patched_comments.append((comment_id, body))
                self._send_json(200, {"id": comment_id, "body": body["body"]})
                return
            self._send_json(404, {"message": f"Unhandled PATCH {self.path}"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class BlindSpecCLITests(unittest.TestCase):
    def test_real_masking_and_schema_validation(self) -> None:
        py_src = "def add(a: int, b: int) -> int:\n    return a + b\n"
        py_patch = (
            "diff --git a/pkg/math.py b/pkg/math.py\n"
            "--- a/pkg/math.py\n"
            "+++ b/pkg/math.py\n"
            "@@ -1,2 +1,2 @@\n"
            "+    return a + b\n"
        )
        py_contracts = cli.run_masker("pkg/math.py", py_src, py_patch, "Add two ints.", "python")
        self.assertEqual(len(py_contracts), 1)
        self.assertIn("...", py_contracts[0]["masked_source"])
        self.assertNotIn("return a + b", py_contracts[0]["masked_source"])
        self.assertEqual(py_contracts[0]["changed_symbols"], ["add"])
        self.assertEqual(py_contracts[0]["language"], "python")

        ts_src = "export function greet(name: string): string {\n  return `hi ${name}`;\n}\n"
        ts_patch = (
            "diff --git a/pkg/greet.tsx b/pkg/greet.tsx\n"
            "--- a/pkg/greet.tsx\n"
            "+++ b/pkg/greet.tsx\n"
            "@@ -1,3 +1,3 @@\n"
            "+export function greet(name: string): string {\n"
        )
        ts_contracts = cli.run_masker("pkg/greet.tsx", ts_src, ts_patch, "Greet user.", "typescript")
        self.assertIn("{ /* HIDDEN */ }", ts_contracts[0]["masked_source"])
        self.assertNotIn("return `hi", ts_contracts[0]["masked_source"])
        self.assertEqual(ts_contracts[0]["changed_symbols"], ["greet"])
        self.assertEqual(ts_contracts[0]["language"], "typescript")

        with self.assertRaises(cli.BlindSpecError):
            cli.validate_masked_contract({**py_contracts[0], "extra": 1})
        with self.assertRaises(cli.BlindSpecError):
            cli.validate_verified_failure(
                {
                    "symbol": "add",
                    "test_code": "assert False",
                    "minimal_counterexample": {"a": 1},
                    "verdict": "INVALID",
                    "spec_quote": "Add two ints.",
                }
            )

    def test_local_diff_cli_dry_run_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_sample_repo(Path(tmp))
            report_file = repo / "report.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--local-diff",
                    "HEAD~1..HEAD",
                    "--dry-run",
                    "--repo-path",
                    str(repo),
                    "--output",
                    str(report_file),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("<!-- blindspec-report -->", proc.stdout)
            self.assertIn("No confirmed bugs found.", proc.stdout)
            self.assertNotIn("stub fallback", proc.stderr)
            self.assertEqual(report_file.read_text(encoding="utf-8"), proc.stdout)

    def test_local_diff_confirmed_bug_filters_other_verdicts_and_exits_one(self) -> None:
        from io import StringIO
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = _init_sample_repo(tmp_path / "repo")

            def fake_gen(contract: dict[str, Any], repo_root: Any = None) -> str:
                self.assertIn("masked_source", contract)
                self.assertNotIn("price - price", contract["masked_source"])
                return "def test_cap():\n    assert apply_discount(100, 80) >= 50\n"

            def fake_filter(repo_path: Any, contract: dict[str, Any], test_code: str) -> list[dict[str, Any]]:
                if contract["file_path"] != "pkg/discount.py":
                    return []
                self.assertIn("Discount must never exceed 50%", contract["spec_text"])
                return [
                    {
                        "symbol": "apply_discount",
                        "test_code": test_code,
                        "minimal_counterexample": {"price": 100.0, "pct": 80.0},
                        "verdict": "CONFIRMED_BUG",
                        "spec_quote": "Discount must never exceed 50%.",
                    },
                    {
                        "symbol": "apply_discount",
                        "test_code": "def test_ambig(): pass",
                        "minimal_counterexample": "pct=None",
                        "verdict": "AMBIGUOUS_SPEC",
                        "spec_quote": "Unclear handling of None.",
                    },
                    {
                        "symbol": "apply_discount",
                        "test_code": "def test_err(): pass",
                        "minimal_counterexample": "timeout",
                        "verdict": "TEST_ERROR",
                        "spec_quote": "N/A",
                    },
                ]

            buf = StringIO()
            with (
                patch.object(cli.bs_generator, "generate_tests", side_effect=fake_gen),
                patch.object(cli.bs_filter, "run_and_filter", side_effect=fake_filter),
                patch.object(sys, "stdout", buf),
            ):
                rc = cli.main(
                    [
                        "--local-diff",
                        "HEAD~1..HEAD",
                        "--repo-path",
                        str(repo),
                        "--spec",
                        "Discount must never exceed 50%.",
                    ]
                )
            out = buf.getvalue()
            self.assertEqual(rc, 1)
            self.assertIn("CONFIRMED_BUG", out)
            self.assertIn("pkg/discount.py", out)
            self.assertIn("apply_discount", out)
            self.assertIn('"pct": 80.0', out)
            self.assertIn("> Discount must never exceed 50%.", out)
            self.assertNotIn("AMBIGUOUS_SPEC", out)
            self.assertNotIn("TEST_ERROR", out)
            self.assertNotIn("Unclear handling of None.", out)

    def test_github_pr_mode_creates_and_updates_single_comment(self) -> None:
        from io import StringIO
        from unittest.mock import patch

        files = [
            {
                "filename": "pkg/discount.py",
                "status": "modified",
                "patch": (
                    "diff --git a/pkg/discount.py b/pkg/discount.py\n"
                    "--- a/pkg/discount.py\n"
                    "+++ b/pkg/discount.py\n"
                    "@@ -1,2 +1,2 @@\n"
                    "+    return price - price * (pct / 100.0)"
                ),
            },
            {
                "filename": "pkg/Badge.tsx",
                "status": "added",
                "patch": (
                    "diff --git a/pkg/Badge.tsx b/pkg/Badge.tsx\n"
                    "--- /dev/null\n"
                    "+++ b/pkg/Badge.tsx\n"
                    "@@ -0,0 +1,3 @@\n"
                    "+export function Badge(label: string) { return <span>{label}</span>; }"
                ),
            },
            {
                "filename": "pkg/obsolete.py",
                "status": "removed",
                "patch": "@@ -1,2 +0,0 @@\n-def removed_fn(): return 1",
            },
            {
                "filename": "README.md",
                "status": "modified",
                "patch": "@@ -1 +1 @@\n+# Updated",
            },
        ]
        contents = {
            "pkg/discount.py": "def apply_discount(price, pct):\n    return price - price * (pct / 100.0)\n",
            "pkg/Badge.tsx": "export function Badge(label: string) {\n  return <span>{label}</span>;\n}\n",
        }

        def fake_gen(contract: dict[str, Any], repo_root: Any = None) -> str:
            return "assert apply_discount(100, 90) >= 50"

        def fake_filter_confirmed(repo_path: Any, contract: dict[str, Any], test_code: str) -> list[dict[str, Any]]:
            if contract["file_path"] != "pkg/discount.py":
                return []
            self.assertIn("Enforce discount bounds", contract["spec_text"])
            self.assertIn("Linked Issue #7: Cap discounts at 50%", contract["spec_text"])
            self.assertIn("Discount percentage must never exceed 50", contract["spec_text"])
            return [
                {
                    "symbol": "apply_discount",
                    "test_code": test_code,
                    "minimal_counterexample": "price=100, pct=51",
                    "verdict": "CONFIRMED_BUG",
                    "spec_quote": "Discount percentage must never exceed 50 for any non-negative price.",
                },
                {
                    "symbol": "apply_discount",
                    "test_code": "skip",
                    "minimal_counterexample": "x=0",
                    "verdict": "TEST_ERROR",
                    "spec_quote": "should never appear",
                },
            ]

        def fake_filter_ambiguous(repo_path: Any, contract: dict[str, Any], test_code: str) -> list[dict[str, Any]]:
            return [
                {
                    "symbol": "apply_discount",
                    "test_code": "pass",
                    "minimal_counterexample": "pct=-1",
                    "verdict": "AMBIGUOUS_SPEC",
                    "spec_quote": "ambiguous only",
                }
            ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            event_path = tmp_path / "event.json"
            event_path.write_text(json.dumps({"pull_request": {"number": 42}}), encoding="utf-8")
            gh_output = tmp_path / "gh_output.txt"

            # 1) Create new PR comment (no existing BlindSpec comment).
            state_create = _MockGitHubState(files, contents, comments=[{"id": 1, "body": "Human comment"}])
            server, api_url = _start_mock_github(state_create)
            try:
                env = {
                    **os.environ,
                    "GITHUB_REPOSITORY": "acme/demo",
                    "GITHUB_EVENT_PATH": str(event_path),
                    "GITHUB_API_URL": api_url,
                    "GITHUB_TOKEN": "test-token",
                    "GITHUB_OUTPUT": str(gh_output),
                }
                with (
                    patch.dict(os.environ, env, clear=True),
                    patch.object(cli.bs_generator, "generate_tests", side_effect=fake_gen),
                    patch.object(cli.bs_filter, "run_and_filter", side_effect=fake_filter_confirmed),
                ):
                    rc = cli.main([])
            finally:
                server.shutdown()
                server.server_close()

            self.assertEqual(rc, 1)
            self.assertEqual(len(state_create.posted_comments), 1)
            self.assertEqual(len(state_create.patched_comments), 0)
            body = state_create.posted_comments[0]["body"]
            self.assertIn("<!-- blindspec-report -->", body)
            self.assertIn("price=100, pct=51", body)
            self.assertIn("> Discount percentage must never exceed 50 for any non-negative price.", body)
            self.assertNotIn("TEST_ERROR", body)
            self.assertNotIn("should never appear", body)
            self.assertIn(("GET", "/repos/acme/demo/issues/7"), state_create.requests)
            self.assertFalse(any("/issues/8" in path for _, path in state_create.requests))
            self.assertFalse(any("obsolete.py" in path for _, path in state_create.requests))
            self.assertFalse(any("README.md" in path for _, path in state_create.requests))
            self.assertIn("confirmed-bugs=1", gh_output.read_text(encoding="utf-8"))

            # 1b) --dry-run prints Markdown to stdout and posts/patches nothing.
            state_dry = _MockGitHubState(files, contents, comments=[])
            server_dry, api_url_dry = _start_mock_github(state_dry)
            dry_buf = StringIO()
            try:
                env_dry = {
                    **os.environ,
                    "GITHUB_REPOSITORY": "acme/demo",
                    "GITHUB_EVENT_PATH": str(event_path),
                    "GITHUB_API_URL": api_url_dry,
                    "GITHUB_TOKEN": "test-token",
                }
                with (
                    patch.dict(os.environ, env_dry, clear=True),
                    patch.object(cli.bs_generator, "generate_tests", side_effect=fake_gen),
                    patch.object(cli.bs_filter, "run_and_filter", side_effect=fake_filter_confirmed),
                    patch.object(sys, "stdout", dry_buf),
                ):
                    rc_dry = cli.main(["--dry-run"])
            finally:
                server_dry.shutdown()
                server_dry.server_close()

            self.assertEqual(rc_dry, 1)
            self.assertEqual(len(state_dry.posted_comments), 0)
            self.assertEqual(len(state_dry.patched_comments), 0)
            self.assertIn("price=100, pct=51", dry_buf.getvalue())

            # 2) Update existing BlindSpec comment idempotently and exit 0 when no CONFIRMED_BUG.
            state_update = _MockGitHubState(
                files,
                contents,
                comments=[{"id": 77, "body": "<!-- blindspec-report -->\nold report"}],
            )
            server2, api_url2 = _start_mock_github(state_update)
            try:
                env2 = {
                    **os.environ,
                    "GITHUB_REPOSITORY": "acme/demo",
                    "GITHUB_EVENT_PATH": str(event_path),
                    "GITHUB_API_URL": api_url2,
                    "GITHUB_TOKEN": "test-token",
                }
                with (
                    patch.dict(os.environ, env2, clear=True),
                    patch.object(cli.bs_generator, "generate_tests", side_effect=fake_gen),
                    patch.object(cli.bs_filter, "run_and_filter", side_effect=fake_filter_ambiguous),
                ):
                    rc2 = cli.main([])
            finally:
                server2.shutdown()
                server2.server_close()

            self.assertEqual(rc2, 0)
            self.assertEqual(len(state_update.posted_comments), 0)
            self.assertEqual(len(state_update.patched_comments), 1)
            comment_id, patch_body = state_update.patched_comments[0]
            self.assertEqual(comment_id, 77)
            self.assertIn("No confirmed bugs found.", patch_body["body"])
            self.assertNotIn("AMBIGUOUS_SPEC", patch_body["body"])
            self.assertNotIn("ambiguous only", patch_body["body"])

    def test_local_diff_staged_and_patch_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_sample_repo(Path(tmp) / "repo")
            (repo / "pkg" / "discount.py").write_text(
                "def apply_discount(price: float, pct: float) -> float:\n"
                "    return max(0.0, price * (1.0 - min(pct, 50.0) / 100.0))\n",
                encoding="utf-8",
            )
            _git(repo, "add", "pkg/discount.py")
            patch_file = Path(tmp) / "changes.patch"
            patch_file.write_text(_git(repo, "diff", "--cached"), encoding="utf-8")

            for target in ("staged", str(patch_file)):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(CLI_PATH),
                        "--local-diff",
                        target,
                        "--dry-run",
                        "--repo-path",
                        str(repo),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"target={target}: {proc.stderr}")
                self.assertIn("No confirmed bugs found.", proc.stdout)

    def test_deduplicates_confirmed_bugs_prefers_shrunk_and_shows_count(self) -> None:
        quote = "Must raise ValueError when percent is negative."
        findings = [
            (
                "pkg/discount.py",
                {
                    "symbol": "apply_discount",
                    "test_code": "def test_a(): pass",
                    "minimal_counterexample": "Case: test_a[-5.0]\nFailed: DID NOT RAISE ValueError",
                    "verdict": "CONFIRMED_BUG",
                    "spec_quote": quote,
                },
            ),
            (
                "pkg/discount.py",
                {
                    "symbol": "apply_discount",
                    "test_code": "def test_b(): pass",
                    "minimal_counterexample": (
                        "Falsifying example: test_b(price=0.0, percent=-0.01)\n"
                        "Failed: DID NOT RAISE ValueError"
                    ),
                    "verdict": "CONFIRMED_BUG",
                    "spec_quote": "  must raise valueerror when percent is negative. ",
                },
            ),
            (
                "pkg/discount.py",
                {
                    "symbol": "apply_discount",
                    "test_code": "def test_c(): pass",
                    "minimal_counterexample": "Case: test_c[-1.0]\nFailed: DID NOT RAISE ValueError",
                    "verdict": "CONFIRMED_BUG",
                    "spec_quote": quote,
                },
            ),
        ]
        deduped = cli.filter_confirmed_bugs(findings)
        self.assertEqual(len(deduped), 1)
        self.assertIn("Falsifying example:", deduped[0][1]["minimal_counterexample"])

        report = cli.render_markdown_report(findings)
        self.assertIn("Found **1** confirmed bug.", report)
        self.assertIn("(3 failing test cases)", report)
        self.assertIn("Falsifying example: test_b(price=0.0, percent=-0.01)", report)
        self.assertNotIn("test_c[-1.0]", report)

    def test_action_and_dockerfile_sanity(self) -> None:
        action_text = (REPO_ROOT / "action.yml").read_text(encoding="utf-8")
        dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        workflow_text = (REPO_ROOT / ".github" / "workflows" / "dogfood.yml").read_text(encoding="utf-8")
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

        self.assertIn("using: 'docker'", action_text)
        self.assertIn("image: 'Dockerfile'", action_text)
        self.assertIn("github-token:", action_text)
        self.assertIn("mode:", action_text)
        self.assertIn("default: 'property'", action_text)
        self.assertIn("INPUT_MODE", action_text)
        self.assertIn("confirmed-bugs:", action_text)
        self.assertIn("branding:", action_text)
        self.assertIn("icon: 'shield'", action_text)
        self.assertIn("color: 'blue'", action_text)
        self.assertIn("author:", action_text)

        self.assertIn('ENTRYPOINT ["python", "/app/src/cli.py"]', dockerfile_text)
        self.assertIn("safe.directory", dockerfile_text)
        self.assertIn("nodejs", dockerfile_text)
        self.assertIn("npm", dockerfile_text)
        self.assertIn("COPY requirements.txt /app/requirements.txt", dockerfile_text)

        self.assertIn("MIT License", license_text)
        self.assertIn("uses: ./", workflow_text)
        self.assertIn("--local-diff HEAD~1..HEAD --dry-run", workflow_text)
        self.assertIn("C4_prop", readme_text)
        self.assertIn("bench/gha_final/summary.csv", readme_text)
        stats = json.loads((REPO_ROOT / "paper/stats_summary.json").read_text(encoding="utf-8"))
        for condition, row in stats["conditions"].items():
            prefix = f"| `{condition}` |"
            line, = (line for line in readme_text.splitlines() if line.startswith(prefix))
            self.assertIn(f"{row['n_evaluated']}/{row['n_tasks']}", line)
            self.assertIn(f"{row['precision']*100:.1f}% ({row['f2p_count']}/{row['precision_denom']})", line)

    def test_cli_mode_defaults_to_property_and_respects_flag_and_env(self) -> None:
        from unittest.mock import patch

        self.assertEqual(cli.resolve_mode(None), "property")
        with patch.dict(os.environ, {"INPUT_MODE": "unit"}, clear=False):
            self.assertEqual(cli.resolve_mode(None), "unit")
            self.assertEqual(cli.resolve_mode("property"), "property")
        with patch.dict(os.environ, {"INPUT_MODE": "bogus"}, clear=False):
            with self.assertRaises(cli.BlindSpecError):
                cli.resolve_mode(None)

        seen_modes: list[str] = []

        def fake_gen(contract: dict[str, Any], repo_root: Any = None, **kwargs: Any) -> str:
            seen_modes.append(kwargs.get("mode", "property"))
            return "def test_ok(): assert True\n"

        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_sample_repo(Path(tmp))
            with (
                patch.object(cli.bs_generator, "generate_tests", side_effect=fake_gen),
                patch.object(cli.bs_filter, "run_and_filter", return_value=[]),
            ):
                rc_default = cli.main(["--local-diff", "HEAD~1..HEAD", "--repo-path", str(repo)])
                rc_unit = cli.main(
                    ["--local-diff", "HEAD~1..HEAD", "--repo-path", str(repo), "--mode", "unit"]
                )
        self.assertEqual(rc_default, 0)
        self.assertEqual(rc_unit, 0)
        self.assertIn("property", seen_modes)
        self.assertIn("unit", seen_modes)


if __name__ == "__main__":
    unittest.main()
