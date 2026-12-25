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
    def test_stub_masking_and_schema_validation(self) -> None:
        py_src = "def add(a: int, b: int) -> int:\n    return a + b\n"
        py_contracts = cli._stub_mask_file("pkg/math.py", py_src, "@@ -1,2 +1,2 @@\n+    return a + b", "Add two ints.", "python")
        self.assertEqual(len(py_contracts), 1)
        self.assertIn("...", py_contracts[0]["masked_source"])
        self.assertNotIn("return a + b", py_contracts[0]["masked_source"])
        self.assertEqual(py_contracts[0]["changed_symbols"], ["add"])
        self.assertEqual(py_contracts[0]["language"], "python")

        ts_src = "export function greet(name: string): string {\n  return `hi ${name}`;\n}\n"
        ts_contracts = cli._stub_mask_file("pkg/greet.tsx", ts_src, "@@ -1,3 +1,3 @@\n+export function greet", "Greet user.", "typescript")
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

    def test_local_diff_cli_dry_run_stubs_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_sample_repo(Path(tmp))
            report_file = repo / "report.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--local-diff",
                    "HEAD~1..HEAD",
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
            self.assertIn("stub fallback", proc.stderr)
            self.assertEqual(report_file.read_text(encoding="utf-8"), proc.stdout)

    def test_local_diff_confirmed_bug_filters_other_verdicts_and_exits_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = _init_sample_repo(tmp_path / "repo")
            overlay = tmp_path / "overlay"
            (overlay / "src").mkdir(parents=True)
            (overlay / "src" / "__init__.py").write_text("", encoding="utf-8")
            (overlay / "src" / "masker.py").write_text(
                "def mask_contract(file_path, source, patch, spec_text, language):\n"
                "    return {\n"
                "        'file_path': file_path,\n"
                "        'language': language,\n"
                "        'spec_text': spec_text,\n"
                "        'masked_source': '...' if language == 'python' else '{ /* HIDDEN */ }',\n"
                "        'changed_symbols': ['apply_discount'] if file_path.endswith('.py') else ['formatTotal'],\n"
                "    }\n",
                encoding="utf-8",
            )
            (overlay / "src" / "generator.py").write_text(
                "def generate_tests(contract):\n"
                "    assert 'masked_source' in contract\n"
                "    return ['def test_cap(): assert apply_discount(100, 80) >= 50']\n",
                encoding="utf-8",
            )
            (overlay / "src" / "filter.py").write_text(
                "def filter_failures(contract, generated_tests):\n"
                "    if contract['file_path'] != 'pkg/discount.py':\n"
                "        return []\n"
                "    assert 'Discount must never exceed 50%' in contract['spec_text']\n"
                "    return [\n"
                "        {\n"
                "            'symbol': 'apply_discount',\n"
                "            'test_code': generated_tests[0],\n"
                "            'minimal_counterexample': {'price': 100.0, 'pct': 80.0},\n"
                "            'verdict': 'CONFIRMED_BUG',\n"
                "            'spec_quote': 'Discount must never exceed 50%.',\n"
                "        },\n"
                "        {\n"
                "            'symbol': 'apply_discount',\n"
                "            'test_code': 'def test_ambig(): pass',\n"
                "            'minimal_counterexample': 'pct=None',\n"
                "            'verdict': 'AMBIGUOUS_SPEC',\n"
                "            'spec_quote': 'Unclear handling of None.',\n"
                "        },\n"
                "        {\n"
                "            'symbol': 'apply_discount',\n"
                "            'test_code': 'def test_err(): pass',\n"
                "            'minimal_counterexample': 'timeout',\n"
                "            'verdict': 'TEST_ERROR',\n"
                "            'spec_quote': 'N/A',\n"
                "        },\n"
                "    ]\n",
                encoding="utf-8",
            )
            # Load real CLI plus overlay modules in an isolated subprocess to verify full pipeline wiring.
            # Notice we copy src/cli.py into overlay/src/cli.py so REPO_ROOT resolves to overlay.
            (overlay / "src" / "cli.py").write_text(CLI_PATH.read_text(encoding="utf-8"), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(overlay / "src" / "cli.py"),
                    "--local-diff",
                    "HEAD~1..HEAD",
                    "--repo-path",
                    str(repo),
                    "--spec",
                    "Discount must never exceed 50%.",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 1, msg=proc.stderr)
            self.assertIn("CONFIRMED_BUG", proc.stdout)
            self.assertIn("pkg/discount.py", proc.stdout)
            self.assertIn("apply_discount", proc.stdout)
            self.assertIn('"pct": 80.0', proc.stdout)
            self.assertIn("> Discount must never exceed 50%.", proc.stdout)
            self.assertNotIn("AMBIGUOUS_SPEC", proc.stdout)
            self.assertNotIn("TEST_ERROR", proc.stdout)
            self.assertNotIn("Unclear handling of None.", proc.stdout)

    def test_github_pr_mode_creates_and_updates_single_comment(self) -> None:
        files = [
            {
                "filename": "pkg/discount.py",
                "status": "modified",
                "patch": "@@ -1,2 +1,2 @@\n+    return price - price * (pct / 100.0)",
            },
            {
                "filename": "pkg/Badge.tsx",
                "status": "added",
                "patch": "@@ -0,0 +1,3 @@\n+export function Badge(label: string) { return <span>{label}</span>; }",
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

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            event_path = tmp_path / "event.json"
            event_path.write_text(json.dumps({"pull_request": {"number": 42}}), encoding="utf-8")
            gh_output = tmp_path / "gh_output.txt"

            overlay = tmp_path / "overlay"
            (overlay / "src").mkdir(parents=True)
            (overlay / "src" / "cli.py").write_text(CLI_PATH.read_text(encoding="utf-8"), encoding="utf-8")
            (overlay / "src" / "masker.py").write_text(
                "def mask_file(file_path, source, patch, spec_text, language):\n"
                "    return {\n"
                "        'file_path': file_path,\n"
                "        'language': language,\n"
                "        'spec_text': spec_text,\n"
                "        'masked_source': '...' if language == 'python' else '{ /* HIDDEN */ }',\n"
                "        'changed_symbols': ['apply_discount'],\n"
                "    }\n",
                encoding="utf-8",
            )
            (overlay / "src" / "generator.py").write_text(
                "def generate(contract):\n"
                "    return ['assert apply_discount(100, 90) >= 50']\n",
                encoding="utf-8",
            )
            (overlay / "src" / "filter.py").write_text(
                "def run_and_filter(contract, generated_tests):\n"
                "    if contract['file_path'] != 'pkg/discount.py':\n"
                "        return []\n"
                "    assert 'Enforce discount bounds' in contract['spec_text']\n"
                "    assert 'Linked Issue #7: Cap discounts at 50%' in contract['spec_text']\n"
                "    assert 'Discount percentage must never exceed 50' in contract['spec_text']\n"
                "    return [\n"
                "        {\n"
                "            'symbol': 'apply_discount',\n"
                "            'test_code': generated_tests[0],\n"
                "            'minimal_counterexample': 'price=100, pct=51',\n"
                "            'verdict': 'CONFIRMED_BUG',\n"
                "            'spec_quote': 'Discount percentage must never exceed 50 for any non-negative price.',\n"
                "        },\n"
                "        {\n"
                "            'symbol': 'apply_discount',\n"
                "            'test_code': 'skip',\n"
                "            'minimal_counterexample': 'x=0',\n"
                "            'verdict': 'TEST_ERROR',\n"
                "            'spec_quote': 'should never appear',\n"
                "        },\n"
                "    ]\n",
                encoding="utf-8",
            )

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
                proc = subprocess.run(
                    [sys.executable, str(overlay / "src" / "cli.py")],
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
            finally:
                server.shutdown()
                server.server_close()

            self.assertEqual(proc.returncode, 1, msg=proc.stderr)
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
            try:
                env_dry = {
                    **os.environ,
                    "GITHUB_REPOSITORY": "acme/demo",
                    "GITHUB_EVENT_PATH": str(event_path),
                    "GITHUB_API_URL": api_url_dry,
                    "GITHUB_TOKEN": "test-token",
                }
                proc_dry = subprocess.run(
                    [sys.executable, str(overlay / "src" / "cli.py"), "--dry-run"],
                    env=env_dry,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
            finally:
                server_dry.shutdown()
                server_dry.server_close()

            self.assertEqual(proc_dry.returncode, 1, msg=proc_dry.stderr)
            self.assertEqual(len(state_dry.posted_comments), 0)
            self.assertEqual(len(state_dry.patched_comments), 0)
            self.assertIn("price=100, pct=51", proc_dry.stdout)

            # 2) Update existing BlindSpec comment idempotently and exit 0 when no CONFIRMED_BUG.
            (overlay / "src" / "filter.py").write_text(
                "def run_and_filter(contract, generated_tests):\n"
                "    return [\n"
                "        {\n"
                "            'symbol': 'apply_discount',\n"
                "            'test_code': 'pass',\n"
                "            'minimal_counterexample': 'pct=-1',\n"
                "            'verdict': 'AMBIGUOUS_SPEC',\n"
                "            'spec_quote': 'ambiguous only',\n"
                "        }\n"
                "    ]\n",
                encoding="utf-8",
            )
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
                proc2 = subprocess.run(
                    [sys.executable, str(overlay / "src" / "cli.py")],
                    env=env2,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
            finally:
                server2.shutdown()
                server2.server_close()

            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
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

    def test_action_and_dockerfile_sanity(self) -> None:
        action_text = (REPO_ROOT / "action.yml").read_text(encoding="utf-8")
        dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("using: 'docker'", action_text)
        self.assertIn("image: 'Dockerfile'", action_text)
        self.assertIn("github-token:", action_text)
        self.assertIn("confirmed-bugs:", action_text)
        self.assertIn('ENTRYPOINT ["python", "/app/src/cli.py"]', dockerfile_text)
        self.assertIn("safe.directory", dockerfile_text)


if __name__ == "__main__":
    unittest.main()
