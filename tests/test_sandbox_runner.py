"""Offline unit tests for bench/sandbox_runner.py and full-file AST masking."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import masking  # noqa: E402
import sandbox_runner  # noqa: E402


def _create_bare_repo_fixture(tmp_path: Path) -> tuple[Path, str, str, str, str]:
    """Create a local bare git repo cached in sandbox_runner format."""
    work = tmp_path / "work"
    work.mkdir()

    def git(cwd: Path, *args: str) -> str:
        proc = subprocess.run(
            ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True
        )
        return proc.stdout

    git(work, "init", "-b", "main")
    git(work, "config", "user.name", "Test")
    git(work, "config", "user.email", "test@example.com")

    (work / "pkg").mkdir()
    (work / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (work / "pkg" / "calc.py").write_text(
        '''class Calc:
    """Simple calculator."""

    def add(self, a: int, b: int) -> int:
        """Return a + b."""
        secret_bug_offset = 1
        return a + b + secret_bug_offset
''',
        encoding="utf-8",
    )
    (work / "tests").mkdir()
    (work / "tests" / "test_calc.py").write_text(
        "from pkg.calc import Calc\n\ndef test_smoke():\n    assert Calc is not None\n",
        encoding="utf-8",
    )
    git(work, "add", ".")
    git(work, "commit", "-m", "base")
    base_sha = git(work, "rev-parse", "HEAD").strip()

    (work / "pkg" / "calc.py").write_text(
        '''class Calc:
    """Simple calculator."""

    def add(self, a: int, b: int) -> int:
        """Return a + b."""
        return a + b
''',
        encoding="utf-8",
    )
    patch = git(work, "diff", "pkg/calc.py")
    (work / "tests" / "test_calc.py").write_text(
        "from pkg.calc import Calc\n\n"
        "def test_smoke():\n    assert Calc is not None\n\n"
        "def test_add_exact():\n    assert Calc().add(2, 3) == 5\n",
        encoding="utf-8",
    )
    test_patch = git(work, "diff", "tests/test_calc.py")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    bare = sandbox_runner.repo_cache_path("acme/calc", cache_dir)
    git(tmp_path, "clone", "--bare", str(work), str(bare))
    return cache_dir, base_sha, patch, test_patch, "acme/calc"


def test_sandbox_runner_fail_on_buggy_pass_on_fixed_and_full_file_mask(tmp_path: Path) -> None:
    cache_dir, base_sha, patch, test_patch, slug = _create_bare_repo_fixture(tmp_path)
    task = {
        "instance_id": "acme__calc-1",
        "repo": slug,
        "language": "python",
        "base_commit": base_sha,
        "patch": patch,
        "test_patch": test_patch,
        "source_files": ["pkg/calc.py"],
        "fail_to_pass": ["tests/test_calc.py::test_add_exact"],
        "problem_statement": "Calc.add must return a + b.",
    }
    task_json = tmp_path / "task.json"
    task_json.write_text(json.dumps(task), encoding="utf-8")
    tpatch_file = tmp_path / "test.patch"
    tpatch_file.write_text(test_patch, encoding="utf-8")

    buggy = subprocess.run(
        [
            sys.executable,
            str(BENCH_DIR / "sandbox_runner.py"),
            "--task",
            str(task_json),
            "--test",
            str(tpatch_file),
            "--side",
            "buggy",
            "--lang",
            "python",
            "--cache-dir",
            str(cache_dir),
            "--no-docker",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert buggy.returncode == 1, buggy.stderr
    b_data = json.loads(buggy.stdout)
    assert b_data["status"] == "fail"
    assert set(b_data.keys()) == {"status", "stdout", "stderr", "runtime_s"}

    fixed = subprocess.run(
        [
            sys.executable,
            str(BENCH_DIR / "sandbox_runner.py"),
            "--task",
            str(task_json),
            "--test",
            str(tpatch_file),
            "--side",
            "fixed",
            "--lang",
            "python",
            "--cache-dir",
            str(cache_dir),
            "--no-docker",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fixed.returncode == 0, fixed.stderr
    f_data = json.loads(fixed.stdout)
    assert f_data["status"] == "pass"

    # Full-file AST masking via cached bare repo must yield ast_body_mask with zero body leak.
    full_sources = sandbox_runner.read_files_from_cache(
        slug, base_sha, ["pkg/calc.py"], cache_dir=cache_dir
    )
    schema = json.loads((REPO_ROOT / "contracts" / "schema.json").read_text(encoding="utf-8"))
    results = masking.build_masked_contracts(task, schema, full_sources=full_sources)
    assert len(results) == 1
    assert results[0].mask_mode == "ast_body_mask"
    assert results[0].contract["changed_symbols"] == ["Calc.add"]
    assert "secret_bug_offset" not in results[0].contract["masked_source"]
    assert '"""Return a + b."""' in results[0].contract["masked_source"]


def test_sandbox_runner_missing_test_returns_error_exit_2(tmp_path: Path) -> None:
    task_json = tmp_path / "task.json"
    task_json.write_text(json.dumps({"repo": "acme/missing", "base_commit": "deadbeef"}), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_DIR / "sandbox_runner.py"),
            "--task",
            str(task_json),
            "--test",
            str(tmp_path / "does_not_exist.py"),
            "--side",
            "buggy",
            "--lang",
            "python",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--no-docker",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    payload = json.loads(proc.stdout)
    assert payload["status"] == "error"


def test_run_eval_task_ids_file_filters_and_preserves_order(tmp_path: Path) -> None:
    import run_eval  # type: ignore[import-not-found]

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows = [
        {"instance_id": "a-1", "language": "python"},
        {"instance_id": "b-2", "language": "python"},
        {"instance_id": "c-3", "language": "python"},
    ]
    (data_dir / "python_slice.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("# verified\nc-3\na-1\nmissing-99\n\na-1\n", encoding="utf-8")

    selected = run_eval.load_tasks(data_dir, ["python"], limit=None, task_ids_file=ids_file)
    assert [t["instance_id"] for t in selected] == ["c-3", "a-1"]

    limited = run_eval.load_tasks(data_dir, ["python"], limit=1, task_ids_file=ids_file)
    assert [t["instance_id"] for t in limited] == ["c-3"]
