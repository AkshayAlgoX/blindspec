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


def test_run_eval_c1_fairness_resume_safety_and_auto_repair(tmp_path: Path, monkeypatch) -> None:
    import run_eval  # type: ignore[import-not-found]
    import masking as bench_masking  # type: ignore[import-not-found]

    # 1. C1 receives full unmasked buggy source file (not just a 3-line diff hunk).
    full_py = (
        "def helper():\n    return 1\n\n"
        "def target(x):\n    secret_body_var = 42\n    return x + secret_body_var\n"
    )
    task = {
        "instance_id": "acme__demo-1",
        "repo": "acme/demo",
        "language": "python",
        "problem_statement": "target(x) must return x.",
        "patch": "diff --git a/demo.py b/demo.py\n--- a/demo.py\n+++ b/demo.py\n@@ -5,2 +5,2 @@\n-    return x + secret_body_var\n+    return x\n",
    }
    mr = bench_masking.MaskResult(
        contract={
            "file_path": "demo.py",
            "language": "python",
            "spec_text": "target(x) must return x.",
            "masked_source": "def helper():\n    ...\n\ndef target(x):\n    ...\n",
            "changed_symbols": ["target"],
        },
        mask_mode="ast_body_mask",
        hunk_count=1,
    )
    _, c1_user = run_eval.build_prompt_for_condition("C1", task, [mr], full_sources={"demo.py": full_py})
    assert "## Full Buggy Source Files" in c1_user
    assert "def helper():" in c1_user
    assert "secret_body_var = 42" in c1_user
    assert "## Buggy Unified Diff" not in c1_user

    _, c2_user = run_eval.build_prompt_for_condition("C2", task, [mr], full_sources={"demo.py": full_py})
    assert "secret_body_var" not in c2_user

    # 2. --resume never reuses dry_run entries when running in live mode.
    log_dir = tmp_path / "logs"
    tasks_dir = log_dir / "tasks"
    tasks_dir.mkdir(parents=True)
    log_file = tasks_dir / "acme__demo-1.jsonl"
    log_file.write_text(
        "\n".join(
            [
                json.dumps({"instance_id": "acme__demo-1", "condition": "C1", "mode": "dry_run", "eval_status": "dry_run"}),
                json.dumps({"instance_id": "acme__demo-1", "condition": "C2", "mode": "live", "eval_status": "error"}),
                json.dumps({"instance_id": "acme__demo-1", "condition": "C3", "mode": "live", "eval_status": "ok"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert run_eval.load_completed_keys(log_dir, mode="live") == {("acme__demo-1", "C3")}
    assert run_eval.load_completed_keys(log_dir, mode="dry_run") == {("acme__demo-1", "C1")}
    live_records = run_eval.collect_latest_records(log_dir, {"acme__demo-1"}, ["C1", "C2", "C3"], mode="live")
    assert all(r["mode"] == "live" for r in live_records)
    assert {r["condition"] for r in live_records} == {"C2", "C3"}

    # 3. Auto-repair loop retries syntax + import error up to 2 times for C3 without leaking raw source.
    llm_responses = iter(
        [
            ("```python\ndef test_bad(:\n```", 10, 5),
            ("```python\nfrom demo import wrong_name\ndef test_x(): pass\n```", 12, 6),
            ("```python\nfrom demo import target\ndef test_x(): assert target(1) == 1\n```", 14, 7),
        ]
    )
    sandbox_calls = iter(
        [
            ("error", "ImportError: cannot import name 'wrong_name'"),
            ("error", "ImportError: cannot import name 'wrong_name'"),
            ("fail", "AssertionError"),
            ("pass", ""),
        ]
    )
    seen_user_prompts: list[str] = []

    def fake_llm(_p, _a, _m, _sys, usr):
        seen_user_prompts.append(usr)
        return next(llm_responses)

    def fake_sandbox(_cmd, _task, _code, side):
        return next(sandbox_calls)

    monkeypatch.setattr(run_eval, "call_llm", fake_llm)
    monkeypatch.setattr(run_eval, "run_sandbox_check", fake_sandbox)
    code, syn_ok, b_st, _b_out, f_st, _f_out, pt, ct, repairs = run_eval._generate_with_repair(
        condition="C3",
        provider="gemini",
        api_base=None,
        model="gemini-3.5-flash-lite",
        sys_prompt="sys",
        user_prompt="initial",
        task=task,
        contracts=[mr.contract],
        lang="python",
        is_tsx=False,
        sandbox_cmd="unused",
        max_retries=2,
    )
    assert syn_ok is True
    assert (b_st, f_st) == ("fail", "pass")
    assert (pt, ct) == (36, 18)
    assert repairs == 2
    assert "target(1) == 1" in code
    assert all("secret_body_var" not in p for p in seen_user_prompts)


def test_run_eval_f2p_precision_c4_hydration_per_test_filter_and_leak_audit(
    tmp_path: Path, monkeypatch
) -> None:
    import csv
    import run_eval  # type: ignore[import-not-found]
    import masking as bench_masking  # type: ignore[import-not-found]

    # 1. F2P/P2F/precision math: failing on fixed is NEVER counted as true_f2p.
    assert run_eval.compute_f2p_p2f("fail", "pass") == (True, False)
    assert run_eval.compute_f2p_p2f("fail", "fail") == (False, True)
    assert run_eval.compute_f2p_p2f("pass", "pass") == (False, False)
    assert run_eval.compute_f2p_p2f("pass", "fail") == (False, True)

    summary_path = tmp_path / "summary.csv"
    rows = run_eval.write_summary_csv(
        summary_path,
        [
            {"condition": "C1", "eval_status": "ok", "f2p_catch": True, "p2f_false_positive": False, "schema_valid": True, "leak_check_passed": True},
            {"condition": "C1", "eval_status": "ok", "f2p_catch": False, "p2f_false_positive": True, "schema_valid": True, "leak_check_passed": True},
        ],
        ["C1"],
        mode="live",
        model="gemini-3.5-flash-lite",
    )
    assert rows[0]["f2p_rate"] == "0.5000"
    assert rows[0]["p2f_rate"] == "0.5000"
    assert rows[0]["precision"] == "0.5000"
    with summary_path.open("r", encoding="utf-8") as fh:
        parsed_csv = list(csv.DictReader(fh))
    assert "precision" in parsed_csv[0]
    assert parsed_csv[0]["precision"] == "0.5000"

    # 2. Per-test parser + filter keeps imports/fixtures and ONLY CONFIRMED_BUG test.
    mixed_suite = (
        "import pytest\n"
        "from pkg.calc import add\n\n"
        "@pytest.fixture\n"
        "def base_val():\n"
        "    return 2\n\n"
        "def test_real_bug(base_val):\n"
        "    assert add(base_val, 3) == 5\n\n"
        "def test_bogus_assumption():\n"
        "    with pytest.raises(ValueError):\n"
        "        add(1, 2)\n"
    )
    buggy_out = (
        "=== FAILURES ===\n"
        "___ test_real_bug ___\n"
        "E   AssertionError: assert 6 == 5\n"
        "___ test_bogus_assumption ___\n"
        "E   Failed: DID NOT RAISE <class 'ValueError'>\n"
        "FAILED generated.py::test_real_bug - AssertionError: assert 6 == 5\n"
        "FAILED generated.py::test_bogus_assumption - Failed: DID NOT RAISE\n"
    )
    cases = run_eval.parse_failing_test_cases(buggy_out, mixed_suite, ["add"], language="python")
    assert [c.test_name for c in cases] == ["test_real_bug", "test_bogus_assumption"]
    assert all(c.symbol == "add" and c.failing_test and c.shrunk_counterexample for c in cases)

    filtered = run_eval.filter_python_test_file(mixed_suite, {"test_real_bug"})
    assert "import pytest" in filtered
    assert "def base_val():" in filtered
    assert "def test_real_bug(base_val):" in filtered
    assert "def test_bogus_assumption():" not in filtered

    # 3. C4 leak-check excludes model's own blind-generated test lines.
    leak_task = {
        "instance_id": "acme__calc-1",
        "repo": "acme/calc",
        "language": "python",
        "problem_statement": "add(a, b) must return a + b.",
        "patch": "diff --git a/pkg/calc.py b/pkg/calc.py\n--- a/pkg/calc.py\n+++ b/pkg/calc.py\n@@ -1 +1 @@\n-    return a + b + 1\n+    return a + b\n",
        "test_patch": "diff --git a/tests/test_calc.py b/tests/test_calc.py\n--- a/tests/test_calc.py\n+++ b/tests/test_calc.py\n@@ -1 +1 @@\n+    with pytest.raises(ValueError):\n",
        "fail_to_pass": [],
    }
    leak_ok, findings = bench_masking.audit_prompt_leakage(
        "spec\nwith pytest.raises(ValueError):\n",
        leak_task,
        [{"masked_source": "def add(a, b): ..."}],
        is_blind=True,
        exclude_substrings=["with pytest.raises(ValueError):"],
    )
    assert leak_ok is True
    assert findings == []

    # 4. End-to-end live run_eval with mocked LLM & sandbox verifying C4_unit and C4_prop:
    #    - Judge omits symbol/test_code/minimal_counterexample -> deterministically hydrated (schema_valid=True)
    #    - Filtered suite re-runs on buggy & fixed -> turns C2/C3 (fail, fail) into C4 (fail, pass) -> prec=1.0000!
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    task_row = {
        **leak_task,
        "base_commit": "deadbeef",
        "source_files": ["pkg/calc.py"],
    }
    (data_dir / "python_slice.jsonl").write_text(json.dumps(task_row) + "\n", encoding="utf-8")
    log_dir = tmp_path / "logs"
    out_csv = tmp_path / "out.csv"

    def fake_llm(provider, api_base, model, sys_p, usr_p):
        if "Spec-Ambiguity Judge" in sys_p:
            # Intentionally omit symbol, test_code, and minimal_counterexample!
            return (
                json.dumps(
                    [
                        {
                            "id": 0,
                            "verdict": "CONFIRMED_BUG",
                            "spec_quote": "add(a, b) must return a + b.",
                        },
                        {
                            "id": 1,
                            "verdict": "AMBIGUOUS_SPEC",
                            "spec_quote": "",
                        },
                    ]
                ),
                20,
                10,
            )
        return (f"```python\n{mixed_suite}\n```", 15, 15)

    def fake_sandbox(_cmd, _task, code, side):
        has_bogus = "test_bogus_assumption" in code
        if has_bogus:
            return ("fail", buggy_out)
        # Filtered suite contains ONLY test_real_bug -> fails on buggy, passes on fixed!
        return ("fail", "FAILED generated.py::test_real_bug") if side == "buggy" else ("pass", "")

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(run_eval, "call_llm", fake_llm)
    monkeypatch.setattr(run_eval, "run_sandbox_check", fake_sandbox)
    monkeypatch.setattr(run_eval, "read_files_from_cache", lambda *a, **kw: {})

    rc = run_eval.main(
        [
            "--provider", "gemini",
            "--model", "gemini-3.5-flash-lite",
            "--languages", "python",
            "--conditions", "C2,C3,C4_unit,C4_prop",
            "--data-dir", str(data_dir),
            "--log-dir", str(log_dir),
            "--summary-csv", str(out_csv),
            "--sandbox-cmd", "unused",
        ]
    )
    assert rc == 0
    with out_csv.open("r", encoding="utf-8") as fh:
        csv_rows = {r["condition"]: r for r in csv.DictReader(fh)}
    assert csv_rows["C2_blind_unit"]["f2p_rate"] == "0.0000"
    assert csv_rows["C2_blind_unit"]["p2f_rate"] == "1.0000"
    assert csv_rows["C4_unit_c2_spec_ambiguity_filter"]["f2p_rate"] == "1.0000"
    assert csv_rows["C4_unit_c2_spec_ambiguity_filter"]["p2f_rate"] == "0.0000"
    assert csv_rows["C4_unit_c2_spec_ambiguity_filter"]["precision"] == "1.0000"
    assert csv_rows["C4_unit_c2_spec_ambiguity_filter"]["schema_valid_rate"] == "1.0000"
    assert csv_rows["C4_unit_c2_spec_ambiguity_filter"]["leak_check_pass_rate"] == "1.0000"
    assert csv_rows["C4_prop_c3_spec_ambiguity_filter"]["f2p_rate"] == "1.0000"
    assert csv_rows["C4_prop_c3_spec_ambiguity_filter"]["p2f_rate"] == "0.0000"
    assert csv_rows["C4_prop_c3_spec_ambiguity_filter"]["precision"] == "1.0000"


def test_run_eval_reuse_upstream_loads_c2_and_runs_only_c4_unit(
    tmp_path: Path, monkeypatch
) -> None:
    import csv
    import run_eval  # type: ignore[import-not-found]

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    task_row = {
        "instance_id": "acme__calc-2",
        "repo": "acme/calc",
        "language": "python",
        "base_commit": "deadbeef",
        "source_files": ["pkg/calc.py"],
        "problem_statement": "add(a, b) must return a + b.",
        "patch": "diff --git a/pkg/calc.py b/pkg/calc.py\n--- a/pkg/calc.py\n+++ b/pkg/calc.py\n@@ -1 +1 @@\n-    return a + b + 1\n+    return a + b\n",
        "test_patch": "",
        "fail_to_pass": [],
    }
    missing_row = {**task_row, "instance_id": "acme__legacy-3"}
    (data_dir / "python_slice.jsonl").write_text(
        json.dumps(task_row) + "\n" + json.dumps(missing_row) + "\n", encoding="utf-8"
    )

    c2_code = (
        "from pkg.calc import add\n\n"
        "def test_add_real():\n"
        "    assert add(2, 3) == 5\n\n"
        "def test_add_bogus():\n"
        "    assert add(2, 3) == 999\n"
    )
    c2_buggy_out = (
        "=== FAILURES ===\n"
        "___ test_add_real ___\nE   AssertionError: assert 6 == 5\n"
        "___ test_add_bogus ___\nE   AssertionError: assert 6 == 999\n"
        "FAILED generated.py::test_add_real - AssertionError\n"
        "FAILED generated.py::test_add_bogus - AssertionError\n"
    )
    log_dir = tmp_path / "logs"
    tasks_dir = log_dir / "tasks"
    tasks_dir.mkdir(parents=True)

    # Full persisted C2 record (plus C1 record that must be preserved in summary.csv).
    (tasks_dir / "acme__calc-2.jsonl").write_text(
        json.dumps(
            {
                "instance_id": "acme__calc-2",
                "condition": "C1",
                "condition_label": "C1_code_aware",
                "mode": "live",
                "eval_status": "ok",
                "buggy_status": "fail",
                "fixed_status": "pass",
                "f2p_catch": True,
                "p2f_false_positive": False,
                "schema_valid": True,
                "leak_check_passed": True,
                "test_syntax_ok": True,
            }
        )
        + "\n"
        + json.dumps(
            {
                "instance_id": "acme__calc-2",
                "condition": "C2",
                "condition_label": "C2_blind_unit",
                "mode": "live",
                "eval_status": "ok",
                "buggy_status": "fail",
                "fixed_status": "fail",
                "f2p_catch": False,
                "p2f_false_positive": True,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "estimated_prompt_tokens": 100,
                "schema_valid": True,
                "leak_check_passed": True,
                "test_syntax_ok": True,
                "test_code": c2_code,
                "buggy_out": c2_buggy_out,
                "fixed_out": c2_buggy_out,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Legacy C2 record missing test_code/buggy_out -> must error explicitly, not fake pass.
    (tasks_dir / "acme__legacy-3.jsonl").write_text(
        json.dumps(
            {
                "instance_id": "acme__legacy-3",
                "condition": "C2",
                "mode": "live",
                "eval_status": "ok",
                "buggy_status": "fail",
                "fixed_status": "pass",
                "f2p_catch": True,
                "p2f_false_positive": False,
                "schema_valid": True,
                "leak_check_passed": True,
                "test_syntax_ok": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    llm_calls: list[str] = []

    def fake_llm(provider, api_base, model, sys_p, usr_p):
        assert "Spec-Ambiguity Judge" in sys_p, "Must NOT call generator LLM when --reuse-upstream is set!"
        llm_calls.append(sys_p)
        return (
            json.dumps(
                [
                    {
                        "id": 0,
                        "verdict": "CONFIRMED_BUG",
                        "spec_quote": "add(a, b) must return a + b.",
                    },
                    {
                        "id": 1,
                        "verdict": "CONFIRMED_BUG",
                        "spec_quote": "Must return 999.",
                    },
                ]
            ),
            20,
            10,
        )

    def fake_sandbox(_cmd, _task, code, side):
        assert "test_add_real" in code and "test_add_bogus" not in code
        return ("fail", "FAILED generated.py::test_add_real") if side == "buggy" else ("pass", "")

    out_csv = tmp_path / "summary.csv"
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(run_eval, "call_llm", fake_llm)
    monkeypatch.setattr(run_eval, "run_sandbox_check", fake_sandbox)
    monkeypatch.setattr(run_eval, "read_files_from_cache", lambda *a, **kw: {})

    rc = run_eval.main(
        [
            "--provider", "gemini",
            "--model", "gemini-3.5-flash-lite",
            "--languages", "python",
            "--conditions", "C4_unit",
            "--reuse-upstream",
            "--data-dir", str(data_dir),
            "--log-dir", str(log_dir),
            "--summary-csv", str(out_csv),
            "--sandbox-cmd", "unused",
        ]
    )
    assert rc == 0
    assert len(llm_calls) == 1

    with out_csv.open("r", encoding="utf-8") as fh:
        rows = {r["condition"]: r for r in csv.DictReader(fh)}
    # Preserved C1 & C2 rows alongside freshly executed C4_unit!
    assert "C1_code_aware" in rows
    assert "C2_blind_unit" in rows
    assert rows["C4_unit_c2_spec_ambiguity_filter"]["n_evaluated"] == "1"
    assert rows["C4_unit_c2_spec_ambiguity_filter"]["f2p_rate"] == "1.0000"
    assert rows["C4_unit_c2_spec_ambiguity_filter"]["p2f_rate"] == "0.0000"
    assert rows["C4_unit_c2_spec_ambiguity_filter"]["precision"] == "1.0000"

    # Verify judge_details persisted with raw verdict, raw quote, and exact drop_reason.
    calc2_records = [
        json.loads(line)
        for line in (tasks_dir / "acme__calc-2.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    c4u = next(r for r in calc2_records if r["condition"] == "C4_unit")
    assert len(c4u["judge_details"]) == 2
    assert c4u["judge_details"][0]["drop_reason"] == ""
    assert c4u["judge_details"][1]["raw_verdict"] == "CONFIRMED_BUG"
    assert c4u["judge_details"][1]["raw_spec_quote"] == "Must return 999."
    assert c4u["judge_details"][1]["quote_verified"] is False
    assert c4u["judge_details"][1]["drop_reason"] == "quote_failed_verification"

    # Verify legacy record missing test_code/buggy_out errors clearly.
    legacy_records = [
        json.loads(line)
        for line in (tasks_dir / "acme__legacy-3.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    legacy_c4u = next(r for r in legacy_records if r["condition"] == "C4_unit")
    assert legacy_c4u["eval_status"] == "error"
    assert "test_code/buggy_out" in legacy_c4u["error"]


def test_run_eval_c4_c1_reuse_upstream_keeps_judge_blind_and_filters(
    tmp_path: Path, monkeypatch
) -> None:
    import csv
    import run_eval  # type: ignore[import-not-found]

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    secret_body = "secret_internal_impl_token_xyz = 999"
    task_row = {
        "instance_id": "acme__c1filter-1",
        "repo": "acme/c1filter",
        "language": "python",
        "base_commit": "deadbeef",
        "source_files": ["pkg/calc.py"],
        "problem_statement": "add(a, b) must return a + b.",
        "patch": (
            "diff --git a/pkg/calc.py b/pkg/calc.py\n"
            "--- a/pkg/calc.py\n"
            "+++ b/pkg/calc.py\n"
            "@@ -1,3 +1,2 @@\n"
            f"-    {secret_body}\n"
            "-    return a + b + 1\n"
            "+    return a + b\n"
        ),
        "test_patch": "",
        "fail_to_pass": [],
    }
    full_buggy_src = f"def add(a: int, b: int) -> int:\n    {secret_body}\n    return a + b + 1\n"
    (data_dir / "python_slice.jsonl").write_text(json.dumps(task_row) + "\n", encoding="utf-8")

    c1_code = (
        "from pkg.calc import add\n\n"
        "def test_add_real():\n"
        "    assert add(2, 3) == 5\n\n"
        "def test_add_overfit():\n"
        "    assert add(2, 3) == 777\n"
    )
    c1_buggy_out = (
        "=== FAILURES ===\n"
        "___ test_add_real ___\nE   AssertionError: assert 6 == 5\n"
        "___ test_add_overfit ___\nE   AssertionError: assert 6 == 777\n"
        "FAILED generated.py::test_add_real - AssertionError\n"
        "FAILED generated.py::test_add_overfit - AssertionError\n"
    )
    log_dir = tmp_path / "logs"
    tasks_dir = log_dir / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "acme__c1filter-1.jsonl").write_text(
        json.dumps(
            {
                "instance_id": "acme__c1filter-1",
                "condition": "C1",
                "condition_label": "C1_code_aware",
                "mode": "live",
                "eval_status": "ok",
                "buggy_status": "fail",
                "fixed_status": "fail",
                "f2p_catch": False,
                "p2f_false_positive": True,
                "prompt_tokens": 200,
                "completion_tokens": 40,
                "estimated_prompt_tokens": 200,
                "schema_valid": True,
                "leak_check_passed": True,
                "test_syntax_ok": True,
                "test_code": c1_code,
                "buggy_out": c1_buggy_out,
                "fixed_out": c1_buggy_out,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    judge_prompts: list[str] = []

    def fake_llm(provider, api_base, model, sys_p, usr_p):
        assert "Spec-Ambiguity Judge" in sys_p, "Must NOT re-call C1 generator!"
        # Judge MUST stay blind to raw implementation body even when filtering C1!
        assert secret_body not in usr_p
        assert "return a + b + 1" not in usr_p
        judge_prompts.append(usr_p)
        return (
            json.dumps(
                [
                    {
                        "id": 0,
                        "verdict": "CONFIRMED_BUG",
                        "spec_quote": "add(a, b) must return a + b.",
                    },
                    {
                        "id": 1,
                        "verdict": "AMBIGUOUS_SPEC",
                        "spec_quote": "",
                    },
                ]
            ),
            25,
            10,
        )

    def fake_sandbox(_cmd, _task, code, side):
        assert "test_add_real" in code and "test_add_overfit" not in code
        return ("fail", "FAILED generated.py::test_add_real") if side == "buggy" else ("pass", "")

    out_csv = tmp_path / "summary.csv"
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(run_eval, "call_llm", fake_llm)
    monkeypatch.setattr(run_eval, "run_sandbox_check", fake_sandbox)
    monkeypatch.setattr(run_eval, "read_files_from_cache", lambda *a, **kw: {"pkg/calc.py": full_buggy_src})

    rc = run_eval.main(
        [
            "--provider", "gemini",
            "--model", "gemini-3.5-flash-lite",
            "--languages", "python",
            "--conditions", "C4_c1",
            "--reuse-upstream",
            "--data-dir", str(data_dir),
            "--log-dir", str(log_dir),
            "--summary-csv", str(out_csv),
            "--sandbox-cmd", "unused",
        ]
    )
    assert rc == 0
    assert len(judge_prompts) == 1

    with out_csv.open("r", encoding="utf-8") as fh:
        rows = {r["condition"]: r for r in csv.DictReader(fh)}
    assert "C1_code_aware" in rows
    assert "C4_c1_code_aware_spec_ambiguity_filter" in rows
    c4c1 = rows["C4_c1_code_aware_spec_ambiguity_filter"]
    assert c4c1["n_evaluated"] == "1"
    assert c4c1["f2p_rate"] == "1.0000"
    assert c4c1["p2f_rate"] == "0.0000"
    assert c4c1["precision"] == "1.0000"
    assert c4c1["schema_valid_rate"] == "1.0000"
    assert c4c1["leak_check_pass_rate"] == "1.0000"


def test_run_eval_uses_generator_ts_prompts_for_c2_and_c3() -> None:
    import masking as bench_masking  # type: ignore[import-not-found]
    import run_eval  # type: ignore[import-not-found]

    ts_task = {
        "instance_id": "acme__ts-1",
        "repo": "acme/ts",
        "language": "typescript",
        "problem_statement": "clamp keeps values within [min, max].",
        "patch": "",
    }
    ts_mr = bench_masking.MaskResult(
        contract={
            "file_path": "src/clamp.ts",
            "language": "typescript",
            "spec_text": "clamp keeps values within [min, max].",
            "masked_source": "export function clamp(x: number, min: number, max: number): number { /* HIDDEN */ }",
            "changed_symbols": ["clamp"],
        },
        mask_mode="ast_body_mask",
        hunk_count=1,
    )
    c2_sys, _ = run_eval.build_prompt_for_condition("C2", ts_task, [ts_mr])
    c3_sys, _ = run_eval.build_prompt_for_condition("C3", ts_task, [ts_mr])
    assert "do NOT use fast-check" in c2_sys
    assert "* as fc" in c3_sys
    assert "await fc.assert(fc.property(" in c3_sys
    assert "runs from the repository root" in c2_sys
    assert "runs from the repository root" in c3_sys
    c1_sys, _ = run_eval.build_prompt_for_condition("C1", ts_task, [ts_mr])
    full_sys, _ = run_eval.build_prompt_for_condition(
        "C1", ts_task, [ts_mr], full_sources={"src/clamp.ts": "export const clamp = () => 1;"}
    )
    for system in (c1_sys, full_sys, c2_sys, c3_sys):
        assert "@testing-library/react" in system
        assert "Avoid internal test/utils" in system
        assert "vitest" in system
