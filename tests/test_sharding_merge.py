"""Unit tests for sharding, shard merging, Docker SWE-bench support, providers, and GHA workflow."""

from __future__ import annotations

import collections
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import merge_shards  # noqa: E402
import run_eval  # noqa: E402
import sandbox_runner  # noqa: E402
from src import generator as bs_generator  # noqa: E402


def _make_task(iid: str, lang: str, repo: str) -> dict:
    if lang == "python":
        patch = (
            "diff --git a/pkg/mod.py b/pkg/mod.py\n"
            "--- a/pkg/mod.py\n"
            "+++ b/pkg/mod.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def compute(x: int) -> int:\n"
            "-    return x\n"
            "+    return x + 1\n"
        )
        src_file = "pkg/mod.py"
    else:
        patch = (
            "diff --git a/src/mod.ts b/src/mod.ts\n"
            "--- a/src/mod.ts\n"
            "+++ b/src/mod.ts\n"
            "@@ -1,3 +1,3 @@\n"
            " export function compute(x: number): number {\n"
            "-  return x;\n"
            "+  return x + 1;\n"
            " }\n"
        )
        src_file = "src/mod.ts"
    return {
        "instance_id": iid,
        "language": lang,
        "repo": repo,
        "base_commit": "0" * 40,
        "problem_statement": "compute must return x + 1.",
        "patch": patch,
        "test_patch": "",
        "source_files": [src_file],
        "changed_files": [src_file],
        "fail_to_pass": [],
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.mark.parametrize("num_shards", [5, 10])
def test_shard_tasks_partitions_cleanly_and_balances_languages(num_shards: int) -> None:
    """5 or 10 shards partition 50 Py + 50 TS tasks with zero overlap and balanced counts."""
    tasks: list[dict] = []
    for i in range(50):
        repo_py = "django/django" if i < 19 else f"org{i % 11}/repo{i % 11}"
        repo_ts = "mui/material-ui" if i < 27 else "vuejs/core"
        tasks.append({"instance_id": f"py-{i:02d}", "language": "python", "repo": repo_py})
        tasks.append({"instance_id": f"ts-{i:02d}", "language": "typescript", "repo": repo_ts})

    seen: list[str] = []
    for idx in range(num_shards):
        shard = run_eval.shard_tasks(tasks, idx, num_shards)
        expected_size = 100 // num_shards
        assert len(shard) == expected_size
        lang_counts = collections.Counter(t["language"] for t in shard)
        assert lang_counts["python"] == expected_size // 2
        assert lang_counts["typescript"] == expected_size // 2
        django_count = sum(1 for t in shard if t["repo"] == "django/django")
        if num_shards == 5:
            assert django_count in {3, 4}
        seen.extend(t["instance_id"] for t in shard)

    assert len(seen) == 100
    assert set(seen) == {t["instance_id"] for t in tasks}


def test_shard_validation_and_empty_shard_exit_clean(tmp_path: Path) -> None:
    """Invalid shard args exit 2; empty shards (> len(tasks)) exit 0 cleanly."""
    with pytest.raises(ValueError):
        run_eval.shard_tasks([], 0, 0)
    with pytest.raises(ValueError):
        run_eval.shard_tasks([{"instance_id": "a"}], 1, 1)
    with pytest.raises(ValueError):
        run_eval.shard_tasks([{"instance_id": "a"}], -1, 2)

    data_dir = tmp_path / "data"
    _write_jsonl(data_dir / "python_slice.jsonl", [_make_task("py-1", "python", "django/django")])
    _write_jsonl(data_dir / "typescript_slice.jsonl", [])

    rc_one_flag = run_eval.main(
        ["--dry-run", "--languages", "python", "--data-dir", str(data_dir), "--shard-index", "0"]
    )
    assert rc_one_flag == 2

    rc_oob = run_eval.main(
        [
            "--dry-run",
            "--languages",
            "python",
            "--data-dir",
            str(data_dir),
            "--shard-index",
            "2",
            "--num-shards",
            "2",
        ]
    )
    assert rc_oob == 2

    empty_csv = tmp_path / "empty_summary.csv"
    rc_empty = run_eval.main(
        [
            "--dry-run",
            "--languages",
            "python",
            "--data-dir",
            str(data_dir),
            "--log-dir",
            str(tmp_path / "logs"),
            "--summary-csv",
            str(empty_csv),
            "--shard-index",
            "2",
            "--num-shards",
            "3",
        ]
    )
    assert rc_empty == 0
    assert empty_csv.is_file()


def test_run_eval_sharded_dry_run_and_merge_shards_end_to_end(tmp_path: Path) -> None:
    """3 dry-run shards across Py+TS merge into unified Combined/Language/Repo summary.csv."""
    data_dir = tmp_path / "data"
    py_tasks = [
        _make_task("django__django-1", "python", "django/django"),
        _make_task("django__django-2", "python", "django/django"),
        _make_task("sympy__sympy-1", "python", "sympy/sympy"),
    ]
    ts_tasks = [
        _make_task("mui__material-ui-1", "typescript", "mui/material-ui"),
        _make_task("vuejs__core-1", "typescript", "vuejs/core"),
        _make_task("mui__material-ui-2", "typescript", "mui/material-ui"),
    ]
    _write_jsonl(data_dir / "python_slice.jsonl", py_tasks)
    _write_jsonl(data_dir / "typescript_slice.jsonl", ts_tasks)

    shard_dirs: list[Path] = []
    for k in range(3):
        sdir = tmp_path / f"shard-{k}"
        shard_dirs.append(sdir)
        rc = run_eval.main(
            [
                "--dry-run",
                "--languages",
                "python,typescript",
                "--conditions",
                "C2,C3",
                "--data-dir",
                str(data_dir),
                "--log-dir",
                str(sdir),
                "--summary-csv",
                str(sdir / "summary.csv"),
                "--shard-index",
                str(k),
                "--num-shards",
                "3",
            ]
        )
        assert rc == 0

    merged_dir = tmp_path / "merged"
    summary_csv = tmp_path / "summary.csv"
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "python": {"instance_ids": [t["instance_id"] for t in py_tasks]},
                "typescript": {"instance_ids": [t["instance_id"] for t in ts_tasks]},
            }
        ),
        encoding="utf-8",
    )

    rc_merge = merge_shards.main(
        [
            "--inputs",
            *[str(d) for d in shard_dirs],
            "--output-log-dir",
            str(merged_dir),
            "--summary-csv",
            str(summary_csv),
            "--manifest",
            str(manifest_path),
            "--strict",
        ]
    )
    assert rc_merge == 0

    merged_records = [
        json.loads(line)
        for line in (merged_dir / "all_records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(merged_records) == 12  # 6 tasks * 2 conditions

    with summary_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    by_key = {(r["scope"], r["language"], r["repo"], r["condition"]): r for r in rows}
    assert by_key[("combined", "all", "all", "C2_blind_unit")]["n_tasks"] == "6"
    assert by_key[("language", "python", "all", "C2_blind_unit")]["n_tasks"] == "3"
    assert by_key[("language", "typescript", "all", "C3_blind_unit_property")]["n_tasks"] == "3"
    assert by_key[("repo", "python", "django/django", "C2_blind_unit")]["n_tasks"] == "2"
    assert by_key[("repo", "python", "sympy/sympy", "C2_blind_unit")]["n_tasks"] == "1"
    assert by_key[("repo", "typescript", "mui/material-ui", "C3_blind_unit_property")]["n_tasks"] == "2"
    assert by_key[("repo", "typescript", "vuejs/core", "C2_blind_unit")]["n_tasks"] == "1"


def test_merge_shards_dedup_prefers_ok_latest_and_computes_metrics(tmp_path: Path) -> None:
    """Dedup prefers eval_status=ok over error, latest timestamp, and computes exact F2P/P2F/precision."""
    def rec(
        iid: str,
        lang: str,
        repo: str,
        cond: str,
        status: str,
        f2p: bool | None,
        p2f: bool | None,
        ts: str,
        cost: float,
    ) -> dict:
        return {
            "timestamp": ts,
            "instance_id": iid,
            "language": lang,
            "repo": repo,
            "condition": cond,
            "mode": "live",
            "model": "test-model",
            "eval_status": status,
            "f2p_catch": f2p,
            "p2f_false_positive": p2f,
            "runtime_s": 2.0,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "estimated_prompt_tokens": 90,
            "token_cost_usd": cost,
            "schema_valid": True,
            "leak_check_passed": True,
        }

    s0 = tmp_path / "s0" / "tasks"
    s1 = tmp_path / "s1" / "tasks"
    _write_jsonl(
        s0 / "py-1.jsonl",
        [
            rec("py-1", "python", "django/django", "C4_prop", "ok", True, False, "2026-12-26T00:01:00Z", 0.01),
            rec("py-2", "python", "sympy/sympy", "C4_prop", "ok", False, True, "2026-12-26T00:01:00Z", 0.02),
        ],
    )
    # Later error must NOT overwrite earlier ok for py-1; newer ok wins for ts-1.
    _write_jsonl(
        s1 / "retries.jsonl",
        [
            rec("py-1", "python", "django/django", "C4_prop", "error", None, None, "2026-12-26T00:05:00Z", 0.05),
            rec("ts-1", "typescript", "vuejs/core", "C4_prop", "ok", False, False, "2026-12-26T00:01:00Z", 0.01),
            rec("ts-1", "typescript", "vuejs/core", "C4_prop", "ok", True, False, "2026-12-26T00:02:00Z", 0.03),
        ],
    )

    summary_csv = tmp_path / "summary.csv"
    repo_csv = tmp_path / "repo_summary.csv"
    rc = merge_shards.main(
        [
            "--inputs",
            str(tmp_path / "s0"),
            str(tmp_path / "s1"),
            "--output-log-dir",
            str(tmp_path / "merged"),
            "--summary-csv",
            str(summary_csv),
            "--repo-summary-csv",
            str(repo_csv),
            "--mode",
            "live",
        ]
    )
    assert rc == 0

    with summary_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_key = {(r["scope"], r["language"], r["repo"]): r for r in rows}

    combined = by_key[("combined", "all", "all")]
    assert combined["n_tasks"] == "3"
    assert combined["n_evaluated"] == "3"
    assert combined["f2p_rate"] == "0.6667"  # 2/3
    assert combined["p2f_rate"] == "0.3333"  # 1/3
    assert combined["precision"] == "0.6667"  # 2/(2+1)
    assert combined["total_token_cost_usd"] == "0.060000"  # 0.01 + 0.02 + 0.03

    assert by_key[("language", "python", "all")]["f2p_rate"] == "0.5000"
    assert by_key[("language", "typescript", "all")]["f2p_rate"] == "1.0000"

    with repo_csv.open("r", encoding="utf-8", newline="") as fh:
        repo_rows = list(csv.DictReader(fh))
    assert len(repo_rows) == 3
    assert all(r["scope"] == "repo" for r in repo_rows)

    # Strict manifest check fails when tasks are missing.
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"python": {"instance_ids": ["py-1", "py-2", "py-missing"]}}),
        encoding="utf-8",
    )
    rc_missing = merge_shards.main(
        [
            "--inputs",
            str(tmp_path / "s0"),
            "--output-log-dir",
            str(tmp_path / "merged2"),
            "--summary-csv",
            str(tmp_path / "summary2.csv"),
            "--manifest",
            str(manifest_path),
            "--strict",
        ]
    )
    assert rc_missing == 1


def test_swebench_docker_candidates_fallback_images_and_cmd_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SWE-bench Docker helpers use _1776_ Hub names, Python 3.8-3.11 fallbacks, and safe mounts."""
    candidates = sandbox_runner.swebench_image_candidates("django__django-11133")
    assert "swebench/sweb.eval.x86_64.django_1776_django-11133:latest" in candidates
    assert "swebench/sweb.eval.x86_64.django_1776_django-11133:v1" in candidates
    assert "swebench/sweb.eval.x86_64.django__django-11133:latest" in candidates

    monkeypatch.delenv("BLINDSPEC_FALLBACK_PYTHON_IMAGE", raising=False)
    assert sandbox_runner.fallback_python_image_for_task({"repo": "django/django", "version": "3.0"}) == "python:3.8-slim"
    assert sandbox_runner.fallback_python_image_for_task({"repo": "django/django", "version": "3.2"}) == "python:3.9-slim"
    assert sandbox_runner.fallback_python_image_for_task({"repo": "astropy/astropy", "version": "5.1"}) == "python:3.10-slim"
    assert sandbox_runner.fallback_python_image_for_task({"repo": "pallets/flask", "version": "2.3"}) == "python:3.11-slim"
    assert sandbox_runner.fallback_python_image_for_task({"repo": "x/y"}, override="python:3.9-alpine") == "python:3.9-alpine"

    test_file = tmp_path / "test_gen.py"
    test_file.write_text("def test_ok(): assert True\n", encoding="utf-8")
    gold_file = tmp_path / "gold.patch"
    gold_file.write_text("diff --git a/x b/x\n", encoding="utf-8")
    conftest_file = tmp_path / "conftest.py"
    conftest_file.write_text("# bootstrap\n", encoding="utf-8")

    cmd = sandbox_runner._build_swebench_docker_cmd(
        "docker",
        "swebench/sweb.eval.x86_64.django_1776_django-11133:latest",
        test_file,
        {"repo": "django/django", "base_commit": "abc123"},
        side="fixed",
        is_patch=False,
        targets=[],
        gold_patch_file=gold_file,
        conftest_file=conftest_file,
    )
    mount_specs = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
    # Must NOT bind-mount over /testbed (preserves compiled C extensions inside SWE-bench image).
    assert not any(m.endswith(":/testbed") or ":/testbed:" in m for m in mount_specs)
    assert any(m.endswith(":/tmp/blindspec_test.py:ro") for m in mount_specs)
    assert any(m.endswith(":/tmp/blindspec_gold.patch:ro") for m in mount_specs)
    assert any(m.endswith(":/tmp/bs_conftest.py:ro") for m in mount_specs)
    assert "BS_SIDE=fixed" in cmd

    calls: list[list[str]] = []

    def fake_run_cmd(args: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(args, 1, "", "not found")
        if args[1:3] == ["image", "ls"]:
            return subprocess.CompletedProcess(
                args,
                0,
                "swebench/sweb.eval.x86_64.old_1776_repo-1:latest\npython:3.10-slim\n",
                "",
            )
        if args[1:3] == ["image", "rm"]:
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[1] == "pull":
            rc = 0 if "django_1776_django-11133:latest" in args[2] else 1
            return subprocess.CompletedProcess(args, rc, "", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(sandbox_runner.shutil, "which", lambda name: "docker" if name == "docker" else None)
    monkeypatch.setattr(sandbox_runner, "_docker_available", lambda _b: True)
    monkeypatch.setattr(sandbox_runner, "_run_cmd", fake_run_cmd)

    found = sandbox_runner._find_swebench_docker_image(
        "django__django-11133", pull=True, prune_others=True
    )
    assert found == "swebench/sweb.eval.x86_64.django_1776_django-11133:latest"
    rm_calls = [c for c in calls if c[1:3] == ["image", "rm"]]
    assert any("old_1776_repo-1:latest" in c[-1] for c in rm_calls)
    assert not any("python:3.10-slim" in c[-1] for c in rm_calls)


def test_typescript_local_uses_ts_tools_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_run_typescript_local discovers vitest in ts_tools_dir and exports NODE_PATH."""
    wt = tmp_path / "wt"
    wt.mkdir()
    tools_dir = tmp_path / "ts_tools"
    bin_dir = tools_dir / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)
    vitest_bin = bin_dir / ("vitest.cmd" if os.name == "nt" else "vitest")
    vitest_bin.write_text("", encoding="utf-8")
    test_file = tmp_path / "sample.test.ts"
    test_file.write_text("expect(1).toBe(1);\n", encoding="utf-8")

    captured: dict = {}

    def fake_run_cmd(args: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        captured["args"] = args
        captured["env"] = kwargs.get("env") or {}
        return subprocess.CompletedProcess(args, 0, "ok", "")

    monkeypatch.setattr(sandbox_runner, "_run_cmd", fake_run_cmd)
    status, _out, _err = sandbox_runner._run_typescript_local(
        wt, test_file, ts_tools_dir=tools_dir, is_patch=False, timeout=10.0
    )
    assert status == "pass"
    assert Path(captured["args"][0]) == vitest_bin
    assert str((tools_dir / "node_modules").resolve()) in captured["env"]["NODE_PATH"]


@pytest.mark.parametrize(("output", "expected"), [
    ("Error: Failed to resolve import '@emotion/styled'", "error"),
    ("Error: Cannot find module 'babel-plugin-macros'", "error"),
    ("Failed Suites 1\nReferenceError: __FEATURE_SUSPENSE__ is not defined", "error"),
    ("Plugin: \x1b[31mvite:oxc\x1b[0m", "error"),
    ("Failed Tests 1\nAssertionError: expected 'Cannot find module' to match", "fail"),
])
def test_vitest_collection_failures_are_not_p2f(tmp_path, monkeypatch, output, expected):
    wt = tmp_path / "wt"
    wt.mkdir()
    binary = wt / "node_modules/.bin" / ("vitest.cmd" if os.name == "nt" else "vitest")
    binary.parent.mkdir(parents=True)
    binary.touch()
    test = tmp_path / "case.ts"
    test.write_text("it('checks', () => {});")
    monkeypatch.setattr(sandbox_runner, "_run_cmd",
                        lambda args, **kw: subprocess.CompletedProcess(args, 1, "", output))
    status, _, _ = sandbox_runner._run_typescript_local(wt, test, is_patch=False, timeout=5)
    assert status == expected


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


def test_openai_compatible_and_preset_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """openai-compatible, groq, openrouter, and deepseek resolve base URLs and chat/completions."""
    for var in (
        "BLINDSPEC_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "GROQ_API_KEY",
        "GROQ_BASE_URL",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "BLINDSPEC_MODEL",
        "BLINDSPEC_MIN_INTERVAL_S",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("BLINDSPEC_MIN_INTERVAL_S", "0")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-compat")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    cfg = bs_generator.resolve_llm_config(provider="openai-compatible", model="llama-3.3-70b-versatile")
    assert cfg.provider == "openai-compatible"
    assert cfg.base_url == "https://api.groq.com/openai/v1"
    assert cfg.model == "llama-3.3-70b-versatile"

    seen: list[urllib.request.Request] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeResp:
        seen.append(req)
        return _FakeResp({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    text, pt, ct = bs_generator.call_llm_with_usage(
        "sys", "usr", provider="openai-compatible", model="llama-3.3-70b-versatile"
    )
    assert (text, pt, ct) == ("ok", 3, 1)
    assert seen[-1].full_url == "https://api.groq.com/openai/v1/chat/completions"

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    assert bs_generator.resolve_llm_config(provider="openrouter").base_url == "https://openrouter.ai/api/v1"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")
    assert bs_generator.resolve_llm_config(provider="deepseek").base_url == "https://api.deepseek.com/v1"
    monkeypatch.setenv("GROQ_API_KEY", "gq-key")
    assert bs_generator.resolve_llm_config(provider="groq").base_url == "https://api.groq.com/openai/v1"


def test_benchmark_matrix_workflow_yaml_sanity() -> None:
    """Validate .github/workflows/benchmark_matrix.yml structure, safety, and matrix setup."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "benchmark_matrix.yml"
    assert wf_path.is_file()
    raw = wf_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    assert isinstance(data, dict)
    on_block = data.get("on") or data.get(True)  # YAML 1.1 may parse bare `on` as boolean True
    assert "workflow_dispatch" in on_block
    inputs = on_block["workflow_dispatch"]["inputs"]
    for key in ("provider", "model", "openai_base_url", "num_shards", "languages"):
        assert key in inputs
    assert "5" in inputs["num_shards"]["options"]
    assert "10" in inputs["num_shards"]["options"]

    jobs = data["jobs"]
    for job_name in ("prepare", "python-bench", "typescript-bench", "merge-results"):
        assert job_name in jobs

    py_job = jobs["python-bench"]
    assert py_job["runs-on"] == "ubuntu-latest"
    assert "fail-fast" in py_job["strategy"] and py_job["strategy"]["fail-fast"] is False
    ts_job = jobs["typescript-bench"]
    assert ts_job["runs-on"] == "ubuntu-latest"
    assert any("setup-node" in str(s.get("uses", "")) and str(s.get("with", {}).get("node-version")) == "20" for s in ts_job["steps"])
    assert "vitest" in raw and "fast-check" in raw
    assert "merge_shards.py" in raw
    assert "--pull-docker" in raw
    assert "--fallback-docker" in raw

    # Ensure secrets are never interpolated directly inside `run:` shell scripts.
    for job in jobs.values():
        for step in job.get("steps", []):
            if "run" in step:
                assert "${{ secrets." not in step["run"]


@pytest.mark.parametrize(
    ("ids", "limit", "expected"),
    [
        ("", 0, {"python": ["p1", "p2", "p3"], "typescript": ["ts1", "ts2"]}),
        (" p2,p2, p3 ", 0, {"python": ["p2", "p3"]}),
        ("p3,ts1,ts2", 0, {"python": ["p3"], "typescript": ["ts1", "ts2"]}),
        ("p2,p3,ts2", 1, {"python": ["p2"], "typescript": ["ts2"]}),
        ("ts1", 0, {"typescript": ["ts1"]}),
        ("unknown", 0, {}),
        (" , ", 0, {}),
    ],
)
def test_workflow_selects_exact_ids_without_changing_cached_slices(tmp_path, ids, limit, expected):
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/benchmark_matrix.yml").read_text())
    inputs = (workflow.get("on") or workflow[True])["workflow_dispatch"]["inputs"]
    assert inputs["task_ids"]["type"] == "string" and inputs["task_ids"]["default"] == ""
    jobs = workflow["jobs"]
    matrix = next(s for s in jobs["prepare"]["steps"] if s.get("id") == "matrix")
    code = matrix["run"].split("<<'PY'\n")[1].rsplit("\nPY", 1)[0]
    cache = tmp_path / "bench/data"
    cache.mkdir(parents=True)
    originals = {}
    for lang, keys in (("python", ["p1", "p2", "p3"]), ("typescript", ["ts1", "ts2"])):
        path = cache / f"{lang}_slice.jsonl"
        _write_jsonl(path, [{"instance_id": k, "language": lang} for k in keys])
        originals[path] = path.read_bytes()

    output = tmp_path / "output"
    env = dict(os.environ, INPUT_TASK_IDS=ids, INPUT_LANGUAGES="both", INPUT_MAX_TASKS=str(limit),
               INPUT_NUM_SHARDS="2", GITHUB_OUTPUT=str(output))
    proc = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                          text=True, capture_output=True)
    assert all(path.read_bytes() == content for path, content in originals.items())
    if not expected:
        assert proc.returncode != 0 and ("task_ids" in proc.stderr or "Unknown IDs" in proc.stderr)
        return
    assert proc.returncode == 0, proc.stderr
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    selected = tmp_path / "bench/selected_slices"
    manifest = json.loads((selected / "manifest.json").read_text())
    assert {k: v["instance_ids"] for k, v in manifest.items()} == expected
    for lang in ("python", "typescript"):
        count = min(2, len(expected.get(lang, [])))
        assert int(values[lang + "_count"]) == count
        assert json.loads(values[lang + "_shards"]) == list(range(count))
        job = jobs[lang + "-bench"]
        assert lang + "_count" in job["if"]
        assert lang + "_shards" in job["strategy"]["matrix"]["shard"]
        path = selected / f"{lang}_slice.jsonl"
        if count:
            tasks = run_eval.load_tasks(selected, [lang], None)
            shards = [run_eval.shard_tasks(tasks, i, count) for i in range(count)]
            assert all(shards)
            assert sorted(t["instance_id"] for shard in shards for t in shard) == expected[lang]
        else:
            assert not path.exists()



def test_merge_shards_runs_without_third_party_imports(tmp_path: Path) -> None:
    """bench/merge_shards.py must import and execute with stdlib only (no tree_sitter/SDKs)."""
    shard_dir = tmp_path / "shard_0"
    shard_dir.mkdir()
    sample_log = shard_dir / "task.jsonl"
    sample_log.write_text(
        json.dumps(
            {
                "instance_id": "acme__demo-1",
                "repo": "acme/demo",
                "language": "python",
                "condition": "C4_prop",
                "mode": "live",
                "model": "gemini-3.5-flash-lite",
                "eval_status": "ok",
                "f2p_catch": True,
                "p2f_false_positive": False,
                "runtime_s": 1.25,
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "estimated_prompt_tokens": 90,
                "token_cost_usd": 0.0,
                "schema_valid": True,
                "leak_check_passed": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_logs = tmp_path / "merged"
    out_csv = tmp_path / "summary.csv"
    merge_script = REPO_ROOT / "bench" / "merge_shards.py"

    probe = (
        "import importlib.abc, sys\n"
        "BLOCKED = {'tree_sitter', 'tree_sitter_python', 'tree_sitter_typescript', "
        "'google', 'openai', 'anthropic', 'hypothesis', 'datasets', 'pytest'}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'blocked {fullname}', name=fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "for mod in list(sys.modules):\n"
        "    if mod.split('.')[0] in BLOCKED:\n"
        "        sys.modules.pop(mod, None)\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'bench')!r})\n"
        "import merge_shards\n"
        f"rc = merge_shards.main(['--inputs', {str(shard_dir)!r}, "
        f"'--output-log-dir', {str(out_logs)!r}, '--summary-csv', {str(out_csv)!r}])\n"
        "assert rc == 0\n"
        "assert 'run_eval' not in sys.modules\n"
        "for mod in sys.modules:\n"
        "    assert mod.split('.')[0] not in BLOCKED, f'unexpected import: {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_csv.is_file()
    rows = list(csv.DictReader(out_csv.read_text(encoding="utf-8").splitlines()))
    combined = [r for r in rows if r["scope"] == "combined"]
    assert len(combined) == 1
    assert combined[0]["condition"] == "C4_prop_c3_spec_ambiguity_filter"
    assert combined[0]["f2p_rate"] == "1.0000"
    assert combined[0]["precision"] == "1.0000"


def test_docker_pydeps_probe_cache_network_none_and_django_conftest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docker runner probes Python version, caches pytest/hypothesis per version, and runs --network=none."""
    pydeps_root = tmp_path / "pydeps"
    pip_cache = tmp_path / "pip_cache"
    monkeypatch.setenv("BLINDSPEC_PYDEPS_DIR", str(pydeps_root))
    monkeypatch.setenv("BLINDSPEC_PIP_CACHE_DIR", str(pip_cache))
    monkeypatch.setattr(sandbox_runner.shutil, "which", lambda name: "docker" if name == "docker" else None)

    calls: list[list[str]] = []

    def fake_run_cmd(args: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        joined = " ".join(args)
        if "importlib.util.find_spec" in joined:
            return subprocess.CompletedProcess(
                args,
                0,
                '{"py_ver": "3.8", "has_pytest": false, "has_hypothesis": false}\n',
                "",
            )
        if "pip install" in joined:
            return subprocess.CompletedProcess(args, 0, "installed", "")
        return subprocess.CompletedProcess(args, 0, "1 passed", "")

    monkeypatch.setattr(sandbox_runner, "_run_cmd", fake_run_cmd)

    test_file = tmp_path / "test_django_case.py"
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    task = {"repo": "django/django", "instance_id": "django__django-11133", "base_commit": "abc123"}

    # First run installs pytest + hypothesis into py38 cache, then executes test with --network=none.
    status1, _out1, _err1 = sandbox_runner._run_python_in_docker(
        "swebench/sweb.eval.x86_64.django_1776_django-11133:latest",
        Path("."),
        test_file,
        task=task,
        side="buggy",
        is_patch=False,
        targets=[],
        timeout=30.0,
    )
    assert status1 == "pass"
    probe_cmd = calls[0]
    install_cmd = calls[1]
    run_cmd = calls[2]
    assert "--network=none" in probe_cmd
    assert "--network=none" not in install_cmd
    assert install_cmd[-2:] == ["pytest", "hypothesis"]
    assert f"{pydeps_root / 'py38'}:/tmp/bs_pydeps" in install_cmd
    assert f"{pip_cache}:/root/.cache/pip" in install_cmd
    assert "--network=none" in run_cmd
    assert f"{pydeps_root / 'py38'}:/tmp/bs_pydeps:ro" in run_cmd
    assert any(tok.endswith(":/tmp/bs_conftest.py:ro") for tok in run_cmd)
    assert "pip install" not in sandbox_runner._SWEBENCH_CONTAINER_SCRIPT

    # Second run on the same Python version hits sentinel cache and skips pip install completely.
    calls.clear()
    status2, _out2, _err2 = sandbox_runner._run_python_in_docker(
        "swebench/sweb.eval.x86_64.django_1776_django-11134:latest",
        Path("."),
        test_file,
        task=task,
        side="buggy",
        is_patch=False,
        targets=[],
        timeout=30.0,
    )
    assert status2 == "pass"
    assert len(calls) == 2
    assert not any("pip install" in " ".join(c) for c in calls)
    assert "--network=none" in calls[1]
    assert f"{pydeps_root / 'py38'}:/tmp/bs_pydeps:ro" in calls[1]


def test_typescript_jsx_tsx_and_jsdom_detection_and_plain_ts_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """React/MUI/TSX tests run as .test.tsx with Oxc JSX + jsdom; plain TS uses Oxc config without jsdom."""
    tools_dir = tmp_path / "ts_tools"
    bin_dir = tools_dir / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)
    vitest_bin = bin_dir / ("vitest.cmd" if os.name == "nt" else "vitest")
    vitest_bin.write_text("", encoding="utf-8")

    captured: list[tuple[list[str], str | None, str | None]] = []

    def fake_run_cmd(args: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        cfg_text = None
        if "--config" in args:
            cfg_path = Path(args[args.index("--config") + 1])
            cfg_text = cfg_path.read_text(encoding="utf-8")
        target = args[-1] if args[-1].endswith((".test.ts", ".test.tsx")) else None
        captured.append((args, target, cfg_text))
        return subprocess.CompletedProcess(args, 0, "ok", "")

    monkeypatch.setattr(sandbox_runner, "_run_cmd", fake_run_cmd)

    # 1. MUI / React import -> .test.tsx, oxc automatic JSX, jsdom, JSX-in-JS plugin, no esbuild
    wt = tmp_path / "wt"
    wt.mkdir()
    mui_test = tmp_path / "generated.test.ts"
    mui_test.write_text(
        "import * as React from 'react';\n"
        "import { expect, test } from 'vitest';\n"
        "test('renders', () => { const el = <div>hi</div>; expect(el).toBeTruthy(); });\n",
        encoding="utf-8",
    )
    status, _out, _err = sandbox_runner._run_typescript_local(
        wt,
        mui_test,
        task={"repo": "mui/material-ui", "source_files": ["packages/lab/Timeline.tsx"]},
        repo_slug="mui/material-ui",
        ts_tools_dir=tools_dir,
        is_patch=False,
        timeout=10.0,
    )
    assert status == "pass"
    args_mui, target_mui, cfg_mui = captured[-1]
    assert target_mui is not None and target_mui.endswith("__blindspec_test__.test.tsx")
    assert "--config" in args_mui
    assert cfg_mui is not None
    assert "esbuild" not in cfg_mui
    assert "oxc:" in cfg_mui
    assert 'runtime: JSX_RUNTIME' in cfg_mui
    assert 'const JSX_RUNTIME = "automatic";' in cfg_mui
    assert "blindspecJsxInJsPlugin" in cfg_mui
    assert 'lang: "jsx"' in cfg_mui
    assert 'environment: "jsdom"' in cfg_mui
    assert not (wt / "__blindspec_vitest.config.mjs").exists()
    assert not (wt / "__blindspec_test__.test.tsx").exists()

    # 2. JSX without explicit React import -> automatic JSX runtime + jsdom
    auto_test = tmp_path / "auto.test.ts"
    auto_test.write_text(
        "import { test, expect } from 'vitest';\n"
        "test('auto', () => { expect(<span className=\"x\">ok</span>).toBeTruthy(); });\n",
        encoding="utf-8",
    )
    sandbox_runner._run_typescript_local(
        wt, auto_test, repo_slug="acme/ui", ts_tools_dir=tools_dir, is_patch=False, timeout=10.0
    )
    _args_auto, target_auto, cfg_auto = captured[-1]
    assert target_auto is not None and target_auto.endswith("__blindspec_test__.test.tsx")
    assert cfg_auto is not None
    assert "esbuild" not in cfg_auto
    assert 'const JSX_RUNTIME = "automatic";' in cfg_auto
    assert 'environment: "jsdom"' in cfg_auto

    # 3. Plain TS repo -> stays .test.ts, emits Oxc config with aliases/fallback but NO jsdom
    plain_test = tmp_path / "plain.test.ts"
    plain_test.write_text(
        "import { test, expect } from 'vitest';\n"
        "test('math', () => { const m = new Map<string, number>(); expect(1 < 2 && m.size === 0).toBe(true); });\n",
        encoding="utf-8",
    )
    sandbox_runner._run_typescript_local(
        wt,
        plain_test,
        task={"repo": "darkreader/darkreader", "source_files": ["src/generators/utils/parse.ts"]},
        repo_slug="darkreader/darkreader",
        ts_tools_dir=tools_dir,
        is_patch=False,
        timeout=10.0,
    )
    args_plain, target_plain, cfg_plain = captured[-1]
    assert target_plain is not None and target_plain.endswith("__blindspec_test__.test.ts")
    assert "--config" in args_plain
    assert cfg_plain is not None
    assert "esbuild" not in cfg_plain
    assert "oxc:" in cfg_plain
    assert 'environment: "jsdom"' not in cfg_plain
    assert "plugins: [blindspecRelativeFallbackPlugin]" in cfg_plain

    # 4. The workflow pins the same package set that the shared resolver exposes.
    wf_raw = (REPO_ROOT / ".github" / "workflows" / "benchmark_matrix.yml").read_text(encoding="utf-8")
    assert "blindspec-ts-tools-node20-vitest-fast-check-jsdom-react-v4" in wf_raw
    steps = yaml.safe_load(wf_raw)["jobs"]["typescript-bench"]["steps"]
    install = next(s["run"] for s in steps if "npm install --no-audit --no-fund" in s.get("run", ""))
    specs = install.split("--save-exact", 1)[1].replace("\\", "").split()
    packages = {s.split("@npm:")[0] if "@npm:" in s else s.rsplit("@", 1)[0] for s in specs}
    assert packages == set(sandbox_runner._SHARED_TS_TOOL_PACKAGES) | {"lru-cache-legacy", "entities-v5"}
    assert {"@emotion/styled", "@testing-library/dom", "react-is", "jss-plugin-global",
            "estree-walker", "entities", "postcss-selector-parser", "@vue/consolidate"} <= packages


def test_virtual_mui_modules_and_shared_exports(tmp_path: Path) -> None:
    """Exercise Vite hooks in Node, including aliases rewritten by Vite before resolveId."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the Vite plugin probe")
    wt, tools = tmp_path / "repo", tmp_path / "ts_tools"
    wt.mkdir()
    nm = tools / "node_modules"
    for name in ("@emotion/styled", "react", "entities-v5", "lru-cache", "lru-cache-legacy"):
        (nm / name).mkdir(parents=True)
    for package, subpath in (("react", "jsx-runtime"), ("entities-v5", "dist/decode.js")):
        (nm / package / "package.json").write_text(json.dumps({"exports": {"./" + subpath: "./entry.js"}}))
        (nm / package / "entry.js").write_text("module.exports = {};")
    cache = wt / "packages/compiler-sfc/src/cache.ts"
    cache.parent.mkdir(parents=True)
    cache.write_text("import LRU from 'lru-cache'")
    cfg = sandbox_runner._write_vitest_config(wt, needs_jsx=True, needs_dom=True, ts_tools_dir=tools)
    probe = f"import cfg from {json.dumps(cfg.as_uri())};\n" + r"""
        import assert from 'node:assert/strict';
        const plugin = cfg.plugins.find(p => p.name === 'blindspec-relative-fallback');
        const context = { resolve: async () => null };
        const resolve = id => plugin.resolveId.call(context, id, '/repo/test.tsx', {});
        for (const path of ['@material-ui/utils/macros/MuiError.macro',
                            '../macros/MuiError.macro.js', '/repo/src/MuiError.macro.js']) {
          const code = plugin.load(await resolve(path));
          const { default: MuiError } = await import('data:text/javascript,' + encodeURIComponent(code));
          assert.equal(MuiError('invalid %s / %s', 'name', 0).message, 'invalid name / 0');
          assert.ok(new MuiError('invalid') instanceof Error);
        }
        assert.equal(await resolve('./NotMuiError.macro.js'), null);
        const utils = await resolve('test/utils');
        assert.equal(utils, await resolve('@material-ui/monorepo/test/utils'));
        assert.match(plugin.load(utils), /@testing-library\/react/);
        assert.equal(await resolve('test/utils-extra'), null);
        assert.match(await resolve('react/jsx-runtime'), /react\/entry\.js$/);
        assert.match(await resolve('entities/dist/decode.js'), /entities-v5\/entry\.js$/);
        const alias = name => cfg.resolve.alias.find(a => a.find.test(name))?.replacement;
        assert.match(alias('@emotion/styled'), /@emotion\/styled$/);
        assert.match(alias('lru-cache'), /lru-cache-legacy$/);
        assert.equal(alias('react-other'), undefined);
    """
    subprocess.run([node, "--input-type=module", "-e", probe], check=True)


def test_real_vitest_mui_render_adapters_when_installed(tmp_path: Path) -> None:
    tools = BENCH_DIR / ".repo_cache/ts_tools"
    if not (tools / "node_modules/chai-dom").is_dir() or not shutil.which("node"):
        pytest.skip("Run the workflow's shared npm install to enable the live Vitest test")
    wt = tmp_path / "repo"
    wt.mkdir()
    test = tmp_path / "render.tsx"
    test.write_text("""
        import { createClientRender, createRenderer, screen, cleanup, fireEvent,
                 act, within, waitFor } from 'test/utils';
        import { render } from '@material-ui/monorepo/test/utils';
        import MuiError from '@material-ui/utils/macros/MuiError.macro';
        import { decodeHTML } from 'entities/dist/decode.js';
        import { decodeHTML as legacyDecode } from 'entities/lib/decode.js';
        it('renders using both adapter forms', async () => {
          for (const fn of [render, createRenderer().render, createClientRender().render, createClientRender()]) {
            const { container } = fn(<button>ready</button>);
            const button = within(container).getByRole('button');
            await act(async () => { fireEvent.click(button); });
            await waitFor(() => expect(screen.getByText('ready')).toBe(button));
            cleanup();
          }
          expect(new MuiError('%s', 'x').message).toBe('x');
          expect(decodeHTML('&amp;')).toBe(legacyDecode('&amp;'));
        });
    """, encoding="utf-8")
    status, out, err = sandbox_runner._run_typescript_local(
        wt, test, repo_slug="mui/material-ui", ts_tools_dir=tools, is_patch=False, timeout=60
    )
    assert status == "pass", out + err



def test_vitest_config_oxc_monorepo_aliases_vue_defines_and_relative_fallback(
    tmp_path: Path,
) -> None:
    """Generated Vitest config wires Oxc JSX, monorepo aliases, Vue defines, and working resolveId fallback."""
    wt = tmp_path / "repo"
    # Monorepo package with src/index.js + internal target file
    mui_pkg = wt / "packages" / "material-ui"
    (mui_pkg / "src" / "internal").mkdir(parents=True)
    (mui_pkg / "package.json").write_text(json.dumps({"name": "@material-ui/core"}), encoding="utf-8")
    (mui_pkg / "src" / "index.js").write_text("export const x = 1;\n", encoding="utf-8")
    switch_classes = mui_pkg / "src" / "internal" / "switchBaseClasses.js"
    switch_classes.write_text("export const classes = {};\n", encoding="utf-8")

    # Nested 2-level monorepo package without index file -> maps to src dir
    nested_pkg = wt / "packages" / "group" / "reactivity"
    (nested_pkg / "src").mkdir(parents=True)
    (nested_pkg / "package.json").write_text(json.dumps({"name": "@vue/reactivity"}), encoding="utf-8")
    (nested_pkg / "src" / "ref.ts").write_text("export const ref = (v) => v;\n", encoding="utf-8")

    # Root-relative target for leading '../' stripping
    dyn_theme = wt / "src" / "generators" / "dynamic-theme.ts"
    dyn_theme.parent.mkdir(parents=True)
    dyn_theme.write_text("export const theme = true;\n", encoding="utf-8")

    # Shared ts_tools packages absent from worktree/node_modules
    tools_dir = tmp_path / "ts_tools"
    for pkg in ("react", "react-dom", "clsx", "prop-types"):
        (tools_dir / "node_modules" / pkg).mkdir(parents=True)
    clsx_entry = tools_dir / "node_modules" / "clsx" / "index.js"
    clsx_entry.write_text("module.exports = () => '';\n", encoding="utf-8")

    task = {
        "repo": "vuejs/core",
        "source_files": ["packages/material-ui/src/internal/SwitchBase.js"],
    }
    cfg_path = sandbox_runner._write_vitest_config(
        wt,
        needs_jsx=True,
        needs_dom=True,
        task=task,
        repo_slug="vuejs/core",
        ts_tools_dir=tools_dir,
    )
    cfg_text = cfg_path.read_text(encoding="utf-8")

    # No deprecated esbuild key; Oxc automatic JSX present
    assert "esbuild" not in cfg_text
    assert "oxc:" in cfg_text
    assert 'const JSX_RUNTIME = "automatic";' in cfg_text

    # Monorepo aliases for both subpath and root entries
    assert "@material-ui/core/(.+)$" in cfg_text
    assert (mui_pkg / "src").resolve().as_posix() + "/$1" in cfg_text
    assert "@material-ui/core$" in cfg_text
    assert (mui_pkg / "src").resolve().as_posix() + "/index" in cfg_text
    assert "@vue/reactivity/(.+)$" in cfg_text
    assert "@vue/reactivity$" in cfg_text
    assert (nested_pkg / "src").resolve().as_posix() in cfg_text

    # Shared ts_tools package alias
    assert (tools_dir / "node_modules" / "react").resolve().as_posix() in cfg_text
    assert (tools_dir / "node_modules" / "clsx").resolve().as_posix() in cfg_text

    # Vue build and feature flags
    for key, val in (
        ("__DEV__", "true"),
        ("__TEST__", "true"),
        ("__BROWSER__", "false"),
        ("__GLOBAL__", "false"),
        ("__ESM_BUNDLER__", "true"),
        ("__ESM_BROWSER__", "false"),
        ("__NODE_JS__", "true"),
        ("__SSR__", "true"),
        ("__COMPAT__", "false"),
        ("__FEATURE_OPTIONS_API__", "true"),
        ("__FEATURE_SUSPENSE__", "true"),
        ("__FEATURE_PROD_DEVTOOLS__", "false"),
        ("__FEATURE_PROD_HYDRATION_MISMATCH_DETAILS__", "false"),
        ("__VERSION__", '"\\"3.0.0\\""'),
    ):
        assert f"{key}: {val}," in cfg_text

    # Exercise the generated config and relative fallback plugin in Node if installed.
    node_bin = shutil.which("node")
    if node_bin:
        probe = (
            f"import cfg from {json.dumps(cfg_path.resolve().as_uri())};\n"
            "const plugin = cfg.plugins.find((p) => p.name === 'blindspec-relative-fallback');\n"
            "if (!plugin) throw new Error('missing fallback plugin');\n"
            "const missCtx = { async resolve() { return null; } };\n"
            "const hitCtx = { async resolve() { return { id: '/already/resolved.ts' }; } };\n"
            f"const importer = {json.dumps((wt / '__blindspec_test__.test.tsx').resolve().as_posix())};\n"
            "const r1 = await plugin.resolveId.call(missCtx, './switchBaseClasses', importer, {});\n"
            "const r2 = await plugin.resolveId.call(missCtx, '../src/generators/dynamic-theme', importer, {});\n"
            "const r3 = await plugin.resolveId.call(missCtx, './does-not-exist', importer, {});\n"
            "const r4 = await plugin.resolveId.call(hitCtx, './switchBaseClasses', importer, {});\n"
            "const r5 = await plugin.resolveId.call(missCtx, 'clsx', importer, {});\n"
            "const aliasMatches = {\n"
            "  sub: cfg.resolve.alias.find((a) => a.find.test('@material-ui/core/Button'))?.replacement,\n"
            "  root: cfg.resolve.alias.find((a) => a.find.test('@material-ui/core'))?.replacement,\n"
            "  nested: cfg.resolve.alias.find((a) => a.find.test('@vue/reactivity'))?.replacement,\n"
            "  noCollision: cfg.resolve.alias.some((a) => a.find.test('@material-ui/core-extra')),\n"
            "};\n"
            "console.log(JSON.stringify({ r1, r2, r3, r4, r5, aliasMatches }));\n"
        )
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        assert Path(data["r1"]).resolve() == switch_classes.resolve()
        assert Path(data["r2"]).resolve() == dyn_theme.resolve()
        assert data["r3"] is None
        assert data["r4"] == {"id": "/already/resolved.ts"}
        assert Path(data["r5"]).resolve() == clsx_entry.resolve()
        assert data["aliasMatches"]["sub"].endswith("/packages/material-ui/src/$1")
        assert data["aliasMatches"]["root"].endswith("/packages/material-ui/src/index")
        assert data["aliasMatches"]["nested"].endswith("/packages/group/reactivity/src")
        assert data["aliasMatches"]["noCollision"] is False


def test_leak_checker_excludes_boilerplate_imports_only() -> None:
    """Generic React/test-runner imports do not trigger false leaks; real test assertions still fail."""
    import masking

    task = {
        "problem_statement": "Component must align right.",
        "fail_to_pass": [],
        "patch": "+import * as React from 'react';\n+const secretInternalSentinelValue = 42;\n",
        "test_patch": (
            "+import * as React from 'react';\n"
            "+import { describe, it, expect } from 'vitest';\n"
            "+import * as fc from 'fast-check';\n"
            "+import { render, screen } from '@testing-library/react';\n"
            "+from hypothesis import given, strategies as st\n"
            "+expect(rendered.getAttribute('data-align')).toBe('right');\n"
        ),
    }
    clean_prompt = (
        "import * as React from 'react';\n"
        "import { describe, it, expect } from 'vitest';\n"
        "import * as fc from 'fast-check';\n"
        "import { render, screen } from '@testing-library/react';\n"
        "from hypothesis import given, strategies as st\n"
        "Component must align right."
    )
    ok, findings = masking.audit_prompt_leakage(clean_prompt, task, [], is_blind=True)
    assert ok, f"Unexpected false-positive leak findings: {findings}"

    leaked_test_prompt = clean_prompt + "\nexpect(rendered.getAttribute('data-align')).toBe('right');\n"
    ok_test, findings_test = masking.audit_prompt_leakage(leaked_test_prompt, task, [], is_blind=True)
    assert not ok_test
    assert any(f.startswith("test_patch_line_leak:") for f in findings_test)

    leaked_patch_prompt = clean_prompt + "\nconst secretInternalSentinelValue = 42;\n"
    ok_patch, findings_patch = masking.audit_prompt_leakage(leaked_patch_prompt, task, [], is_blind=True)
    assert not ok_patch
    assert any(f.startswith("hidden_patch_line_leak:") for f in findings_patch)


def test_gemini_35_flash_lite_pricing_lookup() -> None:
    """run_eval.DEFAULT_PRICES_PER_1M includes verified gemini-3.5-flash-lite pricing."""
    import run_eval

    assert "gemini-3.5-flash-lite" in run_eval.DEFAULT_PRICES_PER_1M
    in_price, out_price = run_eval.DEFAULT_PRICES_PER_1M["gemini-3.5-flash-lite"]
    assert in_price == 0.30
    assert out_price == 2.50
    cost = run_eval.compute_cost(1_000_000, 1_000_000, in_price, out_price)
    assert cost == pytest.approx(2.80)
