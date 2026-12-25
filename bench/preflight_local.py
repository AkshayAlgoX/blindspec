#!/usr/bin/env python3
"""Preflight local Python benchmark tasks without making any LLM calls.

Filters `bench/data/python_slice.jsonl` to pure-Python repositories, provisions
isolated virtualenvs under `bench/.repo_cache/envs/<owner>__<repo>` (skipping
already-working envs), runs `bench/sandbox_runner.py` with each task's gold
`test_patch` on both `buggy` and `fixed` sides, and writes every verified task
(`buggy == fail` AND `fixed == pass`) into `bench/data/verified_local_ids.txt`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_FILE = BENCH_DIR / "data" / "python_slice.jsonl"
DEFAULT_OUTPUT_FILE = BENCH_DIR / "data" / "verified_local_ids.txt"
DEFAULT_SUMMARY_FILE = BENCH_DIR / "logs" / "preflight_summary.json"
DEFAULT_CACHE_DIR = BENCH_DIR / ".repo_cache"

PURE_PYTHON_REPOS: tuple[str, ...] = (
    "pallets/flask",
    "sympy/sympy",
    "psf/requests",
    "pytest-dev/pytest",
    "django/django",
    "pylint-dev/pylint",
    "sphinx-doc/sphinx",
)

REPO_SPECS: dict[str, tuple[list[str], list[str]]] = {
    "pallets/flask": (
        ["pytest>=7,<8", "hypothesis", "werkzeug<3.0", "jinja2", "itsdangerous", "click", "blinker"],
        ["pytest", "hypothesis", "werkzeug", "jinja2", "itsdangerous", "click", "blinker"],
    ),
    "sympy/sympy": (
        ["pytest>=6,<8", "hypothesis", "mpmath<1.4", "setuptools", "py"],
        ["pytest", "hypothesis", "mpmath", "distutils", "py"],
    ),
    "psf/requests": (
        ["pytest>=6,<8", "hypothesis"],
        ["pytest", "hypothesis"],
    ),
    "pytest-dev/pytest": (
        [
            "pytest>=6,<8",
            "hypothesis",
            "attrs",
            "packaging",
            "pluggy<1.0",
            "py",
            "atomicwrites",
            "wcwidth",
            "more-itertools",
            "colorama",
        ],
        ["pytest", "hypothesis", "attr", "pluggy", "py"],
    ),
    "django/django": (
        ["pytest>=6,<8", "hypothesis", "asgiref>=3.6", "sqlparse", "pytz", "tzdata", "setuptools"],
        ["pytest", "hypothesis", "asgiref", "sqlparse", "pytz", "distutils"],
    ),
    "pylint-dev/pylint": (
        [
            "pytest>=6,<8",
            "hypothesis",
            "astroid>=2.6,<2.7",
            "isort>=4.2.5,<6",
            "mccabe>=0.6,<0.7",
            "toml>=0.7.1",
            "colorama",
        ],
        ["pytest", "hypothesis", "astroid", "isort", "mccabe", "toml"],
    ),
    "sphinx-doc/sphinx": (
        [
            "pytest>=6,<8",
            "hypothesis",
            "docutils<0.21",
            "jinja2",
            "pygments",
            "snowballstemmer",
            "babel",
            "alabaster",
            "imagesize",
            "requests",
            "packaging",
            "setuptools",
            "sphinxcontrib-applehelp",
            "sphinxcontrib-devhelp",
            "sphinxcontrib-htmlhelp",
            "sphinxcontrib-jsmath",
            "sphinxcontrib-qthelp",
            "sphinxcontrib-serializinghtml",
        ],
        ["pytest", "hypothesis", "docutils", "jinja2", "pygments", "babel", "distutils"],
    ),
}


def _env_python_path(env_dir: Path) -> Path:
    return env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _venv_is_working(py_exe: Path, imports: list[str]) -> bool:
    if not py_exe.is_file():
        return False
    check_code = "; ".join(f"import {mod}" for mod in imports)
    proc = subprocess.run(
        [str(py_exe), "-c", check_code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    return proc.returncode == 0


def ensure_repo_venv(repo_slug: str, cache_dir: Path) -> Path | None:
    """Provision `cache_dir/envs/<owner>__<repo>` if missing or incomplete."""
    deps, smoke_imports = REPO_SPECS.get(
        repo_slug, (["pytest>=6,<8", "hypothesis"], ["pytest", "hypothesis"])
    )
    safe_name = repo_slug.replace("/", "__")
    env_dir = cache_dir / "envs" / safe_name
    py_exe = _env_python_path(env_dir)

    if _venv_is_working(py_exe, smoke_imports):
        print(f"[env] Reusing working venv for {repo_slug}: {env_dir}", flush=True)
        return py_exe

    print(f"[env] Provisioning venv for {repo_slug}...", flush=True)
    if not py_exe.is_file():
        env_dir.parent.mkdir(parents=True, exist_ok=True)
        create = subprocess.run(
            [sys.executable, "-m", "venv", str(env_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        if create.returncode != 0:
            print(f"[env] Failed to create venv for {repo_slug}: {create.stderr.strip()}", flush=True)
            return None

    install = subprocess.run(
        [str(py_exe), "-m", "pip", "install", "--quiet", *deps],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        check=False,
    )
    if install.returncode != 0:
        print(
            f"[env] Warning: pip install failed for {repo_slug}: {install.stderr.strip()[:400]}",
            flush=True,
        )
        return None
    print(f"[env] Ready: {repo_slug}", flush=True)
    return py_exe


def _run_sandbox(task_json: Path, patch_file: Path, side: str, cache_dir: Path, timeout: float) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_DIR / "sandbox_runner.py"),
            "--task",
            str(task_json),
            "--test",
            str(patch_file),
            "--side",
            side,
            "--lang",
            "python",
            "--cache-dir",
            str(cache_dir),
            "--timeout",
            str(timeout),
            "--no-docker",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=max(timeout + 60.0, 120.0),
        check=False,
    )
    raw = (proc.stdout or "").strip()
    try:
        return json.loads(raw.splitlines()[-1]) if raw else {"status": "error", "stderr": proc.stderr}
    except json.JSONDecodeError:
        return {"status": "error", "stdout": raw[:500], "stderr": proc.stderr[:500]}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify pure-Python benchmark tasks locally (no LLM calls).")
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_FILE)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--repos",
        type=str,
        default=",".join(PURE_PYTHON_REPOS),
        help="Comma-separated list of owner/repo slugs to test in order.",
    )
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-side sandbox timeout in seconds.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Skip tasks already listed in --output and preserve them when writing results.",
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        default=0,
        help="Stop early once N tasks are verified (0 = run all matching tasks).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repos = [r.strip() for r in args.repos.split(",") if r.strip()]
    all_rows = [
        json.loads(line)
        for line in args.data_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_repo: dict[str, list[dict[str, Any]]] = {r: [] for r in repos}
    for row in all_rows:
        repo = row.get("repo")
        if repo in by_repo:
            by_repo[repo].append(row)

    verified_ids: list[str] = []
    if args.append and args.output.is_file():
        verified_ids = [
            line.strip()
            for line in args.output.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    verified_set = set(verified_ids)
    results: list[dict[str, Any]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    for repo in repos:
        tasks = [t for t in by_repo.get(repo, []) if str(t["instance_id"]) not in verified_set]
        if not tasks:
            continue
        py_exe = ensure_repo_venv(repo, args.cache_dir)
        if py_exe is None:
            for task in tasks:
                results.append(
                    {
                        "instance_id": task["instance_id"],
                        "repo": repo,
                        "verified": False,
                        "buggy_status": "error",
                        "fixed_status": "skipped",
                        "reason": "venv_setup_failed",
                    }
                )
            continue

        for task in tasks:
            iid = str(task["instance_id"])
            with tempfile.TemporaryDirectory(prefix="blindspec_preflight_") as tmp:
                tp = Path(tmp)
                task_json = tp / "task.json"
                patch_file = tp / "test.patch"
                task_json.write_text(json.dumps(task), encoding="utf-8")
                patch_file.write_text(str(task.get("test_patch") or ""), encoding="utf-8")

                buggy = _run_sandbox(task_json, patch_file, "buggy", args.cache_dir, args.timeout)
                buggy_status = str(buggy.get("status", "error"))
                if buggy_status != "fail":
                    fixed_status = "skipped"
                    verified = False
                else:
                    fixed = _run_sandbox(task_json, patch_file, "fixed", args.cache_dir, args.timeout)
                    fixed_status = str(fixed.get("status", "error"))
                    verified = fixed_status == "pass"

            record = {
                "instance_id": iid,
                "repo": repo,
                "verified": verified,
                "buggy_status": buggy_status,
                "fixed_status": fixed_status,
                "buggy_runtime_s": buggy.get("runtime_s", 0.0),
                "fixed_runtime_s": fixed.get("runtime_s", 0.0) if buggy_status == "fail" else 0.0,
            }
            if not verified:
                err_hint = (buggy.get("stderr") or buggy.get("stdout") or "") if buggy_status != "fail" else (fixed.get("stderr") or fixed.get("stdout") or "")
                record["detail"] = str(err_hint).strip().splitlines()[-1][:240] if str(err_hint).strip() else ""
            results.append(record)

            tag = "VERIFIED" if verified else "SKIP"
            print(
                f"[{tag}] {iid} (buggy={buggy_status}, fixed={fixed_status})"
                + (f" — {record.get('detail', '')}" if not verified and record.get("detail") else ""),
                flush=True,
            )

            if verified:
                verified_ids.append(iid)
                verified_set.add(iid)
                args.output.write_text("\n".join(verified_ids) + "\n", encoding="utf-8")
                if args.stop_after and len(verified_ids) >= args.stop_after:
                    break

        if args.stop_after and len(verified_ids) >= args.stop_after:
            break

    args.output.write_text(("\n".join(verified_ids) + "\n") if verified_ids else "", encoding="utf-8")
    repo_by_id = {str(r["instance_id"]): str(r["repo"]) for r in all_rows}
    counts = Counter(repo_by_id.get(iid, "unknown") for iid in verified_ids)
    summary = {
        "total_checked": len(results),
        "total_verified": len(verified_ids),
        "verified_by_repo": dict(sorted(counts.items())),
        "verified_ids": verified_ids,
        "results": results,
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nPreflight complete: {len(verified_ids)}/{len(results)} verified -> {args.output}")
    for repo, count in sorted(counts.items()):
        print(f"  {repo}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
