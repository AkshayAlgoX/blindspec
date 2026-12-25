#!/usr/bin/env python3
"""Isolated sandbox runner for BlindSpec benchmark evaluations.

Matches the `--sandbox-cmd` contract of `bench/run_eval.py`:
    python bench/sandbox_runner.py --task {task_json} --test {test_file} --side {side} --lang {language}

Maintains a bare-repo git cache in `bench/.repo_cache/` so each repository is
cloned only once. Checks out `base_commit` into a temporary detached worktree,
applies the task's gold `patch` when `--side fixed`, runs tests via Docker
SWE-bench image (if Docker is running and the image exists locally) or falls
back to a local subprocess (`pytest` for Python, `npx vitest run` / `npm test`
for TypeScript), and emits strictly structured JSON on stdout:
    {"status": "pass"|"fail"|"error", "stdout": "...", "stderr": "...", "runtime_s": 1.23}

Exit codes:
    0 - pass
    1 - fail (test failure)
    2 - error (infrastructure, checkout, apply, dependency, or timeout error)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = BENCH_DIR / ".repo_cache"
DEFAULT_PY_TIMEOUT_S = 30.0
DEFAULT_TS_TIMEOUT_S = 45.0
MAX_OUTPUT_CHARS = 8000

_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
_UNITTEST_ID_RE = re.compile(r"^(?P<method>[A-Za-z_][A-Za-z0-9_]*)\s+\((?P<dotted>[^)]+)\)$")


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return f"{text[:head]}\n...[truncated {len(text) - limit} chars]...\n{text[-tail:]}"


def _run_cmd(
    args: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _remove_readonly(func: Any, path: str, exc_info: Any) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def _safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, onerror=_remove_readonly)


def repo_cache_path(repo_slug: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    safe_name = repo_slug.strip().replace("/", "__").replace("\\", "__")
    return cache_dir / f"{safe_name}.git"


def resolve_repo_python(repo_slug: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> str:
    """Use an isolated per-repo venv under `cache_dir/envs/<owner>__<repo>` if present."""
    safe_name = repo_slug.strip().replace("/", "__").replace("\\", "__")
    env_dir = cache_dir / "envs" / safe_name
    candidate = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if candidate.is_file():
        return str(candidate)
    return sys.executable


def _has_commit(bare_repo: Path, commit_sha: str) -> bool:
    proc = _run_cmd(["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"], cwd=bare_repo, timeout=15.0)
    return proc.returncode == 0


def ensure_cached_repo(
    repo_slug: str,
    base_commit: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path:
    """Ensure a bare git clone for `owner/repo` exists and contains `base_commit`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bare_repo = repo_cache_path(repo_slug, cache_dir)
    remote_url = f"https://github.com/{repo_slug}.git"

    if not (bare_repo / "HEAD").is_file():
        clone_proc = _run_cmd(
            ["git", "clone", "--bare", "--filter=blob:none", remote_url, str(bare_repo)],
            timeout=300.0,
        )
        if clone_proc.returncode != 0:
            # Fallback without partial clone filter if remote/git rejects it.
            _safe_rmtree(bare_repo)
            fallback_proc = _run_cmd(
                ["git", "clone", "--bare", remote_url, str(bare_repo)],
                timeout=300.0,
            )
            if fallback_proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to clone {remote_url}: {fallback_proc.stderr.strip() or clone_proc.stderr.strip()}"
                )

    if base_commit and not _has_commit(bare_repo, base_commit):
        fetch_one = _run_cmd(
            ["git", "fetch", "--depth=1", "origin", base_commit],
            cwd=bare_repo,
            timeout=180.0,
        )
        if fetch_one.returncode != 0 or not _has_commit(bare_repo, base_commit):
            fetch_all = _run_cmd(["git", "fetch", "origin"], cwd=bare_repo, timeout=300.0)
            if fetch_all.returncode != 0 or not _has_commit(bare_repo, base_commit):
                raise RuntimeError(
                    f"Commit {base_commit} not available in {repo_slug}: {fetch_all.stderr.strip() or fetch_one.stderr.strip()}"
                )

    return bare_repo


def read_files_from_cache(
    repo_slug: str,
    commit_sha: str,
    file_paths: list[str],
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    clone_if_missing: bool = False,
) -> dict[str, str]:
    """Read full file contents at `commit_sha` from the bare repo cache."""
    bare_repo = repo_cache_path(repo_slug, cache_dir)
    if clone_if_missing:
        bare_repo = ensure_cached_repo(repo_slug, commit_sha, cache_dir=cache_dir)
    elif not (bare_repo / "HEAD").is_file() or not _has_commit(bare_repo, commit_sha):
        return {}

    sources: dict[str, str] = {}
    for rel_path in file_paths:
        norm = rel_path.replace("\\", "/").lstrip("/")
        proc = _run_cmd(["git", "show", f"{commit_sha}:{norm}"], cwd=bare_repo, timeout=30.0)
        if proc.returncode == 0:
            sources[norm] = proc.stdout
    return sources


@contextlib.contextmanager
def checkout_task_worktree(
    bare_repo: Path,
    base_commit: str,
    *,
    patch: str = "",
    side: str = "buggy",
) -> Iterator[Path]:
    """Check out `base_commit` into a temp detached worktree; apply gold `patch` if side=='fixed'."""
    tmp_root = Path(tempfile.mkdtemp(prefix="blindspec_wt_"))
    worktree_dir = tmp_root / "repo"
    try:
        add_proc = _run_cmd(
            ["git", "worktree", "add", "--detach", str(worktree_dir), base_commit],
            cwd=bare_repo,
            timeout=180.0,
        )
        if add_proc.returncode != 0:
            raise RuntimeError(f"git worktree add failed: {add_proc.stderr.strip()}")

        if side == "fixed" and patch.strip():
            patch_file = tmp_root / "gold.patch"
            patch_file.write_text(patch, encoding="utf-8")
            apply_proc = _run_cmd(
                ["git", "apply", "--whitespace=nowarn", str(patch_file)],
                cwd=worktree_dir,
                timeout=60.0,
            )
            if apply_proc.returncode != 0:
                raise RuntimeError(f"git apply gold patch failed: {apply_proc.stderr.strip()}")

        yield worktree_dir
    finally:
        if worktree_dir.exists():
            _run_cmd(["git", "worktree", "remove", "--force", str(worktree_dir)], cwd=bare_repo, timeout=60.0)
        _run_cmd(["git", "worktree", "prune"], cwd=bare_repo, timeout=30.0)
        _safe_rmtree(tmp_root)


def _find_swebench_docker_image(instance_id: str) -> str | None:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return None
    try:
        info = _run_cmd([docker_bin, "info"], timeout=5.0)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if info.returncode != 0:
        return None

    iid_lower = instance_id.lower()
    candidates = [
        f"swebench/sweb.eval.x86_64.{iid_lower}:latest",
        f"sweb.eval.x86_64.{iid_lower}:latest",
        f"swebench/sweb.eval.arm64.{iid_lower}:latest",
    ]
    for image in candidates:
        probe = _run_cmd([docker_bin, "image", "inspect", image], timeout=10.0)
        if probe.returncode == 0:
            return image
    return None


def _is_unified_diff_file(path: Path) -> bool:
    if path.suffix.lower() in {".patch", ".diff"}:
        return True
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:512]
    except OSError:
        return False
    return head.startswith("diff --git ") or ("\n--- " in head and "\n+++ " in head)


def _extract_patch_files(patch_text: str) -> list[str]:
    files: list[str] = []
    for line in patch_text.splitlines():
        m = _DIFF_FILE_RE.match(line)
        if m:
            target = m.group(2).strip().replace("\\", "/")
            if target != "/dev/null" and target not in files:
                files.append(target)
    return files


def _find_defining_patch_file(patch_files: list[str], worktree: Path, pattern: str) -> str | None:
    regex = re.compile(pattern, re.MULTILINE)
    for pf in patch_files:
        candidate = worktree / pf
        if not candidate.is_file():
            continue
        try:
            content = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if regex.search(content):
            return pf
    return None


def _resolve_pytest_targets(
    task: dict[str, Any],
    patch_files: list[str],
    worktree: Path,
) -> list[str]:
    raw_f2p = [str(item).strip() for item in (task.get("fail_to_pass") or []) if str(item).strip()]
    targets: list[str] = []
    for item in raw_f2p:
        if "::" in item:
            rel_file = item.split("::", 1)[0].replace("\\", "/")
            if (worktree / rel_file).is_file():
                targets.append(item)
                continue
        unit_match = _UNITTEST_ID_RE.match(item)
        if unit_match and patch_files:
            method = unit_match.group("method")
            dotted = unit_match.group("dotted").split(".")
            cls_name = dotted[-1]
            owner = (
                _find_defining_patch_file(
                    patch_files,
                    worktree,
                    rf"^\s*class\s+{re.escape(cls_name)}\b",
                )
                or patch_files[0]
            )
            targets.append(f"{owner}::{cls_name}::{method}")
            continue
        if patch_files and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", item):
            owner = (
                _find_defining_patch_file(
                    patch_files,
                    worktree,
                    rf"^\s*(?:async\s+)?def\s+{re.escape(item)}\s*\(",
                )
                or patch_files[0]
            )
            targets.append(f"{owner}::{item}")
            continue
        if item not in targets:
            targets.append(item)

    if not targets:
        return patch_files
    return list(dict.fromkeys(targets))


def _python_env(worktree: Path) -> dict[str, str]:
    env = os.environ.copy()
    path_parts = [str(worktree)]
    src_dir = worktree / "src"
    if src_dir.is_dir():
        path_parts.append(str(src_dir))
    existing = env.get("PYTHONPATH", "")
    if existing:
        path_parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(path_parts)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _classify_pytest_exit(returncode: int, stdout: str, stderr: str) -> str:
    if returncode == 0:
        return "pass"
    if returncode == 1:
        return "fail"
    # Exit code 2+ usually means collection/usage/internal error; inspect for genuine import/missing-dep vs test failure.
    return "error"


def _run_python_in_docker(
    image: str,
    worktree: Path,
    test_file: Path,
    *,
    is_patch: bool,
    targets: list[str],
    timeout: float,
) -> tuple[str, str, str]:
    docker_bin = shutil.which("docker")
    assert docker_bin is not None
    if is_patch:
        pytest_args = ["pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", *targets]
        mount_args = ["-v", f"{worktree}:/testbed"]
    else:
        pytest_args = [
            "pytest",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "/tmp/blindspec_test.py",
        ]
        mount_args = ["-v", f"{worktree}:/testbed", "-v", f"{test_file}:/tmp/blindspec_test.py:ro"]

    cmd = [docker_bin, "run", "--rm", "-w", "/testbed", *mount_args, image, *pytest_args]
    try:
        proc = _run_cmd(cmd, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return "error", str(exc.stdout or ""), f"Docker pytest timed out after {timeout:.1f}s"
    return _classify_pytest_exit(proc.returncode, proc.stdout, proc.stderr), proc.stdout, proc.stderr


def _resolve_django_labels(task: dict[str, Any], patch_files: list[str]) -> list[str]:
    labels: list[str] = []
    for item in task.get("fail_to_pass") or []:
        text = str(item).strip()
        if not text:
            continue
        match = _UNITTEST_ID_RE.match(text)
        if match:
            labels.append(f"{match.group('dotted')}.{match.group('method')}")
            continue
        desc_match = re.match(r"^.+?\((?P<dotted>[A-Za-z_][A-Za-z0-9_.]*)\)$", text)
        if desc_match:
            labels.append(desc_match.group("dotted"))
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", text):
            labels.append(text)
    if labels:
        return list(dict.fromkeys(labels))
    return [
        pf.removeprefix("tests/").removesuffix(".py").replace("/", ".")
        for pf in patch_files
        if pf.endswith(".py")
    ]


_DJANGO_BOOTSTRAP_CONFTEST = '''"""Auto-generated BlindSpec Django bootstrap for standalone pytest files."""
import django
from django.conf import settings

if not settings.configured:
    settings.configure(
        DEBUG=True,
        SECRET_KEY="blindspec-test-key",
        DATABASES={
            "default": {
                "ENGINE": "django.db.backends.sqlite3",
                "NAME": ":memory:",
            }
        },
        INSTALLED_APPS=[
            "django.contrib.contenttypes",
            "django.contrib.auth",
            "django.contrib.admin",
            "django.contrib.sessions",
            "django.contrib.messages",
            "django.contrib.staticfiles",
        ],
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "DIRS": [],
                "APP_DIRS": True,
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.debug",
                        "django.template.context_processors.request",
                        "django.contrib.auth.context_processors.auth",
                        "django.contrib.messages.context_processors.messages",
                    ]
                },
            }
        ],
        MIDDLEWARE=[],
        ROOT_URLCONF="",
        USE_TZ=True,
        DEFAULT_AUTO_FIELD="django.db.models.BigAutoField",
    )

django.setup()
'''


def _run_python_local(
    python_exe: str,
    worktree: Path,
    task: dict[str, Any],
    test_file: Path,
    *,
    is_patch: bool,
    timeout: float,
) -> tuple[str, str, str]:
    env = _python_env(worktree)
    with tempfile.TemporaryDirectory(prefix="blindspec_py_") as tmpdir:
        tmp_path = Path(tmpdir)
        env["HYPOTHESIS_DATABASE_DIRECTORY"] = str(tmp_path / ".hypothesis")

        if is_patch:
            patch_text = test_file.read_text(encoding="utf-8")
            patch_files = _extract_patch_files(patch_text)
            apply_proc = _run_cmd(
                ["git", "apply", "--whitespace=nowarn", str(test_file)],
                cwd=worktree,
                timeout=30.0,
            )
            if apply_proc.returncode != 0:
                return "error", apply_proc.stdout, f"Failed to apply test_patch: {apply_proc.stderr.strip()}"

            if task.get("repo") == "django/django" and (worktree / "tests" / "runtests.py").is_file():
                labels = _resolve_django_labels(task, patch_files)
                cmd = [
                    python_exe,
                    "tests/runtests.py",
                    "--parallel",
                    "1",
                    "--verbosity",
                    "1",
                    *labels,
                ]
                run_cwd = worktree
            else:
                targets = _resolve_pytest_targets(task, patch_files, worktree)
                cmd = [
                    python_exe,
                    "-m",
                    "pytest",
                    "-q",
                    "--tb=short",
                    "-o",
                    "addopts=",
                    "-o",
                    "filterwarnings=default",
                    "-p",
                    "no:cacheprovider",
                    *targets,
                ]
                run_cwd = worktree
        else:
            local_test = tmp_path / test_file.name
            shutil.copyfile(test_file, local_test)
            is_django = (
                task.get("repo") == "django/django"
                or (worktree / "django" / "conf").is_dir()
            )
            if is_django:
                (tmp_path / "conftest.py").write_text(
                    _DJANGO_BOOTSTRAP_CONFTEST, encoding="utf-8"
                )
            cmd = [
                python_exe,
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "-o",
                "addopts=",
                "-o",
                "filterwarnings=default",
                "-p",
                "no:cacheprovider",
                str(local_test),
            ]
            run_cwd = worktree

        try:
            proc = _run_cmd(cmd, cwd=run_cwd, env=env, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            return "error", str(exc.stdout or ""), f"pytest timed out after {timeout:.1f}s"

        return _classify_pytest_exit(proc.returncode, proc.stdout, proc.stderr), proc.stdout, proc.stderr


def _run_typescript_local(
    worktree: Path,
    test_file: Path,
    *,
    is_patch: bool,
    timeout: float,
) -> tuple[str, str, str]:
    npx_bin = shutil.which("npx")
    npm_bin = shutil.which("npm")
    local_vitest = worktree / "node_modules" / ".bin" / ("vitest.cmd" if os.name == "nt" else "vitest")

    copied_test: Path | None = None
    try:
        if is_patch:
            apply_proc = _run_cmd(
                ["git", "apply", "--whitespace=nowarn", str(test_file)],
                cwd=worktree,
                timeout=30.0,
            )
            if apply_proc.returncode != 0:
                return "error", apply_proc.stdout, f"Failed to apply test_patch: {apply_proc.stderr.strip()}"
            target_arg: str | None = None
        else:
            ext = ".test.tsx" if test_file.name.endswith(".tsx") else ".test.ts"
            copied_test = worktree / f"__blindspec_test__{ext}"
            shutil.copyfile(test_file, copied_test)
            target_arg = str(copied_test)

        if local_vitest.is_file():
            cmd = [str(local_vitest), "run"] + ([target_arg] if target_arg else [])
        elif npx_bin:
            cmd = [npx_bin, "--no-install", "vitest", "run"] + ([target_arg] if target_arg else [])
        elif npm_bin:
            cmd = [npm_bin, "test"] + (["--", target_arg] if target_arg else [])
        else:
            return "error", "", "Neither vitest, npx, nor npm is available on PATH."

        try:
            proc = _run_cmd(cmd, cwd=worktree, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            return "error", str(exc.stdout or ""), f"TypeScript test run timed out after {timeout:.1f}s"

        if proc.returncode == 0:
            return "pass", proc.stdout, proc.stderr

        # Distinguish missing vitest/node_modules infra error from a real test failure.
        combined = (proc.stdout + "\n" + proc.stderr).lower()
        infra_markers = (
            "could not determine executable",
            "command not found",
            "not found in path",
            "canceled: `vitest`",
            "cannot find package 'vitest'",
            "enoent",
        )
        if any(marker in combined for marker in infra_markers):
            return "error", proc.stdout, proc.stderr
        return "fail", proc.stdout, proc.stderr
    finally:
        if copied_test is not None and copied_test.exists():
            copied_test.unlink()


def run_task(
    task: dict[str, Any],
    test_file: Path,
    side: str,
    lang: str,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    python_exe: str | None = None,
    timeout: float | None = None,
    use_docker: bool = True,
) -> dict[str, Any]:
    """Execute `test_file` against `task` on `side` ('buggy'|'fixed') and return structured result."""
    t0 = time.perf_counter()
    if side not in {"buggy", "fixed"}:
        return {
            "status": "error",
            "stdout": "",
            "stderr": f"Invalid --side: {side!r}. Expected 'buggy' or 'fixed'.",
            "runtime_s": round(time.perf_counter() - t0, 4),
        }
    if not test_file.is_file():
        return {
            "status": "error",
            "stdout": "",
            "stderr": f"Test file not found: {test_file}",
            "runtime_s": round(time.perf_counter() - t0, 4),
        }

    repo_slug = str(task.get("repo") or "").strip()
    base_commit = str(task.get("base_commit") or "").strip()
    instance_id = str(task.get("instance_id") or "").strip()
    patch = str(task.get("patch") or "")
    if not repo_slug or not base_commit:
        return {
            "status": "error",
            "stdout": "",
            "stderr": "Task JSON is missing required 'repo' or 'base_commit'.",
            "runtime_s": round(time.perf_counter() - t0, 4),
        }

    effective_timeout = (
        timeout
        if timeout is not None
        else (DEFAULT_PY_TIMEOUT_S if lang == "python" else DEFAULT_TS_TIMEOUT_S)
    )
    is_patch = _is_unified_diff_file(test_file)

    try:
        bare_repo = ensure_cached_repo(repo_slug, base_commit, cache_dir=cache_dir)
        with checkout_task_worktree(bare_repo, base_commit, patch=patch, side=side) as worktree:
            if lang == "python":
                docker_image = _find_swebench_docker_image(instance_id) if (use_docker and instance_id) else None
                if docker_image is not None:
                    patch_files = _extract_patch_files(test_file.read_text(encoding="utf-8")) if is_patch else []
                    if is_patch:
                        apply_proc = _run_cmd(
                            ["git", "apply", "--whitespace=nowarn", str(test_file)],
                            cwd=worktree,
                            timeout=30.0,
                        )
                        if apply_proc.returncode != 0:
                            status, out, err = (
                                "error",
                                apply_proc.stdout,
                                f"Failed to apply test_patch: {apply_proc.stderr.strip()}",
                            )
                        else:
                            targets = _resolve_pytest_targets(task, patch_files, worktree)
                            status, out, err = _run_python_in_docker(
                                docker_image,
                                worktree,
                                test_file,
                                is_patch=True,
                                targets=targets,
                                timeout=effective_timeout,
                            )
                    else:
                        status, out, err = _run_python_in_docker(
                            docker_image,
                            worktree,
                            test_file,
                            is_patch=False,
                            targets=[],
                            timeout=effective_timeout,
                        )
                else:
                    effective_py = python_exe or resolve_repo_python(repo_slug, cache_dir=cache_dir)
                    status, out, err = _run_python_local(
                        effective_py,
                        worktree,
                        task,
                        test_file,
                        is_patch=is_patch,
                        timeout=effective_timeout,
                    )
            elif lang == "typescript":
                status, out, err = _run_typescript_local(
                    worktree,
                    test_file,
                    is_patch=is_patch,
                    timeout=effective_timeout,
                )
            else:
                status, out, err = "error", "", f"Unsupported language: {lang!r}"
    except Exception as exc:
        return {
            "status": "error",
            "stdout": "",
            "stderr": _truncate(str(exc)),
            "runtime_s": round(time.perf_counter() - t0, 4),
        }

    return {
        "status": status,
        "stdout": _truncate(out),
        "stderr": _truncate(err),
        "runtime_s": round(time.perf_counter() - t0, 4),
    }


def _exit_code_for_status(status: str) -> int:
    if status == "pass":
        return 0
    if status == "fail":
        return 1
    return 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a generated test or test_patch against a cached repo checkout."
    )
    parser.add_argument("--task", required=True, type=Path, help="Path to task JSON file.")
    parser.add_argument("--test", required=True, type=Path, help="Path to test file or unified test_patch.")
    parser.add_argument("--side", required=True, choices=("buggy", "fixed"), help="Checkout side to evaluate.")
    parser.add_argument("--lang", required=True, choices=("python", "typescript"), help="Task language.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory for bare git repo cache (default: bench/.repo_cache).",
    )
    parser.add_argument("--python-exe", default=None, help="Python executable for local pytest runs.")
    parser.add_argument("--timeout", type=float, default=None, help="Override execution timeout in seconds.")
    parser.add_argument("--no-docker", action="store_true", help="Force local subprocess even if Docker is present.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        task = json.loads(args.task.read_text(encoding="utf-8"))
    except Exception as exc:
        result = {
            "status": "error",
            "stdout": "",
            "stderr": f"Failed to read task JSON {args.task}: {exc}",
            "runtime_s": 0.0,
        }
        sys.stdout.write(json.dumps(result) + "\n")
        return 2

    result = run_task(
        task,
        args.test.resolve(),
        args.side,
        args.lang,
        cache_dir=args.cache_dir.resolve(),
        python_exe=args.python_exe,
        timeout=args.timeout,
        use_docker=not args.no_docker,
    )
    sys.stdout.write(json.dumps(result) + "\n")
    return _exit_code_for_status(str(result["status"]))


if __name__ == "__main__":
    raise SystemExit(main())
