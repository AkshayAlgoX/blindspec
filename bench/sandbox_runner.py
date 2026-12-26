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
    """Use an isolated per-repo venv or conda env under `cache_dir` if present."""
    safe_name = repo_slug.strip().replace("/", "__").replace("\\", "__")
    for base in (cache_dir / "envs" / safe_name, cache_dir / "conda_envs" / safe_name):
        candidates = (
            (base / "Scripts" / "python.exe", base / "python.exe")
            if os.name == "nt"
            else (base / "bin" / "python", base / "bin" / "python3")
        )
        for candidate in candidates:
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
            patch_file.write_bytes(patch.encode("utf-8"))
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


def swebench_image_candidates(instance_id: str) -> list[str]:
    """Return official SWE-bench Docker image tags (handles `_1776_` Hub naming and raw IDs)."""
    iid_lower = instance_id.strip().lower()
    if not iid_lower:
        return []
    iid_1776 = iid_lower.replace("__", "_1776_")
    candidates: list[str] = []
    if iid_1776 != iid_lower:
        candidates.extend(
            [
                f"swebench/sweb.eval.x86_64.{iid_1776}:latest",
                f"swebench/sweb.eval.x86_64.{iid_1776}:v1",
                f"swebench/sweb.eval.arm64.{iid_1776}:latest",
            ]
        )
    candidates.extend(
        [
            f"swebench/sweb.eval.x86_64.{iid_lower}:latest",
            f"sweb.eval.x86_64.{iid_lower}:latest",
            f"swebench/sweb.eval.arm64.{iid_lower}:latest",
        ]
    )
    return list(dict.fromkeys(candidates))


def fallback_python_image_for_task(
    task: dict[str, Any],
    override: str | None = None,
) -> str:
    """Choose a fallback Docker Python 3.8-3.11 image matching repo/version heuristics."""
    explicit = (override or os.environ.get("BLINDSPEC_FALLBACK_PYTHON_IMAGE") or "").strip()
    if explicit:
        return explicit

    repo = str(task.get("repo") or "").strip().lower()
    raw_ver = str(task.get("version") or "").strip()
    ver_match = re.match(r"^(\d+)(?:\.(\d+))?", raw_ver)
    major = int(ver_match.group(1)) if ver_match else 0
    minor = int(ver_match.group(2) or 0) if ver_match else 0
    ver_tuple = (major, minor)

    py_ver = "3.10"
    if repo == "django/django":
        if ver_tuple and ver_tuple < (3, 2):
            py_ver = "3.8"
        elif ver_tuple == (3, 2):
            py_ver = "3.9"
        elif ver_tuple >= (4, 2):
            py_ver = "3.11"
        else:
            py_ver = "3.10"
    elif repo == "scikit-learn/scikit-learn":
        py_ver = "3.8" if (not ver_tuple or ver_tuple <= (0, 22)) else "3.10"
    elif repo == "matplotlib/matplotlib":
        if ver_tuple and ver_tuple < (3, 3):
            py_ver = "3.8"
        elif ver_tuple < (3, 6):
            py_ver = "3.9"
        else:
            py_ver = "3.10"
    elif repo == "sphinx-doc/sphinx":
        if ver_tuple and ver_tuple < (4, 0):
            py_ver = "3.8"
        elif ver_tuple < (6, 0):
            py_ver = "3.9"
        else:
            py_ver = "3.11"
    elif repo == "sympy/sympy":
        py_ver = "3.8" if (ver_tuple and ver_tuple < (1, 8)) else "3.9"
    elif repo in {"pydata/xarray", "psf/requests", "pytest-dev/pytest"}:
        py_ver = "3.8"
    elif repo == "pylint-dev/pylint":
        py_ver = "3.9"
    elif repo in {"astropy/astropy", "mwaskom/seaborn"}:
        py_ver = "3.10"
    elif repo == "pallets/flask":
        py_ver = "3.11"

    return f"python:{py_ver}-slim"


def _docker_available(docker_bin: str | None) -> bool:
    if not docker_bin:
        return False
    try:
        info = _run_cmd([docker_bin, "info"], timeout=5.0)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return info.returncode == 0


def _prune_swebench_docker_images(docker_bin: str, keep_images: set[str]) -> None:
    """Remove stale pulled SWE-bench images not in `keep_images` to conserve runner disk."""
    try:
        listing = _run_cmd(
            [docker_bin, "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
            timeout=15.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    if listing.returncode != 0:
        return
    for line in listing.stdout.splitlines():
        tag = line.strip()
        if not tag or tag in keep_images:
            continue
        if tag.startswith(("swebench/sweb.eval.", "sweb.eval.")):
            try:
                _run_cmd([docker_bin, "image", "rm", "-f", tag], timeout=60.0)
            except (OSError, subprocess.TimeoutExpired):
                pass


def _find_swebench_docker_image(
    instance_id: str,
    *,
    pull: bool = False,
    prune_others: bool = False,
    pull_timeout: float = 300.0,
) -> str | None:
    docker_bin = shutil.which("docker")
    if not _docker_available(docker_bin):
        return None
    assert docker_bin is not None

    candidates = swebench_image_candidates(instance_id)
    for image in candidates:
        probe = _run_cmd([docker_bin, "image", "inspect", image], timeout=10.0)
        if probe.returncode == 0:
            return image

    if not pull:
        return None

    if prune_others:
        _prune_swebench_docker_images(docker_bin, set(candidates))

    pull_candidates = [img for img in candidates if ".x86_64." in img]
    for image in pull_candidates:
        try:
            pulled = _run_cmd([docker_bin, "pull", image], timeout=pull_timeout)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if pulled.returncode == 0:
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


_SWEBENCH_CONTAINER_SCRIPT = r"""set -u
if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then
  . /opt/miniconda3/etc/profile.d/conda.sh
  conda activate testbed >/dev/null 2>&1 || true
fi
if [ -d /opt/miniconda3/envs/testbed/bin ]; then
  export PATH="/opt/miniconda3/envs/testbed/bin:$PATH"
fi
PYBIN="$(command -v python || command -v python3 || true)"
if [ -z "$PYBIN" ]; then
  echo "No python executable found in SWE-bench container" >&2
  exit 2
fi
cd /testbed || exit 2
if [ -n "${BS_BASE_COMMIT:-}" ] && [ -d .git ]; then
  CUR="$(git rev-parse HEAD 2>/dev/null || true)"
  if [ "$CUR" != "$BS_BASE_COMMIT" ]; then
    git checkout -f "$BS_BASE_COMMIT" >/dev/null 2>&1 || true
  fi
  git checkout -- . >/dev/null 2>&1 || true
fi
if [ "${BS_SIDE:-buggy}" = "fixed" ] && [ -f /tmp/blindspec_gold.patch ]; then
  git apply --whitespace=nowarn /tmp/blindspec_gold.patch || exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONIOENCODING=utf-8
if [ -d /testbed/src ]; then
  export PYTHONPATH="/testbed:/testbed/src:${PYTHONPATH:-}"
else
  export PYTHONPATH="/testbed:${PYTHONPATH:-}"
fi
if [ -d /tmp/bs_pydeps ]; then
  export PYTHONPATH="/tmp/bs_pydeps:${PYTHONPATH:-}"
fi
if [ "${BS_IS_PATCH:-0}" = "1" ]; then
  git apply --whitespace=nowarn /tmp/blindspec_test.patch || exit 2
  if [ "${BS_REPO:-}" = "django/django" ] && [ -f tests/runtests.py ]; then
    exec "$PYBIN" tests/runtests.py --parallel 1 --verbosity 1 "$@"
  fi
  exec "$PYBIN" -m pytest -q --tb=short -o addopts= -p no:cacheprovider "$@"
fi
mkdir -p /tmp/bs_pytest
TEST_DEST="/tmp/bs_pytest/${BS_TEST_BASENAME:-blindspec_test.py}"
cp /tmp/blindspec_test.py "$TEST_DEST"
if [ -f /tmp/bs_conftest.py ]; then
  cp /tmp/bs_conftest.py /tmp/bs_pytest/conftest.py
fi
export HYPOTHESIS_DATABASE_DIRECTORY=/tmp/bs_pytest/.hypothesis
exec "$PYBIN" -m pytest -q --tb=short -o addopts= -p no:cacheprovider "$TEST_DEST"
"""

_DOCKER_PY_PROBE_SCRIPT = r"""set -u
if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then
  . /opt/miniconda3/etc/profile.d/conda.sh
  conda activate testbed >/dev/null 2>&1 || true
fi
if [ -d /opt/miniconda3/envs/testbed/bin ]; then
  export PATH="/opt/miniconda3/envs/testbed/bin:$PATH"
fi
PYBIN="$(command -v python || command -v python3 || true)"
if [ -z "$PYBIN" ]; then
  echo "No python executable found in Docker image" >&2
  exit 2
fi
"$PYBIN" -c 'import importlib.util, json, sys; print(json.dumps({"py_ver": f"{sys.version_info.major}.{sys.version_info.minor}", "has_pytest": importlib.util.find_spec("pytest") is not None, "has_hypothesis": importlib.util.find_spec("hypothesis") is not None}))'
"""

_DOCKER_PY_INSTALL_SCRIPT = r"""set -eu
if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then
  . /opt/miniconda3/etc/profile.d/conda.sh
  conda activate testbed >/dev/null 2>&1 || true
fi
if [ -d /opt/miniconda3/envs/testbed/bin ]; then
  export PATH="/opt/miniconda3/envs/testbed/bin:$PATH"
fi
PYBIN="$(command -v python || command -v python3 || true)"
if [ -z "$PYBIN" ]; then
  echo "No python executable found in Docker image" >&2
  exit 2
fi
if [ -d /tmp/bs_wheelhouse ]; then
  "$PYBIN" -m pip install -q --find-links=/tmp/bs_wheelhouse --target=/tmp/bs_pydeps "$@"
else
  "$PYBIN" -m pip install -q --target=/tmp/bs_pydeps "$@"
fi
chmod -R a+rX /tmp/bs_pydeps || true
"""

_FALLBACK_DOCKER_SCRIPT = r"""set -u
PYBIN="$(command -v python || command -v python3 || true)"
if [ -z "$PYBIN" ]; then
  echo "No python executable found in fallback Docker image" >&2
  exit 2
fi
cd /testbed || exit 2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONIOENCODING=utf-8
mkdir -p /tmp/bs_pytest
if [ -d /testbed/src ]; then
  export PYTHONPATH="/testbed:/testbed/src:${PYTHONPATH:-}"
else
  export PYTHONPATH="/testbed:${PYTHONPATH:-}"
fi
if [ -d /tmp/bs_pydeps ]; then
  export PYTHONPATH="/tmp/bs_pydeps:${PYTHONPATH:-}"
fi
if [ "${BS_IS_PATCH:-0}" = "1" ]; then
  if [ "${BS_REPO:-}" = "django/django" ] && [ -f tests/runtests.py ]; then
    exec "$PYBIN" tests/runtests.py --parallel 1 --verbosity 1 "$@"
  fi
  exec "$PYBIN" -m pytest -q --tb=short -o addopts= -p no:cacheprovider "$@"
fi
TEST_DEST="/tmp/bs_pytest/${BS_TEST_BASENAME:-blindspec_test.py}"
cp /tmp/blindspec_test.py "$TEST_DEST"
if [ -f /tmp/bs_conftest.py ]; then
  cp /tmp/bs_conftest.py /tmp/bs_pytest/conftest.py
fi
export HYPOTHESIS_DATABASE_DIRECTORY=/tmp/bs_pytest/.hypothesis
exec "$PYBIN" -m pytest -q --tb=short -o addopts= -p no:cacheprovider "$TEST_DEST"
"""


def _default_docker_pydeps_root() -> Path:
    raw = (os.environ.get("BLINDSPEC_PYDEPS_DIR") or "").strip()
    if raw:
        return Path(raw)
    return Path("/tmp/blindspec_pydeps") if os.name != "nt" else Path(tempfile.gettempdir()) / "blindspec_pydeps"


def _default_docker_pip_cache_dir() -> Path:
    raw = (os.environ.get("BLINDSPEC_PIP_CACHE_DIR") or "").strip()
    if raw:
        return Path(raw)
    return Path("/tmp/blindspec_pip_cache") if os.name != "nt" else Path(tempfile.gettempdir()) / "blindspec_pip_cache"


def _probe_docker_python_env(
    docker_bin: str,
    image: str,
    *,
    timeout: float = 30.0,
) -> tuple[str, list[str]]:
    """Detect the image Python major.minor version and which of pytest/hypothesis are missing."""
    cmd = [
        docker_bin,
        "run",
        "--rm",
        "--network=none",
        image,
        "bash",
        "-lc",
        _DOCKER_PY_PROBE_SCRIPT,
    ]
    proc = _run_cmd(cmd, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to probe Python environment in Docker image {image}: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    raw_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not raw_lines:
        raise RuntimeError(f"Empty Python probe output from Docker image {image}.")
    try:
        info = json.loads(raw_lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON from Python probe in Docker image {image}: {raw_lines[-1]!r}"
        ) from exc
    py_ver = str(info.get("py_ver") or "").strip()
    if not re.match(r"^\d+\.\d+$", py_ver):
        raise RuntimeError(f"Invalid Python version from probe in {image}: {py_ver!r}")
    missing: list[str] = []
    if not info.get("has_pytest"):
        missing.append("pytest")
    if not info.get("has_hypothesis"):
        missing.append("hypothesis")
    return py_ver, missing


def _ensure_docker_pydeps(
    docker_bin: str,
    image: str,
    *,
    pydeps_root: Path | None = None,
    pip_cache_dir: Path | None = None,
    wheelhouse_dir: Path | None = None,
    timeout: float = 180.0,
) -> Path | None:
    """Populate a per-Python-version host cache dir when an image lacks pytest or hypothesis."""
    py_ver, missing = _probe_docker_python_env(docker_bin, image)
    if not missing:
        return None

    root = pydeps_root if pydeps_root is not None else _default_docker_pydeps_root()
    pip_cache = pip_cache_dir if pip_cache_dir is not None else _default_docker_pip_cache_dir()
    ver_tag = "py" + py_ver.replace(".", "")
    deps_dir = root / ver_tag
    deps_dir.mkdir(parents=True, exist_ok=True)
    pip_cache.mkdir(parents=True, exist_ok=True)

    sentinel = deps_dir / ".blindspec_pkgs.json"
    installed: set[str] = set()
    if sentinel.is_file():
        try:
            loaded = json.loads(sentinel.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                installed = {str(p) for p in loaded}
        except (OSError, json.JSONDecodeError):
            installed = set()

    to_install = [pkg for pkg in missing if pkg not in installed]
    if to_install:
        mounts = [
            "-v", f"{deps_dir}:/tmp/bs_pydeps",
            "-v", f"{pip_cache}:/root/.cache/pip",
        ]
        if wheelhouse_dir is not None and wheelhouse_dir.is_dir():
            mounts.extend(["-v", f"{wheelhouse_dir}:/tmp/bs_wheelhouse:ro"])
        cmd = [
            docker_bin,
            "run",
            "--rm",
            *mounts,
            image,
            "bash",
            "-lc",
            _DOCKER_PY_INSTALL_SCRIPT,
            "--",
            *to_install,
        ]
        proc = _run_cmd(cmd, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to install {to_install} into {deps_dir} using {image}: "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        installed.update(to_install)
        sentinel.write_text(json.dumps(sorted(installed)), encoding="utf-8")

    return deps_dir


def _build_swebench_docker_cmd(
    docker_bin: str,
    image: str,
    test_file: Path,
    task: dict[str, Any],
    *,
    side: str,
    is_patch: bool,
    targets: list[str],
    gold_patch_file: Path | None = None,
    conftest_file: Path | None = None,
    pydeps_dir: Path | None = None,
    wheelhouse_dir: Path | None = None,
) -> list[str]:
    """Build `docker run` command for an official SWE-bench image without clobbering /testbed."""
    mount_path = "/tmp/blindspec_test.patch" if is_patch else "/tmp/blindspec_test.py"
    mounts = ["-v", f"{test_file}:{mount_path}:ro"]
    if side == "fixed" and gold_patch_file is not None and gold_patch_file.is_file():
        mounts.extend(["-v", f"{gold_patch_file}:/tmp/blindspec_gold.patch:ro"])
    if conftest_file is not None and conftest_file.is_file():
        mounts.extend(["-v", f"{conftest_file}:/tmp/bs_conftest.py:ro"])
    if pydeps_dir is not None and pydeps_dir.is_dir():
        mounts.extend(["-v", f"{pydeps_dir}:/tmp/bs_pydeps:ro"])
    if wheelhouse_dir is not None and wheelhouse_dir.is_dir():
        mounts.extend(["-v", f"{wheelhouse_dir}:/tmp/bs_wheelhouse:ro"])

    env_args = [
        "-e", f"BS_BASE_COMMIT={task.get('base_commit') or ''}",
        "-e", f"BS_SIDE={side}",
        "-e", f"BS_REPO={task.get('repo') or ''}",
        "-e", f"BS_IS_PATCH={'1' if is_patch else '0'}",
        "-e", f"BS_TEST_BASENAME={test_file.name}",
    ]
    return [
        docker_bin,
        "run",
        "--rm",
        "--network=none",
        *env_args,
        *mounts,
        image,
        "bash",
        "-lc",
        _SWEBENCH_CONTAINER_SCRIPT,
        "--",
        *targets,
    ]


def _run_python_in_docker(
    image: str,
    worktree: Path,
    test_file: Path,
    *,
    task: dict[str, Any] | None = None,
    side: str = "buggy",
    is_patch: bool,
    targets: list[str],
    timeout: float,
) -> tuple[str, str, str]:
    docker_bin = shutil.which("docker")
    assert docker_bin is not None
    task_data = task or {}
    repo_slug = str(task_data.get("repo") or "")
    instance_id = str(task_data.get("instance_id") or "")
    patch_text = str(task_data.get("patch") or "")
    raw_wheelhouse = (os.environ.get("BLINDSPEC_HYPOTHESIS_WHEEL_DIR") or "").strip()
    wheelhouse_dir = Path(raw_wheelhouse) if raw_wheelhouse else None

    try:
        pydeps_dir = _ensure_docker_pydeps(
            docker_bin,
            image,
            wheelhouse_dir=wheelhouse_dir,
        )
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return "error", "", str(exc)

    with tempfile.TemporaryDirectory(prefix="blindspec_dkr_") as tmpdir:
        tmp_path = Path(tmpdir)
        gold_patch_file: Path | None = None
        if side == "fixed" and patch_text.strip():
            gold_patch_file = tmp_path / "gold.patch"
            gold_patch_file.write_text(patch_text, encoding="utf-8")
        conftest_file: Path | None = None
        if not is_patch and (repo_slug == "django/django" or instance_id.startswith("django__")):
            conftest_file = tmp_path / "conftest.py"
            conftest_file.write_text(_DJANGO_BOOTSTRAP_CONFTEST, encoding="utf-8")

        cmd = _build_swebench_docker_cmd(
            docker_bin,
            image,
            test_file,
            task_data,
            side=side,
            is_patch=is_patch,
            targets=targets,
            gold_patch_file=gold_patch_file,
            conftest_file=conftest_file,
            pydeps_dir=pydeps_dir,
            wheelhouse_dir=wheelhouse_dir,
        )
        try:
            proc = _run_cmd(cmd, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            return "error", str(exc.stdout or ""), f"Docker pytest timed out after {timeout:.1f}s"
    return _classify_pytest_exit(proc.returncode, proc.stdout, proc.stderr), proc.stdout, proc.stderr


def _run_python_in_fallback_docker(
    image: str,
    worktree: Path,
    task: dict[str, Any],
    test_file: Path,
    *,
    cache_dir: Path,
    is_patch: bool,
    timeout: float,
) -> tuple[str, str, str]:
    docker_bin = shutil.which("docker")
    if not _docker_available(docker_bin):
        return "error", "", "Docker is not available for fallback Python container execution."
    assert docker_bin is not None

    repo_slug = str(task.get("repo") or "").strip()
    raw_wheelhouse = (os.environ.get("BLINDSPEC_HYPOTHESIS_WHEEL_DIR") or "").strip()
    wheelhouse_dir = Path(raw_wheelhouse) if raw_wheelhouse else None

    try:
        pydeps_dir = _ensure_docker_pydeps(
            docker_bin,
            image,
            wheelhouse_dir=wheelhouse_dir,
        )
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return "error", "", str(exc)

    with tempfile.TemporaryDirectory(prefix="blindspec_fb_") as tmpdir:
        tmp_path = Path(tmpdir)
        targets: list[str] = []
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
            if repo_slug == "django/django" and (worktree / "tests" / "runtests.py").is_file():
                targets = _resolve_django_labels(task, patch_files)
            else:
                targets = _resolve_pytest_targets(task, patch_files, worktree)

        mounts = [
            "-v", f"{worktree}:/testbed",
            "-v", f"{test_file}:{'/tmp/blindspec_test.patch' if is_patch else '/tmp/blindspec_test.py'}:ro",
        ]
        if pydeps_dir is not None and pydeps_dir.is_dir():
            mounts.extend(["-v", f"{pydeps_dir}:/tmp/bs_pydeps:ro"])
        if not is_patch and (repo_slug == "django/django" or (worktree / "django" / "conf").is_dir()):
            conftest_file = tmp_path / "conftest.py"
            conftest_file.write_text(_DJANGO_BOOTSTRAP_CONFTEST, encoding="utf-8")
            mounts.extend(["-v", f"{conftest_file}:/tmp/bs_conftest.py:ro"])
        if wheelhouse_dir is not None and wheelhouse_dir.is_dir():
            mounts.extend(["-v", f"{wheelhouse_dir}:/tmp/bs_wheelhouse:ro"])

        cmd = [
            docker_bin,
            "run",
            "--rm",
            "--network=none",
            "-e", f"BS_REPO={repo_slug}",
            "-e", f"BS_IS_PATCH={'1' if is_patch else '0'}",
            "-e", f"BS_TEST_BASENAME={test_file.name}",
            *mounts,
            image,
            "sh",
            "-c",
            _FALLBACK_DOCKER_SCRIPT,
            "--",
            *targets,
        ]
        try:
            proc = _run_cmd(cmd, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            return "error", str(exc.stdout or ""), f"Fallback Docker pytest timed out after {timeout:.1f}s"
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


_REACT_IMPORT_RE = re.compile(
    r"""(?:from\s+['"](?:react|react-dom|@testing-library/|@mui/|@material-ui/)[^'"]*['"]|"""
    r"""require\(\s*['"](?:react|react-dom)['"]\s*\)|"""
    r"""\bimport\s+(?:\*\s+as\s+)?React\b)""",
)
_CLASSIC_JSX_PRAGMA_RE = re.compile(r"/\*\s*@jsx\s+React\.createElement\s*\*/")
_JSX_TAG_RE = re.compile(
    r"(?:<>|</>|"
    r"</[A-Za-z][A-Za-z0-9_.]*\s*>|"
    r"<[A-Z][A-Za-z0-9_.]*(?:\s+[A-Za-z_:][\w.:-]*(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|\{[^}]*\}))?)*\s*/>|"
    r"<[a-z][a-z0-9-]*(?:\s+[A-Za-z_:][\w.:-]*\s*=\s*(?:\"[^\"]*\"|'[^']*'|\{[^}]*\}))+\s*/?>)",
)
_DOM_GLOBAL_RE = re.compile(
    r"\b(?:document|window|HTMLElement|Element|navigator|localStorage|sessionStorage)\b"
)
_SHARED_TS_TOOL_PACKAGES = (
    "vitest", "vite", "fast-check", "jsdom", "chai", "chai-dom",
    "react", "react-dom", "@testing-library/react", "@testing-library/dom",
    "prop-types", "clsx", "@babel/runtime", "react-is", "hoist-non-react-statics",
    "react-transition-group", "@emotion/react", "@emotion/styled", "@emotion/cache",
    "@emotion/hash", "@emotion/is-prop-valid", "stylis", "@popperjs/core",
    "@floating-ui/react-dom", "rifm", "prismjs", "clipboard-copy", "next",
    "jss", "jss-plugin-rule-value-function", "jss-plugin-global", "jss-plugin-nested",
    "jss-plugin-camel-case", "jss-plugin-default-unit", "jss-plugin-vendor-prefixer",
    "jss-plugin-props-sort", "csstype",
    "estree-walker", "@babel/parser", "@babel/types", "@vue/consolidate", "magic-string", "entities",
    "source-map-js", "postcss", "postcss-selector-parser", "postcss-modules",
    "minimatch", "typescript", "hash-sum", "merge-source-map", "lru-cache",
)
_VUE_CORE_DEFINES: dict[str, Any] = {
    "__DEV__": True,
    "__TEST__": True,
    "__BROWSER__": False,
    "__GLOBAL__": False,
    "__ESM_BUNDLER__": True,
    "__ESM_BROWSER__": False,
    "__NODE_JS__": True,
    "__SSR__": True,
    "__COMPAT__": False,
    "__FEATURE_OPTIONS_API__": True,
    "__FEATURE_SUSPENSE__": True,
    "__COMMIT__": '"test"',
    "__FEATURE_PROD_DEVTOOLS__": False,
    "__FEATURE_PROD_HYDRATION_MISMATCH_DETAILS__": False,
    "__VERSION__": '"3.0.0"',
}


def _escape_js_regex(text: str) -> str:
    return re.sub(r"([.*+?^${}()|[\]\\])", r"\\\1", text)


def _discover_monorepo_aliases(worktree: Path) -> list[tuple[str, str]]:
    """Scan packages/*/package.json and packages/*/*/package.json for Vite resolve.alias entries."""
    pkg_files = sorted(
        {
            *worktree.glob("packages/*/package.json"),
            *worktree.glob("packages/*/*/package.json"),
        }
    )
    entries: list[tuple[str, str, str]] = []
    seen_names: set[str] = set()
    index_candidates = ("index.ts", "index.tsx", "index.mts", "index.js", "index.jsx", "index.mjs")
    for pkg_json in pkg_files:
        if not pkg_json.is_file():
            continue
        try:
            data = json.loads(pkg_json.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        name = str(data.get("name") or "").strip()
        if not name or name in seen_names:
            continue
        src_dir = pkg_json.parent / "src"
        # Some MUI revisions check in generated icons only in lib/esm.
        if name == "@mui/icons-material" and (pkg_json.parent / "lib/esm").is_dir():
            src_dir = pkg_json.parent / "lib/esm"
        if not src_dir.is_dir():
            continue
        seen_names.add(name)
        src_posix = src_dir.resolve().as_posix()
        root_target = (
            f"{src_posix}/index"
            if any((src_dir / idx).is_file() for idx in index_candidates)
            else src_posix
        )
        entries.append((name, src_posix, root_target))

    entries.sort(key=lambda item: (-len(item[0]), item[0]))
    aliases: list[tuple[str, str]] = []
    for name, src_posix, _root_target in entries:
        aliases.append((f"^{_escape_js_regex(name)}/(.+)$", f"{src_posix}/$1"))
    for name, _src_posix, root_target in entries:
        aliases.append((f"^{_escape_js_regex(name)}$", root_target))
    for prefix in ("docs", "packages"):
        if (worktree / prefix).is_dir():
            aliases.append((f"^{prefix}/(.+)$", f"{worktree.resolve().as_posix()}/{prefix}/$1"))
    # The MUI docs import this CommonJS entry directly from the package root.
    prism = worktree / "packages/markdown/prism.js"
    if prism.is_file():
        aliases.insert(0, ("^@mui/markdown/prism$", prism.resolve().as_posix()))
    return aliases


def _discover_shared_ts_tool_aliases(
    worktree: Path,
    ts_tools_dir: Path | None,
) -> list[tuple[str, str]]:
    """Alias package roots only. Resolve exported subpaths via Node in the plugin."""
    if ts_tools_dir is None:
        return []
    tools_nm = ts_tools_dir / "node_modules"
    if not tools_nm.is_dir():
        return []
    aliases: list[tuple[str, str]] = []
    for pkg in _SHARED_TS_TOOL_PACKAGES:
        if (worktree / "node_modules" / pkg).exists():
            continue
        candidate = tools_nm / pkg
        if pkg == "lru-cache":
            # Earlier Vue compiler-sfc revisions use the v5 numeric constructor.
            cache = worktree / "packages/compiler-sfc/src/cache.ts"
            if cache.is_file() and "import LRU from" in cache.read_text(encoding="utf-8"):
                candidate = tools_nm / "lru-cache-legacy"
        if candidate.is_dir():
            aliases.append((f"^{_escape_js_regex(pkg)}$", candidate.resolve().as_posix()))
    return aliases


def _primary_target_dir(worktree: Path, task: dict[str, Any] | None) -> Path | None:
    if not task:
        return None
    for key in ("source_files", "changed_files"):
        for item in task.get(key) or ():
            rel = str(item).strip().replace("\\", "/").lstrip("/")
            if rel:
                return (worktree / rel).resolve().parent
    return None


def _ts_needs_jsx_and_dom(
    test_file: Path,
    test_code: str,
    *,
    task: dict[str, Any] | None = None,
    repo_slug: str = "",
) -> tuple[bool, bool, str]:
    """Return (needs_jsx, needs_dom, jsx_runtime) for TypeScript/TSX Vitest execution."""
    task_data = task or {}
    repo_lower = (repo_slug or str(task_data.get("repo") or "")).strip().lower()
    target_files = [
        str(p)
        for p in (
            *(task_data.get("source_files") or ()),
            *(task_data.get("changed_files") or ()),
        )
    ]
    is_tsx_target = any(p.lower().endswith((".tsx", ".jsx")) for p in target_files)
    is_react_repo = repo_lower == "mui/material-ui"
    imports_react = bool(_REACT_IMPORT_RE.search(test_code))
    has_jsx_tag = bool(_JSX_TAG_RE.search(test_code))
    needs_jsx = (
        test_file.name.lower().endswith((".tsx", ".jsx"))
        or is_tsx_target
        or is_react_repo
        or imports_react
        or has_jsx_tag
    )
    uses_dom = bool(_DOM_GLOBAL_RE.search(test_code))
    needs_dom = needs_jsx or uses_dom
    jsx_runtime = "classic" if _CLASSIC_JSX_PRAGMA_RE.search(test_code) else "automatic"
    return needs_jsx, needs_dom, jsx_runtime


# Vite does not run MUI's Babel macros or its original test harness.
_MUI_ERROR_MODULE = """
export default function MuiError(message, ...args) {
  let index = 0;
  return new Error(String(message).replace(/%s/g, () =>
    index < args.length ? String(args[index++]) : "%s"));
}
export { MuiError };
"""

_MUI_TEST_UTILS_MODULE = """
import * as rtl from "@testing-library/react";
import * as chai from "chai";
import chaiDom from "chai-dom";
chai.use(chaiDom);
export { render, screen, fireEvent, act, cleanup, within, waitFor } from "@testing-library/react";
export function createRenderer(defaults = {}) {
  const render = (ui, options) => rtl.render(ui, { ...defaults, ...options });
  return { ...rtl, render };
}
// Older tests call the client renderer directly, others destructure render.
export function createClientRender(defaults) {
  const api = createRenderer(defaults);
  return Object.assign(api.render, api);
}
export const createMount = createClientRender;
"""


def _write_vitest_config(
    worktree: Path,
    *,
    needs_jsx: bool,
    needs_dom: bool,
    jsx_mode: str = "automatic",
    task: dict[str, Any] | None = None,
    repo_slug: str = "",
    ts_tools_dir: Path | None = None,
) -> Path:
    """Write a temporary Vite 8 / Vitest 4 config using Oxc JSX, monorepo aliases, Vue defines, and fallback resolution."""
    jsx_runtime = "classic" if jsx_mode in {"classic", "transform"} else "automatic"
    repo_lower = (repo_slug or str((task or {}).get("repo") or "")).strip().lower()
    repo_root_posix = worktree.resolve().as_posix()
    primary_dir = _primary_target_dir(worktree, task)
    primary_dir_posix = primary_dir.as_posix() if primary_dir is not None else ""
    tools_nm_dir = (
        (ts_tools_dir / "node_modules").resolve()
        if ts_tools_dir is not None and (ts_tools_dir / "node_modules").is_dir()
        else None
    )
    tools_nm_posix = tools_nm_dir.as_posix() if tools_nm_dir is not None else ""
    vite_entry = (
        (tools_nm_dir / "vite" / "dist" / "node" / "index.js").resolve().as_uri()
        if tools_nm_dir is not None
        and (tools_nm_dir / "vite" / "dist" / "node" / "index.js").is_file()
        else "vite"
    )

    aliases = [
        *_discover_monorepo_aliases(worktree),
        *_discover_shared_ts_tool_aliases(worktree, ts_tools_dir),
    ]
    alias_lines = [
        f"      {{ find: new RegExp({json.dumps(pattern)}), replacement: {json.dumps(replacement)} }},"
        for pattern, replacement in aliases
    ]
    alias_block = "[\n" + "\n".join(alias_lines) + "\n    ]" if alias_lines else "[]"

    define_block = ""
    if repo_lower == "vuejs/core":
        define_lines = [
            f"    {key}: {json.dumps(val)},"
            for key, val in _VUE_CORE_DEFINES.items()
        ]
        define_block = "  define: {\n" + "\n".join(define_lines) + "\n  },\n"

    test_block = '  test: { globals: true, environment: "jsdom" },\n' if needs_dom else ""
    plugins_expr = (
        "[blindspecJsxInJsPlugin, blindspecRelativeFallbackPlugin]"
        if needs_jsx
        else "[blindspecRelativeFallbackPlugin]"
    )

    config_text = f"""import fs from "node:fs";
import path from "node:path";
import {{ createRequire }} from "node:module";

const REPO_ROOT = {json.dumps(repo_root_posix)};
const PRIMARY_TARGET_DIR = {json.dumps(primary_dir_posix)};
const TS_TOOLS_NM = {json.dumps(tools_nm_posix)};
const VITE_ENTRY = {json.dumps(vite_entry)};
const JSX_RUNTIME = {json.dumps(jsx_runtime)};
const EXTS = [".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"];
const INDEX_FILES = ["index.ts", "index.tsx", "index.mts", "index.js", "index.jsx", "index.mjs"];
const JSX_TAG_HINT = /<[A-Za-z][A-Za-z0-9_.]*[\\s/>]|<>|<\\//;

const toolsRequire = TS_TOOLS_NM
  ? createRequire(path.join(TS_TOOLS_NM, "..", "package.json"))
  : null;

function isFile(p) {{
  try {{
    return fs.existsSync(p) && fs.statSync(p).isFile();
  }} catch {{
    return false;
  }}
}}

function isDir(p) {{
  try {{
    return fs.existsSync(p) && fs.statSync(p).isDirectory();
  }} catch {{
    return false;
  }}
}}

function probeFile(base) {{
  if (isFile(base)) return base;
  for (const ext of EXTS) {{
    const candidate = base + ext;
    if (isFile(candidate)) return candidate;
  }}
  if (base.endsWith(".js")) {{
    const stem = base.slice(0, -3);
    for (const ext of [".ts", ".tsx", ".jsx", ".mjs"]) {{
      const candidate = stem + ext;
      if (isFile(candidate)) return candidate;
    }}
  }}
  if (isDir(base)) {{
    for (const idx of INDEX_FILES) {{
      const candidate = path.join(base, idx);
      if (isFile(candidate)) return candidate;
    }}
  }}
  return null;
}}

let cachedTransformWithOxcPromise = null;
async function getTransformWithOxc() {{
  if (!cachedTransformWithOxcPromise) {{
    cachedTransformWithOxcPromise = import(VITE_ENTRY)
      .then((mod) => (typeof mod.transformWithOxc === "function" ? mod.transformWithOxc : null))
      .catch(() => null);
  }}
  return cachedTransformWithOxcPromise;
}}

const blindspecJsxInJsPlugin = {{
  name: "blindspec-jsx-in-js",
  enforce: "pre",
  async transform(code, id) {{
    const cleanId = id.split("?")[0];
    if (!cleanId.endsWith(".js")) return null;
    if (cleanId.includes("/node_modules/") || cleanId.includes("\\\\node_modules\\\\")) return null;
    if (!JSX_TAG_HINT.test(code)) return null;
    const transformWithOxc = await getTransformWithOxc();
    if (!transformWithOxc) return null;
    const result = await transformWithOxc(code, cleanId, {{
      lang: "jsx",
      jsx: {{ runtime: JSX_RUNTIME }},
    }});
    return result ? {{ code: result.code, map: result.map }} : null;
  }},
}};

const blindspecRelativeFallbackPlugin = {{
  name: "blindspec-relative-fallback",
  enforce: "pre",
  load(id) {{
    if (id === "\\0blindspec:mui-error") return {json.dumps(_MUI_ERROR_MODULE)};
    if (id === "\\0blindspec:test-utils") return {json.dumps(_MUI_TEST_UTILS_MODULE)};
    return null;
  }},
  async resolveId(source, importer, options) {{
    if (!source || source.startsWith("\\0") || source.startsWith("node:")) return null;
    if (/(?:^|\\/)MuiError\\.macro(?:\\.js)?$/.test(source)) return "\\0blindspec:mui-error";
    if (source === "test/utils" || source === "@material-ui/monorepo/test/utils") {{
      return "\\0blindspec:test-utils";
    }}
    const resolved = await this.resolve(source, importer, {{ ...options, skipSelf: true }});
    if (resolved) return resolved;

    const cleanImporter = importer ? importer.split("?")[0] : "";
    const isTestImporter = path.basename(cleanImporter).startsWith("__blindspec_test__.test.");

    if (isTestImporter && (source.startsWith("./") || source.startsWith("../"))) {{
      if (PRIMARY_TARGET_DIR) {{
        const fromTarget = probeFile(path.resolve(PRIMARY_TARGET_DIR, source));
        if (fromTarget) return fromTarget;
      }}
      const stripped = source.replace(/^(?:\\.\\.\\/)+/, "");
      const fromRoot = probeFile(path.resolve(REPO_ROOT, stripped));
      if (fromRoot) return fromRoot;
    }}

    if (toolsRequire && !source.startsWith(".") && !path.isAbsolute(source)) {{
      // Vue 3.4 used entities v5's dist path between two v4 (lib) revisions.
      const specifier = source === "entities/dist/decode.js" ? "entities-v5/dist/decode.js" : source;
      try {{
        return toolsRequire.resolve(specifier).replaceAll("\\\\", "/");
      }} catch {{
        const fromTools = probeFile(path.join(TS_TOOLS_NM, source));
        if (fromTools) return fromTools;
      }}
    }}

    return null;
  }},
}};

export default {{
  oxc: {{
    jsx: {{
      runtime: JSX_RUNTIME,
    }},
  }},
{define_block}  resolve: {{
    alias: {alias_block},
  }},
  plugins: {plugins_expr},
{test_block}}};
"""
    config_path = worktree / "__blindspec_vitest.config.mjs"
    config_path.write_text(config_text, encoding="utf-8")
    return config_path


def _run_typescript_local(
    worktree: Path,
    test_file: Path,
    *,
    task: dict[str, Any] | None = None,
    repo_slug: str = "",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    ts_tools_dir: Path | None = None,
    is_patch: bool,
    timeout: float,
) -> tuple[str, str, str]:
    npx_bin = shutil.which("npx")
    npm_bin = shutil.which("npm")
    bin_name = "vitest.cmd" if os.name == "nt" else "vitest"
    local_vitest = worktree / "node_modules" / ".bin" / bin_name

    resolved_tools = ts_tools_dir
    if resolved_tools is None:
        env_tools = (os.environ.get("BLINDSPEC_TS_TOOLS_DIR") or "").strip()
        if env_tools:
            resolved_tools = Path(env_tools)
        elif (cache_dir / "ts_tools").is_dir():
            resolved_tools = cache_dir / "ts_tools"

    tools_vitest = (
        resolved_tools / "node_modules" / ".bin" / bin_name
        if resolved_tools is not None
        else None
    )

    env = os.environ.copy()
    if resolved_tools is not None and (resolved_tools / "node_modules").is_dir():
        tools_nm = str((resolved_tools / "node_modules").resolve())
        existing_np = env.get("NODE_PATH", "")
        env["NODE_PATH"] = f"{tools_nm}{os.pathsep}{existing_np}" if existing_np else tools_nm
        tools_bin = str((resolved_tools / "node_modules" / ".bin").resolve())
        env["PATH"] = f"{tools_bin}{os.pathsep}{env.get('PATH', '')}"

    safe_name = repo_slug.strip().replace("/", "__").replace("\\", "__")
    cached_nm = (
        cache_dir / "ts_node_modules" / safe_name / "node_modules" if safe_name else None
    )
    linked_nm: Path | None = None
    copied_test: Path | None = None
    temp_config: Path | None = None
    try:
        wt_nm = worktree / "node_modules"
        if cached_nm is not None and cached_nm.is_dir() and not wt_nm.exists():
            try:
                wt_nm.symlink_to(cached_nm, target_is_directory=True)
                linked_nm = wt_nm
            except OSError:
                linked_nm = None

        extra_vitest_args: list[str] = []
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
            test_code = test_file.read_text(encoding="utf-8", errors="replace")
            needs_jsx, needs_dom, jsx_mode = _ts_needs_jsx_and_dom(
                test_file, test_code, task=task, repo_slug=repo_slug
            )
            ext = ".test.tsx" if needs_jsx else ".test.ts"
            copied_test = worktree / f"__blindspec_test__{ext}"
            shutil.copyfile(test_file, copied_test)
            target_arg = str(copied_test)
            temp_config = _write_vitest_config(
                worktree,
                needs_jsx=needs_jsx,
                needs_dom=needs_dom,
                jsx_mode=jsx_mode,
                task=task,
                repo_slug=repo_slug,
                ts_tools_dir=resolved_tools,
            )
            extra_vitest_args = ["--config", str(temp_config)]

        if local_vitest.is_file():
            cmd = [str(local_vitest), "run", *extra_vitest_args] + ([target_arg] if target_arg else [])
        elif tools_vitest is not None and tools_vitest.is_file():
            cmd = [str(tools_vitest), "run", *extra_vitest_args] + ([target_arg] if target_arg else [])
        elif npx_bin:
            cmd = [npx_bin, "--no-install", "vitest", "run", *extra_vitest_args] + ([target_arg] if target_arg else [])
        elif npm_bin:
            cmd = [npm_bin, "test"] + (["--", target_arg] if target_arg else [])
        else:
            return "error", "", "Neither vitest, npx, nor npm is available on PATH."

        try:
            proc = _run_cmd(cmd, cwd=worktree, env=env, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            return "error", str(exc.stdout or ""), f"TypeScript test run timed out after {timeout:.1f}s"

        if proc.returncode == 0:
            return "pass", proc.stdout, proc.stderr

        # Collection/transform failures must not become false positives on the fixed side.
        combined = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout + "\n" + proc.stderr).lower()
        if "failed tests" in combined and "failed suites" not in combined:
            return "fail", proc.stdout, proc.stderr
        infra_markers = (
            "failed to resolve import",
            "cannot find module",
            "cannot find package",
            "could not resolve ",
            "failed to parse source for import analysis",
            "plugin: vite:oxc",
            "failed to load config",
            "no test files found",
            "failed suites",
            "no tests found",
            "could not determine executable",
            "command not found",
            "not found in path",
            "canceled: `vitest`",
            "enoent",
        )
        if any(marker in combined for marker in infra_markers):
            return "error", proc.stdout, proc.stderr
        return "fail", proc.stdout, proc.stderr
    finally:
        if temp_config is not None and temp_config.exists():
            temp_config.unlink()
        if copied_test is not None and copied_test.exists():
            copied_test.unlink()
        if linked_nm is not None and linked_nm.is_symlink():
            linked_nm.unlink()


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
    pull_docker: bool = False,
    prune_docker: bool = False,
    fallback_docker: bool = False,
    docker_python_image: str | None = None,
    ts_tools_dir: Path | None = None,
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
        docker_image: str | None = None
        if lang == "python" and use_docker and instance_id:
            docker_image = _find_swebench_docker_image(
                instance_id,
                pull=pull_docker,
                prune_others=prune_docker,
            )

        if lang == "python" and docker_image is not None:
            # Official SWE-bench image already carries /testbed + compiled C extensions.
            if is_patch:
                bare_repo = ensure_cached_repo(repo_slug, base_commit, cache_dir=cache_dir)
                with checkout_task_worktree(bare_repo, base_commit, patch=patch, side=side) as worktree:
                    patch_files = _extract_patch_files(test_file.read_text(encoding="utf-8"))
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
                        targets = (
                            _resolve_django_labels(task, patch_files)
                            if repo_slug == "django/django"
                            else _resolve_pytest_targets(task, patch_files, worktree)
                        )
                        status, out, err = _run_python_in_docker(
                            docker_image,
                            worktree,
                            test_file,
                            task=task,
                            side=side,
                            is_patch=True,
                            targets=targets,
                            timeout=effective_timeout,
                        )
            else:
                status, out, err = _run_python_in_docker(
                    docker_image,
                    Path("."),
                    test_file,
                    task=task,
                    side=side,
                    is_patch=False,
                    targets=[],
                    timeout=effective_timeout,
                )
        else:
            bare_repo = ensure_cached_repo(repo_slug, base_commit, cache_dir=cache_dir)
            with checkout_task_worktree(bare_repo, base_commit, patch=patch, side=side) as worktree:
                if lang == "python":
                    if use_docker and (fallback_docker or docker_python_image):
                        fb_image = fallback_python_image_for_task(task, override=docker_python_image)
                        status, out, err = _run_python_in_fallback_docker(
                            fb_image,
                            worktree,
                            task,
                            test_file,
                            cache_dir=cache_dir,
                            is_patch=is_patch,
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
                        task=task,
                        repo_slug=repo_slug,
                        cache_dir=cache_dir,
                        ts_tools_dir=ts_tools_dir,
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
    parser.add_argument(
        "--pull-docker",
        action="store_true",
        help="Pull official SWE-bench Docker images if missing locally (or BLINDSPEC_PULL_DOCKER=1).",
    )
    parser.add_argument(
        "--prune-docker",
        action="store_true",
        help="Prune stale SWE-bench Docker images before pulling (or BLINDSPEC_PRUNE_DOCKER=1).",
    )
    parser.add_argument(
        "--fallback-docker",
        action="store_true",
        help="Use python:3.8-3.11-slim Docker fallback if no SWE-bench image is found (or BLINDSPEC_FALLBACK_DOCKER=1).",
    )
    parser.add_argument(
        "--docker-python-image",
        default=None,
        help="Override fallback Docker Python image (or BLINDSPEC_FALLBACK_PYTHON_IMAGE).",
    )
    parser.add_argument(
        "--ts-tools-dir",
        type=Path,
        default=None,
        help="Directory containing shared node_modules (vitest, fast-check) (or BLINDSPEC_TS_TOOLS_DIR).",
    )
    return parser.parse_args(argv)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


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
        pull_docker=args.pull_docker or _env_truthy("BLINDSPEC_PULL_DOCKER"),
        prune_docker=args.prune_docker or _env_truthy("BLINDSPEC_PRUNE_DOCKER"),
        fallback_docker=args.fallback_docker or _env_truthy("BLINDSPEC_FALLBACK_DOCKER"),
        docker_python_image=args.docker_python_image,
        ts_tools_dir=args.ts_tools_dir.resolve() if args.ts_tools_dir is not None else None,
    )
    sys.stdout.write(json.dumps(result) + "\n")
    return _exit_code_for_status(str(result["status"]))


if __name__ == "__main__":
    raise SystemExit(main())
