#!/usr/bin/env python3
"""Download stratified Python and TypeScript evaluation slices for BlindSpec.

Sources:
  - Python: princeton-nlp/SWE-bench_Verified (split=test parquet),
    filtered by IBM/TDD-Bench-Verified id_list.txt (449 verified tasks),
    then stratified by (repo, difficulty) to --python-n (default 50).
  - TypeScript: ByteDance-Seed/Multi-SWE-bench (ts/*.jsonl),
    filtered to tasks whose fix_patch touches at least one non-test .ts/.tsx
    file and has non-empty f2p_tests + problem statement, then stratified by
    (repo, patch_size_bucket) to --ts-n (default 50).

Outputs (under --output-dir, default bench/data/):
  - python_slice.jsonl
  - typescript_slice.jsonl
  - manifest.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

USER_AGENT = "blindspec-bench/0.1"

SWEBENCH_PARQUET_URL = (
    "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified"
    "/resolve/main/data/test-00000-of-00001.parquet"
)
TDD_BENCH_IDS_URL = (
    "https://raw.githubusercontent.com/IBM/TDD-Bench-Verified/main/id_list.txt"
)
MULTI_SWEBENCH_TS_FILES: dict[str, str] = {
    "darkreader/darkreader": (
        "https://huggingface.co/datasets/ByteDance-Seed/Multi-SWE-bench"
        "/resolve/main/ts/darkreader__darkreader_dataset.jsonl"
    ),
    "vuejs/core": (
        "https://huggingface.co/datasets/ByteDance-Seed/Multi-SWE-bench"
        "/resolve/main/ts/vuejs__core_dataset.jsonl"
    ),
    "mui/material-ui": (
        "https://huggingface.co/datasets/ByteDance-Seed/Multi-SWE-bench"
        "/resolve/main/ts/mui__material-ui_dataset.jsonl"
    ),
}

DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)
TEST_PATH_RE = re.compile(
    r"(^|/)(test|tests|__tests__|spec|specs)/|\.(test|spec)\.(py|ts|tsx|js|jsx)$",
    re.IGNORECASE,
)


def fetch_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    """Download URL bytes with simple exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}") from last_err


def parse_changed_files(patch_text: str) -> list[str]:
    """Extract unique repository-relative POSIX paths touched by a unified diff."""
    files: list[str] = []
    seen: set[str] = set()
    for match in DIFF_HEADER_RE.finditer(patch_text or ""):
        path = match.group(2).strip().replace("\\", "/")
        if path == "/dev/null":
            path = match.group(1).strip().replace("\\", "/")
        if path and path not in seen:
            seen.add(path)
            files.append(path)
    return files


def count_changed_lines(patch_text: str) -> int:
    """Count added/removed content lines (excluding diff headers)."""
    count = 0
    for line in (patch_text or "").splitlines():
        if line.startswith(("+++ ", "--- ", "@@ ", "diff --git")):
            continue
        if line.startswith(("+", "-")):
            count += 1
    return count


def patch_size_bucket(changed_lines: int) -> str:
    if changed_lines <= 20:
        return "small (<=20 lines)"
    if changed_lines <= 80:
        return "medium (21-80 lines)"
    return "large (>80 lines)"


def parse_test_list(value: Any) -> list[str]:
    """Parse SWE-bench JSON-encoded or list-typed test list columns."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
        return [stripped]
    return [str(value)]


def allocate_strata(
    counts: dict[str, int], target: int
) -> dict[str, int]:
    """Proportional allocation with largest-remainder rounding.

    Ensures every non-empty stratum gets at least 1 task when
    target >= number of strata.
    """
    if target <= 0 or not counts:
        return {k: 0 for k in counts}
    total = sum(counts.values())
    if target >= total:
        return dict(counts)

    items = sorted(counts.keys())
    alloc: dict[str, int] = {}
    if target >= len(items):
        # Start with 1 per stratum, distribute remaining proportionally.
        for k in items:
            alloc[k] = 1
        remaining = target - len(items)
        weights = {k: max(0, counts[k] - 1) for k in items}
        weight_sum = sum(weights.values())
        if weight_sum == 0:
            return alloc
        raw = {k: remaining * (weights[k] / weight_sum) for k in items}
        floors = {k: min(weights[k], int(raw[k])) for k in items}
        for k in items:
            alloc[k] += floors[k]
        leftover = target - sum(alloc.values())
        remainders = sorted(
            items,
            key=lambda k: (-(raw[k] - floors[k]), -weights[k], k),
        )
        while leftover > 0:
            progressed = False
            for k in remainders:
                if alloc[k] < counts[k]:
                    alloc[k] += 1
                    leftover -= 1
                    progressed = True
                    if leftover == 0:
                        break
            if not progressed:
                break
        return alloc

    raw = {k: target * (counts[k] / total) for k in items}
    alloc = {k: min(counts[k], int(raw[k])) for k in items}
    leftover = target - sum(alloc.values())
    remainders = sorted(
        items, key=lambda k: (-(raw[k] - alloc[k]), -counts[k], k)
    )
    while leftover > 0:
        progressed = False
        for k in remainders:
            if alloc[k] < counts[k]:
                alloc[k] += 1
                leftover -= 1
                progressed = True
                if leftover == 0:
                    break
        if not progressed:
            break
    return alloc


def stratified_sample(
    records: list[dict[str, Any]],
    target: int,
    primary_key: str,
    secondary_key: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically stratify records by primary_key, then round-robin secondary_key."""
    rng = random.Random(seed)
    by_primary: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_primary[str(rec.get(primary_key, "unknown"))].append(rec)

    counts = {k: len(v) for k, v in by_primary.items()}
    alloc = allocate_strata(counts, target)

    selected: list[dict[str, Any]] = []
    for p_key in sorted(by_primary.keys()):
        want = alloc.get(p_key, 0)
        if want <= 0:
            continue
        by_secondary: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for rec in by_primary[p_key]:
            by_secondary[str(rec.get(secondary_key, "unknown"))].append(rec)

        sec_keys = sorted(by_secondary.keys())
        for s_key in sec_keys:
            bucket = sorted(by_secondary[s_key], key=lambda r: r["instance_id"])
            rng.shuffle(bucket)
            by_secondary[s_key] = bucket

        picked: list[dict[str, Any]] = []
        while len(picked) < want:
            progressed = False
            for s_key in sec_keys:
                if by_secondary[s_key]:
                    picked.append(by_secondary[s_key].pop(0))
                    progressed = True
                    if len(picked) == want:
                        break
            if not progressed:
                break
        selected.extend(picked)

    selected.sort(key=lambda r: (r["repo"], r["instance_id"]))
    return selected


def has_source_file(files: list[str], extensions: tuple[str, ...]) -> bool:
    for f in files:
        if f.endswith(extensions) and not f.endswith(".d.ts") and not TEST_PATH_RE.search(f):
            return True
    return False


def download_python_slice(python_n: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print(f"[python] Downloading TDD-Bench-Verified ID list from {TDD_BENCH_IDS_URL}")
    ids_text = fetch_bytes(TDD_BENCH_IDS_URL, timeout=60).decode("utf-8")
    tdd_ids = {line.strip() for line in ids_text.splitlines() if line.strip()}
    print(f"[python] Loaded {len(tdd_ids)} TDD-Bench-Verified task IDs")

    print(f"[python] Downloading SWE-bench_Verified parquet from {SWEBENCH_PARQUET_URL}")
    parquet_bytes = fetch_bytes(SWEBENCH_PARQUET_URL, timeout=120)
    table = pq.read_table(io.BytesIO(parquet_bytes))
    rows = table.to_pylist()
    print(f"[python] Loaded {len(rows)} rows from SWE-bench_Verified")

    candidates: list[dict[str, Any]] = []
    matched_ids = 0
    for row in rows:
        iid = str(row.get("instance_id", "")).strip()
        if iid not in tdd_ids:
            continue
        matched_ids += 1
        patch = str(row.get("patch") or "")
        changed_files = parse_changed_files(patch)
        if not has_source_file(changed_files, (".py",)):
            continue
        f2p = parse_test_list(row.get("FAIL_TO_PASS"))
        p2p = parse_test_list(row.get("PASS_TO_PASS"))
        problem = str(row.get("problem_statement") or "").strip()
        if not f2p or not problem:
            continue
        n_lines = count_changed_lines(patch)
        candidates.append(
            {
                "instance_id": iid,
                "language": "python",
                "source_dataset": "princeton-nlp/SWE-bench_Verified+IBM/TDD-Bench-Verified",
                "repo": str(row.get("repo") or ""),
                "base_commit": str(row.get("base_commit") or ""),
                "version": str(row.get("version") or ""),
                "difficulty": str(row.get("difficulty") or "unknown"),
                "patch_size_bucket": patch_size_bucket(n_lines),
                "patch_changed_lines": n_lines,
                "created_at": str(row.get("created_at") or ""),
                "problem_statement": problem,
                "hints_text": str(row.get("hints_text") or ""),
                "patch": patch,
                "test_patch": str(row.get("test_patch") or ""),
                "changed_files": changed_files,
                "source_files": [
                    f for f in changed_files if f.endswith(".py") and not TEST_PATH_RE.search(f)
                ],
                "fail_to_pass": f2p,
                "pass_to_pass_count": len(p2p),
                "pass_to_pass_sample": sorted(p2p)[:50],
                "environment_setup_commit": str(row.get("environment_setup_commit") or ""),
            }
        )

    print(
        f"[python] Matched {matched_ids} TDD-Bench-Verified IDs; "
        f"{len(candidates)} valid candidates; sampling {python_n}"
    )
    selected = stratified_sample(
        candidates,
        target=python_n,
        primary_key="repo",
        secondary_key="difficulty",
        seed=seed,
    )
    meta = {
        "source_parquet_url": SWEBENCH_PARQUET_URL,
        "tdd_bench_ids_url": TDD_BENCH_IDS_URL,
        "swebench_verified_rows": len(rows),
        "tdd_bench_id_count": len(tdd_ids),
        "matched_tdd_ids": matched_ids,
        "valid_candidates": len(candidates),
        "selected_count": len(selected),
        "repo_counts": dict(collections.Counter(r["repo"] for r in selected).most_common()),
        "difficulty_counts": dict(
            collections.Counter(r["difficulty"] for r in selected).most_common()
        ),
        "patch_size_counts": dict(
            collections.Counter(r["patch_size_bucket"] for r in selected).most_common()
        ),
    }
    return selected, meta


def build_ts_problem_statement(obj: dict[str, Any]) -> str:
    """Prefer resolved issue descriptions to avoid leaking PR fix summaries."""
    parts: list[str] = []
    for issue in obj.get("resolved_issues") or []:
        if not isinstance(issue, dict):
            continue
        title = str(issue.get("title") or "").strip()
        body = str(issue.get("body") or "").strip()
        block = "\n\n".join(x for x in (title, body) if x)
        if block:
            parts.append(block)
    if parts:
        return "\n\n---\n\n".join(parts)
    pr_title = str(obj.get("title") or "").strip()
    pr_body = str(obj.get("body") or "").strip()
    return "\n\n".join(x for x in (pr_title, pr_body) if x)


def stream_ts_repo(
    repo_name: str,
    url: str,
    max_valid: int | None,
    timeout: int = 120,
) -> tuple[list[dict[str, Any]], int, int]:
    """Stream a Multi-SWE-bench TS JSONL file line-by-line, stripping huge test log blobs."""
    print(f"[ts] Streaming {repo_name} (max_valid={max_valid}) from {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    candidates: list[dict[str, Any]] = []
    lines_seen = 0
    bytes_read = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            bytes_read += len(raw_line)
            if not raw_line.strip():
                continue
            lines_seen += 1
            try:
                obj = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            patch = str(obj.get("fix_patch") or "")
            changed_files = parse_changed_files(patch)
            ts_sources = [
                f
                for f in changed_files
                if f.endswith((".ts", ".tsx"))
                and not f.endswith(".d.ts")
                and not TEST_PATH_RE.search(f)
            ]
            if not ts_sources:
                continue
            f2p_raw = obj.get("f2p_tests")
            f2p_keys = sorted(str(k) for k in f2p_raw.keys()) if isinstance(f2p_raw, dict) else []
            if not f2p_keys:
                continue
            problem = build_ts_problem_statement(obj)
            if not problem:
                continue
            p2p_raw = obj.get("p2p_tests")
            p2p_keys = sorted(str(k) for k in p2p_raw.keys()) if isinstance(p2p_raw, dict) else []
            base_obj = obj.get("base") if isinstance(obj.get("base"), dict) else {}
            n_lines = count_changed_lines(patch)
            iid = str(obj.get("instance_id") or f"{repo_name.replace('/', '__')}-{obj.get('number')}")
            candidates.append(
                {
                    "instance_id": iid,
                    "language": "typescript",
                    "source_dataset": "ByteDance-Seed/Multi-SWE-bench",
                    "repo": repo_name,
                    "base_commit": str(base_obj.get("sha") or ""),
                    "version": str(base_obj.get("ref") or ""),
                    "difficulty": patch_size_bucket(n_lines),
                    "patch_size_bucket": patch_size_bucket(n_lines),
                    "patch_changed_lines": n_lines,
                    "created_at": "",
                    "problem_statement": problem,
                    "hints_text": str(obj.get("hints") or ""),
                    "patch": patch,
                    "test_patch": str(obj.get("test_patch") or ""),
                    "changed_files": changed_files,
                    "source_files": ts_sources,
                    "fail_to_pass": f2p_keys,
                    "pass_to_pass_count": len(p2p_keys),
                    "pass_to_pass_sample": p2p_keys[:50],
                    "environment_setup_commit": "",
                }
            )
            if max_valid is not None and len(candidates) >= max_valid:
                break
    print(
        f"[ts] {repo_name}: scanned {lines_seen} rows ({bytes_read / (1024 * 1024):.2f} MB), "
        f"kept {len(candidates)} valid .ts/.tsx candidates"
    )
    return candidates, lines_seen, bytes_read


def download_ts_slice(
    ts_n: int, ts_scan_limit: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scan_stats: dict[str, dict[str, Any]] = {}
    pool_by_repo: dict[str, list[dict[str, Any]]] = {}

    for repo_name, url in MULTI_SWEBENCH_TS_FILES.items():
        # Read all rows of tiny darkreader file; cap large files for fast stratified sampling.
        max_valid = None if repo_name == "darkreader/darkreader" else ts_scan_limit
        cands, seen, n_bytes = stream_ts_repo(repo_name, url, max_valid=max_valid)
        pool_by_repo[repo_name] = cands
        scan_stats[repo_name] = {
            "url": url,
            "rows_scanned": seen,
            "mb_streamed": round(n_bytes / (1024 * 1024), 2),
            "valid_candidates": len(cands),
        }

    # Build a balanced target allocation across available repos:
    # take all darkreader tasks (2), split the remainder evenly across vuejs/core and mui/material-ui.
    candidates: list[dict[str, Any]] = []
    for cands in pool_by_repo.values():
        candidates.extend(cands)

    # Deduplicate by instance_id just in case.
    dedup: dict[str, dict[str, Any]] = {}
    for rec in candidates:
        dedup[rec["instance_id"]] = rec
    candidates = list(dedup.values())

    print(f"[ts] Total valid .ts/.tsx candidates: {len(candidates)}; sampling {ts_n}")
    selected = stratified_sample(
        candidates,
        target=ts_n,
        primary_key="repo",
        secondary_key="patch_size_bucket",
        seed=seed,
    )
    meta = {
        "source_dataset": "ByteDance-Seed/Multi-SWE-bench",
        "scan_stats": scan_stats,
        "valid_candidates": len(candidates),
        "selected_count": len(selected),
        "repo_counts": dict(collections.Counter(r["repo"] for r in selected).most_common()),
        "patch_size_counts": dict(
            collections.Counter(r["patch_size_bucket"] for r in selected).most_common()
        ),
    }
    return selected, meta


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    """Write UTF-8 JSONL file and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            fh.write(line)
            hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download stratified Python and TypeScript slices for BlindSpec."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory where python_slice.jsonl, typescript_slice.jsonl, and manifest.json are written.",
    )
    parser.add_argument(
        "--python-n",
        type=int,
        default=50,
        help="Number of Python tasks to sample (default: 50).",
    )
    parser.add_argument(
        "--ts-n",
        type=int,
        default=50,
        help="Number of TypeScript tasks to sample (default: 50).",
    )
    parser.add_argument(
        "--ts-scan-limit",
        type=int,
        default=60,
        help="Max valid .ts/.tsx rows to stream per large Multi-SWE-bench repo before stratifying (default: 60).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic stratified sampling (default: 42).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip downloading if slice files and manifest already exist.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.output_dir
    py_path = out_dir / "python_slice.jsonl"
    ts_path = out_dir / "typescript_slice.jsonl"
    manifest_path = out_dir / "manifest.json"

    if args.skip_existing and py_path.exists() and ts_path.exists() and manifest_path.exists():
        print(f"All files already exist in {out_dir}; skipping (--skip-existing).")
        return 0

    if args.python_n < 0 or args.ts_n < 0:
        print("Error: --python-n and --ts-n must be >= 0", file=sys.stderr)
        return 2

    py_records, py_meta = download_python_slice(args.python_n, seed=args.seed)
    ts_records, ts_meta = download_ts_slice(
        args.ts_n, ts_scan_limit=args.ts_scan_limit, seed=args.seed
    )

    if len(py_records) < args.python_n:
        print(
            f"Error: requested {args.python_n} Python tasks, got {len(py_records)}",
            file=sys.stderr,
        )
        return 1
    if len(ts_records) < args.ts_n:
        print(
            f"Error: requested {args.ts_n} TypeScript tasks, got {len(ts_records)}",
            file=sys.stderr,
        )
        return 1

    py_sha = write_jsonl(py_path, py_records)
    ts_sha = write_jsonl(ts_path, ts_records)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "python": {
            **py_meta,
            "file": py_path.name,
            "sha256": py_sha,
            "size_bytes": py_path.stat().st_size,
            "instance_ids": [r["instance_id"] for r in py_records],
        },
        "typescript": {
            **ts_meta,
            "file": ts_path.name,
            "sha256": ts_sha,
            "size_bytes": ts_path.stat().st_size,
            "instance_ids": [r["instance_id"] for r in ts_records],
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nSaved:\n"
        f"  {py_path} ({len(py_records)} tasks, {py_path.stat().st_size / 1024:.1f} KB)\n"
        f"  {ts_path} ({len(ts_records)} tasks, {ts_path.stat().st_size / 1024:.1f} KB)\n"
        f"  {manifest_path}\n"
        f"Python repos: {py_meta['repo_counts']}\n"
        f"TypeScript repos: {ts_meta['repo_counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
