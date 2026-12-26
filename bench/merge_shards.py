#!/usr/bin/env python3
"""Merge BlindSpec benchmark shard JSONL logs into a unified summary CSV.

Combines per-shard `tasks/*.jsonl` (or arbitrary `.jsonl` logs), deduplicates
records per `(instance_id, condition, mode, model)` preferring `eval_status=ok`
over errors and latest timestamp/order, writes merged JSONL logs, and emits a
unified `bench/summary.csv` with rows scoped by:
  - `combined` (all languages, all repos)
  - `language` (`python` / `typescript`)
  - `repo` (per-repository breakdown)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from constants import (  # noqa: E402
    ALL_CONDITIONS,
    CONDITION_LABELS,
    LANGUAGE_ORDER as _LANGUAGE_ORDER,
    SUMMARY_COLUMNS,
)

MERGED_SUMMARY_COLUMNS = ["scope", "language", "repo", *SUMMARY_COLUMNS]
_CONDITION_ORDER = {cond: idx for idx, cond in enumerate(ALL_CONDITIONS)}


def discover_jsonl_files(
    inputs: list[Path],
    *,
    exclude_dir: Path | None = None,
) -> list[Path]:
    """Recursively discover `.jsonl` shard log files from files or directories."""
    excluded = exclude_dir.resolve() if exclude_dir is not None else None
    found: list[Path] = []
    seen: set[Path] = set()

    for raw_path in inputs:
        path = raw_path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Shard input path does not exist: {raw_path}")
        if path.is_file():
            if path.suffix.lower() == ".jsonl" and path not in seen:
                seen.add(path)
                found.append(path)
            continue
        for candidate in sorted(path.rglob("*.jsonl")):
            resolved = candidate.resolve()
            if excluded is not None:
                try:
                    resolved.relative_to(excluded)
                    continue
                except ValueError:
                    pass
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


def load_and_merge_records(
    jsonl_files: list[Path],
    *,
    mode: str | None = None,
    conditions: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Load records from JSONL files and deduplicate by `(instance_id, condition, mode, model)`."""
    best: dict[tuple[str, str, str, str], tuple[tuple[int, str, int, int], dict[str, Any]]] = {}

    for file_idx, path in enumerate(jsonl_files):
        for line_idx, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            rec_mode = str(rec.get("mode") or "")
            rec_cond = str(rec.get("condition") or "")
            rec_iid = str(rec.get("instance_id") or "")
            rec_model = str(rec.get("model") or "")
            if not rec_iid or not rec_cond:
                continue
            if mode is not None and rec_mode != mode:
                continue
            if conditions is not None and rec_cond not in conditions:
                continue

            key = (rec_iid, rec_cond, rec_mode, rec_model)
            status_rank = 1 if rec.get("eval_status") == "ok" else 0
            ts_rank = str(rec.get("timestamp") or "")
            rank = (status_rank, ts_rank, file_idx, line_idx)
            prev = best.get(key)
            if prev is None or rank >= prev[0]:
                best[key] = (rank, rec)

    records = [item[1] for item in best.values()]
    records.sort(
        key=lambda r: (
            str(r.get("instance_id") or ""),
            _CONDITION_ORDER.get(str(r.get("condition") or ""), 999),
            str(r.get("condition") or ""),
            str(r.get("mode") or ""),
            str(r.get("model") or ""),
        )
    )
    return records


def _summarize_group(
    *,
    scope: str,
    language: str,
    repo: str,
    condition: str,
    mode: str,
    model: str,
    group: list[dict[str, Any]],
) -> dict[str, Any]:
    evaluated = [r for r in group if r.get("eval_status") == "ok"]
    n_tasks = len(group)
    n_eval = len(evaluated)

    if n_eval > 0:
        f2p_vals = [
            1.0 if r.get("f2p_catch") else 0.0
            for r in evaluated
            if r.get("f2p_catch") is not None
        ]
        p2f_vals = [
            1.0 if r.get("p2f_false_positive") else 0.0
            for r in evaluated
            if r.get("p2f_false_positive") is not None
        ]
        f2p_count = sum(f2p_vals)
        fp_count = sum(p2f_vals)
        f2p_rate = f"{f2p_count / len(f2p_vals):.4f}" if f2p_vals else "N/A"
        p2f_rate = f"{fp_count / len(p2f_vals):.4f}" if p2f_vals else "N/A"
        precision = (
            f"{f2p_count / (f2p_count + fp_count):.4f}"
            if (f2p_count + fp_count) > 0
            else "N/A"
        )
    else:
        f2p_rate = "N/A"
        p2f_rate = "N/A"
        precision = "N/A"

    avg_runtime = sum(float(r.get("runtime_s", 0.0)) for r in group) / n_tasks
    total_pt = sum(int(r.get("prompt_tokens", 0)) for r in group)
    total_ct = sum(int(r.get("completion_tokens", 0)) for r in group)
    avg_est_pt = sum(int(r.get("estimated_prompt_tokens", 0)) for r in group) / n_tasks
    total_cost = sum(float(r.get("token_cost_usd", 0.0)) for r in group)
    avg_cost = total_cost / n_tasks
    schema_valid = sum(1 for r in group if r.get("schema_valid")) / n_tasks
    leak_pass = sum(1 for r in group if r.get("leak_check_passed")) / n_tasks

    return {
        "scope": scope,
        "language": language,
        "repo": repo,
        "condition": CONDITION_LABELS.get(condition, condition),
        "mode": mode,
        "model": model,
        "n_tasks": n_tasks,
        "n_evaluated": n_eval,
        "f2p_rate": f2p_rate,
        "p2f_rate": p2f_rate,
        "precision": precision,
        "avg_runtime_s": f"{avg_runtime:.4f}",
        "total_prompt_tokens": total_pt,
        "total_completion_tokens": total_ct,
        "avg_estimated_prompt_tokens": f"{avg_est_pt:.1f}",
        "avg_token_cost_usd": f"{avg_cost:.6f}",
        "total_token_cost_usd": f"{total_cost:.6f}",
        "schema_valid_rate": f"{schema_valid:.4f}",
        "leak_check_pass_rate": f"{leak_pass:.4f}",
    }


def build_summary_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build Combined, per-language (Python/TypeScript), and per-repo summary rows."""
    if not records:
        return []

    def sort_key(item: tuple[str, str, str]) -> tuple[int, str, str, str]:
        cond, mode, model = item
        return (_CONDITION_ORDER.get(cond, 999), cond, mode, model)

    by_combined: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_lang: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_repo: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        cond = str(rec.get("condition") or "")
        mode = str(rec.get("mode") or "")
        model = str(rec.get("model") or "")
        lang = str(rec.get("language") or "unknown").lower()
        repo = str(rec.get("repo") or "unknown")
        by_combined[(cond, mode, model)].append(rec)
        by_lang[(lang, cond, mode, model)].append(rec)
        by_repo[(lang, repo, cond, mode, model)].append(rec)

    rows: list[dict[str, Any]] = []

    for cond, mode, model in sorted(by_combined, key=sort_key):
        rows.append(
            _summarize_group(
                scope="combined",
                language="all",
                repo="all",
                condition=cond,
                mode=mode,
                model=model,
                group=by_combined[(cond, mode, model)],
            )
        )

    present_langs = sorted(
        {k[0] for k in by_lang},
        key=lambda lg: (_LANGUAGE_ORDER.index(lg) if lg in _LANGUAGE_ORDER else 99, lg),
    )
    for lang in present_langs:
        lang_keys = [(c, m, mdl) for lg, c, m, mdl in by_lang if lg == lang]
        for cond, mode, model in sorted(lang_keys, key=sort_key):
            rows.append(
                _summarize_group(
                    scope="language",
                    language=lang,
                    repo="all",
                    condition=cond,
                    mode=mode,
                    model=model,
                    group=by_lang[(lang, cond, mode, model)],
                )
            )

    repo_pairs = sorted(
        {(k[0], k[1]) for k in by_repo},
        key=lambda pair: (
            _LANGUAGE_ORDER.index(pair[0]) if pair[0] in _LANGUAGE_ORDER else 99,
            pair[0],
            pair[1],
        ),
    )
    for lang, repo in repo_pairs:
        repo_keys = [
            (c, m, mdl) for lg, rp, c, m, mdl in by_repo if lg == lang and rp == repo
        ]
        for cond, mode, model in sorted(repo_keys, key=sort_key):
            rows.append(
                _summarize_group(
                    scope="repo",
                    language=lang,
                    repo=repo,
                    condition=cond,
                    mode=mode,
                    model=model,
                    group=by_repo[(lang, repo, cond, mode, model)],
                )
            )

    return rows


def write_merged_logs(output_log_dir: Path, records: list[dict[str, Any]]) -> Path:
    """Write deduplicated per-task JSONL files and `all_records.jsonl`."""
    tasks_dir = output_log_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for stale in tasks_dir.glob("*.jsonl"):
        stale.unlink()

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_task[str(rec["instance_id"])].append(rec)

    for iid in sorted(by_task):
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", iid)
        task_path = tasks_dir / f"{safe_id}.jsonl"
        with task_path.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in by_task[iid]:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    combined_path = output_log_dir / "all_records.jsonl"
    with combined_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return combined_path


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MERGED_SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def check_manifest_coverage(
    manifest_path: Path,
    records: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Return missing instance_ids grouped by language relative to manifest.json."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        observed[str(rec.get("language") or "").lower()].add(str(rec.get("instance_id") or ""))

    missing: dict[str, list[str]] = {}
    for lang in ("python", "typescript"):
        section = manifest.get(lang)
        if not isinstance(section, dict):
            continue
        expected = [str(iid) for iid in (section.get("instance_ids") or [])]
        lang_missing = [iid for iid in expected if iid not in observed.get(lang, set())]
        if lang_missing:
            missing[lang] = lang_missing
    return missing


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge BlindSpec shard JSONL logs into a unified summary CSV."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        required=True,
        help="One or more shard log directories or JSONL files.",
    )
    parser.add_argument(
        "--output-log-dir",
        type=Path,
        default=BENCH_DIR / "logs" / "merged",
        help="Output directory for merged tasks/*.jsonl and all_records.jsonl.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=BENCH_DIR / "summary.csv",
        help="Unified CSV output path (Combined + Python/TypeScript + per-repo).",
    )
    parser.add_argument(
        "--repo-summary-csv",
        type=Path,
        default=None,
        help="Optional separate CSV containing only per-repo breakdown rows.",
    )
    parser.add_argument(
        "--mode",
        choices=("live", "dry_run"),
        default=None,
        help="Optional filter to include only records with this mode.",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=None,
        help="Optional comma-separated condition filter (e.g. C1,C2,C3,C4_prop).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest.json to report missing tasks per language.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if --manifest reports missing tasks.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cond_filter: set[str] | None = None
    if args.conditions:
        cond_filter = {c.strip() for c in args.conditions.split(",") if c.strip()}

    jsonl_files = discover_jsonl_files(args.inputs, exclude_dir=args.output_log_dir)
    if not jsonl_files:
        print("Error: no JSONL files found under --inputs.", file=sys.stderr)
        return 1

    records = load_and_merge_records(jsonl_files, mode=args.mode, conditions=cond_filter)
    if not records:
        print("Error: no matching benchmark records found in shard logs.", file=sys.stderr)
        return 1

    combined_jsonl = write_merged_logs(args.output_log_dir, records)
    rows = build_summary_rows(records)
    write_csv(args.summary_csv, rows)
    if args.repo_summary_csv is not None:
        write_csv(args.repo_summary_csv, [r for r in rows if r["scope"] == "repo"])

    print(
        f"Merged {len(records)} unique records from {len(jsonl_files)} JSONL file(s) "
        f"-> {combined_jsonl}"
    )
    print(f"Unified summary written to {args.summary_csv} ({len(rows)} rows):")
    for row in rows:
        if row["scope"] in {"combined", "language"}:
            print(
                f"  [{row['scope']}:{row['language']}] {row['condition']} ({row['model']}): "
                f"n={row['n_tasks']} eval={row['n_evaluated']} "
                f"F2P={row['f2p_rate']} P2F={row['p2f_rate']} Prec={row['precision']}"
            )

    if args.manifest is not None and args.manifest.is_file():
        missing = check_manifest_coverage(args.manifest, records)
        if missing:
            for lang, ids in missing.items():
                print(
                    f"[warn] Missing {len(ids)} {lang} task(s) vs {args.manifest}: "
                    f"{', '.join(ids[:10])}{'...' if len(ids) > 10 else ''}",
                    file=sys.stderr,
                )
            if args.strict:
                return 1
        else:
            print(f"Manifest coverage OK: all tasks in {args.manifest} present.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
