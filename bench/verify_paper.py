"""Check both paper bundles against the frozen live records and extract case evidence.

Run from the project root after both analyze_results.py commands. No network access.
"""
import ast
import csv
import json
import math
from tempfile import TemporaryDirectory
from collections import Counter
from pathlib import Path

import analyze_results as analysis

ROOT = Path("bench/gha_final")
PAPER = Path("paper")
OUT = PAPER / "generated"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_groups(tasks):
    report = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    stats = json.loads((PAPER / "stats_summary.json").read_text(encoding="utf-8"))
    groups = report["groups"]
    summary = read_csv(ROOT / "summary.csv")
    failures = read_csv(OUT / "failure_modes.csv")
    assert [r for r in summary if r["scope"] == "repo"] == read_csv(ROOT / "repo_summary.csv")
    assert len(summary) == len(failures) == len(groups) * len(analysis.ALL_CONDITIONS)
    analysis._check_summary(ROOT, groups)
    readme = Path("README.md").read_text(encoding="utf-8")
    for c, s in groups[0]["conditions"].items():
        line, = (line for line in readme.splitlines() if line.startswith(f"| `{c}` |"))
        for metric, count, denominator in (("f2p_rate", "f2p_count", "n_evaluated"),
                                           ("p2f_rate", "p2f_count", "n_evaluated"),
                                           ("precision", "f2p_count", "precision_denom")):
            assert f"{s[metric]*100:.1f}% ({s[count]}/{s[denominator]})" in line
        assert f"{s['avg_total_tokens_eval']:,.0f} | {s['avg_token_cost_usd']*1000:.3f}" in line
        if c in analysis.PARENT_MAP:
            parent = analysis.PARENT_MAP[c]
            ids = s["judge_usage_without_cases"]
            for iid in ids:
                source = ast.parse(tasks[iid][parent]["test_code"])
                assert not any(isinstance(node, ast.ClassDef) and node.name.startswith("Test")
                               for node in source.body)
                assert tasks[iid][parent]["buggy_status"] == "fail"
                assert tasks[iid][c]["n_failing_tests"] == 0
            print(c, "USD/1k including failed parents", s["avg_cost_including_failed_parents_usd"]*1000,
                  "unparsed parents", Counter(analysis.failure_mode(tasks[i][parent]) for i in ids))
    for g in groups:
        scope, lang, repo = g["scope"], g["language"], g["repo"]
        subset = [t for t in tasks.values() if lang in ("all", t["C1"]["language"])
                  and repo in ("all", t["C1"]["repo"])]
        assert len(subset) == g["n_tasks"]
        legacy = stats
        if scope != "combined":
            legacy, = (s for s in stats["per_" + scope] if s[scope] == g[scope])
        for c, s in g["conditions"].items():
            records = [t[c] for t in subset]
            scored = [r for r in records if r["eval_status"] == "ok"]
            n = len(scored)
            hits = sum(r["buggy_status"] == "fail" and r["fixed_status"] == "pass" for r in scored)
            fp = sum(r["fixed_status"] == "fail" for r in scored)
            old = legacy["conditions"][c]
            for field, expected in (("f2p_count", hits), ("p2f_count", fp), ("n_evaluated", n),
                                    ("f2p_rate", hits / n if n else None),
                                    ("p2f_rate", fp / n if n else None),
                                    ("precision", hits / (hits + fp) if hits + fp else None)):
                key = "n_eval" if scope != "combined" and field == "n_evaluated" else field
                assert s[field] == old[key] == expected, (lang, repo, c, field)
            fm, = (r for r in failures if (r["scope"], r["language"], r["repo"], r["condition"])
                   == (scope, lang, repo, c))
            counts = {name: int(fm[name]) for name in analysis.FAILURE_MODES}
            assert counts == s["failure_modes"] and sum(counts.values()) == len(records)
            assert (counts["true_f2p"], counts["false_positive_p2f"], counts["pass_both"]) == (hits, fp, n-hits-fp)
            assert not counts["quota_429"]
            tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in scored)
            assert old["avg_total_tokens_eval"] == s["avg_total_tokens_eval"] == (tokens / n if n else None)
            if scope != "repo":
                print(lang, c, n, hits, fp, *(f"{100*s[k]:.1f}" for k in ("f2p_rate", "p2f_rate", "precision")))
        if scope != "repo":
            contrast, = (p for p in g["comparisons"] if (p["a"], p["b"]) == ("C1", "C4_c1"))
            pairs = [(t["C1"], t["C4_c1"]) for t in subset
                     if t["C1"]["eval_status"] == t["C4_c1"]["eval_status"] == "ok"]
            assert len(pairs) == contrast["n_paired"]
            for metric, key in zip(analysis.METRICS, (*analysis.OUTCOMES, "f2p_catch")):
                binary = [(a[key], b[key]) for a, b in pairs if metric != "precision" or
                          all(r["f2p_catch"] or r["p2f_false_positive"] for r in (a, b))]
                x, y = binary.count((True, False)), binary.count((False, True))
                p = min(1, sum(math.comb(x+y, j) for j in range(min(x, y)+1)) * 2 / 2**(x+y))
                test = contrast[metric]["mcnemar"]
                assert (test["n"], test["a_only"], test["b_only"], test["p_exact"]) == (len(binary), x, y, p)
                print(lang, metric, "exact p", p, "CI", contrast[metric]["ci95"])
    # Compare all printed tables to the checked JSON without altering paper files.
    with TemporaryDirectory() as directory:
        analysis._paper_tables(Path(directory), groups, report["resamples"])
        for path in Path(directory).glob("*.tex"):
            assert path.read_bytes() == (OUT / path.name).read_bytes(), path.name
    assert analysis.render_markdown_report(stats) == (PAPER / "stats_report.md").read_text(encoding="utf-8")


def extract_cases(tasks):
    sample = read_csv(PAPER / "audit_sample.csv")
    key = read_csv(PAPER / "audit_key.csv")
    assert len(sample) == len(key) == sum(len(r["judge_details"]) for t in tasks.values() for r in t.values())
    # The audit key links blinded examples to their parent suites. Keep the output separate.
    selections = {
        "A158": "assert '3' == '23'",
        "A012": "name='.',",
        "A051": "DID NOT RAISE",
        "A006": "Invalid Chai property: toHaveFocus",
        "A120": "window.matchMedia is not a function",
        "A016": 'Expected tag "a", but got "button"',
        "A033": 'Unable to find an accessible element with the role "link"',
    }
    cases = {}
    for a, k in zip(sample, key):
        assert all(a[field] == k[field] for field in ("audit_id", "instance_id", "test_name", "symbol"))
        iid, child = a["instance_id"], k["condition"]
        filtered = tasks[iid][child]
        parent = tasks[iid][analysis.PARENT_MAP[child]]
        assert any(all(j[field] == k[field] for field in ("test_name", "final_verdict", "raw_spec_quote"))
                   for j in filtered["judge_details"])
        if a["audit_id"] not in selections:
            continue
        excerpt = selections[a["audit_id"]]
        assert excerpt in parent["buggy_out"]
        if parent["p2f_false_positive"] and k["final_verdict"] != "CONFIRMED_BUG":
            assert excerpt in parent["fixed_out"], a["audit_id"]
        if a["audit_id"] == "A033":
            assert 'to="/some-route"' in parent["fixed_out"] and "<a%0A" in parent["fixed_out"]
        assert a["test_code_snippet"] in parent["test_code"]
        case = cases.setdefault(iid, {"repo": parent["repo"], "evidence": []})
        case["evidence"].append({
            "audit_id": a["audit_id"], "test": a["test_name"], "snippet": a["test_code_snippet"],
            "parent": parent["condition"], "buggy": parent["buggy_status"], "fixed": parent["fixed_status"],
            "failure_text": excerpt, "child": child, "decision": k["final_verdict"],
            "spec_quote": k["raw_spec_quote"], "verified": k["quote_verified"] == "True",
            "filtered_outcome": analysis.failure_mode(filtered),
        })
    assert len(cases) == 4 and sum(len(c["evidence"]) for c in cases.values()) == len(selections)
    (OUT / "case_studies.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so verification assertions execute")
    tasks = analysis._read_merged(ROOT)
    assert tasks == analysis.load_task_records(ROOT / "logs/merged/tasks")
    assert Counter(t["C1"]["language"] for t in tasks.values()) == {"python": 50, "typescript": 50}
    for task in tasks.values():
        for c, parent in analysis.PARENT_MAP.items():
            r, p = task[c], task[parent]
            for field in ("prompt_tokens", "completion_tokens", "token_cost_usd"):
                if p["eval_status"] == "ok":
                    assert math.isclose(r[field], p[field] + r["filter_"+field], abs_tol=1e-8)
                else:
                    assert r[field] == r["filter_"+field] == 0
                    assert analysis.failure_mode(r) == "parent_skipped"
        assert set(task) == set(analysis.ALL_CONDITIONS)
        for r in task.values():
            assert r["mode"] == "live" and r["model"] == "gemini-3.5-flash-lite"
            for prefix in ("", "filter_"):
                amount = (0.30*r[prefix+"prompt_tokens"] + 2.50*r[prefix+"completion_tokens"]) / 1e6
                assert math.isclose(amount, r[prefix+"token_cost_usd"], abs_tol=5e-9)
    verify_groups(tasks)
    extract_cases(tasks)
    print("Frozen records, summaries, failure counts, paired tests and case evidence verified.")


if __name__ == "__main__":
    main()
