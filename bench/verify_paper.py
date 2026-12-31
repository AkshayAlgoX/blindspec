"""Check both paper bundles against the frozen live records and extract case evidence.

Run from the project root with the TypeScript slice and local MUI cache.
No model calls, repository downloads or execution of generated tests.
"""
import ast
import csv
import json
import math
from tempfile import TemporaryDirectory
from collections import Counter
from pathlib import Path

import analyze_results as analysis
import masking
import run_eval
import sandbox_runner

ROOT = Path("bench/gha_final")
PAPER = Path("paper")
OUT = PAPER / "generated"
MUI = "mui__material-ui-"
PARENTS = tuple(analysis.PARENT_MAP.values())


def verify_context(tasks, inputs):
    repairs = {c: sum(t[c]["repair_attempts"] > 0 for t in tasks.values()) for c in PARENTS}
    assert repairs == {"C1": 25, "C2": 7, "C3": 10}
    schema = masking.load_schema(Path("contracts/schema.json"))
    proposal, module, fallback = (MUI + n for n in ("35477", "33040", "29898"))
    for iid, c in [(proposal, "C2"), (module, "C2"), (fallback, "C1")]:
        task, row = inputs[iid], tasks[iid][c]
        sources = sandbox_runner.read_files_from_cache(
            task["repo"], task["base_commit"], task["source_files"], clone_if_missing=False)
        masks = masking.build_masked_contracts(task, schema, full_sources=sources)
        mask, = masks
        assert row["mask_modes"] == [mask.mask_mode] and row["leak_check_passed"]
        prompt = "\n\n".join(run_eval.build_prompt_for_condition(c, task, masks, full_sources=sources))
        assert run_eval.estimate_tokens(prompt) == row["estimated_prompt_tokens"]
        if iid == proposal:
            spec = task["problem_statement"].strip()
            assert "```diff" in spec and "+    if (propName === 'components')" in spec
            assert spec in prompt
        elif iid == module:
            source = sources[mask.contract["file_path"]]
            masked = mask.contract["masked_source"]
            assert (len(masked), len(source)) == (4635, 4672)
            start = "const buttonClasses: ButtonClasses = generateUtilityClasses("
            assert source[source.index(start):] in masked and masked in prompt
        else:
            assert not sources and mask.mask_mode == "hunk_body_stub"
            assert masking.reverse_unified_diff(task["patch"]) in prompt
            assert "-  const totalAvatars = total || children.length;" in prompt
            assert tasks[iid]["C1"]["f2p_catch"] and tasks[iid]["C4_c1"]["f2p_catch"]

    def counts(c, excluded):
        ids = {i for i in inputs if i not in excluded and tasks[i][c]["eval_status"] == "ok"}
        return sum(tasks[i][c]["f2p_catch"] for i in ids), len(ids)

    for c in ("C2", "C4_unit"):
        assert counts(c, set()) == (1, 47) and counts(c, {proposal}) == (0, 46)
    sensitivity = {c: counts(c, {proposal, fallback}) for c in ("C1", "C4_c1", "C2", "C4_unit")}
    assert sensitivity == {"C1": (11, 43), "C4_c1": (8, 43), "C2": (0, 46), "C4_unit": (0, 46)}
    print("Repaired tasks", repairs, "TS F2P excluding 35477 and 29898", sensitivity)


def verify_validation(tasks, inputs):
    rejected = Counter()
    runtime = []
    for iid, task in inputs.items():
        for c in PARENTS:
            r = tasks[iid][c]
            code = r["test_code"]
            if not r["test_syntax_ok"]:
                assert r["eval_status"] == "error" and "tree-sitter" in r["error"]
                assert not any(p.endswith(".tsx") for p in task["source_files"])
                assert not masking.check_generated_syntax(code, "typescript")
                jsx, _, _ = sandbox_runner._ts_needs_jsx_and_dom(Path("test.ts"), code, task=task)
                assert jsx and masking.check_generated_syntax(code, "typescript", is_tsx=True)
                rejected[iid, c] += 1
            elif "SyntaxError" in r["buggy_out"] + r["fixed_out"]:
                assert r["p2f_false_positive"] and "(window as any)" in r["buggy_out"]
                assert "[vue/compiler-sfc] Unexpected token" in r["buggy_out"]
                runtime.append((iid, c))
    expected = {"C1": ["26460", "35088", "35410", "37141", "38182"],
                "C2": ["35410", "36056"], "C3": ["35410", "36056"]}
    assert rejected == Counter((MUI + n, c) for c, ids in expected.items() for n in ids)
    assert runtime == [("vuejs__core-8535", "C3")]
    print("TSX-valid exclusions", sum(rejected.values()), "runtime fixture", runtime)


def verify_alerts(tasks):
    for c, (alerts, flags) in zip(("C1", "C2", "C3"), [(75, 76), (58, 59), (60, 61)]):
        rows = [t[c] for t in tasks.values() if t[c]["eval_status"] == "ok"]
        assert sum(r["buggy_status"] == "fail" for r in rows) == alerts
        assert sum(r["f2p_catch"] or r["p2f_false_positive"] for r in rows) == flags
        assert sum(r["buggy_status"] == "pass" and r["fixed_status"] == "fail" for r in rows) == 1
        if c == "C1":
            assert sum(r["f2p_catch"] for r in rows) / alerts == 0.44
    r = tasks["sympy__sympy-13877"]["C2"]
    assert r["f2p_catch"] and "NameError: name 'S' is not defined" in r["buggy_out"]
    assert r["test_code"].index("S.NaN") < r["test_code"].index("res = f(6)")


def verify_decisions(tasks):
    reasons, removed = Counter(), Counter()
    rejected = set()
    for iid, t in tasks.items():
        for child, parent in analysis.PARENT_MAP.items():
            p, r = t[parent], t[child]
            for decision in r["judge_details"]:
                reason = decision["drop_reason"]
                reasons[reason] += 1
                if decision["raw_verdict"] == "CONFIRMED_BUG":
                    if decision["quote_verified"]:
                        assert not reason and decision["final_verdict"] == "CONFIRMED_BUG"
                    else:
                        assert reason == "quote_failed_verification"
                        rejected.add((iid, parent))
                elif reason.startswith("invalid_verdict:"):
                    assert iid == MUI + "34478" and decision["raw_verdict"] == "CONFIRMBED_BUG"
                else:
                    assert reason
            if (child == "C4_c1" and p["language"] == "typescript"
                    and p["p2f_false_positive"] and not r["p2f_false_positive"]):
                if p["buggy_status"] == "pass":
                    assert not r["judge_details"]
                    removed["buggy_pass"] += 1
                else:
                    decision, = r["judge_details"]
                    removed[decision["drop_reason"]] += 1
    assert sum(reasons.values()) == 214 and reasons == {
        "": 84, "quote_failed_verification": 10, "judge_said_TEST_ERROR": 59,
        "judge_said_AMBIGUOUS_SPEC": 56, "missing_from_judge_response": 4,
        "invalid_verdict:CONFIRMBED_BUG": 1}
    assert len(rejected) == 8
    assert tuple(sum(tasks[i][c][key] for i, c in rejected) for key in analysis.OUTCOMES) == (6, 2)
    assert removed == {"judge_said_TEST_ERROR": 11, "judge_said_AMBIGUOUS_SPEC": 3, "buggy_pass": 1}
    print("Judge decisions", reasons, "TS C1 P2F removals", removed)


def verify_discovery(tasks):
    pairs = [(t["C1"], t["C4_c1"]) for t in tasks.values()
             if t["C1"]["language"] == "python" and t["C1"]["eval_status"] == "ok"]
    missing, retained = [], []
    for p, r in pairs:
        assert r["eval_status"] == "ok"
        if p["buggy_status"] == "fail" and not run_eval.parse_failing_test_cases(
                p["buggy_out"], p["test_code"], p["changed_symbols"]):
            assert p["repo"] == "django/django" and r["filter_prompt_tokens"] > 0
            assert not r["judge_details"] and r["buggy_status"] == r["fixed_status"] == "pass"
            missing.append(p)
        else:
            retained.append((p, r))
    assert (len(missing), len(retained)) == (11, 37)
    assert tuple(sum(p[key] for p in missing) for key in analysis.OUTCOMES) == (4, 7)
    assert sum(p["p2f_false_positive"] and not r["p2f_false_positive"] for p, r in pairs) == 13
    for key, expected in zip(analysis.OUTCOMES, [(16, 11, 0.125), (16, 10, 0.03125)]):
        outcomes = [(p[key], r[key]) for p, r in retained]
        prob = analysis.exact_mcnemar_test(outcomes.count((True, False)), outcomes.count((False, True)))
        result = sum(x for x, _ in outcomes), sum(y for _, y in outcomes), prob
        assert result == expected
        print("Python excluding failed discovery", key, len(retained), result)


def verify_properties(tasks):
    paired = analysis.paired_comparison(tasks, "C2", "C3")
    assert paired["n_paired"] == 95
    for key, expected in [("f2p", (8, 5, 0.5811)), ("p2f", (14, 20, 0.3915))]:
        test = paired[key]["mcnemar"]
        assert (test["a_only"], test["b_only"], round(test["p_exact"], 4)) == expected
        print("C2 vs C3", key, test)
    paired = analysis.paired_comparison(tasks, "C4_c1", "C4_unit")
    precision = paired["precision"]
    assert paired["n_paired"] == 91
    assert [round(100*x, 1) for x in (precision["delta_b_minus_a"], *precision["ci95"])] == [
        11.3, -16.4, 38.5]

    # Classify only named confirmations, not every test in the original C3 suite.
    kinds = Counter()
    for t in tasks.values():
        r = t["C4_prop"]
        if r["language"] != "python" or not r["f2p_catch"]:
            continue
        names = {j["test_name"] for j in r["judge_details"] if j["final_verdict"] == "CONFIRMED_BUG"}
        tree = ast.parse(t["C3"]["test_code"])
        tests = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name in names]
        assert names and len(names) == len(tests) and {n.name for n in tests} == names
        properties = sum(any(isinstance(d, ast.Call) and ast.unparse(d.func) in ("given", "hypothesis.given")
                             for d in n.decorator_list) for n in tests)
        assert properties < len(tests)
        kinds[properties] += 1
    assert kinds == {0: 6, 1: 1}
    print("Python C4_prop F2P by confirmed property count", kinds)


def read_csv(path):
    # Normalize Git checkout line endings inside multiline CSV fields too.
    with path.open(encoding="utf-8-sig", newline=None) as fh:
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
        snippet = a["test_code_snippet"]
        assert snippet in parent["test_code"]
        case = cases.setdefault(iid, {"repo": parent["repo"], "evidence": []})
        case["evidence"].append({
            "audit_id": a["audit_id"], "test": a["test_name"], "snippet": snippet,
            "parent": parent["condition"], "buggy": parent["buggy_status"], "fixed": parent["fixed_status"],
            "failure_text": excerpt, "child": child, "decision": k["final_verdict"],
            "spec_quote": k["raw_spec_quote"], "verified": k["quote_verified"] == "True",
            "filtered_outcome": analysis.failure_mode(filtered),
        })
    assert len(cases) == 4 and sum(len(c["evidence"]) for c in cases.values()) == len(selections)
    path = OUT / "case_studies.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == cases
    else:
        path.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")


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
    inputs = {t["instance_id"]: t for t in run_eval.load_tasks(Path("bench/data"), ["typescript"], None)}
    assert inputs.keys() == {i for i, t in tasks.items() if t["C1"]["language"] == "typescript"}
    verify_context(tasks, inputs)
    verify_validation(tasks, inputs)
    verify_alerts(tasks)
    verify_decisions(tasks)
    verify_discovery(tasks)
    verify_properties(tasks)
    extract_cases(tasks)
    print("Frozen records, summaries, failure counts, paired tests and case evidence verified.")


if __name__ == "__main__":
    main()
