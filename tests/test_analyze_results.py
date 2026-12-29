"""Unit and integration tests for bench/analyze_results.py."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import analyze_results as ar  # noqa: E402


def _make_record(
    iid: str,
    repo: str,
    condition: str,
    *,
    eval_status: str = "ok",
    buggy_status: str = "pass",
    fixed_status: str = "pass",
    prompt_tokens: int = 1000,
    completion_tokens: int = 200,
    filter_prompt_tokens: int = 0,
    filter_completion_tokens: int = 0,
    test_code: str = "",
    buggy_out: str = "",
    judge_details: list[dict] | None = None,
    error: str = "",
    language: str = "python",
) -> dict:
    f2p = (buggy_status == "fail" and fixed_status == "pass") if eval_status == "ok" else None
    p2f = (fixed_status == "fail") if eval_status == "ok" else None
    details = judge_details or []
    return {
        "instance_id": iid,
        "repo": repo,
        "language": language,
        "mode": "live",
        "model": "test-model",
        "condition": condition,
        "condition_label": condition,
        "eval_status": eval_status,
        "buggy_status": buggy_status,
        "fixed_status": fixed_status,
        "f2p_catch": f2p,
        "p2f_false_positive": p2f,
        "n_failing_tests": len(details),
        "n_confirmed_tests": sum(1 for jd in details if jd.get("final_verdict") == "CONFIRMED_BUG"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "filter_prompt_tokens": filter_prompt_tokens,
        "filter_completion_tokens": filter_completion_tokens,
        "token_cost_usd": 0.0,
        "runtime_s": 1.5,
        "schema_valid": True,
        "leak_check_passed": True,
        "test_code": test_code,
        "buggy_out": buggy_out,
        "judge_details": details,
        "error": error,
    }


def _write_synthetic_logs(logs_dir: Path) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    # Task 1: Suite rescue (C3 failed on fixed, C4_prop dropped bad test and achieved true F2P).
    t1 = [
        _make_record("org__repo-1", "org/repo", "C1", buggy_status="fail", fixed_status="fail", prompt_tokens=4000),
        _make_record("org__repo-1", "org/repo", "C2", buggy_status="fail", fixed_status="pass", prompt_tokens=1500),
        _make_record(
            "org__repo-1",
            "org/repo",
            "C3",
            buggy_status="fail",
            fixed_status="fail",
            prompt_tokens=1600,
            test_code="def test_good():\n    assert 1 == 2\n\ndef test_bad():\n    assert 0 == 1\n",
            buggy_out="___ test_good ___\nAssertionError: 1 != 2\n___ test_bad ___\nAssertionError: 0 != 1\n",
        ),
        _make_record(
            "org__repo-1",
            "org/repo",
            "C4_c1",
            buggy_status="fail",
            fixed_status="fail",
            prompt_tokens=4500,
            filter_prompt_tokens=500,
            judge_details=[
                {
                    "test_name": "test_c1",
                    "symbol": "foo",
                    "raw_verdict": "CONFIRMED_BUG",
                    "raw_spec_quote": "must do X",
                    "quote_verified": True,
                    "final_verdict": "CONFIRMED_BUG",
                    "drop_reason": "",
                }
            ],
        ),
        _make_record(
            "org__repo-1",
            "org/repo",
            "C4_unit",
            buggy_status="fail",
            fixed_status="pass",
            prompt_tokens=2000,
            filter_prompt_tokens=500,
            judge_details=[
                {
                    "test_name": "test_u",
                    "symbol": "foo",
                    "raw_verdict": "CONFIRMED_BUG",
                    "raw_spec_quote": "must do X",
                    "quote_verified": True,
                    "final_verdict": "CONFIRMED_BUG",
                    "drop_reason": "",
                }
            ],
        ),
        # Write an older stale C4_prop line first to test latest-record deduplication.
        _make_record("org__repo-1", "org/repo", "C4_prop", buggy_status="pass", fixed_status="pass", prompt_tokens=99999),
        _make_record(
            "org__repo-1",
            "org/repo",
            "C4_prop",
            buggy_status="fail",
            fixed_status="pass",
            prompt_tokens=2200,
            filter_prompt_tokens=600,
            judge_details=[
                {
                    "test_name": "test_good",
                    "symbol": "foo",
                    "raw_verdict": "CONFIRMED_BUG",
                    "raw_spec_quote": "must do X",
                    "quote_verified": True,
                    "final_verdict": "CONFIRMED_BUG",
                    "drop_reason": "",
                },
                {
                    "test_name": "test_bad",
                    "symbol": "foo",
                    "raw_verdict": "TEST_ERROR",
                    "raw_spec_quote": "",
                    "quote_verified": False,
                    "final_verdict": "TEST_ERROR",
                    "drop_reason": "judge_said_TEST_ERROR",
                },
            ],
        ),
    ]
    # Task 2: C1 & C4_c1 error excluded; C4_prop drops ambiguous test (no leak of test_code in child).
    t2 = [
        _make_record("org__other-2", "org/other", "C1", eval_status="error", prompt_tokens=50000, error="timeout"),
        _make_record("org__other-2", "org/other", "C2", buggy_status="pass", fixed_status="fail", prompt_tokens=1200),
        _make_record(
            "org__other-2",
            "org/other",
            "C3",
            buggy_status="pass",
            fixed_status="fail",
            prompt_tokens=1300,
            test_code="def test_ambig():\n    assert False\n",
            buggy_out="___ test_ambig ___\nAssertionError\n",
        ),
        _make_record("org__other-2", "org/other", "C4_c1", eval_status="error", prompt_tokens=0, error="no C1"),
        _make_record("org__other-2", "org/other", "C4_unit", buggy_status="pass", fixed_status="pass", prompt_tokens=1700, filter_prompt_tokens=500),
        _make_record(
            "org__other-2",
            "org/other",
            "C4_prop",
            buggy_status="pass",
            fixed_status="pass",
            prompt_tokens=1800,
            filter_prompt_tokens=500,
            test_code="",
            buggy_out="",
            judge_details=[
                {
                    "test_name": "test_ambig",
                    "symbol": "bar",
                    "raw_verdict": "AMBIGUOUS_SPEC",
                    "raw_spec_quote": "",
                    "quote_verified": False,
                    "final_verdict": "AMBIGUOUS_SPEC",
                    "drop_reason": "judge_said_AMBIGUOUS_SPEC",
                }
            ],
        ),
    ]
    (logs_dir / "org__repo-1.jsonl").write_text("\n".join(json.dumps(r) for r in t1) + "\n", encoding="utf-8")
    (logs_dir / "org__other-2.jsonl").write_text("\n".join(json.dumps(r) for r in t2) + "\n", encoding="utf-8")


class AnalyzeResultsTests(unittest.TestCase):
    def test_exact_mcnemar_and_wilson_math(self) -> None:
        self.assertAlmostEqual(ar.exact_mcnemar_test(12, 0), 2 / 4096, places=12)
        self.assertAlmostEqual(ar.exact_mcnemar_test(0, 12), 2 / 4096, places=12)
        self.assertEqual(ar.exact_mcnemar_test(0, 0), 1.0)
        self.assertEqual(ar.exact_mcnemar_test(5, 5), 1.0)
        self.assertAlmostEqual(ar.exact_mcnemar_test(6, 1), 0.125, places=12)
        # Large discordant sum exercises log-space path without overflow.
        p_large = ar.exact_mcnemar_test(620, 580)
        self.assertGreater(p_large, 0.0)
        self.assertLess(p_large, 1.0)

        self.assertEqual(ar.wilson_ci(0, 0), (None, None))
        lo1, hi1 = ar.wilson_ci(8, 21)
        lo2, hi2 = ar.wilson_ci(13, 21)
        assert lo1 is not None and hi1 is not None and lo2 is not None and hi2 is not None
        self.assertAlmostEqual(lo1, 1.0 - hi2, places=12)
        self.assertAlmostEqual(hi1, 1.0 - lo2, places=12)
        self.assertLess(lo1, 8 / 21)
        self.assertGreater(hi1, 8 / 21)

        adj = ar.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.2})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["b"], 0.08)
        self.assertAlmostEqual(adj["c"], 0.20)

    def test_end_to_end_synthetic_logs_and_blinding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "logs"
            out_dir = Path(tmp) / "paper"
            _write_synthetic_logs(logs_dir)

            bundle = ar.analyze(
                logs_dir,
                out_dir,
                audit_seed=7,
                price_input_per_1m=1.0,
                price_output_per_1m=2.0,
            )

            # Deduplication kept latest C4_prop record (not 99999 tokens).
            self.assertEqual(bundle["conditions"]["C4_prop"]["total_prompt_tokens_eval"], 4000)
            # Errored C1 task excluded from evaluated token totals.
            self.assertEqual(bundle["conditions"]["C1"]["n_evaluated"], 1)
            self.assertEqual(bundle["conditions"]["C1"]["total_prompt_tokens_eval"], 4000)
            self.assertEqual(bundle["meta"]["n_common_evaluated"], 1)
            # Suite-Rescue detection.
            rescues = bundle["suite_rescues"]["C3_to_C4_prop"]
            self.assertEqual([r["instance_id"] for r in rescues], ["org__repo-1"])
            self.assertEqual(len(rescues[0]["kept_tests"]), 1)
            self.assertEqual(len(rescues[0]["dropped_tests"]), 1)
            # C4_c1 vs C4_prop classification.
            counts = bundle["c4_c1_vs_c4_prop"]["counts"]
            self.assertEqual(counts["c4_prop_only_f2p_c4_c1_fp"], 1)
            self.assertEqual(counts["error_excluded"], 1)
            # Per-repo breakdown.
            self.assertEqual({r["repo"] for r in bundle["per_repo"]}, {"org/repo", "org/other"})
            # Projected cost computed.
            self.assertGreater(bundle["conditions"]["C4_prop"]["projected_cost_usd_eval"], 0.0)

            # Verify blinded CSV leaks no verdicts/condition/fixed status and inherits parent test snippet.
            with (out_dir / "audit_sample.csv").open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fields = reader.fieldnames or []
                rows = list(reader)
            forbidden = {
                "condition",
                "condition_label",
                "raw_verdict",
                "final_verdict",
                "raw_spec_quote",
                "quote_verified",
                "drop_reason",
                "parent_fixed_status",
                "c4_f2p_catch",
                "c4_p2f_false_positive",
            }
            self.assertTrue(forbidden.isdisjoint(fields))
            self.assertEqual(len(rows), 5)
            ambig_row = next(r for r in rows if r["test_name"] == "test_ambig")
            self.assertIn("def test_ambig()", ambig_row["test_code_snippet"])
            self.assertIn("AssertionError", ambig_row["buggy_failure_excerpt"])

            with (out_dir / "audit_key.csv").open(encoding="utf-8", newline="") as fh:
                key_rows = list(csv.DictReader(fh))
            self.assertEqual([r["audit_id"] for r in rows], [r["audit_id"] for r in key_rows])

            # Deterministic stratified sampling.
            out_dir2 = Path(tmp) / "paper2"
            meta2 = ar.analyze(logs_dir, out_dir2, audit_seed=7, audit_size=3, skip_plots=True)
            self.assertEqual(meta2["audit"]["n_sampled"], 3)
            self.assertEqual(len(meta2["audit"]["verdict_counts_in_sample"]), 3)

            # LaTeX sanity checks (balanced tabular env & uniform column count).
            tex = (out_dir / "table_main.tex").read_text(encoding="utf-8")
            self.assertIn(r"\begin{tabular}{lccrccccrrr}", tex)
            self.assertIn(r"\end{tabular}", tex)
            data_lines = [ln for ln in tex.splitlines() if ln.strip().endswith(r"\\")]
            self.assertEqual(len(data_lines), 7)  # 1 header + 6 rows
            for ln in data_lines:
                self.assertEqual(ln.count("&"), 10)

            # Verify PDF and PNG plot files exist with valid magic headers.
            for stem in ("fig_2x3_ablation", "fig_precision_recall_tokens"):
                pdf_bytes = (out_dir / f"{stem}.pdf").read_bytes()
                png_bytes = (out_dir / f"{stem}.png").read_bytes()
                self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                self.assertTrue(png_bytes.startswith(b"\x89PNG"))


class MergedAnalysisTests(unittest.TestCase):
    def test_corrected_and_exact_mcnemar(self):
        test = ar._mcnemar([(True, False)] * 6 + [(False, True), (False, False)])
        self.assertEqual((test["n"], test["a_only"], test["b_only"]), (8, 6, 1))
        self.assertAlmostEqual(test["p_exact"], 0.125)
        self.assertAlmostEqual(test["chi2_cc"], 16 / 7)
        self.assertAlmostEqual(test["p_cc"], 0.1305700181)
        tied = ar._mcnemar([(True, False), (False, True)])
        self.assertEqual((tied["p_exact"], tied["p_cc"]), (1, 1))
        self.assertEqual(ar._mcnemar([(True, True)])["p_exact"], 1)
        self.assertIsNone(ar._mcnemar([])["p_exact"])

    def test_paired_bootstrap_and_precision_denominators(self):
        # A flags tasks 1 and 2. B flags only task 1. Task 3 is not a pair.
        tasks = {
            "1": {"C1": _make_record("1", "p", "C1", buggy_status="fail"),
                  "C2": _make_record("1", "p", "C2", fixed_status="fail")},
            "2": {"C1": _make_record("2", "p", "C1", fixed_status="fail"),
                  "C2": _make_record("2", "p", "C2")},
            "3": {"C1": _make_record("3", "p", "C1", eval_status="error"),
                  "C2": _make_record("3", "p", "C2", buggy_status="fail")},
            "4": {"C2": _make_record("4", "p", "C2")},
        }
        pair = ar.paired_comparison(tasks, "C1", "C2")
        self.assertEqual(pair, ar.paired_comparison(dict(reversed(tasks.items())), "C1", "C2"))
        self.assertEqual(pair["n_paired"], 2)
        self.assertEqual(pair["f2p"]["valid_resamples"], 10_000)
        self.assertEqual(pair["f2p"]["ci95"], [-1, 0])
        self.assertEqual(pair["p2f"]["ci95"], [-1, 1])
        prec = pair["precision"]
        self.assertEqual(prec["delta_b_minus_a"], -0.5)
        self.assertEqual(prec["ci95"], [-1, -0.5])
        self.assertTrue(7000 < prec["valid_resamples"] < 8000)
        self.assertEqual(prec["mcnemar"]["n"], 1)
        self.assertEqual(prec["mcnemar"]["a_only"], 1)
        missing = ar.paired_comparison(tasks, "C1", "C3")
        self.assertEqual(missing["n_paired"], 0)
        self.assertIsNone(missing["p2f"]["delta_b_minus_a"])
        identical = ar.paired_comparison(tasks, "C1", "C1", resamples=500)
        for metric in ar.METRICS:
            self.assertEqual(identical[metric]["ci95"], [0, 0])

    def test_diagnostic_precedence(self):
        cases = [
            ({"error": "LLM HTTP 429", "test_syntax_ok": False}, "quota_429"),
            ({"error": "C1 did not complete cleanly; skipping C4_c1 filter."}, "parent_skipped"),
            ({"error": "ModuleNotFoundError: no module named foo"}, "sandbox_import_crash"),
            ({"error": "SyntaxError: invalid syntax"}, "syntax_error"),
            ({"error": "unknown API failure"}, "other"),
        ]
        for fields, expected in cases:
            with self.subTest(fields=fields):
                self.assertEqual(ar.failure_mode(dict(eval_status="error", **fields)), expected)
        fp = _make_record("1", "p", "C1", fixed_status="fail")
        self.assertEqual(ar.failure_mode(fp), "false_positive_p2f")
        for output, diagnostic in (("Error: Failed to resolve import 'x'", "sandbox_import_crash"),
                                   ("SyntaxError: Unexpected token", "syntax_error")):
            scored = dict(fp, fixed_out=output)
            self.assertEqual(ar.failure_mode(scored), "false_positive_p2f")
            summary = ar._paper_summary({"1": {"C1": scored}}, "C1")
            self.assertEqual(summary["evaluated_diagnostics"], {diagnostic: 1})
            self.assertEqual(summary["failure_modes"]["false_positive_p2f"], summary["p2f_count"])
        catch = _make_record("1", "p", "C2", buggy_status="fail", buggy_out="OperationalError: SQL syntax error")
        self.assertEqual(ar.failure_mode(catch), "true_f2p")
        self.assertEqual(ar.failure_mode(_make_record("1", "p", "C3")), "pass_both")

    def _merged_fixture(self, root):
        folder = root / "logs/merged"
        folder.mkdir(parents=True)
        with (folder / "all_records.jsonl").open("w", encoding="utf-8") as fh:
            for i, lang in enumerate(("python", "typescript")):
                for cond in ar.ALL_CONDITIONS:
                    rec = _make_record(str(i), "foo/a_b&c" if not i else "foo/bar", cond,
                                       language=lang, buggy_status="fail",
                                       eval_status="error" if i else "ok",
                                       error="HTTP 429" if i else "")
                    rec["token_cost_usd"] = 0.003 if i else 0.001
                    fh.write(json.dumps(rec) + "\n")
        with (root / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["scope", "language", "repo", "condition", "n_tasks", "n_evaluated",
                             "f2p_rate", "p2f_rate", "precision", "avg_token_cost_usd"])
            for cond in ar.ALL_CONDITIONS:
                writer.writerow(["combined", "all", "all", cond + "_label", 2, 1, 1, 0, 1, 0.002])

    def test_merged_cli_tables_and_fallback_charts(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "paper"
            self._merged_fixture(root)
            with patch.dict(sys.modules, {"matplotlib.figure": None, "scipy.stats": None}):
                self.assertEqual(ar.main(["--input", tmp, "--out", str(out)]), 0)
            report = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(report["resamples"], 10_000)
            combined, py, ts, repo1, repo2 = report["groups"]
            self.assertEqual([py["language"], ts["language"]], ["python", "typescript"])
            self.assertEqual({repo1["repo"], repo2["repo"]}, {"foo/a_b&c", "foo/bar"})
            self.assertEqual(combined["conditions"]["C1"]["avg_token_cost_usd"], 0.002)
            self.assertIsNone(ts["conditions"]["C1"]["precision"])
            self.assertEqual(ts["comparisons"][0]["precision"]["ci95"], [None, None])
            self.assertEqual([(c["a"], c["b"]) for c in combined["comparisons"]], list(ar.PAPER_PAIRS))
            self.assertEqual(len(combined["comparisons"]), 7)
            sig = (out / "significance_table.tex").read_text(encoding="utf-8")
            for group in ("Combined", "Python", "TypeScript"):
                self.assertIn(group + r" & C1 & C4\_c1 & F2P", sig)
            with (out / "failure_modes.csv").open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 30)
            self.assertEqual(rows[0]["quota_429"], "1")
            for r in rows:
                self.assertEqual(sum(int(r[k]) for k in ar.FAILURE_MODES), int(r["n_tasks"]))
            for stem in ("main_2x3", "repo_breakdown", "significance"):
                tex = (out / f"{stem}_table.tex").read_text(encoding="utf-8")
                self.assertIn(r"\begin{tabular}", tex)
                self.assertIn(r"\end{table*}", tex)
                self.assertEqual(tex.count("{"), tex.count("}"))
                if stem == "repo_breakdown":
                    self.assertIn(r"foo/a\_b\&c", tex)
            for stem in ("precision_f2p_pareto", "cost_vs_precision"):
                pdf = (out / f"{stem}.pdf").read_bytes()
                self.assertTrue(pdf.startswith(b"%PDF-") and pdf.endswith(b"%%EOF\n"))
                self.assertTrue((out / f"{stem}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_skipped_child_has_zero_usage_and_no_evaluated_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._merged_fixture(root)
            path = root / "logs/merged/all_records.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            child = next(r for r in rows if r["instance_id"] == "1" and r["condition"] == "C4_c1")
            child.update(error="C1 did not complete cleanly; skipping C4_c1 filter.",
                         prompt_tokens=0, completion_tokens=0, token_cost_usd=0)
            summary = root / "summary.csv"
            summary.write_text(summary.read_text().replace("C4_c1_label,2,1,1,0,1,0.002",
                                                          "C4_c1_label,2,1,1,0,1,0.0005"))
            path.write_text("\n".join(map(json.dumps, rows)))
            report = ar.analyze_merged(root, root / "out", resamples=5, skip_plots=True)
            result = report["groups"][0]["conditions"]["C4_c1"]
            self.assertEqual(result["avg_total_tokens_eval"], 1200)
            self.assertEqual(result["avg_token_cost_usd"], 0.0005)
            self.assertEqual(result["avg_cost_including_failed_parents_usd"], 0.002)
            self.assertEqual(result["failure_modes"]["parent_skipped"], 1)
            child["prompt_tokens"] = 1
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "Inconsistent prompt_tokens"):
                ar.analyze_merged(root, root / "out", resamples=5, skip_plots=True)

    def test_empty_judgments_are_distinct_from_skips(self):
        child = _make_record("1", "p", "C4_c1", filter_prompt_tokens=20)
        result = ar._paper_summary({"1": {"C4_c1": child}}, "C4_c1")
        self.assertEqual(result["judge_usage_without_cases"], ["1"])
        self.assertEqual(result["failure_modes"]["pass_both"], 1)
        self.assertEqual(result["failure_modes"]["parent_skipped"], 0)

    def test_rejects_stale_summary_and_duplicate_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._merged_fixture(root)
            summary = root / "summary.csv"
            summary.write_text(summary.read_text().replace("C1_label,2,", "C1_label,3,"))
            with self.assertRaisesRegex(ValueError, "summary.csv mismatch"):
                ar.analyze_merged(root, root / "out", resamples=10)
            path = root / "logs/merged/all_records.jsonl"
            path.write_text(path.read_text() * 2)
            with self.assertRaisesRegex(ValueError, "duplicate condition"):
                ar.analyze_merged(root, root / "out", resamples=10)

    def test_pareto_frontier(self):
        from bench.paper_figures import frontier

        points = {"a": (1, 5), "b": (2, 5), "c": (2, 4), "d": (3, 3), "e": (3, 3)}
        self.assertEqual(frontier(points), [(2, 5), (3, 3)])


if __name__ == "__main__":
    unittest.main()
