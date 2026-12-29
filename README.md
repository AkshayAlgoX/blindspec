# BlindSpec

**Catch spec violations in pull requests without showing the LLM your implementation.**

BlindSpec strips every function and method body from changed `.py`, `.ts`, and `.tsx` files using `tree-sitter`, generates Hypothesis / `fast-check` property-based tests strictly from the PR/issue spec and masked signatures, runs them in a subprocess, and filters every failure through a Spec-Ambiguity Judge that requires a **verbatim sentence quote** from the spec or docstring. Unproven failures are dropped before a single PR comment is posted.

By default, BlindSpec runs **`C4_prop`** (`--mode property` + Spec-Ambiguity Filter).

## Frozen benchmark results

The [live run](bench/gha_final/summary.csv) contains 100 issues across 15 repositories, split evenly between Python and TypeScript. All six conditions used `gemini-3.5-flash-lite`. The 600 records include errors and skips, with zero remaining HTTP 429 errors.

A **catch (F2P)** fails on the buggy revision and passes on the fixed revision. A **false alarm (P2F)** fails on the fixed revision, even if it also failed on the buggy one. Both rates use evaluated tasks. Precision is catches divided by catches plus false alarms. Suppressed reports contribute to the evaluated denominator only.

| Condition | Generation | Filter | Evaluated | F2P | P2F | Precision | Mean tokens | USD/1k |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1` | Code-aware unit | No | 93/100 | 35.5% (33/93) | 46.2% (43/93) | 43.4% (33/76) | 19,246 | 6.517 |
| `C2` | Blind unit | No | 96/100 | 18.8% (18/96) | 42.7% (41/96) | 30.5% (18/59) | 8,478 | 3.279 |
| `C3` | Blind unit + properties | No | 95/100 | 14.7% (14/95) | 49.5% (47/95) | 23.0% (14/61) | 9,052 | 4.231 |
| `C4_c1` | Code-aware unit | Yes | 93/100 | 22.6% (21/93) | 16.1% (15/93) | 58.3% (21/36) | 25,694 | 8.041 |
| `C4_unit` | Blind unit | Yes | 96/100 | 14.6% (14/96) | 6.2% (6/96) | 70.0% (14/20) | 13,658 | 4.663 |
| `C4_prop` | Blind unit + properties | Yes | 95/100 | 9.5% (9/95) | 10.5% (10/95) | 47.4% (9/19) | 12,997 | 4.772 |

- **Most catches** came from code-aware C1. Filtering C1 reduced false alarms from 43 to 15 while catches fell from 33 to 21.
- **Highest pooled precision** came from `C4_unit`. It caught 13/49 evaluated Python issues and only 1/47 TypeScript issues. In TypeScript, `C4_c1` caught 10/45 with five false alarms, compared with 13 catches and 20 false alarms for C1.
- **Property prompts** produced fewer pooled catches than blind unit prompts. Filtering C3 rescued three suites and lost eight catches. The CLI default remains `C4_prop`.
- **Accounting** uses prompt plus completion tokens per evaluated task, including repairs and any judge usage. USD/1k is logged cost per 1,000 assigned tasks including errors. Completed C4 rows include their parent's usage. The 16 skipped children logged zero, with failed generation charged only to the parent. Do not sum columns to estimate run cost.
- **Test discovery** also affected filtering. Eleven Django C1 suites had no recognized cases for the judge despite buggy-side failures. Their children consumed judge tokens and suppressed four catches and seven false alarms.

See the [paper](paper/main.pdf), [statistical report](paper/stats_report.md), [paired comparisons](paper/generated/analysis.json) and [failure counts](paper/generated/failure_modes.csv). The [blinded audit](paper/audit_sample.csv) contains 214 unlabeled judgments. Keep the key and unblinded case evidence away from raters.

### Reproduce from the frozen logs

Run from the repository root in PowerShell with the project environment and Matplotlib/NumPy installed. These commands read saved records only. The second command regenerates the audit CSVs, so save any future human labels separately first.

```powershell
.venv\Scripts\python.exe bench/analyze_results.py --input bench/gha_final --out-dir paper/generated --mode live
.venv\Scripts\python.exe bench/analyze_results.py --logs-dir bench/gha_final/logs/merged/tasks --out-dir paper --mode live
.venv\Scripts\python.exe bench/verify_paper.py
.venv\Scripts\pytest.exe -q
```

The verifier reconciles both log formats and both analysis outputs, checks paired exact p-values and extracts [case evidence](paper/generated/case_studies.json). With a TeX Live installation on PATH, build the manuscript separately.

```powershell
Push-Location paper
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
Pop-Location
```

## Drop-In GitHub Action

```yaml
on: [pull_request]
permissions:
  contents: read
  pull-requests: read
  issues: write
jobs:
  blindspec:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: ./ # Replace with <owner>/blindspec@v1 after Marketplace publish
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
```

Also supports `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` (auto-detected, or set `BLINDSPEC_PROVIDER` / `BLINDSPEC_MODEL`). Optional `with:` inputs: `mode` (`property` default, or `unit`), `dry-run`, `pr-number`, `repository`, and `github-token`.

## Example from the frozen run

In `django__django-13670` (audit A158), the blind unit test checked the two-digit year for 123 with `assert df1.y() == '23'`. The buggy revision reported `assert '3' == '23'`. The fixed revision passed. The filter retained the test after verifying the quote “dateformat.y() doesn't support years < 1000.” Both C2 and `C4_unit` scored F2P.

## Local CLI

```bash
# Mask and validate contracts locally without calling an LLM
python src/cli.py --local-diff HEAD~1..HEAD --dry-run

# Run full C4_prop verification against a local diff (default: --mode property)
export GEMINI_API_KEY="..."
python src/cli.py --local-diff main...HEAD --spec "Discount must never exceed 50%."

# Switch to unit-only mode (still runs Spec-Ambiguity Filter, i.e. C4_unit)
python src/cli.py --local-diff main...HEAD --mode unit --spec-file spec.md
```

Exit codes: `0` (no confirmed bugs), `1` (at least one `CONFIRMED_BUG`), `2` (configuration, I/O, API, or schema error).

## License

[MIT](LICENSE)
