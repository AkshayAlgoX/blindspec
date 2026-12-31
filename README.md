# BlindSpec

**Can a generated test pass the benchmark without reaching the bug?**

[A SymPy test failed on an undefined name](https://akshayalgox.github.io/blindspec/#C2/sympy__sympy-13877) before it reached the regression check. [A Django test exposed a missing digit](https://akshayalgox.github.io/blindspec/#C2/django__django-13670). Both earned the same fail-to-pass score. You can inspect the generated code and both execution logs for each case.

BlindSpec compares three prompting pipelines on **100 known-bug issues across 15 repositories**. Code-aware suites distinguished the revisions on **33 of 93** evaluated issues. Filtering reduced fixed-side failures from **43 to 15** and fail-to-pass results from **33 to 21**.

[Explore all 100 issues](https://akshayalgox.github.io/blindspec/) · [Watch the 60-second video](https://akshayalgox.github.io/blindspec/blindspec-demo.mp4) · [Read the paper](paper/main.pdf) · [Inspect frozen records](bench/gha_final/)

[![BlindSpec dashboard comparing the same 100 issues before and after review](docs/explorer.png)](https://akshayalgox.github.io/blindspec/)

Each square represents one issue. Select a square to inspect it. On a phone, switch between **Before** and **After**. Try **Body-masked → TypeScript**, then check **Exclude MUI #35477** to see why the only fail-to-pass result disappears. In **Flow**, select a ribbon to list the corresponding issues and export them as CSV.

For offline use, [download the explorer and video](https://github.com/AkshayAlgoX/blindspec/raw/refs/heads/main/docs/blindspec-explorer.zip), extract the ZIP and open `index.html`.

## How BlindSpec works

```mermaid
flowchart LR
    I["Issue + reference change"] --> L["Localize files and symbols"]
    L --> A["C1 · Buggy source"]
    L --> M["Mask function bodies"]
    M --> B["C2 · Unit prompt"]
    M --> C["C3 · Unit + property prompt"]
    A --> T["Validate generated suite"]
    B --> T
    C --> T
    T --> R["Run on buggy and fixed revisions"]
    R --> S["Score original suite"]
    R --> F["Review buggy-side failures"]
    F --> U["Score filtered child"]
```

BlindSpec uses `tree-sitter` to mask function and method bodies in changed Python, TypeScript and TSX files. It can request ordinary tests and Hypothesis or `fast-check` properties. The benchmark uses **body-masked, reference-localized prompting** for `C2` and `C3`. This experimental context-reduction policy provides **no confidentiality boundary**. Issue text, executable module code, reference-derived file and symbol hints, and repair diagnostics can expose implementation details to the model. Review inputs before using a hosted provider.

By default, BlindSpec runs **`C4_prop`** (`--mode property` plus the Spec-Ambiguity Filter). The judge reviews failures and a deterministic check looks for a supporting quote in the specification or retained documentation. A matching quote establishes where the text came from. It cannot prove an assertion follows from it.

<details>
<summary>How does the composite filter decide what to report?</summary>

```mermaid
flowchart TD
    A{Parent evaluated?} -->|No| B[Skip child]
    A -->|Yes| C{Buggy side failed?}
    C -->|No| D[Suppress report]
    C -->|Yes| E[Discover Python cases or TypeScript suite]
    E -->|No cases| D
    E -->|Cases found| F[Judge against issue and retained documentation]
    F --> G{Any confirmations with verified quotes?}
    G -->|No| D
    G -->|Python| H[Rerun retained named tests on both revisions]
    G -->|TypeScript| I[Retain whole suite]
    H --> J[Score filtered outcome]
    I --> J
```

Pass/pass includes suppressed reports. The benchmark measures the full policy, including discovery failures. A quote alone cannot establish a reproduction.

</details>

## Frozen benchmark results

The [live run](bench/gha_final/summary.csv) contains 100 issues across 15 repositories, split evenly between Python and TypeScript. All six conditions used `gemini-3.5-flash-lite`. The 600 records include errors and skips, with zero remaining HTTP 429 errors. When merging duplicate records, `bench/merge_shards.py` prefers successful evaluations over errors, then later timestamps.

A **catch (F2P)** is a suite that fails on the buggy revision and passes on the fix. This measures revision discrimination. For example, `sympy__sympy-13877` scored F2P in `C2` because `NameError: name 'S' is not defined` stopped the buggy run before the regression check. A **false alarm (P2F)** fails on the fixed revision, including failures on both revisions. Both rates use evaluated tasks. Retrospective precision is `F2P / (F2P + P2F)`. Suppressed reports contribute only to the evaluated denominator. All tasks are known-bug issues, so these rates cannot predict false alerts on defect-free PRs.

| Condition | Generation | Filter | Evaluated | F2P | P2F | Precision | Mean tokens | USD/1k |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1` | Code-aware unit | No | 93/100 | 35.5% (33/93) | 46.2% (43/93) | 43.4% (33/76) | 19,246 | 6.517 |
| `C2` | Body-masked unit | No | 96/100 | 18.8% (18/96) | 42.7% (41/96) | 30.5% (18/59) | 8,478 | 3.279 |
| `C3` | Body-masked unit + properties | No | 95/100 | 14.7% (14/95) | 49.5% (47/95) | 23.0% (14/61) | 9,052 | 4.231 |
| `C4_c1` | Code-aware unit | Yes | 93/100 | 22.6% (21/93) | 16.1% (15/93) | 58.3% (21/36) | 25,694 | 8.041 |
| `C4_unit` | Body-masked unit | Yes | 96/100 | 14.6% (14/96) | 6.2% (6/96) | 70.0% (14/20) | 13,658 | 4.663 |
| `C4_prop` | Body-masked unit + properties | Yes | 95/100 | 9.5% (9/95) | 10.5% (10/95) | 47.4% (9/19) | 12,997 | 4.772 |

- **Revision discrimination** was highest for `C1` at 33/93. Filtering reduced F2P from 33 to 21 and P2F from 43 to 15. Three P2F suites failed only on the fix, one per generator. Buggy-side failures were 75, 58 and 60 for `C1`, `C2` and `C3`, versus retrospective totals of 76, 59 and 61. `C1` buggy-side alert precision was 33/75 (44.0%).
- **Highest observed pooled precision** was 14/20 for `C4_unit`, with F2P on 13/49 Python and 1/47 TypeScript tasks. Its paired advantage over `C4_c1` was 11.3 percentage points (95% CI −16.4 to 38.5), leaving superiority uncertain. On TypeScript, `C4_c1` reduced P2F from 20 to five and F2P from 13/45 to 10/45 (−6.7 points, 95% CI −15.6 to 0.0). The interval permits a meaningful decline.
- **Property prompts** regenerated whole suites. On 95 paired tasks, `C2`-only/`C3`-only outcomes were 8/5 for F2P (exact p = 0.5811) and 14/20 for P2F (p = 0.3915). Filtering `C3` rescued three suites and lost eight catches. Six of seven Python `C4_prop` catches retained only ordinary tests among named confirmations. The seventh mixed ordinary tests and a Hypothesis property. These data cannot isolate the contribution of properties.
- **Gemini token and USD estimates** use logged prompt and candidate tokens per evaluated task, including repairs and any judge usage. USD/1k estimates cost at configured rates per 1,000 assigned tasks including errors. Completed C4 rows include their parent's usage. The 16 skipped children logged zero, with failed generation charged only to the parent. Do not sum columns to estimate run cost.

### Context and validation checks

`C1` versus `C2` compares complete prompting pipelines, including different instructions and repair paths. Repository mix, framework and runner behavior also differ between language samples. The leakage audit is circular for masking errors because it exempts patch lines already present in the masked source. It also exempts issue text. The logs count repairs on 25 `C1`, seven `C2` and ten `C3` tasks but omit the intermediate feedback, which can include diagnostics from either revision.

- `mui__material-ui-35477` included a proposed solution diff in the issue description. It was the sole TypeScript F2P for `C2` and `C4_unit`. Excluding it takes each from 1/47 to 0/46.
- `mui__material-ui-33040` retained 4,635 of 4,672 characters after masking, including executable module-level `generateUtilityClasses` code.
- `mui__material-ui-29898` scored F2P for `C1` and `C4_c1`. The reversed unified-diff fallback exposed the reference fix as deleted lines. Excluding both `29898` and `35477` leaves TypeScript F2P at `C1` 11/43, `C4_c1` 8/43, `C2` 0/46 and `C4_unit` 0/46. The latter two already excluded `29898` as unevaluated.

All nine tree-sitter rejections (`mui__material-ui-26460`, `35088`, `35410` ×3, `36056` ×2, `37141`, `38182`) parse cleanly under the TSX grammar the sandbox would select. They remain excluded for a validation-pipeline grammar mismatch. Execution outcomes are unknown. The sole runtime script-fixture syntax failure was `vuejs__core-8535` in `C3`, a scored P2F.

### What the composite filter removed

The 214 decisions include 84 confirmations with accepted quotes, ten with rejected quotes across eight parent suites (six F2P and two P2F), 59 test errors, 56 ambiguous specifications, four missing responses and one malformed verdict (`CONFIRMBED_BUG` on `mui__material-ui-34478`). Of the 15 TypeScript P2F outcomes removed by `C4_c1`, 11 were judged test errors and three ambiguous. One passed on the buggy side. **Zero** were removed by deterministic quote rejection. The results apply to the composite filtering policy. The incremental value of quotation enforcement remains unestablished.

Eleven Django `C1` suites failed on the buggy revision but yielded no recognized cases. The filter suppressed four F2P and seven P2F outcomes in those suites. Failed discovery thus accounted for seven of the 13 Python P2F removals. Excluding those suites leaves 37 paired Python evaluations. From `C1` to `C4_c1`, F2P falls from 16 to 11 (exact p = 0.125) and P2F from 16 to 10 (exact p = 0.03125). All sensitivity checks leave frozen v1 scores unchanged.

See the [paper](paper/main.pdf), [statistical report](paper/stats_report.md), [paired comparisons](paper/generated/analysis.json) and [failure counts](paper/generated/failure_modes.csv). The [blinded audit](paper/audit_sample.csv) contains 214 unlabeled judgments. Keep the key and unblinded case evidence away from raters.

### Rebuild the dashboard and review a sample

```powershell
.venv\Scripts\python.exe bench/build_phase1.py
# Optional, requires both local dataset slices
.venv\Scripts\python.exe bench/build_phase1.py --review
```

The first command checks the explorer against the frozen summary and rebuilds the HTML and packages it with the demo video for offline use. The second creates [a separate 12-suite review packet](docs/review-protocol.md) under `bench/logs/review/`. Share only `review.html` with raters. The private key, model judgments and fixed-side results stay outside the form. This exercise leaves the paper's original audit unchanged.

### Reproduce from the frozen logs

Run from the repository root with the project environment and Matplotlib/NumPy installed. The verifier also needs `bench/data/typescript_slice.jsonl`, the local `bench/.repo_cache/mui__material-ui.git` base revisions and the tree-sitter packages in `requirements.txt`. It does not download inputs, invoke models or execute generated tests. The second analysis command regenerates audit CSVs, so save future human labels separately first.

```powershell
.venv\Scripts\python.exe bench/analyze_results.py --input bench/gha_final --out-dir paper/generated --mode live
.venv\Scripts\python.exe bench/analyze_results.py --logs-dir bench/gha_final/logs/merged/tasks --out-dir paper --mode live
.venv\Scripts\python.exe bench/verify_paper.py
.venv\Scripts\pytest.exe -q
```

The verifier reconciles both log formats and both analysis outputs, reconstructs the three exposure cases, reparses rejected TypeScript suites, checks paired statistics, sensitivity counts and judge decisions, and verifies [case evidence](paper/generated/case_studies.json). With a TeX Live installation on PATH, build the manuscript separately.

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
      - uses: AkshayAlgoX/blindspec@v1.1-arxiv
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
```

Also supports `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` (auto-detected, or set `BLINDSPEC_PROVIDER` / `BLINDSPEC_MODEL`). Optional `with:` inputs: `mode` (`property` default, or `unit`), `dry-run`, `pr-number`, `repository`, and `github-token`.

## Example from the frozen run

In `django__django-13670` (audit A158), the body-masked unit test checked the two-digit year for 123 with `assert df1.y() == '23'`. The buggy revision reported `assert '3' == '23'`. The fixed revision passed. The filter retained the test after verifying the quote “dateformat.y() doesn't support years < 1000.” Both C2 and `C4_unit` scored F2P.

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

Exit codes: `0` (no reports retained), `1` (at least one `CONFIRMED_BUG`), `2` (configuration, I/O, API, or schema error).

## License

[MIT](LICENSE)
