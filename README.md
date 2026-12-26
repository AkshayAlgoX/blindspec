# BlindSpec

**Catch spec violations in pull requests without showing the LLM your implementation.**

BlindSpec strips every function and method body from changed `.py`, `.ts`, and `.tsx` files using `tree-sitter`, generates Hypothesis / `fast-check` property-based tests strictly from the PR/issue spec and masked signatures, runs them in a subprocess, and filters every failure through a Spec-Ambiguity Judge that requires a **verbatim sentence quote** from the spec or docstring. Unproven failures are dropped before a single PR comment is posted.

By default, BlindSpec runs **`C4_prop`** (`--mode property` + Spec-Ambiguity Filter).

## Benchmark Results (2×3 Live Pilot)

Evaluated on 21 verified Python tasks from `princeton-nlp/SWE-bench_Verified` ∩ `IBM/TDD-Bench-Verified` ([`bench/summary.csv`](bench/summary.csv), [`bench/data/pilot_ids.txt`](bench/data/pilot_ids.txt)), using `gemini-3.5-flash-lite` across all conditions:

| Condition | Blind? | Tests | Judge Filter? | Evaluated | F2P (Bug Catch) | P2F (False Positive) | Precision | Avg Prompt Tokens | Avg Runtime |
| --- | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_code_aware` | No | Unit | No | 20/21 | 25.0% (5/20) | 60.0% (12/20) | 29.4% (5/17) | 21,206 | 50.6s |
| `C2_blind_unit` | Yes | Unit | No | 20/21 | 35.0% (7/20) | 45.0% (9/20) | 43.8% (7/16) | 5,726 | 40.1s |
| `C3_blind_unit_property` | Yes | Unit + Prop | No | 21/21 | 23.8% (5/21) | 61.9% (13/21) | 27.8% (5/18) | 5,970 | 54.6s |
| `C4_c1` (Code-Aware + Judge) | No | Unit | Yes | 20/21 | 20.0% (4/20) | 20.0% (4/20) | 50.0% (4/8) | 20,916 | 15.9s |
| `C4_unit` (Blind Unit + Judge) | Yes | Unit | Yes | 20/21 | 30.0% (6/20) | 10.0% (2/20) | 75.0% (6/8) | 10,313 | 14.4s |
| **`C4_prop` (default)** | **Yes** | **Unit + Prop** | **Yes** | **21/21** | **38.1% (8/21)** | **4.8% (1/21)** | **88.9% (8/9)** | **10,836** | **17.8s** |

*Notes:*
- `C4_prop` achieves **38.1% F2P**, **4.8% P2F**, and **88.9% precision** while using **49% fewer average prompt tokens** than code-aware `C1` (10,836 vs. 21,206) and **48% fewer** than `C4_c1` (10,836 vs. 20,916).
- Unfiltered `C3` scores lower on clean F2P than `C4_prop` because 4 tasks emitted both a real bug-catching test and a noisy false-positive test; dropping the unquoted noise flips them to clean catches (5/21 → 8/21) and cuts P2F from 61.9% → 4.8%.
- `C4_*` runtime reflects the Judge filtering pass reusing upstream generated test outputs (paired ablation). `n=20` in `C1`/`C2`/`C4_c1`/`C4_unit` reflects 1 task where test generation/evaluation errored out.
- This is a 21-task Python pilot; scaling across larger Python and TypeScript slices is tracked in [`bench/README.md`](bench/README.md).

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

## Example PR Comment

Output from a real `C4_prop` run on `django__django-14155` (verbatim spec quote + shrunk Hypothesis counterexample; duplicate failing tests on the same `(file, symbol, quote)` collapse into one entry):

<!-- blindspec-report -->
> ## BlindSpec Verification Report
>
> Found **1** confirmed bug.
>
> ### 1. `CONFIRMED_BUG` — `django/urls/resolvers.py` :: `ResolverMatch.__repr__` (2 failing test cases)
>
> **Shrunk Counterexample:**
> ```text
> Failing test case: test_property_resolver_match_repr_partial(
>     # The test always failed when commented parts were varied together.
>     arg_val=0,  # or any other generated value
>     kwarg_val=0,  # or any other generated value
> )
> AssertionError: assert 'sample_view' in 'ResolverMatch(func=functools.partial, args=(), kwargs={}, url_name=prop_test, app_names=[], namespaces=[], route=None)'
> ```
>
> **Spec Quote:**
> > When a partial function is passed as the view, the __repr__ shows the func argument as functools.partial which isn't very helpful, especially as it doesn't reveal the underlying function or arguments provided.
>
> <details>
> <summary>Reproducing test</summary>
>
> ```python
> @given(
>     arg_val=st.integers(),
>     kwarg_val=st.integers(),
> )
> def test_property_resolver_match_repr_partial(arg_val, kwarg_val):
>     partial_view = functools.partial(sample_view, arg_val, b=kwarg_val)
>     match = ResolverMatch(partial_view, args=(), kwargs={}, url_name='prop_test')
>     repr_str = repr(match)
>     assert isinstance(repr_str, str)
>     assert 'sample_view' in repr_str
>     assert 'ResolverMatch' in repr_str
> ```
>
> </details>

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
