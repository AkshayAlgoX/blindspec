"""Unit and integration tests for src/generator.py and src/filter.py."""

from __future__ import annotations

import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import pytest

from src.filter import (
    filter_confirmed_bugs,
    is_exact_spec_quote,
    judge_failure,
    run_and_filter,
)
from src.generator import (
    DEFAULT_MODELS,
    ContractValidationError,
    TestGenerationError,
    _reset_llm_rate_state,
    call_llm,
    call_llm_with_usage,
    generate_tests,
    generate_tests_with_meta,
    resolve_llm_config,
    validate_masked_contract,
    validate_verified_failure,
)


BUGGY_REPO_CODE = '''\
def apply_discount(price: float, percent: float) -> float:
    """Apply a percentage discount to price."""
    secret_bug_marker = "percent >= 100"
    _ = secret_bug_marker
    if price < 0:
        raise ValueError("price must be non-negative")
    if percent < 0 or percent >= 100:  # BUG: rejects 100% discount
        raise ValueError("percent must be in [0, 100)")
    return price * (1.0 - percent / 100.0)
'''

BUGGY_MASKED_SOURCE = '''\
def apply_discount(price: float, percent: float) -> float:
    """Apply a percentage discount to price."""
    ...
'''

BUGGY_SPEC_TEXT = (
    "Calculates the discounted price for non-negative prices. "
    "Percent must be accepted across the closed interval [0, 100] inclusive, "
    "and percent=100 must return 0.0. "
    "Raises ValueError if price < 0 or percent is outside [0, 100]."
)

UNDERSPEC_REPO_CODE = '''\
def round_amount(value: float) -> int:
    """Round a numeric amount to an integer."""
    secret_impl_marker = "BANKERS_ROUNDING_BUILTIN"
    _ = secret_impl_marker
    return round(value)
'''

UNDERSPEC_MASKED_SOURCE = '''\
def round_amount(value: float) -> int:
    """Round a numeric amount to an integer."""
    ...
'''

UNDERSPEC_SPEC_TEXT = "Rounds a numeric amount to an integer."


def _make_buggy_contract() -> dict:
    return {
        "file_path": "billing.py",
        "language": "python",
        "spec_text": BUGGY_SPEC_TEXT,
        "masked_source": BUGGY_MASKED_SOURCE,
        "changed_symbols": ["apply_discount"],
    }


def _make_underspec_contract() -> dict:
    return {
        "file_path": "pricing.py",
        "language": "python",
        "spec_text": UNDERSPEC_SPEC_TEXT,
        "masked_source": UNDERSPEC_MASKED_SOURCE,
        "changed_symbols": ["round_amount"],
    }


def test_end_to_end_bug_confirmed_and_underspecified_dropped(tmp_path: Path) -> None:
    """Real buggy function is CONFIRMED_BUG; underspecified failure is AMBIGUOUS_SPEC."""
    (tmp_path / "billing.py").write_text(BUGGY_REPO_CODE, encoding="utf-8")
    (tmp_path / "pricing.py").write_text(UNDERSPEC_REPO_CODE, encoding="utf-8")

    # 1. Buggy function: generator emits boundary + Hypothesis property test.
    buggy_contract = _make_buggy_contract()
    gen_prompts: list[str] = []

    def mock_bug_gen(sys_prompt: str, user_prompt: str) -> str:
        gen_prompts.append(sys_prompt + "\n" + user_prompt)
        return (
            "```python\n"
            "import math\n"
            "import pytest\n"
            "from hypothesis import given, settings, strategies as st\n"
            "from billing import apply_discount\n\n"
            "@settings(max_examples=100, deadline=None)\n"
            "@given(price=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False))\n"
            "def test_apply_discount_full_percent_property(price: float) -> None:\n"
            "    result = apply_discount(price, 100.0)\n"
            "    assert math.isclose(result, 0.0, abs_tol=1e-9)\n"
            "```\n"
        )

    buggy_test_code = generate_tests(
        buggy_contract, llm_fn=mock_bug_gen, repo_root=tmp_path
    )
    assert gen_prompts
    assert "secret_bug_marker" not in gen_prompts[0]
    assert "percent >= 100" not in gen_prompts[0]

    bug_judge_prompts: list[str] = []

    def mock_bug_judge(sys_prompt: str, user_prompt: str) -> str:
        bug_judge_prompts.append(sys_prompt + "\n" + user_prompt)
        assert "secret_bug_marker" not in user_prompt
        assert "percent >= 100" not in user_prompt
        assert "spec_text:" in user_prompt
        assert "masked_source:" in user_prompt
        assert "failing_test:" in user_prompt
        assert "shrunk_counterexample:" in user_prompt
        assert "billing.py" not in user_prompt
        return json.dumps(
            {
                "verdict": "CONFIRMED_BUG",
                "spec_quote": (
                    "Percent must be accepted across the closed interval [0, 100] inclusive, "
                    "and percent=100 must return 0.0."
                ),
            }
        )

    bug_failures = run_and_filter(
        tmp_path,
        buggy_contract,
        buggy_test_code,
        llm_fn=mock_bug_judge,
        timeout=15.0,
    )
    assert len(bug_failures) == 1
    bug_result = validate_verified_failure(bug_failures[0])
    assert bug_result["symbol"] == "apply_discount"
    assert bug_result["verdict"] == "CONFIRMED_BUG"
    assert bug_result["spec_quote"] == (
        "Percent must be accepted across the closed interval [0, 100] inclusive, "
        "and percent=100 must return 0.0."
    )
    assert (
        "Falsifying example:" in bug_result["minimal_counterexample"]
        or "Failing test case:" in bug_result["minimal_counterexample"]
    )
    assert "price=0.0" in bug_result["minimal_counterexample"]
    assert "100" in bug_result["minimal_counterexample"]
    assert len(filter_confirmed_bugs(bug_failures)) == 1
    assert len(bug_judge_prompts) == 1

    # 2. Underspecified function: test assumes round-half-up (fails on round(2.5) == 2).
    underspec_contract = _make_underspec_contract()

    def mock_underspec_gen(sys_prompt: str, user_prompt: str) -> str:
        assert "BANKERS_ROUNDING_BUILTIN" not in user_prompt
        return (
            "```python\n"
            "from pricing import round_amount\n\n"
            "def test_round_amount_half_rounds_up() -> None:\n"
            "    assert round_amount(2.5) == 3\n"
            "```\n"
        )

    underspec_test_code = generate_tests(
        underspec_contract, llm_fn=mock_underspec_gen, repo_root=tmp_path
    )

    # Even if an overconfident judge tries to claim CONFIRMED_BUG with a fabricated quote,
    # the deterministic quote gate must drop it as AMBIGUOUS_SPEC.
    def mock_overconfident_judge(sys_prompt: str, user_prompt: str) -> str:
        assert "BANKERS_ROUNDING_BUILTIN" not in user_prompt
        assert "pricing.py" not in user_prompt
        return json.dumps(
            {
                "verdict": "CONFIRMED_BUG",
                "spec_quote": "Half values must always round up away from zero.",
            }
        )

    underspec_failures = run_and_filter(
        tmp_path,
        underspec_contract,
        underspec_test_code,
        llm_fn=mock_overconfident_judge,
        timeout=15.0,
    )
    assert len(underspec_failures) == 1
    drop_result = validate_verified_failure(underspec_failures[0])
    assert drop_result["symbol"] == "round_amount"
    assert drop_result["verdict"] == "AMBIGUOUS_SPEC"
    assert drop_result["spec_quote"] == ""
    assert filter_confirmed_bugs(underspec_failures) == []


def test_validate_masked_contract_rejects_raw_source_and_unmasked_bodies() -> None:
    """Generator contract validator enforces schema additionalProperties=false and masking."""
    with_extra = _make_buggy_contract()
    with_extra["raw_source"] = BUGGY_REPO_CODE
    with pytest.raises(ContractValidationError, match="additionalProperties=false"):
        validate_masked_contract(with_extra)

    unmasked_py = {
        "file_path": "billing.py",
        "language": "python",
        "spec_text": "Adds numbers.",
        "masked_source": "def add(a: int, b: int) -> int:\n    return a + b\n",
        "changed_symbols": ["add"],
    }
    with pytest.raises(ContractValidationError, match="unmasked body"):
        validate_masked_contract(unmasked_py)

    unmasked_ts = {
        "file_path": "src/math.ts",
        "language": "typescript",
        "spec_text": "Adds numbers.",
        "masked_source": "export function add(a: number, b: number): number { return a + b; }",
        "changed_symbols": ["add"],
    }
    with pytest.raises(ContractValidationError, match="unmasked body"):
        validate_masked_contract(unmasked_ts)

    valid_ts = {
        "file_path": "src/math.ts",
        "language": "typescript",
        "spec_text": "Adds numbers.",
        "masked_source": "export function add(a: number, b: number): number { /* HIDDEN */ }",
        "changed_symbols": ["add"],
    }
    assert validate_masked_contract(valid_ts)["language"] == "typescript"


def test_generator_auto_repairs_syntax_and_import_errors_up_to_two_retries(
    tmp_path: Path,
) -> None:
    """Auto-repair fixes syntax error (attempt 1) and import error (attempt 2)."""
    (tmp_path / "billing.py").write_text(BUGGY_REPO_CODE, encoding="utf-8")
    responses = iter(
        [
            "```python\ndef test_broken(:\n    pass\n```",
            "```python\nfrom billing import nonexistent_helper\n\ndef test_ok():\n    assert True\n```",
            (
                "```python\n"
                "from hypothesis import given, settings, strategies as st\n"
                "from billing import apply_discount\n\n"
                "@settings(max_examples=20, deadline=None)\n"
                "@given(price=st.floats(min_value=0, max_value=100, allow_nan=False, allow_infinity=False))\n"
                "def test_zero_discount(price: float) -> None:\n"
                "    assert apply_discount(price, 0.0) == price\n"
                "```"
            ),
        ]
    )
    seen_prompts: list[str] = []

    def mock_llm(sys_prompt: str, user_prompt: str) -> str:
        seen_prompts.append(user_prompt)
        return next(responses)

    result = generate_tests_with_meta(
        _make_buggy_contract(),
        llm_fn=mock_llm,
        repo_root=tmp_path,
        max_retries=2,
    )
    assert result.attempts == 3
    assert len(result.repair_errors) == 2
    assert "SyntaxError" in result.repair_errors[0]
    assert "ImportError" in result.repair_errors[1] or "cannot import name" in result.repair_errors[1]
    assert "Error to fix:" in seen_prompts[1]
    assert "Error to fix:" in seen_prompts[2]
    assert "apply_discount" in result.code


def test_generator_raises_after_exhausting_retries() -> None:
    """After initial attempt + 2 retries fail, TestGenerationError is raised."""
    calls = 0

    def always_bad(sys_prompt: str, user_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "```python\ndef bad_syntax(:\n```"

    with pytest.raises(TestGenerationError) as exc_info:
        generate_tests(_make_buggy_contract(), llm_fn=always_bad, max_retries=2)

    assert calls == 3
    assert exc_info.value.attempts == 3
    assert "SyntaxError" in exc_info.value.last_error


def test_generator_typescript_syntax_repair() -> None:
    """TypeScript contracts generate vitest + fast-check tests with syntax repair."""
    ts_contract = {
        "file_path": "src/clamp.ts",
        "language": "typescript",
        "spec_text": "Clamps x into [min, max].",
        "masked_source": (
            "/** Clamps x into [min, max]. */\n"
            "export function clamp(x: number, min: number, max: number): number { /* HIDDEN */ }"
        ),
        "changed_symbols": ["clamp"],
    }
    responses = iter(
        [
            "```typescript\nimport { describe, it, expect } from 'vitest';\ndescribe('clamp', () => {\n```",
            (
                "```typescript\n"
                "import { describe, it, expect } from 'vitest';\n"
                "import fc from 'fast-check';\n"
                "import { clamp } from './src/clamp';\n\n"
                "describe('clamp', () => {\n"
                "  it('stays within bounds', () => {\n"
                "    fc.assert(fc.property(fc.integer(), (x) => {\n"
                "      const res = clamp(x, 0, 10);\n"
                "      expect(res).toBeGreaterThanOrEqual(0);\n"
                "      expect(res).toBeLessThanOrEqual(10);\n"
                "    }));\n"
                "  });\n"
                "});\n"
                "```"
            ),
        ]
    )
    meta = generate_tests_with_meta(ts_contract, llm_fn=lambda _s, _u: next(responses))
    assert meta.attempts == 2
    assert "fast-check" in meta.code
    assert "vitest" in meta.code


def test_judge_quote_enforcement_rules() -> None:
    """Exact sentence from spec_text or docstring passes; fragments/paraphrases fail."""
    spec = "Calculates totals. Negative prices must raise ValueError."
    masked_py = (
        'def total(items: list[float]) -> float:\n'
        '    """Returns 0.0 for an empty item list."""\n'
        '    ...\n'
    )
    assert is_exact_spec_quote("Negative prices must raise ValueError.", spec, masked_py)
    assert is_exact_spec_quote("Returns 0.0 for an empty item list.", spec, masked_py)
    assert not is_exact_spec_quote("Negative prices raise ValueError.", spec, masked_py)
    assert not is_exact_spec_quote("Negative prices", spec, masked_py)
    assert not is_exact_spec_quote("", spec, masked_py)

    # Docstring quote accepted by judge_failure.
    accepted = judge_failure(
        spec,
        masked_py,
        "def test_empty(): assert total([]) == 0.0",
        "AssertionError: assert None == 0.0",
        symbol="total",
        llm_fn=lambda _s, _u: json.dumps(
            {
                "verdict": "CONFIRMED_BUG",
                "spec_quote": "Returns 0.0 for an empty item list.",
            }
        ),
    )
    assert accepted["verdict"] == "CONFIRMED_BUG"

    # Partial fragment downgraded to AMBIGUOUS_SPEC.
    rejected_frag = judge_failure(
        spec,
        masked_py,
        "def test_neg(): total([-1])",
        "AssertionError",
        symbol="total",
        llm_fn=lambda _s, _u: json.dumps(
            {"verdict": "CONFIRMED_BUG", "spec_quote": "Negative prices"}
        ),
    )
    assert rejected_frag["verdict"] == "AMBIGUOUS_SPEC"
    assert rejected_frag["spec_quote"] == ""

    # Malformed LLM output fails safe to AMBIGUOUS_SPEC.
    malformed = judge_failure(
        spec,
        masked_py,
        "def test_neg(): total([-1])",
        "AssertionError",
        symbol="total",
        llm_fn=lambda _s, _u: "not json at all",
    )
    assert malformed["verdict"] == "AMBIGUOUS_SPEC"
    assert malformed["spec_quote"] == ""

    # TypeScript JSDoc quote works too.
    masked_ts = (
        "/** Returns null when the input string is blank. */\n"
        "export function parse(s: string): number | null { /* HIDDEN */ }"
    )
    assert is_exact_spec_quote(
        "Returns null when the input string is blank.",
        "",
        masked_ts,
        language="typescript",
    )

    # Markdown formatting in GitHub issues (backticks, bullets, blockquotes, wrapped lines, bold)
    # normalizes cleanly while still rejecting paraphrases and mid-sentence fragments.
    md_spec = (
        "## Behavior\n\n"
        "> - Must call `prepend_prolog(content, prolog)` when the\n"
        ">   input contains a **non-empty** `prolog`.\n"
    )
    assert is_exact_spec_quote(
        "Must call prepend_prolog(content, prolog) when the input contains a non-empty prolog.",
        md_spec,
        "",
    )
    assert is_exact_spec_quote(
        "Must call `prepend_prolog(content, prolog)` when the input contains a non-empty `prolog`.",
        md_spec,
        "",
    )
    assert not is_exact_spec_quote(
        "Should invoke prepend_prolog(content, prolog) when prolog is non-empty.",
        md_spec,
        "",
    )
    assert not is_exact_spec_quote(
        "when the input contains a non-empty prolog.",
        md_spec,
        "",
    )


def test_informal_github_issue_judge_prompts_and_quote_rules() -> None:
    """Informal GitHub issue phrasing counts as valid spec; paraphrases/fabrications/underspecified fail."""
    from src.filter import TestCaseFailure, build_batch_judge_prompts, build_judge_prompts

    informal_spec = (
        "Require a non-empty name for Blueprints\n"
        "Things do not work correctly if a Blueprint is given an empty name (e.g. #4944).\r\n"
        "It would be helpful if a `ValueError` was raised when trying to do that."
    )
    masked_src = "class Blueprint:\n    def __init__(self, name: str):\n        ...\n"
    failing_test = "def test_empty_name():\n    with pytest.raises(ValueError):\n        Blueprint('')"
    ce = "Failed: DID NOT RAISE <class 'ValueError'>"

    # Both single and batched Judge prompts explicitly treat informal GitHub issue wording as valid spec,
    # while keeping AMBIGUOUS_SPEC and TEST_ERROR categories strict.
    single_sys, _ = build_judge_prompts(informal_spec, masked_src, failing_test, ce)
    batch_sys, _ = build_batch_judge_prompts(
        informal_spec,
        masked_src,
        [
            TestCaseFailure(
                test_name="test_empty_name",
                symbol="Blueprint.__init__",
                failing_test=failing_test,
                shrunk_counterexample=ce,
                error_kind="failure",
                raw_message=ce,
            )
        ],
    )
    for sys_p in (single_sys, batch_sys):
        assert "informal GitHub issue" in sys_p
        assert "It would be helpful if" in sys_p
        assert "Expected X / Actual Y" in sys_p
        assert "TEST_ERROR" in sys_p
        assert "broken test setup" in sys_p
        assert "AMBIGUOUS_SPEC" in sys_p
        assert "genuinely silent" in sys_p

    # Verbatim quote from informal issue passes (with or without backticks).
    accepted = judge_failure(
        informal_spec,
        masked_src,
        failing_test,
        ce,
        symbol="Blueprint.__init__",
        llm_fn=lambda _s, _u: json.dumps(
            {
                "verdict": "CONFIRMED_BUG",
                "spec_quote": "It would be helpful if a ValueError was raised when trying to do that.",
            }
        ),
    )
    assert accepted["verdict"] == "CONFIRMED_BUG"

    # Paraphrased quote is still rejected as AMBIGUOUS_SPEC.
    paraphrased = judge_failure(
        informal_spec,
        masked_src,
        failing_test,
        ce,
        symbol="Blueprint.__init__",
        llm_fn=lambda _s, _u: json.dumps(
            {
                "verdict": "CONFIRMED_BUG",
                "spec_quote": "Empty blueprint names should raise ValueError.",
            }
        ),
    )
    assert paraphrased["verdict"] == "AMBIGUOUS_SPEC"
    assert paraphrased["spec_quote"] == ""

    # Fabricated quote for unmentioned edge case is still rejected.
    fabricated = judge_failure(
        informal_spec,
        masked_src,
        "def test_whitespace_name(): pytest.raises(ValueError, Blueprint, '   ')",
        ce,
        symbol="Blueprint.__init__",
        llm_fn=lambda _s, _u: json.dumps(
            {
                "verdict": "CONFIRMED_BUG",
                "spec_quote": "Whitespace-only names must raise ValueError.",
            }
        ),
    )
    assert fabricated["verdict"] == "AMBIGUOUS_SPEC"
    assert fabricated["spec_quote"] == ""

    # Genuinely underspecified test judged AMBIGUOUS_SPEC stays AMBIGUOUS_SPEC.
    underspec = judge_failure(
        informal_spec,
        masked_src,
        "def test_max_name_len(): Blueprint('a' * 500)",
        ce,
        symbol="Blueprint.__init__",
        llm_fn=lambda _s, _u: json.dumps(
            {"verdict": "AMBIGUOUS_SPEC", "spec_quote": ""}
        ),
    )
    assert underspec["verdict"] == "AMBIGUOUS_SPEC"
    assert underspec["spec_quote"] == ""


def test_filter_handles_timeout_and_collection_errors_and_all_pass(
    tmp_path: Path,
) -> None:
    """Timeout and import/collection errors map to TEST_ERROR; all-pass returns []."""
    (tmp_path / "slow.py").write_text(
        "def hang(x: int) -> int:\n    while True:\n        pass\n",
        encoding="utf-8",
    )
    contract = {
        "file_path": "slow.py",
        "language": "python",
        "spec_text": "Returns x.",
        "masked_source": "def hang(x: int) -> int:\n    ...\n",
        "changed_symbols": ["hang"],
    }

    judge_called = False

    def fail_if_called(_s: str, _u: str) -> str:
        nonlocal judge_called
        judge_called = True
        return "{}"

    timeout_res = run_and_filter(
        tmp_path,
        contract,
        "from slow import hang\ndef test_hang():\n    assert hang(1) == 1\n",
        timeout=1.0,
        llm_fn=fail_if_called,
    )
    assert len(timeout_res) == 1
    assert timeout_res[0]["verdict"] == "TEST_ERROR"
    assert "Timeout" in timeout_res[0]["minimal_counterexample"]
    assert not judge_called

    collect_err = run_and_filter(
        tmp_path,
        contract,
        "from nonexistent_module_xyz import foo\ndef test_x(): pass\n",
        timeout=15.0,
        llm_fn=fail_if_called,
    )
    assert len(collect_err) == 1
    assert collect_err[0]["verdict"] == "TEST_ERROR"
    assert not judge_called

    (tmp_path / "ok.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    ok_contract = {
        "file_path": "ok.py",
        "language": "python",
        "spec_text": "Returns the sum of a and b.",
        "masked_source": "def add(a: int, b: int) -> int:\n    ...\n",
        "changed_symbols": ["add"],
    }
    passed = run_and_filter(
        tmp_path,
        ok_contract,
        "from ok import add\ndef test_add():\n    assert add(2, 3) == 5\n",
        timeout=15.0,
        llm_fn=fail_if_called,
    )
    assert passed == []


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


@pytest.mark.parametrize(
    ("provider", "env_key", "expected_url_part", "response_payload", "expected_text"),
    [
        (
            "gemini",
            "GEMINI_API_KEY",
            ":generateContent",
            {"candidates": [{"content": {"parts": [{"text": "gemini-ok"}]}}]},
            "gemini-ok",
        ),
        (
            "openai",
            "OPENAI_API_KEY",
            "/chat/completions",
            {"choices": [{"message": {"content": "openai-ok"}}]},
            "openai-ok",
        ),
        (
            "anthropic",
            "ANTHROPIC_API_KEY",
            "/v1/messages",
            {"content": [{"type": "text", "text": "anthropic-ok"}]},
            "anthropic-ok",
        ),
    ],
)
def test_llm_providers_via_env_vars(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    env_key: str,
    expected_url_part: str,
    response_payload: dict,
    expected_text: str,
) -> None:
    """Gemini, OpenAI, and Anthropic REST calls resolve credentials from env vars."""
    for var in (
        "BLINDSPEC_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("BLINDSPEC_PROVIDER", provider)
    monkeypatch.setenv(env_key, "test-secret-key")
    cfg = resolve_llm_config()
    assert cfg.provider == provider

    captured: list[urllib.request.Request] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        captured.append(req)
        return _FakeHTTPResponse(response_payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    text = call_llm("sys", "usr")
    assert text == expected_text
    assert len(captured) == 1
    assert expected_url_part in captured[0].full_url
    assert "test-secret-key" not in captured[0].full_url


def test_gemini_default_model_and_backoff_retry_and_key_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default Gemini model is gemini-3.5-flash-lite; 429/503 retry with backoff, Retry-After, pacing, and key rotation."""
    assert DEFAULT_MODELS["gemini"] == "gemini-3.5-flash-lite"

    for var in (
        "BLINDSPEC_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "BLINDSPEC_MODEL",
        "BLINDSPEC_MIN_INTERVAL_S",
    ):
        monkeypatch.delenv(var, raising=False)

    _reset_llm_rate_state()
    monkeypatch.setenv("BLINDSPEC_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "key-a, key-b")
    monkeypatch.setenv("BLINDSPEC_MIN_INTERVAL_S", "0")

    sleeps: list[float] = []
    seen_keys: list[str] = []
    seen_urls: list[str] = []

    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    def _http_err(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
        hdrs = {"Retry-After": retry_after} if retry_after is not None else {}
        return urllib.error.HTTPError(
            url="https://generativelanguage.googleapis.com/v1beta/test",
            code=code,
            msg="err",
            hdrs=hdrs,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error":"rate limited"}'),
        )

    outcomes: list[object] = [
        _http_err(429),  # key-a -> immediate switch to key-b (no sleep)
        _http_err(429),  # key-b -> full cycle exhausted -> sleep 6.0
        _http_err(429, retry_after="9"),  # key-a -> immediate switch to key-b (no sleep)
        _http_err(503),  # key-b -> sleep 12.0 (2nd backoff)
        {"candidates": [{"content": {"parts": [{"text": "recovered"}]}}], "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3}},
    ]

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        seen_keys.append(req.headers.get("X-goog-api-key", ""))
        seen_urls.append(req.full_url)
        item = outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeHTTPResponse(item)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    text, pt, ct = call_llm_with_usage("sys", "usr")
    assert text == "recovered"
    assert (pt, ct) == (7, 3)
    assert all("gemini-3.5-flash-lite:generateContent" in u for u in seen_urls)
    assert seen_keys == ["key-a", "key-b", "key-a", "key-b", "key-b"]
    assert sleeps == [6.0, 12.0]

    # Verify single-key Retry-After header and default pacing (4.5s).
    _reset_llm_rate_state()
    sleeps.clear()
    seen_keys.clear()
    monkeypatch.delenv("BLINDSPEC_MIN_INTERVAL_S", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "solo-key")
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda s: (sleeps.append(s), clock.__setitem__(0, clock[0] + s)))

    solo_outcomes: list[object] = [
        _http_err(429, retry_after="15"),
        {"candidates": [{"content": {"parts": [{"text": "ok1"}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "ok2"}]}}]},
    ]

    def fake_urlopen_solo(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        seen_keys.append(req.headers.get("X-goog-api-key", ""))
        item = solo_outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeHTTPResponse(item)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_solo)
    assert call_llm("s", "u") == "ok1"
    # Second call occurs immediately at t=115.0 (last slot=115.0), so default 4.5s pacing sleeps 4.5s.
    assert call_llm("s", "u") == "ok2"
    assert sleeps == [15.0, 4.5]

    # Verify full exponential backoff schedule (6 -> 12 -> 24 -> 48 -> 48) across 5 retries.
    _reset_llm_rate_state()
    sleeps.clear()
    monkeypatch.setenv("BLINDSPEC_MIN_INTERVAL_S", "0")
    attempts_seen = 0

    def always_429(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        nonlocal attempts_seen
        attempts_seen += 1
        raise _http_err(429)

    monkeypatch.setattr(urllib.request, "urlopen", always_429)
    with pytest.raises(RuntimeError, match="after 6 attempts"):
        call_llm("s", "u")
    assert attempts_seen == 6
    assert sleeps == [6.0, 12.0, 24.0, 48.0, 48.0]

    # Verify round-robin rotation across normal calls with 2 keys.
    _reset_llm_rate_state()
    sleeps.clear()
    seen_keys.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "k1,k2")
    monkeypatch.setenv("BLINDSPEC_MIN_INTERVAL_S", "0")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=60.0: (
            seen_keys.append(req.headers.get("X-goog-api-key", "")),
            _FakeHTTPResponse({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
        )[1],
    )
    call_llm("s", "1")
    call_llm("s", "2")
    call_llm("s", "3")
    assert seen_keys == ["k1", "k2", "k1"]
    assert sleeps == []


def test_batched_judge_calls_llm_once_and_enforces_exact_quotes(tmp_path: Path) -> None:
    """Multiple failing tests on one MaskedContract produce ONE Judge LLM call with per-item quote gating."""
    (tmp_path / "calc.py").write_text(
        "def divide(a: float, b: float) -> float:\n"
        "    if b == 0:\n"
        "        return 0.0\n"
        "    return a / b\n",
        encoding="utf-8",
    )
    contract = {
        "file_path": "calc.py",
        "language": "python",
        "spec_text": (
            "Divides a by b. "
            "Must raise ZeroDivisionError when b is zero."
        ),
        "masked_source": "def divide(a: float, b: float) -> float:\n    ...\n",
        "changed_symbols": ["divide"],
    }
    test_code = (
        "import pytest\n"
        "from calc import divide\n\n"
        "def test_divide_by_zero_raises():\n"
        "    with pytest.raises(ZeroDivisionError):\n"
        "        divide(10, 0)\n\n"
        "def test_divide_paraphrased_quote_rejected():\n"
        "    assert divide(1, 2) == 999\n\n"
        "def test_divide_missing_id_fails_safe():\n"
        "    assert divide(4, 2) == -1\n"
    )

    judge_calls: list[str] = []

    def mock_batch_judge(sys_p: str, usr_p: str) -> str:
        judge_calls.append(usr_p)
        assert "Failure id=0" in usr_p
        assert "Failure id=1" in usr_p
        assert "Failure id=2" in usr_p
        return json.dumps(
            [
                {
                    "id": 0,
                    "verdict": "CONFIRMED_BUG",
                    "spec_quote": "Must raise ZeroDivisionError when b is zero.",
                },
                {
                    "id": 1,
                    "verdict": "CONFIRMED_BUG",
                    "spec_quote": "Division should equal 999 for half.",
                },
            ]
        )

    results = run_and_filter(
        tmp_path,
        contract,
        test_code,
        llm_fn=mock_batch_judge,
        timeout=15.0,
    )
    assert len(judge_calls) == 1
    assert len(results) == 3
    by_test = {r["test_code"].splitlines()[0]: r for r in results}

    r0 = by_test["def test_divide_by_zero_raises():"]
    assert r0["verdict"] == "CONFIRMED_BUG"
    assert r0["spec_quote"] == "Must raise ZeroDivisionError when b is zero."

    r1 = by_test["def test_divide_paraphrased_quote_rejected():"]
    assert r1["verdict"] == "AMBIGUOUS_SPEC"
    assert r1["spec_quote"] == ""

    r2 = by_test["def test_divide_missing_id_fails_safe():"]
    assert r2["verdict"] == "AMBIGUOUS_SPEC"
    assert r2["spec_quote"] == ""

    confirmed = filter_confirmed_bugs(results)
    assert len(confirmed) == 1
    assert confirmed[0]["symbol"] == "divide"


def test_parametrized_did_not_raise_includes_case_in_counterexample(tmp_path: Path) -> None:
    """When pytest hides inputs (e.g. DID NOT RAISE), minimal_counterexample includes the parametrize case."""
    (tmp_path / "disc.py").write_text(
        "def apply_discount(price: float, percent: float) -> float:\n"
        "    return price * (1.0 - percent / 100.0)\n",
        encoding="utf-8",
    )
    contract = {
        "file_path": "disc.py",
        "language": "python",
        "spec_text": "Must raise ValueError when percent is negative.",
        "masked_source": "def apply_discount(price: float, percent: float) -> float:\n    ...\n",
        "changed_symbols": ["apply_discount"],
    }
    test_code = (
        "import pytest\n"
        "from disc import apply_discount\n\n"
        "@pytest.mark.parametrize('percent', [-0.01, -5.0])\n"
        "def test_rejects_negative(percent):\n"
        "    with pytest.raises(ValueError):\n"
        "        apply_discount(100.0, percent)\n"
    )
    results = run_and_filter(
        tmp_path,
        contract,
        test_code,
        llm_fn=lambda _s, _u: json.dumps(
            [
                {
                    "id": 0,
                    "verdict": "CONFIRMED_BUG",
                    "spec_quote": "Must raise ValueError when percent is negative.",
                },
                {
                    "id": 1,
                    "verdict": "CONFIRMED_BUG",
                    "spec_quote": "Must raise ValueError when percent is negative.",
                },
            ]
        ),
        timeout=15.0,
    )
    assert len(results) == 2
    ces = [r["minimal_counterexample"] for r in results]
    assert any("percent=-0.01" in ce and "DID NOT RAISE" in ce for ce in ces)
    assert any("percent=-5.0" in ce and "DID NOT RAISE" in ce for ce in ces)


def test_mode_prompts_and_fast_check_nested_counterexample() -> None:
    """Default mode is property (C4_prop); unit mode omits PBT libs; fast-check nested CE parses cleanly."""
    from src.filter import extract_counterexample
    from src.generator import build_generation_prompts

    py_contract = _make_buggy_contract()
    py_prop_sys, _ = build_generation_prompts(py_contract)
    py_unit_sys, _ = build_generation_prompts(py_contract, mode="unit")
    assert "Hypothesis" in py_prop_sys
    assert "@given" in py_prop_sys
    assert "do NOT use Hypothesis" in py_unit_sys

    ts_contract = {
        "file_path": "src/merge.ts",
        "language": "typescript",
        "spec_text": "Merges two arrays.",
        "masked_source": "export function merge(a: number[], b: number[]): number[] { /* HIDDEN */ }",
        "changed_symbols": ["merge"],
    }
    ts_prop_sys, _ = build_generation_prompts(ts_contract)
    ts_unit_sys, _ = build_generation_prompts(ts_contract, mode="unit")
    assert "* as fc" in ts_prop_sys
    assert "await fc.assert" in ts_prop_sys
    assert "do NOT use fast-check" in ts_unit_sys

    with pytest.raises(ValueError, match="Unsupported mode"):
        build_generation_prompts(py_contract, mode="invalid")

    fc_failure = (
        "\x1b[31mError: Property failed after 1 tests\x1b[0m\n"
        '{ seed: -1962200885, path: "0:0:4", endOnFailure: true }\n'
        "Counterexample: [[0,0],[2,1]]\n"
        "Shrunk 14 time(s)\n"
        "Caused by: AssertionError: expected [ 2, 1 ] to deeply equal [ 1, 2 ]"
    )
    ce = extract_counterexample(fc_failure, language="typescript")
    assert "Counterexample: [[0,0],[2,1]]" in ce
    assert "Shrunk 14 time(s)" in ce
    assert "AssertionError:" in ce
    assert "\x1b[" not in ce


def test_gemini_quota_exhausted_429_fast_failover_and_deprioritization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quota-exhausted 429 skips dead key immediately without sleep and deprioritizes it for later calls."""
    for var in (
        "BLINDSPEC_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "BLINDSPEC_MODEL",
        "BLINDSPEC_MIN_INTERVAL_S",
    ):
        monkeypatch.delenv(var, raising=False)

    _reset_llm_rate_state()
    monkeypatch.setenv("BLINDSPEC_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "dead-key, live-key")
    monkeypatch.setenv("BLINDSPEC_MIN_INTERVAL_S", "0")

    sleeps: list[float] = []
    seen_keys: list[str] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    def _err(body: bytes) -> urllib.error.HTTPError:
        return urllib.error.HTTPError(
            url="https://generativelanguage.googleapis.com/v1beta/test",
            code=429,
            msg="Too Many Requests",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(body),
        )

    exhausted_body = (
        b'{"error":{"code":429,"status":"RESOURCE_EXHAUSTED",'
        b'"message":"You exceeded your current quota, please check your plan and billing details."}}'
    )
    rpm_body = (
        b'{"error":{"code":429,"status":"RESOURCE_EXHAUSTED",'
        b'"message":"Quota exceeded for GenerateRequestsPerMinutePerProjectPerModel (per minute)."}}'
    )

    # First call: dead-key hits quota exhaustion -> immediate failover to live-key (0 sleep).
    # Second call: dead-key is already deprioritized -> only live-key is called.
    outcomes: list[object] = [
        _err(exhausted_body),
        {"candidates": [{"content": {"parts": [{"text": "ok1"}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "ok2"}]}}]},
    ]

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        seen_keys.append(req.headers.get("X-goog-api-key", ""))
        item = outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeHTTPResponse(item)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert call_llm("s", "1") == "ok1"
    assert call_llm("s", "2") == "ok2"
    assert seen_keys == ["dead-key", "live-key", "live-key"]
    assert sleeps == []

    # Transient per-minute 429 must NOT permanently ban a key.
    _reset_llm_rate_state()
    sleeps.clear()
    seen_keys.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "rpm-key-a, rpm-key-b")
    rpm_outcomes: list[object] = [
        _err(rpm_body),
        _err(rpm_body),
        {"candidates": [{"content": {"parts": [{"text": "rpm-ok"}]}}]},
    ]

    def fake_urlopen_rpm(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        seen_keys.append(req.headers.get("X-goog-api-key", ""))
        item = rpm_outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeHTTPResponse(item)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_rpm)
    assert call_llm("s", "rpm") == "rpm-ok"
    assert seen_keys == ["rpm-key-a", "rpm-key-b", "rpm-key-a"]
    assert sleeps == [6.0]

    # When ALL keys are quota-exhausted, fail fast on call 1 (0 sleep) and make 0 HTTP calls on call 2.
    _reset_llm_rate_state()
    sleeps.clear()
    seen_keys.clear()
    monkeypatch.setenv("GEMINI_API_KEY", "d1, d2")

    def all_exhausted(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        seen_keys.append(req.headers.get("X-goog-api-key", ""))
        raise _err(exhausted_body)

    monkeypatch.setattr(urllib.request, "urlopen", all_exhausted)
    with pytest.raises(RuntimeError, match="quota-exhausted"):
        call_llm("s", "1")
    assert seen_keys == ["d1", "d2"]
    assert sleeps == []

    with pytest.raises(RuntimeError, match="quota-exhausted"):
        call_llm("s", "2")
    assert seen_keys == ["d1", "d2"]
    assert sleeps == []
