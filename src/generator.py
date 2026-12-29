"""BlindSpec test generator.

Generates boundary and property-based tests strictly from a MaskedContract
(never raw source code), supporting Gemini, OpenAI, and Anthropic via
environment variables, with syntax/import auto-repair retries.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.request

try:
    import tree_sitter
    import tree_sitter_typescript
except ImportError:  # pragma: no cover - optional dependency fallback
    tree_sitter = None  # type: ignore[assignment]
    tree_sitter_typescript = None  # type: ignore[assignment]


SCHEMA_PATH = Path(__file__).resolve().parent.parent / "contracts" / "schema.json"

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "openai-compatible": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "google/gemini-2.0-flash-001",
    "deepseek": "deepseek-chat",
}

DEFAULT_BASE_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "openai-compatible": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com/v1",
}

_PROVIDER_ALIASES = {
    "openai-compat": "openai-compatible",
    "openai_compatible": "openai-compatible",
}
_OPENAI_COMPAT_PROVIDERS = frozenset(
    {"openai", "openai-compatible", "groq", "openrouter", "deepseek"}
)
_OPENAI_COMPAT_ENV = {
    "openai": ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"),
    "openai-compatible": ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"),
    "groq": ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_BASE_URL"),
    "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "OPENROUTER_BASE_URL"),
    "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"),
}

DEFAULT_GEMINI_MIN_INTERVAL_S = 4.5
RETRYABLE_HTTP_CODES = frozenset({429, 503})
MAX_LLM_RETRIES = 5
BACKOFF_SCHEDULE_S = (6.0, 12.0, 24.0, 48.0)

_rate_limit_lock = threading.Lock()
_gemini_key_cursor = 0
_last_request_slots: dict[tuple[str, str], float] = {}
_exhausted_keys: set[tuple[str, str]] = set()

_TS_SUFFIXES = (".tsx", ".ts", ".mts", ".cts")
_VALID_LANGUAGES = frozenset({"python", "typescript"})
_VALID_MODES = frozenset({"unit", "property"})
_VALID_VERDICTS = frozenset({"CONFIRMED_BUG", "AMBIGUOUS_SPEC", "TEST_ERROR"})
_TS_FUNCTION_NODES = frozenset(
    {
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "function_expression",
        "arrow_function",
    }
)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\r?\n(.*?)```", re.DOTALL)
_TS_IMPORT_RE = re.compile(
    r"""^\s*import\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?['"]([^'"]+)['"]""",
    re.MULTILINE,
)

LLMFn = Callable[[str, str], str]


class ContractValidationError(ValueError):
    """Raised when a MaskedContract or VerifiedFailure violates schema.json."""


class TestGenerationError(RuntimeError):
    """Raised when generated tests fail validation after all repair retries."""

    __test__ = False

    def __init__(
        self,
        message: str,
        *,
        last_code: str = "",
        last_error: str = "",
        attempts: int = 0,
    ) -> None:
        super().__init__(message)
        self.last_code = last_code
        self.last_error = last_error
        self.attempts = attempts


@dataclass(frozen=True)
class LLMConfig:
    """Resolved provider configuration for LLM requests."""

    provider: str
    api_key: str
    model: str
    base_url: str
    api_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationResult:
    """Output and retry metadata from test generation."""

    code: str
    language: str
    file_path: str
    target_module: str
    attempts: int
    repair_errors: list[str] = field(default_factory=list)


def load_schema() -> dict[str, Any]:
    """Load the shared BlindSpec JSON Schema from contracts/schema.json."""
    with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _schema_required_keys(def_name: str) -> frozenset[str]:
    schema = load_schema()
    definition = schema["$defs"][def_name]
    return frozenset(definition["required"])


def _is_relative_posix_path(value: str) -> bool:
    if not value or not value.strip() or "\x00" in value:
        return False
    if "\\" in value or value.startswith("/") or _WINDOWS_DRIVE_RE.match(value):
        return False
    parts = PurePosixPath(value).parts
    return ".." not in parts and len(parts) > 0


def _assert_python_bodies_masked(masked_source: str) -> None:
    if not masked_source.strip():
        return
    try:
        tree = ast.parse(masked_source)
    except SyntaxError as exc:
        raise ContractValidationError(
            f"Python masked_source is not valid syntax: {exc.msg} (line {exc.lineno})"
        ) from exc

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for idx, stmt in enumerate(node.body):
            if (
                idx == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and stmt.value.value is Ellipsis
            ):
                continue
            if isinstance(stmt, ast.Pass):
                continue
            raise ContractValidationError(
                f"masked_source leaks unmasked body in Python function '{node.name}' "
                f"(line {getattr(stmt, 'lineno', '?')})."
            )


def _ts_language(file_path: str) -> Any:
    if tree_sitter is None or tree_sitter_typescript is None:
        return None
    raw_lang = (
        tree_sitter_typescript.language_tsx()
        if file_path.endswith(".tsx")
        else tree_sitter_typescript.language_typescript()
    )
    return tree_sitter.Language(raw_lang)


def _assert_ts_bodies_masked(masked_source: str, file_path: str) -> None:
    if not masked_source.strip():
        return
    lang = _ts_language(file_path)
    if lang is None:
        return
    parser = tree_sitter.Parser(lang)
    tree = parser.parse(masked_source.encode("utf-8"))
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type in _TS_FUNCTION_NODES and not node.has_error:
            body = node.child_by_field_name("body")
            if body is not None and body.type == "statement_block":
                non_comment = [
                    child for child in body.named_children if child.type != "comment"
                ]
                if non_comment:
                    line = non_comment[0].start_point[0] + 1
                    raise ContractValidationError(
                        "masked_source leaks unmasked body in TypeScript function "
                        f"(line {line})."
                    )
        stack.extend(node.children)


def validate_masked_contract(contract: Any) -> dict[str, Any]:
    """Validate and copy a MaskedContract mapping strictly against schema.json.

    Rejects extra keys (e.g. raw_source) and unmasked function bodies.
    """
    if not isinstance(contract, Mapping):
        raise ContractValidationError(
            f"MaskedContract must be a mapping, got {type(contract).__name__}."
        )

    required = _schema_required_keys("MaskedContract")
    actual = frozenset(contract.keys())
    extra = sorted(actual - required)
    if extra:
        raise ContractValidationError(
            f"Unexpected fields in MaskedContract (additionalProperties=false): {extra}"
        )
    missing = sorted(required - actual)
    if missing:
        raise ContractValidationError(
            f"Missing required fields in MaskedContract: {missing}"
        )

    file_path = contract["file_path"]
    if not isinstance(file_path, str) or not _is_relative_posix_path(file_path):
        raise ContractValidationError(
            "MaskedContract.file_path must be a non-empty repository-relative POSIX path."
        )

    language = contract["language"]
    if not isinstance(language, str) or language not in _VALID_LANGUAGES:
        raise ContractValidationError(
            f"MaskedContract.language must be one of {sorted(_VALID_LANGUAGES)}, got {language!r}."
        )

    spec_text = contract["spec_text"]
    if not isinstance(spec_text, str):
        raise ContractValidationError("MaskedContract.spec_text must be a string.")

    masked_source = contract["masked_source"]
    if not isinstance(masked_source, str):
        raise ContractValidationError("MaskedContract.masked_source must be a string.")

    changed_symbols = contract["changed_symbols"]
    if not isinstance(changed_symbols, list) or not all(
        isinstance(sym, str) for sym in changed_symbols
    ):
        raise ContractValidationError(
            "MaskedContract.changed_symbols must be a list of strings."
        )

    if language == "python":
        _assert_python_bodies_masked(masked_source)
    else:
        _assert_ts_bodies_masked(masked_source, file_path)

    return {
        "file_path": file_path,
        "language": language,
        "spec_text": spec_text,
        "masked_source": masked_source,
        "changed_symbols": list(changed_symbols),
    }


def validate_verified_failure(failure: Any) -> dict[str, Any]:
    """Validate and copy a VerifiedFailure mapping strictly against schema.json."""
    if not isinstance(failure, Mapping):
        raise ContractValidationError(
            f"VerifiedFailure must be a mapping, got {type(failure).__name__}."
        )

    required = _schema_required_keys("VerifiedFailure")
    actual = frozenset(failure.keys())
    extra = sorted(actual - required)
    if extra:
        raise ContractValidationError(
            f"Unexpected fields in VerifiedFailure (additionalProperties=false): {extra}"
        )
    missing = sorted(required - actual)
    if missing:
        raise ContractValidationError(
            f"Missing required fields in VerifiedFailure: {missing}"
        )

    for key in ("symbol", "test_code", "spec_quote"):
        if not isinstance(failure[key], str):
            raise ContractValidationError(f"VerifiedFailure.{key} must be a string.")

    verdict = failure["verdict"]
    if not isinstance(verdict, str) or verdict not in _VALID_VERDICTS:
        raise ContractValidationError(
            f"VerifiedFailure.verdict must be one of {sorted(_VALID_VERDICTS)}, got {verdict!r}."
        )

    counterexample = failure["minimal_counterexample"]
    try:
        json.dumps(counterexample, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(
            f"VerifiedFailure.minimal_counterexample must be valid JSON: {exc}"
        ) from exc

    return {
        "symbol": failure["symbol"],
        "test_code": failure["test_code"],
        "minimal_counterexample": counterexample,
        "verdict": verdict,
        "spec_quote": failure["spec_quote"],
    }


def _parse_api_keys(raw: str) -> list[str]:
    """Split a comma-separated API key string into clean non-empty keys."""
    return [part.strip() for part in raw.split(",") if part.strip()]


def _reset_llm_rate_state() -> None:
    """Reset round-robin key index, pacing, and exhausted-key state (intended for tests)."""
    global _gemini_key_cursor
    with _rate_limit_lock:
        _gemini_key_cursor = 0
        _last_request_slots.clear()
        _exhausted_keys.clear()


def _mark_key_exhausted(provider: str, api_key: str) -> None:
    with _rate_limit_lock:
        _exhausted_keys.add((provider, api_key))


def _is_quota_exhausted_429(exc: _RetryableHTTPError) -> bool:
    """Distinguish exhausted-quota 429s (deprioritize key) from transient RPM 429s."""
    if exc.code != 429:
        return False
    detail = (exc.detail or "").lower()
    rpm_markers = ("per minute", "perminute", "requests per minute", "rpm")
    daily_or_zero_markers = ("per day", "perday", "per_day", "limit: 0", "limit:0")
    hard_quota_markers = (
        "exceeded your current quota",
        "insufficient_quota",
        "billing",
    )
    if any(marker in detail for marker in daily_or_zero_markers):
        return True
    if any(marker in detail for marker in rpm_markers):
        return False
    if any(marker in detail for marker in hard_quota_markers):
        return True
    return "resource_exhausted" in detail or "quota exceeded" in detail


def _pick_starting_key_index(provider: str, num_keys: int) -> int:
    global _gemini_key_cursor
    if provider != "gemini" or num_keys <= 1:
        return 0
    with _rate_limit_lock:
        idx = _gemini_key_cursor % num_keys
        _gemini_key_cursor = (_gemini_key_cursor + 1) % num_keys
        return idx


def _resolve_min_interval_s(provider: str) -> float:
    raw = os.environ.get("BLINDSPEC_MIN_INTERVAL_S")
    if raw is not None and raw.strip():
        try:
            return max(0.0, float(raw.strip()))
        except ValueError as exc:
            raise RuntimeError(f"Invalid BLINDSPEC_MIN_INTERVAL_S value: {raw!r}") from exc
    if provider == "gemini":
        return DEFAULT_GEMINI_MIN_INTERVAL_S
    return 0.0


def _pace_request(provider: str, api_key: str, min_interval_s: float) -> None:
    if min_interval_s <= 0.0:
        return
    slot_key = (provider, api_key)
    with _rate_limit_lock:
        now = time.monotonic()
        last = _last_request_slots.get(slot_key)
        if last is None:
            wait_s = 0.0
            _last_request_slots[slot_key] = now
        else:
            target = last + min_interval_s
            wait_s = max(0.0, target - now)
            _last_request_slots[slot_key] = max(now, target)
    if wait_s > 0.0:
        time.sleep(wait_s)


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, delta)


class _RetryableHTTPError(RuntimeError):
    def __init__(self, code: int, detail: str, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {code}: {detail}")
        self.code = code
        self.detail = detail
        self.retry_after = retry_after


def resolve_llm_config(
    provider: str | None = None,
    model: str | None = None,
) -> LLMConfig:
    """Resolve LLM provider, API key(s), model, and base URL from environment vars."""
    raw_selected = (provider or os.environ.get("BLINDSPEC_PROVIDER") or "").strip().lower()
    selected = _PROVIDER_ALIASES.get(raw_selected, raw_selected)

    if not selected:
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            selected = "gemini"
        elif os.environ.get("OPENAI_API_KEY"):
            selected = "openai"
        elif os.environ.get("GROQ_API_KEY"):
            selected = "groq"
        elif os.environ.get("OPENROUTER_API_KEY"):
            selected = "openrouter"
        elif os.environ.get("DEEPSEEK_API_KEY"):
            selected = "deepseek"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            selected = "anthropic"
        else:
            raise RuntimeError(
                "No LLM provider configured. Set BLINDSPEC_PROVIDER and one of: "
                "GEMINI_API_KEY/GOOGLE_API_KEY, OPENAI_API_KEY (with optional OPENAI_BASE_URL), "
                "GROQ_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY, or ANTHROPIC_API_KEY."
            )

    if selected not in DEFAULT_MODELS:
        raise RuntimeError(
            f"Unsupported LLM provider {selected!r}. Expected one of: "
            f"{sorted(DEFAULT_MODELS)}."
        )

    if selected == "gemini":
        raw_keys = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        keys = _parse_api_keys(raw_keys)
        if not keys:
            raise RuntimeError(
                "Gemini provider selected, but GEMINI_API_KEY / GOOGLE_API_KEY is not set."
            )
        api_key = keys[0]
        api_keys = tuple(keys)
        resolved_model = (
            model
            or os.environ.get("GEMINI_MODEL")
            or os.environ.get("BLINDSPEC_MODEL")
            or DEFAULT_MODELS["gemini"]
        ).strip()
        base_url = (
            os.environ.get("GEMINI_BASE_URL") or DEFAULT_BASE_URLS["gemini"]
        ).rstrip("/")
    elif selected in _OPENAI_COMPAT_PROVIDERS:
        key_env, model_env, base_env = _OPENAI_COMPAT_ENV[selected]
        raw_key = os.environ.get(key_env) or os.environ.get("OPENAI_API_KEY") or ""
        api_key = raw_key.strip()
        if not api_key:
            hint = key_env if key_env == "OPENAI_API_KEY" else f"{key_env} / OPENAI_API_KEY"
            raise RuntimeError(f"Provider {selected!r} selected, but {hint} is not set.")
        api_keys = (api_key,)
        resolved_model = (
            model
            or os.environ.get(model_env)
            or os.environ.get("OPENAI_MODEL")
            or os.environ.get("BLINDSPEC_MODEL")
            or DEFAULT_MODELS[selected]
        ).strip()
        base_url = (
            os.environ.get(base_env)
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_BASE_URLS[selected]
        ).rstrip("/")
    else:
        api_key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError(
                "Anthropic provider selected, but ANTHROPIC_API_KEY is not set."
            )
        api_keys = (api_key,)
        resolved_model = (
            model
            or os.environ.get("ANTHROPIC_MODEL")
            or os.environ.get("BLINDSPEC_MODEL")
            or DEFAULT_MODELS["anthropic"]
        ).strip()
        base_url = (
            os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_BASE_URLS["anthropic"]
        ).rstrip("/")

    return LLMConfig(
        provider=selected,
        api_key=api_key,
        model=resolved_model,
        base_url=base_url,
        api_keys=api_keys,
    )


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1200]
        if exc.code in RETRYABLE_HTTP_CODES:
            retry_after = _parse_retry_after(getattr(exc, "headers", None))
            raise _RetryableHTTPError(exc.code, detail, retry_after=retry_after) from exc
        raise RuntimeError(f"LLM HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM network error calling {url}: {exc.reason}") from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LLM returned invalid JSON response: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("LLM returned unexpected non-object JSON payload.")
    return parsed


def _post_json_with_retry(
    url: str,
    headers_builder: Callable[[str], dict[str, str]],
    payload: dict[str, Any],
    *,
    timeout: float,
    provider: str,
    api_keys: list[str],
    min_interval_s: float,
    max_retries: int = MAX_LLM_RETRIES,
) -> dict[str, Any]:
    """POST JSON with pacing, key rotation, quota-exhausted failover, and 429/503 backoff."""
    keys = api_keys or [""]
    with _rate_limit_lock:
        dead_keys = {k for (p, k) in _exhausted_keys if p == provider}
    active_keys = [k for k in keys if k not in dead_keys]
    if not active_keys:
        raise RuntimeError(
            f"LLM HTTP 429 from {url}: all {len(keys)} {provider} API key(s) are quota-exhausted."
        )

    key_idx = _pick_starting_key_index(provider, len(active_keys))
    keys_tried_in_round = 0
    backoff_attempt = 0
    transient_attempts = 0
    exhausted_skips = 0
    max_exhausted_skips = len(active_keys)

    while True:
        active_key = active_keys[key_idx]
        _pace_request(provider, active_key, min_interval_s)
        try:
            return _post_json(url, headers_builder(active_key), payload, timeout=timeout)
        except _RetryableHTTPError as exc:
            if _is_quota_exhausted_429(exc):
                _mark_key_exhausted(provider, active_key)
                active_keys.pop(key_idx)
                exhausted_skips += 1
                if not active_keys or exhausted_skips > max_exhausted_skips:
                    raise RuntimeError(
                        f"LLM HTTP 429 from {url}: all {len(keys)} {provider} API key(s) are quota-exhausted: {exc.detail}"
                    ) from exc
                key_idx %= len(active_keys)
                keys_tried_in_round = 0
                continue

            if transient_attempts >= max_retries:
                raise RuntimeError(
                    f"LLM HTTP {exc.code} from {url} after {max_retries + 1} attempts: {exc.detail}"
                ) from exc
            transient_attempts += 1
            keys_tried_in_round += 1
            if exc.code == 429 and len(active_keys) > 1 and keys_tried_in_round < len(active_keys):
                # Switch immediately to the next healthy key before falling back to sleep.
                key_idx = (key_idx + 1) % len(active_keys)
                continue
            if exc.code == 429 and len(active_keys) > 1:
                key_idx = (key_idx + 1) % len(active_keys)
                keys_tried_in_round = 0
            wait_s = (
                exc.retry_after
                if exc.retry_after is not None
                else BACKOFF_SCHEDULE_S[min(backoff_attempt, len(BACKOFF_SCHEDULE_S) - 1)]
            )
            backoff_attempt += 1
            time.sleep(wait_s)


def call_llm_with_usage(
    system_prompt: str,
    user_prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.2,
    timeout: float = 60.0,
) -> tuple[str, int, int]:
    """Call Gemini, OpenAI, or Anthropic REST API and return (text, prompt_tokens, completion_tokens)."""
    cfg = resolve_llm_config(provider=provider, model=model)
    base_url = api_base.rstrip("/") if api_base else cfg.base_url
    min_interval_s = _resolve_min_interval_s(cfg.provider)
    keys = list(cfg.api_keys) if cfg.api_keys else [cfg.api_key]

    if cfg.provider == "gemini":
        url = f"{base_url}/models/{cfg.model}:generateContent"
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        data = _post_json_with_retry(
            url,
            lambda k: {"x-goog-api-key": k},
            payload,
            timeout=timeout,
            provider=cfg.provider,
            api_keys=keys,
            min_interval_s=min_interval_s,
        )
        candidates = data.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount", 0))
        completion_tokens = int(usage.get("candidatesTokenCount", 0))
    elif cfg.provider in _OPENAI_COMPAT_PROVIDERS:
        url = f"{base_url}/chat/completions"
        payload = {
            "model": cfg.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _post_json_with_retry(
            url,
            lambda k: {"Authorization": f"Bearer {k}"},
            payload,
            timeout=timeout,
            provider=cfg.provider,
            api_keys=keys,
            min_interval_s=min_interval_s,
        )
        choices = data.get("choices") or []
        message = choices[0].get("message") or {} if choices else {}
        content = message.get("content", "")
        text = content if isinstance(content, str) else ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
    else:
        url = f"{base_url}/v1/messages"
        payload = {
            "model": cfg.model,
            "max_tokens": 4096,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        data = _post_json_with_retry(
            url,
            lambda k: {
                "x-api-key": k,
                "anthropic-version": "2023-06-01",
            },
            payload,
            timeout=timeout,
            provider=cfg.provider,
            api_keys=keys,
            min_interval_s=min_interval_s,
        )
        blocks = data.get("content") or []
        text = "".join(
            b.get("text", "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens", 0))
        completion_tokens = int(usage.get("output_tokens", 0))

    if not text.strip():
        raise RuntimeError(f"LLM provider '{cfg.provider}' returned empty text.")
    return text, prompt_tokens, completion_tokens


def call_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    timeout: float = 60.0,
) -> str:
    """Call Gemini, OpenAI, or Anthropic REST API using environment credentials."""
    text, _, _ = call_llm_with_usage(
        system_prompt,
        user_prompt,
        provider=provider,
        model=model,
        timeout=timeout,
    )
    return text


def target_module_from_path(file_path: str, language: str = "python") -> str:
    """Derive the importable module path for a repo-relative POSIX file path."""
    path = PurePosixPath(file_path)
    if language == "python":
        without_ext = path.with_suffix("") if path.suffix == ".py" else path
        parts = list(without_ext.parts)
        if parts and parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts)

    raw = path.as_posix()
    for suffix in _TS_SUFFIXES:
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    if raw.endswith("/index"):
        raw = raw[: -len("/index")]
    if not raw.startswith("./") and not raw.startswith("../"):
        raw = f"./{raw}"
    return raw


def extract_code_block(response: str, language: str) -> str:
    """Extract the primary code block from an LLM response."""
    preferred_tags = (
        {"python", "py"}
        if language == "python"
        else {"typescript", "ts", "tsx"}
    )
    matches = list(_FENCE_RE.finditer(response))
    if not matches:
        return response.strip()

    preferred = [
        m.group(2).strip()
        for m in matches
        if m.group(1).strip().lower() in preferred_tags
    ]
    if preferred:
        return max(preferred, key=len)
    return max((m.group(2).strip() for m in matches), key=len)


def _validate_mode(mode: str) -> str:
    normalized = (mode or "property").strip().lower()
    if normalized not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode {mode!r}. Expected one of: {sorted(_VALID_MODES)}."
        )
    return normalized


TS_REACT_GUIDANCE = (
    "For React, render JSX with render, screen and fireEvent imported directly from "
    "'@testing-library/react'. Avoid internal test/utils helpers. Never call components as functions."
)


def build_generation_prompts(
    contract: Mapping[str, Any],
    mode: str = "property",
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) using ONLY MaskedContract fields."""
    valid = validate_masked_contract(contract)
    resolved_mode = _validate_mode(mode)
    target_module = target_module_from_path(valid["file_path"], valid["language"])
    symbols_text = ", ".join(valid["changed_symbols"]) or "(none specified)"

    if valid["language"] == "python":
        if resolved_mode == "property":
            system_prompt = (
                "You are BlindSpec, a blind specification-based test generator.\n"
                "You see ONLY the specification and masked signatures/docstrings — never the implementation.\n"
                "Emit a self-contained Python test file using pytest and Hypothesis.\n"
                "Requirements:\n"
                f"- Import changed symbols from `{target_module}`.\n"
                "- Write explicit boundary/edge-case pytest tests (empty, zero, negative, min/max, exact boundaries).\n"
                "- Write Hypothesis property-based tests using `@given(...)` and `@settings(max_examples=100, deadline=None)`.\n"
                "- Assert ONLY behavior explicitly required by `spec_text` or docstrings in `masked_source`.\n"
                "- Do NOT invent unspecified behavior or edge-case exceptions.\n"
                "- Name test functions clearly after the symbol under test (e.g., `test_<symbol>_...`).\n"
                "- Return ONLY valid Python code inside a single ```python code block."
            )
        else:
            system_prompt = (
                "You are BlindSpec, a blind specification-based test generator.\n"
                "You see ONLY the specification and masked signatures/docstrings — never the implementation.\n"
                "Emit a self-contained Python test file using pytest unit tests only (do NOT use Hypothesis).\n"
                "Requirements:\n"
                f"- Import changed symbols from `{target_module}`.\n"
                "- Write explicit boundary/edge-case pytest unit tests (empty, zero, negative, min/max, exact boundaries).\n"
                "- Assert ONLY behavior explicitly required by `spec_text` or docstrings in `masked_source`.\n"
                "- Do NOT invent unspecified behavior or edge-case exceptions.\n"
                "- Name test functions clearly after the symbol under test (e.g., `test_<symbol>_...`).\n"
                "- Return ONLY valid Python code inside a single ```python code block."
            )
    else:
        if resolved_mode == "property":
            system_prompt = (
                "You are BlindSpec, a blind specification-based test generator.\n"
                "You see ONLY the specification and masked signatures/JSDoc — never the implementation.\n"
                "Emit a self-contained TypeScript test file using vitest and fast-check.\n"
                "Requirements:\n"
                "- Import `{ describe, it, expect }` from `'vitest'` and `* as fc` from `'fast-check'`.\n"
                f"- {TS_REACT_GUIDANCE}\n"
                f"- Import changed symbols from `'{target_module}'`.\n"
                "- The test file runs from the repository root, so keep all relative imports repo-root relative (e.g., `'./src/...'` or `'./packages/...'`).\n"
                "- Write explicit boundary/edge-case `it(...)` tests (empty, zero, negative, min/max, exact boundaries).\n"
                "- Write fast-check property-based tests using `it('...', async () => { await fc.assert(fc.property(...)); })` (compatible with fast-check v3–v5).\n"
                "- Assert ONLY behavior explicitly required by `spec_text` or JSDoc in `masked_source`.\n"
                "- Do NOT invent unspecified behavior or edge-case exceptions.\n"
                "- Return ONLY valid TypeScript code inside a single ```typescript code block."
            )
        else:
            system_prompt = (
                "You are BlindSpec, a blind specification-based test generator.\n"
                "You see ONLY the specification and masked signatures/JSDoc — never the implementation.\n"
                "Emit a self-contained TypeScript test file using vitest unit tests only (do NOT use fast-check).\n"
                "Requirements:\n"
                "- Import `{ describe, it, expect }` from `'vitest'`.\n"
                f"- {TS_REACT_GUIDANCE}\n"
                f"- Import changed symbols from `'{target_module}'`.\n"
                "- The test file runs from the repository root, so keep all relative imports repo-root relative (e.g., `'./src/...'` or `'./packages/...'`).\n"
                "- Write explicit boundary/edge-case `it(...)` unit tests (empty, zero, negative, min/max, exact boundaries).\n"
                "- Assert ONLY behavior explicitly required by `spec_text` or JSDoc in `masked_source`.\n"
                "- Do NOT invent unspecified behavior or edge-case exceptions.\n"
                "- Return ONLY valid TypeScript code inside a single ```typescript code block."
            )

    user_prompt = (
        f"File path: {valid['file_path']}\n"
        f"Language: {valid['language']}\n"
        f"Import module: {target_module}\n"
        f"Changed symbols: {symbols_text}\n\n"
        f"Specification:\n{valid['spec_text']}\n\n"
        f"Masked source:\n```{valid['language']}\n{valid['masked_source']}\n```"
    )
    return system_prompt, user_prompt


def build_repair_prompts(
    contract: Mapping[str, Any],
    previous_code: str,
    error_message: str,
    mode: str = "property",
) -> tuple[str, str]:
    """Build repair prompts fixing syntax/import errors without leaking raw source."""
    valid = validate_masked_contract(contract)
    resolved_mode = _validate_mode(mode)
    system_prompt, contract_prompt = build_generation_prompts(valid, mode=resolved_mode)
    coverage_desc = (
        "boundary and property-based coverage"
        if resolved_mode == "property"
        else "boundary unit test coverage"
    )
    repair_system = (
        f"{system_prompt}\n\n"
        "You are repairing a syntax or import error in the previously generated test file.\n"
        f"Fix ONLY the syntax/import error while keeping {coverage_desc}.\n"
        f"Return ONLY the corrected {valid['language']} test file inside a single code block."
    )
    repair_user = (
        f"{contract_prompt}\n\n"
        f"Previous generated tests:\n```{valid['language']}\n{previous_code}\n```\n\n"
        f"Error to fix:\n{error_message}"
    )
    return repair_system, repair_user


def _defined_python_symbols(masked_source: str) -> set[str]:
    names: set[str] = set()
    if not masked_source.strip():
        return names
    try:
        tree = ast.parse(masked_source)
    except SyntaxError:
        return names
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _module_exists_in_repo(top_level: str, repo_root: Path | None) -> bool:
    if repo_root is None:
        return False
    return (
        (repo_root / f"{top_level}.py").is_file()
        or (repo_root / top_level / "__init__.py").is_file()
        or (repo_root / top_level).is_dir()
    )


def _check_python_ast_imports(
    tree: ast.Module,
    valid_contract: dict[str, Any],
    repo_root: Path | None,
) -> str | None:
    target_module = target_module_from_path(valid_contract["file_path"], "python")
    target_top = target_module.split(".")[0] if target_module else ""
    allowed_target_symbols = _defined_python_symbols(valid_contract["masked_source"])
    allowed_target_symbols.update(
        sym.split(".")[0] for sym in valid_contract["changed_symbols"] if sym
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top == target_top or _module_exists_in_repo(top, repo_root):
                    continue
                try:
                    spec = importlib.util.find_spec(top)
                except (ImportError, ValueError):
                    spec = None
                if spec is None:
                    return f"ImportError: cannot find module '{alias.name}' (line {node.lineno})"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                return (
                    f"ImportError: relative imports are not allowed in generated tests "
                    f"(line {node.lineno})"
                )
            mod = node.module or ""
            top = mod.split(".")[0] if mod else ""
            if mod == target_module:
                if repo_root is None and allowed_target_symbols:
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name not in allowed_target_symbols:
                            return (
                                f"ImportError: cannot import name '{alias.name}' "
                                f"from '{mod}' (line {node.lineno})"
                            )
                continue
            if top and (top == target_top or _module_exists_in_repo(top, repo_root)):
                continue
            if not top:
                continue
            try:
                spec = importlib.util.find_spec(top)
            except (ImportError, ValueError):
                spec = None
            if spec is None:
                return f"ImportError: cannot find module '{mod}' (line {node.lineno})"
    return None


def _check_python_collect(
    test_code: str,
    repo_root: Path,
    python_executable: str | None,
    timeout: float,
) -> str | None:
    exe = python_executable or sys.executable
    env = os.environ.copy()
    repo_str = str(repo_root.resolve())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    with tempfile.TemporaryDirectory(prefix="blindspec_check_") as tmpdir:
        test_file = Path(tmpdir) / "test_blindspec_check.py"
        test_file.write_text(test_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [
                    exe,
                    "-m",
                    "pytest",
                    str(test_file),
                    "--collect-only",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-o",
                    "addopts=",
                ],
                cwd=repo_str,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"TimeoutError: pytest --collect-only exceeded {timeout:.1f}s"

    if proc.returncode != 0:
        output = (proc.stdout + "\n" + proc.stderr).strip()
        return output[:2000] or f"pytest --collect-only exited with code {proc.returncode}"
    return None


def _find_first_ts_error(root: Any) -> Any | None:
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            return node
        for child in reversed(node.children):
            if child.has_error or child.is_missing:
                stack.append(child)
    return None


def _check_ts_delimiters(code: str) -> str | None:
    pairs = {")": "(", "}": "{", "]": "["}
    stack: list[tuple[str, int]] = []
    i = 0
    line = 1
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "\n":
            line += 1
        elif ch == "/" and i + 1 < n and code[i + 1] == "/":
            i = code.find("\n", i + 2)
            if i == -1:
                break
            line += 1
        elif ch == "/" and i + 1 < n and code[i + 1] == "*":
            end = code.find("*/", i + 2)
            if end == -1:
                return f"SyntaxError: unterminated block comment starting at line {line}"
            line += code.count("\n", i, end + 2)
            i = end + 1
        elif ch in {"'", '"', "`"}:
            quote = ch
            start_line = line
            i += 1
            while i < n:
                if code[i] == "\\":
                    i += 2
                    continue
                if code[i] == "\n":
                    line += 1
                if code[i] == quote:
                    break
                i += 1
            else:
                return f"SyntaxError: unterminated string literal starting at line {start_line}"
        elif ch in "({[":
            stack.append((ch, line))
        elif ch in ")}]":
            if not stack or stack[-1][0] != pairs[ch]:
                return f"SyntaxError: unexpected '{ch}' at line {line}"
            stack.pop()
        i += 1
    if stack:
        unclosed, open_line = stack[-1]
        return f"SyntaxError: unclosed '{unclosed}' from line {open_line}"
    return None


def _check_ts_imports(code: str, repo_root: Path | None) -> str | None:
    if repo_root is None:
        return None
    node_modules = repo_root / "node_modules"
    for spec in _TS_IMPORT_RE.findall(code):
        if spec.startswith("."):
            candidate = (repo_root / spec).resolve()
            variants = [
                candidate,
                *(candidate.with_suffix(ext) for ext in (*_TS_SUFFIXES, ".js", ".jsx")),
                *(candidate / f"index{ext}" for ext in (*_TS_SUFFIXES, ".js", ".jsx")),
            ]
            if not any(p.is_file() for p in variants):
                return f"ImportError: cannot resolve relative import '{spec}'"
        elif node_modules.is_dir():
            if spec.startswith("@"):
                pkg_parts = spec.split("/")[:2]
            else:
                pkg_parts = [spec.split("/")[0]]
            pkg_dir = node_modules.joinpath(*pkg_parts)
            if not pkg_dir.exists():
                return f"ImportError: package '{spec}' is not installed in node_modules"
    return None


def check_generated_tests(
    test_code: str,
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path | None = None,
    python_executable: str | None = None,
    timeout: float = 15.0,
) -> str | None:
    """Validate generated test syntax and imports. Returns an error string or None."""
    valid = validate_masked_contract(contract)
    if not test_code or not test_code.strip():
        return "SyntaxError: generated test code is empty."

    root_path = Path(repo_root).resolve() if repo_root is not None else None

    if valid["language"] == "python":
        try:
            tree = ast.parse(test_code, filename="<generated_test>")
            compile(test_code, "<generated_test>", "exec")
        except SyntaxError as exc:
            return f"SyntaxError: {exc.msg} (line {exc.lineno}, col {exc.offset})"

        import_err = _check_python_ast_imports(tree, valid, root_path)
        if import_err is not None:
            return import_err

        if root_path is not None:
            return _check_python_collect(test_code, root_path, python_executable, timeout)
        return None

    lang = _ts_language(valid["file_path"])
    if lang is not None:
        parser = tree_sitter.Parser(lang)
        tree = parser.parse(test_code.encode("utf-8"))
        if tree.root_node.has_error:
            err_node = _find_first_ts_error(tree.root_node)
            if err_node is not None:
                line, col = err_node.start_point
                return f"SyntaxError: TypeScript parse error at line {line + 1}, col {col + 1}"
            return "SyntaxError: TypeScript parse error in generated tests."
    else:
        delim_err = _check_ts_delimiters(test_code)
        if delim_err is not None:
            return delim_err

    return _check_ts_imports(test_code, root_path)


def generate_tests_with_meta(
    contract: Mapping[str, Any],
    *,
    llm_fn: LLMFn | None = None,
    provider: str | None = None,
    model: str | None = None,
    repo_root: str | Path | None = None,
    max_retries: int = 2,
    python_executable: str | None = None,
    timeout: float = 15.0,
    mode: str = "property",
) -> GenerationResult:
    """Generate and validate tests from a MaskedContract, repairing up to max_retries."""
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0.")

    resolved_mode = _validate_mode(mode)
    valid = validate_masked_contract(contract)
    target_module = target_module_from_path(valid["file_path"], valid["language"])
    invoke_llm: LLMFn = llm_fn or (
        lambda sys_p, usr_p: call_llm(
            sys_p, usr_p, provider=provider, model=model, timeout=max(timeout, 60.0)
        )
    )

    repair_errors: list[str] = []
    last_code = ""
    last_error = ""
    total_attempts = max_retries + 1

    for attempt in range(1, total_attempts + 1):
        if attempt == 1:
            sys_prompt, usr_prompt = build_generation_prompts(valid, mode=resolved_mode)
        else:
            sys_prompt, usr_prompt = build_repair_prompts(
                valid, last_code, last_error, mode=resolved_mode
            )

        raw_response = invoke_llm(sys_prompt, usr_prompt)
        candidate = extract_code_block(raw_response, valid["language"])
        err = check_generated_tests(
            candidate,
            valid,
            repo_root=repo_root,
            python_executable=python_executable,
            timeout=timeout,
        )
        if err is None:
            return GenerationResult(
                code=candidate,
                language=valid["language"],
                file_path=valid["file_path"],
                target_module=target_module,
                attempts=attempt,
                repair_errors=repair_errors,
            )

        last_code = candidate
        last_error = err
        repair_errors.append(err)

    raise TestGenerationError(
        f"Generated tests still failed validation after {total_attempts} attempt(s): "
        f"{last_error}",
        last_code=last_code,
        last_error=last_error,
        attempts=total_attempts,
    )


def generate_tests(
    contract: Mapping[str, Any],
    *,
    llm_fn: LLMFn | None = None,
    provider: str | None = None,
    model: str | None = None,
    repo_root: str | Path | None = None,
    max_retries: int = 2,
    python_executable: str | None = None,
    timeout: float = 15.0,
    mode: str = "property",
) -> str:
    """Generate validated tests from a MaskedContract (default mode='property')."""
    result = generate_tests_with_meta(
        contract,
        llm_fn=llm_fn,
        provider=provider,
        model=model,
        repo_root=repo_root,
        max_retries=max_retries,
        python_executable=python_executable,
        timeout=timeout,
        mode=mode,
    )
    return result.code
