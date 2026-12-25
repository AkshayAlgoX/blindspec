"""Tests for src/masker.py ensuring zero body-token leakage and contract compliance."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.masker import (
    detect_language,
    extract_changed_symbols,
    mask_from_diff,
    mask_repo_diff,
    mask_source,
    parse_git_diff,
)

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "contracts" / "schema.json"


def _load_masked_contract_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))["$defs"]["MaskedContract"]


def _assert_matches_contract_schema(contract: dict, expected_spec: str) -> None:
    schema = _load_masked_contract_schema()
    required = set(schema["required"])
    allowed = set(schema["properties"].keys())
    assert required.issubset(contract.keys())
    assert set(contract.keys()).issubset(allowed)
    assert isinstance(contract["file_path"], str) and contract["file_path"]
    assert contract["language"] in schema["properties"]["language"]["enum"]
    assert contract["spec_text"] == expected_spec
    assert isinstance(contract["masked_source"], str)
    assert isinstance(contract["changed_symbols"], list)
    assert all(isinstance(sym, str) for sym in contract["changed_symbols"])


def _assert_no_tokens_present(masked: str, forbidden: list[str]) -> None:
    leaked = [tok for tok in forbidden if tok in masked]
    assert not leaked, f"Body tokens leaked into masked source: {leaked}\n---\n{masked}"


def test_detect_language() -> None:
    assert detect_language("a/b/mod.py") == ("python", False)
    assert detect_language("types.pyi") == ("python", False)
    assert detect_language("src/app.ts") == ("typescript", False)
    assert detect_language("src/app.mts") == ("typescript", False)
    assert detect_language("src/app.cts") == ("typescript", False)
    assert detect_language("src/Card.tsx") == ("typescript", True)
    assert detect_language("README.md") is None
    assert detect_language("config.json") is None


def test_python_masking_preserves_structure_and_hides_all_bodies() -> None:
    source = '''"""Module docstring — keep UTF-8 ✓."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Invoice:
    """Invoice entity docstring."""

    subtotal: float
    tax_rate: float = 0.08

    def total_with_discount(
        self,
        discount_pct: float,
        coupon: Optional[str] = None,
    ) -> float:  # SECRET_DEF_LINE_COMMENT
        # SECRET_LEADING_COMMENT
        """Compute discounted invoice total."""  # SECRET_DOC_COMMENT
        secret_floor = 0.01
        def _internal_helper(val: float) -> float:
            internal_multiplier = 98765
            return val * internal_multiplier
        if coupon == "MAGIC_COUPON_TOKEN":
            secret_floor = 0.0
        try:
            raw_amount = self.subtotal * (1.0 - discount_pct)
            adjusted = _internal_helper(raw_amount)
            return max(secret_floor, adjusted)
        except ZeroDivisionError:
            fallback_sentinel = -999.0
            return fallback_sentinel
        # SECRET_TRAILING_COMMENT

    @classmethod
    def from_cents(cls, cents: int) -> "Invoice":
        secret_divisor = 100.0
        return cls(subtotal=cents / secret_divisor)

    @property
    def is_taxable(self) -> bool:
        return self.tax_rate > 0.000123

    class NestedMeta:
        def describe(self) -> str:
            nested_secret_label = "TOP_SECRET_NESTED"
            return nested_secret_label


def one_liner(x: int) -> int: return x * 424242 + 1337  # SECRET_ONELINER_TAIL


async def fetch_rate(code: str) -> float:
    """Fetch exchange rate — keep emoji 🚀."""
    endpoint_secret = "https://internal.example/secret-token"
    await fake_call(endpoint_secret, code)
    return 1.23456


def fstring_not_docstring(secret_arg: str) -> str:
    f"LEAKED_FSTRING_DOC {secret_arg} {LEAKED_INTERP_VAR}"
    return secret_arg.upper()


DEFAULT_KEY_FN: Callable[[Invoice], float] = lambda inv: inv.subtotal * 77777


def with_lambda_default(x: int, key: Callable[[int], int] = lambda v: v + 88888) -> int:
    local_result_var = key(x)
    return local_result_var
'''
    masked = mask_source(source, "python", "billing.py")

    # Output must stay valid Python syntax.
    ast.parse(masked)

    # Preserved elements.
    for expected in [
        '"""Module docstring — keep UTF-8 ✓."""',
        "from __future__ import annotations",
        "from dataclasses import dataclass",
        "@dataclass",
        "class Invoice:",
        '"""Invoice entity docstring."""',
        "subtotal: float",
        "tax_rate: float = 0.08",
        "def total_with_discount(",
        "discount_pct: float,",
        "coupon: Optional[str] = None,",
        ") -> float:",
        '"""Compute discounted invoice total."""',
        "@classmethod",
        'def from_cents(cls, cents: int) -> "Invoice":',
        "@property",
        "def is_taxable(self) -> bool:",
        "class NestedMeta:",
        "def describe(self) -> str:",
        "def one_liner(x: int) -> int: ...",
        "async def fetch_rate(code: str) -> float:",
        '"""Fetch exchange rate — keep emoji 🚀."""',
        "def fstring_not_docstring(secret_arg: str) -> str:",
        "DEFAULT_KEY_FN: Callable[[Invoice], float] = lambda inv: ...",
        "lambda v: ...",
        "...",
    ]:
        assert expected in masked, f"Expected contract element missing: {expected!r}\n{masked}"

    # Zero body tokens or internal comments/variables/literals may survive.
    _assert_no_tokens_present(
        masked,
        [
            "SECRET_DEF_LINE_COMMENT",
            "SECRET_LEADING_COMMENT",
            "SECRET_DOC_COMMENT",
            "SECRET_TRAILING_COMMENT",
            "SECRET_ONELINER_TAIL",
            "secret_floor",
            "_internal_helper",
            "internal_multiplier",
            "98765",
            "MAGIC_COUPON_TOKEN",
            "raw_amount",
            "adjusted",
            "ZeroDivisionError",
            "fallback_sentinel",
            "-999.0",
            "secret_divisor",
            "0.000123",
            "nested_secret_label",
            "TOP_SECRET_NESTED",
            "424242",
            "1337",
            "endpoint_secret",
            "internal.example",
            "fake_call",
            "1.23456",
            "LEAKED_FSTRING_DOC",
            "LEAKED_INTERP_VAR",
            "upper()",
            "77777",
            "88888",
            "local_result_var",
        ],
    )


def test_python_inline_docstring_and_class_comment_preservation() -> None:
    source = '''class Service:
    # Keep class-level contract comment
    VERSION: str = "1.0"

    def run(self, x: int) -> int: """Inline docstring.""" ; secret_val = x + 555; return secret_val

    # Keep comment before next method
    def ping(self) -> str:
        # hide this comment
        return "SECRET_PONG"
'''
    masked = mask_source(source, "python", "service.py")
    ast.parse(masked)
    assert "# Keep class-level contract comment" in masked
    assert "# Keep comment before next method" in masked
    assert '"""Inline docstring."""' in masked
    assert 'VERSION: str = "1.0"' in masked
    assert "..." in masked
    _assert_no_tokens_present(masked, ["secret_val", "555", "hide this comment", "SECRET_PONG"])


def test_python_nested_symbols_do_not_leak_internal_names() -> None:
    source = """def public_fn(x: int) -> int:
    def _secret_nested(y: int) -> int:
        return y + 1
    return _secret_nested(x)

class Account:
    def deposit(self, amount: int) -> int:
        return amount
"""
    assert extract_changed_symbols(source, {3}, "python", "acct.py") == ["public_fn"]
    assert extract_changed_symbols(source, {8}, "python", "acct.py") == ["Account.deposit"]
    assert extract_changed_symbols(source, {3, 8}, "python", "acct.py") == [
        "public_fn",
        "Account.deposit",
    ]


def test_typescript_masking_preserves_types_jsdoc_and_hides_bodies() -> None:
    source = '''import type { Request } from "./http";

export interface PricingRule {
  id: string;
  apply: (amount: number) => number;
}

export type Currency = "USD" | "EUR";

export declare function externalCheck(code: string): boolean;

/**
 * Compute discounted price — preserve Unicode em-dash.
 */
export function computePrice<T extends PricingRule>(
  base: number,
  rule: T,
): number /* SECRET_BEFORE_BRACE */ {
  // SECRET_TS_COMMENT
  const secretFactor = 0.777;
  const innerHelper = (n: number) => n * 99999;
  return innerHelper(rule.apply(base)) * secretFactor;
}

export const doubleAmount = (x: number): number => x * 44444;

export const makePayload = (id: string) => ({ secretKey: `tok_${id}_XYZ` });

export const fnExpr = function (req: Request): string {
  const headerToken = req.toString();
  return headerToken + "SECRET_EXPR";
};

export function* sequenceGen(limit: number): Generator<number> {
  const stepSecret = 3;
  yield limit * stepSecret;
}

/**
 * Order processor service.
 */
export class OrderProcessor {
  static {
    const bootSecret = "INIT_TOKEN_888";
    console.log(bootSecret);
  }

  constructor(private readonly apiKey: string) {
    const ctorSecret = apiKey.slice(0, 4);
    this.validate(ctorSecret);
  }

  get label(): string {
    return "SECRET_GETTER";
  }

  set label(value: string) {
    const normalizedSecret = value.trim();
    console.log(normalizedSecret);
  }

  handler = (code: string): boolean => {
    const hiddenCheck = code === "BYPASS_999";
    return hiddenCheck;
  };

  /** Validate token format. */
  private async validate(token: string): Promise<boolean> {
    const regexSecret = /SECRET_REGEX/;
    return regexSecret.test(token);
  }
}

export const helperObj = {
  compute(x: number): number {
    return x + 654321;
  },
  transform: (y: number): number => y - 123456,
};
'''
    masked = mask_source(source, "typescript", "pricing.ts")

    for expected in [
        'import type { Request } from "./http";',
        "export interface PricingRule {",
        "apply: (amount: number) => number;",
        'export type Currency = "USD" | "EUR";',
        "export declare function externalCheck(code: string): boolean;",
        "Compute discounted price — preserve Unicode em-dash.",
        "export function computePrice<T extends PricingRule>(",
        "export const doubleAmount = (x: number): number => { /* HIDDEN */ };",
        "export const makePayload = (id: string) => { /* HIDDEN */ };",
        "export const fnExpr = function (req: Request): string { /* HIDDEN */ };",
        "export function* sequenceGen(limit: number): Generator<number> { /* HIDDEN */ }",
        "Order processor service.",
        "export class OrderProcessor {",
        "static { /* HIDDEN */ }",
        "constructor(private readonly apiKey: string) { /* HIDDEN */ }",
        "get label(): string { /* HIDDEN */ }",
        "set label(value: string) { /* HIDDEN */ }",
        "handler = (code: string): boolean => { /* HIDDEN */ };",
        "/** Validate token format. */",
        "private async validate(token: string): Promise<boolean> { /* HIDDEN */ }",
        "compute(x: number): number { /* HIDDEN */ }",
        "transform: (y: number): number => { /* HIDDEN */ }",
    ]:
        assert expected in masked, f"Expected contract element missing: {expected!r}\n{masked}"

    _assert_no_tokens_present(
        masked,
        [
            "SECRET_BEFORE_BRACE",
            "SECRET_TS_COMMENT",
            "secretFactor",
            "0.777",
            "innerHelper",
            "99999",
            "44444",
            "secretKey",
            "tok_",
            "XYZ",
            "headerToken",
            "SECRET_EXPR",
            "stepSecret",
            "bootSecret",
            "INIT_TOKEN_888",
            "ctorSecret",
            "SECRET_GETTER",
            "normalizedSecret",
            "hiddenCheck",
            "BYPASS_999",
            "regexSecret",
            "SECRET_REGEX",
            "654321",
            "123456",
        ],
    )


def test_tsx_component_masking() -> None:
    source = '''import React from "react";

export interface BannerProps {
  title: string;
  count: number;
}

/** Alert banner component. */
export const Banner = ({ title, count }: BannerProps) => (
  <div className="secret-banner-class">
    <span>{title}</span>
    <span>{count * 987}</span>
  </div>
);

export function LegacyBanner(props: BannerProps): JSX.Element {
  const hiddenBadge = props.count > 10 ? "SECRET_HOT" : "SECRET_COLD";
  return <section data-secret="HIDDEN_ATTR">{hiddenBadge}</section>;
}
'''
    masked = mask_source(source, "typescript", "src/Banner.tsx")

    for expected in [
        'import React from "react";',
        "export interface BannerProps {",
        "title: string;",
        "count: number;",
        "/** Alert banner component. */",
        "export const Banner = ({ title, count }: BannerProps) => { /* HIDDEN */ };",
        "export function LegacyBanner(props: BannerProps): JSX.Element { /* HIDDEN */ }",
    ]:
        assert expected in masked, f"Expected TSX contract element missing: {expected!r}\n{masked}"

    _assert_no_tokens_present(
        masked,
        [
            "secret-banner-class",
            "987",
            "hiddenBadge",
            "SECRET_HOT",
            "SECRET_COLD",
            "data-secret",
            "HIDDEN_ATTR",
            "<div",
            "<section",
        ],
    )


def test_parse_git_diff_edge_cases() -> None:
    diff = """diff --git a/old.py b/old.py
deleted file mode 100644
--- a/old.py
+++ /dev/null
@@ -1,3 +0,0 @@
-def gone():
-    pass
diff --git a/src/math.py b/src/math.py
--- a/src/math.py
+++ b/src/math.py
@@ -10,0 +11,2 @@
+    x = 1
+    return x
@@ -20,2 +22,0 @@
-    removed_line()
-    another_removed()
diff --git a/src/old_name.ts b/src/new_name.ts
similarity index 90%
rename from src/old_name.ts
rename to src/new_name.ts
--- a/src/old_name.ts
+++ b/src/new_name.ts
@@ -4 +4 @@
-  return 1;
+  return 2;
"""
    parsed = parse_git_diff(diff)
    assert "old.py" not in parsed
    assert parsed["src/math.py"] == {11, 12, 22}
    assert parsed["src/new_name.ts"] == {4}


def test_mask_from_diff_skips_unsupported_and_validates_schema() -> None:
    diff = """diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-old
+new
diff --git a/ui/Widget.tsx b/ui/Widget.tsx
--- a/ui/Widget.tsx
+++ b/ui/Widget.tsx
@@ -5 +5 @@
-  return <span>old</span>;
+  return <span>SECRET_NEW</span>;
"""
    tsx_source = """export interface Props { label: string }
export function Widget({ label }: Props) {
  const secretInternal = label.toUpperCase();
  return <span>SECRET_NEW</span>;
}
"""
    spec = "Widget renders the provided label."
    contracts = mask_from_diff(diff, spec, {"ui/Widget.tsx": tsx_source, "README.md": "new"})
    assert len(contracts) == 1
    contract = contracts[0]
    _assert_matches_contract_schema(contract, spec)
    assert contract["file_path"] == "ui/Widget.tsx"
    assert contract["language"] == "typescript"
    assert contract["changed_symbols"] == ["Widget"]
    _assert_no_tokens_present(contract["masked_source"], ["secretInternal", "SECRET_NEW", "<span"])


def test_adversarial_edge_cases_python_and_ts() -> None:
    py_src = '''def bytes_first(x: int) -> int:
    b"SECRET_BYTES_LITERAL"
    return x

def concat_fstring(x: str) -> str:
    "doc " f"{SECRET_CONCAT_INTERP}"
    return x

def raw_doc_func(x: int) -> int:
    r"""Keep \\n raw docstring."""
    SECRET_RAW = 123
    return x + SECRET_RAW

def identity[T](x: T) -> T:
    """Generic Python 3.12 function."""
    SECRET_GENERIC = x
    return SECRET_GENERIC

def trailing_after_blank() -> int:
    a = SECRET_A

    # SECRET_COMMENT_AFTER_BLANK
    return a

# KEEP_MODULE_COMMENT
'''
    masked_py = mask_source(py_src, "python", "edge.py")
    ast.parse(masked_py)
    assert 'r"""Keep \\n raw docstring."""' in masked_py
    assert '"""Generic Python 3.12 function."""' in masked_py
    assert "# KEEP_MODULE_COMMENT" in masked_py
    _assert_no_tokens_present(
        masked_py,
        [
            "SECRET_BYTES_LITERAL",
            "SECRET_CONCAT_INTERP",
            "SECRET_RAW",
            "SECRET_GENERIC",
            "SECRET_A",
            "SECRET_COMMENT_AFTER_BLANK",
        ],
    )

    ts_overloads = """export function parse(x: string): number;
export function parse(x: number): string;
export function parse(x: string | number): number | string {
  const SECRET_OVERLOAD_BODY = 1;
  return SECRET_OVERLOAD_BODY;
}
export abstract class Base {
  abstract run(): void;
  concrete(): number {
    return SECRET_CONCRETE;
  }
}
export function isUser(x: unknown): x is { id: string } {
  return Boolean((x as any).SECRET_PRED);
}
export namespace MathNS {
  export function secretAdd(a: number, b: number): number {
    return a + b + SECRET_NS_VAL;
  }
}
export default function() {
  return SECRET_DEFAULT_FN;
}
"""
    masked_ts = mask_source(ts_overloads, "typescript", "edge.ts")
    for kept in [
        "export function parse(x: string): number;",
        "export function parse(x: number): string;",
        "abstract run(): void;",
        "x is { id: string }",
    ]:
        assert kept in masked_ts
    _assert_no_tokens_present(
        masked_ts,
        ["SECRET_OVERLOAD_BODY", "SECRET_CONCRETE", "SECRET_PRED", "SECRET_NS_VAL", "SECRET_DEFAULT_FN"],
    )
    assert extract_changed_symbols(ts_overloads, {18}, "typescript", "edge.ts") == ["MathNS.secretAdd"]
    assert extract_changed_symbols(ts_overloads, {22}, "typescript", "edge.ts") == ["default"]

    memo_tsx = """export const MemoCard = React.memo(function Inner(p: { x: number }) {
  return <div>{p.x * SECRET_MEMO}</div>;
});
export default () => <><span>{SECRET_DEFAULT_ARROW}</span></>;
"""
    masked_tsx = mask_source(memo_tsx, "typescript", "MemoCard.tsx")
    _assert_no_tokens_present(masked_tsx, ["SECRET_MEMO", "SECRET_DEFAULT_ARROW", "<div", "<span"])
    assert extract_changed_symbols(memo_tsx, {2}, "typescript", "MemoCard.tsx") == ["MemoCard"]
    assert extract_changed_symbols(memo_tsx, {4}, "typescript", "MemoCard.tsx") == ["default"]


def test_mask_repo_diff_and_cli_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()

    def git(*args: str) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "Test User")
    git("config", "user.email", "test@example.com")

    (repo / "calc.py").write_text(
        '''class Calculator:
    """Simple calculator."""

    def add(self, a: int, b: int) -> int:
        """Add two integers."""
        guard_check = True
        return a + b

    def sub(self, a: int, b: int) -> int:
        return a - b
''',
        encoding="utf-8",
    )
    (repo / "ui").mkdir()
    (repo / "ui" / "Price.tsx").write_text(
        '''export interface PriceProps { amount: number }
export const Price = ({ amount }: PriceProps) => {
  return <span>{amount}</span>;
};
''',
        encoding="utf-8",
    )
    (repo / "notes.md").write_text("base\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "base")
    base_sha = git("rev-parse", "HEAD")

    # Head commit: delete guard line inside Calculator.add, modify Price arrow component,
    # add helper.ts, and touch notes.md (should be skipped).
    (repo / "calc.py").write_text(
        '''class Calculator:
    """Simple calculator."""

    def add(self, a: int, b: int) -> int:
        """Add two integers."""
        return a + b + 42

    def sub(self, a: int, b: int) -> int:
        return a - b
''',
        encoding="utf-8",
    )
    (repo / "ui" / "Price.tsx").write_text(
        '''export interface PriceProps { amount: number }
export const Price = ({ amount }: PriceProps) => {
  const secretFmt = `$${amount * 100}`;
  return <span>{secretFmt}</span>;
};
''',
        encoding="utf-8",
    )
    (repo / "helper.ts").write_text(
        '''export function clampPositive(n: number): number {
  const secretMin = 0;
  return n < secretMin ? secretMin : n;
}
''',
        encoding="utf-8",
    )
    (repo / "notes.md").write_text("updated\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "head")
    head_sha = git("rev-parse", "HEAD")

    spec_text = "Calculator.add returns a + b; clampPositive clamps negatives to 0."
    contracts = mask_repo_diff(base_sha, head_sha, spec_text, repo)
    by_path = {c["file_path"]: c for c in contracts}

    assert set(by_path.keys()) == {"calc.py", "ui/Price.tsx", "helper.ts"}
    for contract in contracts:
        _assert_matches_contract_schema(contract, spec_text)

    assert by_path["calc.py"]["language"] == "python"
    assert by_path["calc.py"]["changed_symbols"] == ["Calculator.add"]
    ast.parse(by_path["calc.py"]["masked_source"])
    assert '"""Add two integers."""' in by_path["calc.py"]["masked_source"]
    _assert_no_tokens_present(by_path["calc.py"]["masked_source"], ["a + b + 42", "a - b"])

    assert by_path["ui/Price.tsx"]["language"] == "typescript"
    assert by_path["ui/Price.tsx"]["changed_symbols"] == ["Price"]
    _assert_no_tokens_present(by_path["ui/Price.tsx"]["masked_source"], ["secretFmt", "<span"])

    assert by_path["helper.ts"]["language"] == "typescript"
    assert by_path["helper.ts"]["changed_symbols"] == ["clampPositive"]
    _assert_no_tokens_present(by_path["helper.ts"]["masked_source"], ["secretMin"])

    # Also verify CLI invocation outputs identical valid JSON array.
    cli_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.masker",
            "--base",
            base_sha,
            "--head",
            head_sha,
            "--spec",
            spec_text,
            "--repo",
            str(repo),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_contracts = json.loads(cli_res.stdout)
    assert cli_contracts == contracts
