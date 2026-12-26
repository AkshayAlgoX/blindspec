"""Contract validation, unified-diff parsing, tree-sitter masking, and leak auditing.

Strictly enforces contracts/schema.json ($defs.MaskedContract and $defs.VerifiedFailure)
using only stdlib + tree-sitter (tree-sitter-python, tree-sitter-typescript).
"""

from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tree_sitter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import filter as bs_filter  # noqa: E402
from src import generator as bs_generator  # noqa: E402
from src import masker as bs_masker  # noqa: E402

PY_LANGUAGE = bs_masker.PY_LANGUAGE
TS_LANGUAGE = bs_masker.TS_LANGUAGE
TSX_LANGUAGE = bs_masker.TSX_LANGUAGE

DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
PY_DEF_CTX_RE = re.compile(r"\b(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
PY_CLASS_CTX_RE = re.compile(r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)\b")
TS_FUNC_CTX_RE = re.compile(
    r"\b(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*[(<]"
)
TS_METHOD_CTX_RE = re.compile(
    r"^\s*(?:public|private|protected|static|async|readonly|override|\s)*"
    r"([A-Za-z_$][A-Za-z0-9_$]*)\s*\("
)
TS_CLASS_CTX_RE = re.compile(r"\bclass\s+([A-Za-z_$][A-Za-z0-9_$]*)\b")

TS_FUNCTION_NODE_TYPES = {
    "function_declaration",
    "generator_function_declaration",
    "function_expression",
    "generator_function",
    "method_definition",
    "arrow_function",
}

TS_ALLOWED_TOP_LEVEL = {
    "import_statement",
    "export_statement",
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
    "class_declaration",
    "abstract_class_declaration",
    "function_declaration",
    "generator_function_declaration",
    "lexical_declaration",
    "variable_declaration",
    "ambient_declaration",
    "module",
    "comment",
    "empty_statement",
}

PY_ALLOWED_TOP_LEVEL = {
    "import_statement",
    "import_from_statement",
    "future_import_statement",
    "function_definition",
    "decorated_definition",
    "class_definition",
    "comment",
    "type_alias_statement",
}


@dataclass
class DiffHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    context: str
    buggy_lines: list[str]
    fixed_lines: list[str]
    removed_lines: list[str]
    added_lines: list[str]


@dataclass
class FileDiff:
    file_path: str
    hunks: list[DiffHunk]


@dataclass
class MaskResult:
    contract: dict[str, Any]
    mask_mode: str  # "ast_body_mask" | "hunk_body_stub"
    hunk_count: int


def load_schema(schema_path: Path) -> dict[str, Any]:
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _check_json_type(value: Any, expected_type: str | list[str]) -> bool:
    types = expected_type if isinstance(expected_type, list) else [expected_type]
    for t in types:
        if t == "string" and isinstance(value, str):
            return True
        if t == "object" and isinstance(value, dict):
            return True
        if t == "array" and isinstance(value, list):
            return True
        if t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if t == "boolean" and isinstance(value, bool):
            return True
        if t == "null" and value is None:
            return True
    return False


def validate_against_def(obj: Any, schema: dict[str, Any], def_name: str) -> list[str]:
    """Validate obj strictly against schema['$defs'][def_name]. Returns error messages."""
    defs = schema.get("$defs", {})
    if def_name not in defs:
        return [f"Unknown schema definition: {def_name}"]
    definition = defs[def_name]
    errors: list[str] = []
    if not isinstance(obj, dict):
        return [f"{def_name}: expected object, got {type(obj).__name__}"]

    props = definition.get("properties", {})
    required = definition.get("required", [])
    additional = definition.get("additionalProperties", True)

    for req in required:
        if req not in obj:
            errors.append(f"{def_name}: missing required property '{req}'")

    if additional is False:
        extra = sorted(set(obj.keys()) - set(props.keys()))
        if extra:
            errors.append(f"{def_name}: unexpected properties {extra}")

    for key, spec in props.items():
        if key not in obj:
            continue
        val = obj[key]
        if "type" in spec and not _check_json_type(val, spec["type"]):
            errors.append(
                f"{def_name}.{key}: expected type {spec['type']}, got {type(val).__name__}"
            )
            continue
        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"{def_name}.{key}: value {val!r} not in enum {spec['enum']}")
        if spec.get("type") == "array" and isinstance(val, list):
            item_spec = spec.get("items", {})
            if "type" in item_spec:
                for idx, item in enumerate(val):
                    if not _check_json_type(item, item_spec["type"]):
                        errors.append(
                            f"{def_name}.{key}[{idx}]: expected {item_spec['type']}, "
                            f"got {type(item).__name__}"
                        )
    return errors


def validate_masked_contract(obj: dict[str, Any], schema: dict[str, Any] | None = None) -> list[str]:
    """Validate MaskedContract via src.generator (schema + zero unmasked body check)."""
    del schema  # src.generator validates strictly against contracts/schema.json
    try:
        bs_generator.validate_masked_contract(obj)
        return []
    except bs_generator.ContractValidationError as exc:
        return [str(exc)]


def validate_verified_failure(obj: dict[str, Any], schema: dict[str, Any] | None = None) -> list[str]:
    """Validate VerifiedFailure via src.generator against contracts/schema.json."""
    del schema
    try:
        bs_generator.validate_verified_failure(obj)
        return []
    except bs_generator.ContractValidationError as exc:
        return [str(exc)]


def reverse_unified_diff(patch_text: str) -> str:
    """Invert a gold fix diff so + and - represent introducing the bug."""
    out: list[str] = []
    for line in (patch_text or "").splitlines():
        m = HUNK_HEADER_RE.match(line)
        if m:
            old_s, old_c, new_s, new_c, ctx = m.groups()
            old_part = f"-{new_s}" + (f",{new_c}" if new_c is not None else "")
            new_part = f"+{old_s}" + (f",{old_c}" if old_c is not None else "")
            out.append(f"@@ {old_part} {new_part} @@{ctx}")
            continue
        if line.startswith(("diff --git ", "index ", "--- ", "+++ ", "new file ", "deleted file ")):
            out.append(line)
            continue
        if line.startswith("+"):
            out.append("-" + line[1:])
        elif line.startswith("-"):
            out.append("+" + line[1:])
        else:
            out.append(line)
    return "\n".join(out) + ("\n" if patch_text.endswith("\n") else "")


def parse_unified_diff(patch_text: str) -> list[FileDiff]:
    """Parse a unified diff into per-file FileDiff objects."""
    files: list[FileDiff] = []
    current_file: FileDiff | None = None
    current_hunk: DiffHunk | None = None

    for raw in (patch_text or "").splitlines():
        fm = DIFF_FILE_RE.match(raw)
        if fm:
            path = fm.group(2).strip().replace("\\", "/")
            if path == "/dev/null":
                path = fm.group(1).strip().replace("\\", "/")
            current_file = FileDiff(file_path=path, hunks=[])
            files.append(current_file)
            current_hunk = None
            continue
        hm = HUNK_HEADER_RE.match(raw)
        if hm and current_file is not None:
            old_s, old_c, new_s, new_c, ctx = hm.groups()
            current_hunk = DiffHunk(
                old_start=int(old_s),
                old_count=int(old_c) if old_c is not None else 1,
                new_start=int(new_s),
                new_count=int(new_c) if new_c is not None else 1,
                context=ctx.strip(),
                buggy_lines=[],
                fixed_lines=[],
                removed_lines=[],
                added_lines=[],
            )
            current_file.hunks.append(current_hunk)
            continue
        if current_hunk is None:
            continue
        if raw.startswith("\\ No newline at end of file"):
            continue
        if raw.startswith("-"):
            content = raw[1:]
            current_hunk.buggy_lines.append(content)
            current_hunk.removed_lines.append(content)
        elif raw.startswith("+"):
            content = raw[1:]
            current_hunk.fixed_lines.append(content)
            current_hunk.added_lines.append(content)
        elif raw.startswith(" "):
            content = raw[1:]
            current_hunk.buggy_lines.append(content)
            current_hunk.fixed_lines.append(content)
        elif raw == "":
            current_hunk.buggy_lines.append("")
            current_hunk.fixed_lines.append("")
    return files


def _dedent_lines(lines: list[str]) -> str:
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return ""
    min_indent = min(len(line) - len(line.lstrip(" \t")) for line in non_empty)
    return "\n".join(line[min_indent:] if len(line) >= min_indent else line for line in lines)


def _apply_replacements(source_bytes: bytes, edits: list[tuple[int, int, bytes]]) -> str:
    """Apply outermost non-overlapping byte-range edits."""
    if not edits:
        return source_bytes.decode("utf-8", errors="replace")
    # Sort by start ascending, then longest span first to drop nested spans.
    edits_sorted = sorted(edits, key=lambda e: (e[0], -(e[1] - e[0])))
    non_overlapping: list[tuple[int, int, bytes]] = []
    last_end = -1
    for start, end, repl in edits_sorted:
        if start < last_end:
            continue
        non_overlapping.append((start, end, repl))
        last_end = end
    # Apply from back to front.
    buf = bytearray(source_bytes)
    for start, end, repl in reversed(non_overlapping):
        buf[start:end] = repl
    return buf.decode("utf-8", errors="replace")


def _extract_hunk_symbol(context: str, language: str) -> str | None:
    if not context:
        return None
    if language == "python":
        m = PY_DEF_CTX_RE.search(context)
        if m:
            return m.group(1)
        m = PY_CLASS_CTX_RE.search(context)
        if m:
            return m.group(1)
        return None
    m = TS_FUNC_CTX_RE.search(context)
    if m:
        return m.group(1)
    m = TS_CLASS_CTX_RE.search(context)
    if m:
        return m.group(1)
    m = TS_METHOD_CTX_RE.match(context)
    if m and m.group(1) not in {"if", "for", "while", "switch", "catch", "return"}:
        return m.group(1)
    return None


def _python_line_indent(source_bytes: bytes, byte_offset: int) -> str:
    line_start = source_bytes.rfind(b"\n", 0, byte_offset) + 1
    prefix = source_bytes[line_start:byte_offset].decode("utf-8", errors="replace")
    return prefix if prefix.strip() == "" else ""


def _collect_py_symbols_and_edits(
    node: tree_sitter.Node,
    source_bytes: bytes,
    class_stack: list[str],
    symbols: list[str],
    edits: list[tuple[int, int, bytes]],
    inside_masked_fn: bool = False,
) -> None:
    if node.type == "class_definition":
        name_node = node.child_by_field_name("name")
        cls_name = name_node.text.decode("utf-8", errors="replace") if name_node else "Class"
        qual = ".".join([*class_stack, cls_name])
        if qual not in symbols:
            symbols.append(qual)
        body = node.child_by_field_name("body")
        if body is not None:
            for child in body.children:
                _collect_py_symbols_and_edits(
                    child,
                    source_bytes,
                    [*class_stack, cls_name],
                    symbols,
                    edits,
                    inside_masked_fn=inside_masked_fn,
                )
        return

    if node.type == "function_definition":
        name_node = node.child_by_field_name("name")
        fn_name = name_node.text.decode("utf-8", errors="replace") if name_node else "function"
        qual = ".".join([*class_stack, fn_name])
        if qual not in symbols:
            symbols.append(qual)
        body = node.child_by_field_name("body")
        if body is not None and not inside_masked_fn:
            # Determine if single-line body (`def f(): return 1`) or multi-line block.
            fn_header_line = node.start_point.row
            if body.start_point.row == fn_header_line:
                edits.append((body.start_byte, body.end_byte, b"..."))
            else:
                indent = _python_line_indent(source_bytes, body.start_byte)
                if not indent:
                    def_indent = _python_line_indent(source_bytes, node.start_byte)
                    indent = def_indent + "    "
                # Replace from first body byte through last body byte.
                edits.append((body.start_byte, body.end_byte, b"..."))
        return

    for child in node.children:
        _collect_py_symbols_and_edits(
            child, source_bytes, class_stack, symbols, edits, inside_masked_fn=inside_masked_fn
        )


def _py_has_unanchored_body(root: tree_sitter.Node) -> bool:
    for child in root.children:
        if child.type not in PY_ALLOWED_TOP_LEVEL:
            return True
    return False


def mask_python_hunk(hunk: DiffHunk) -> tuple[str, list[str], str]:
    """Return (masked_snippet, symbols, mask_mode) for one Python hunk (buggy side)."""
    raw_snippet = _dedent_lines(hunk.buggy_lines)
    ctx_sym = _extract_hunk_symbol(hunk.context, "python")
    if not raw_snippet.strip():
        sig = f"def {ctx_sym}(*args, **kwargs):\n    ..." if ctx_sym else "..."
        return sig, ([ctx_sym] if ctx_sym else []), "hunk_body_stub"

    parser = tree_sitter.Parser(PY_LANGUAGE)
    src_bytes = raw_snippet.encode("utf-8")
    tree = parser.parse(src_bytes)
    root = tree.root_node

    symbols: list[str] = []
    edits: list[tuple[int, int, bytes]] = []
    _collect_py_symbols_and_edits(root, src_bytes, [], symbols, edits)

    # Check if snippet contains raw mid-function statements or syntax errors.
    if root.has_error or _py_has_unanchored_body(root) or not edits:
        if ctx_sym and ctx_sym not in symbols:
            symbols.insert(0, ctx_sym)
        if ctx_sym:
            if hunk.context.strip().startswith("class "):
                return f"class {ctx_sym}:\n    ...", symbols, "hunk_body_stub"
            return f"def {ctx_sym}(*args, **kwargs):\n    ...", symbols, "hunk_body_stub"
        return "...", symbols, "hunk_body_stub"

    masked = bs_masker.mask_source(raw_snippet, "python", "hunk.py")
    try:
        ast.parse(masked)
    except SyntaxError:
        if ctx_sym and ctx_sym not in symbols:
            symbols.insert(0, ctx_sym)
        if ctx_sym:
            if hunk.context.strip().startswith("class "):
                return f"class {ctx_sym}:\n    ...", symbols, "hunk_body_stub"
            return f"def {ctx_sym}(*args, **kwargs):\n    ...", symbols, "hunk_body_stub"
        return "...", symbols, "hunk_body_stub"
    real_syms = bs_masker.extract_changed_symbols(
        raw_snippet, set(range(1, len(raw_snippet.splitlines()) + 1)), "python", "hunk.py"
    )
    merged_syms = list(dict.fromkeys([*real_syms, *symbols]))
    if ctx_sym and ctx_sym not in merged_syms:
        merged_syms.insert(0, ctx_sym)
    return masked, merged_syms, "ast_body_mask"


def _ts_var_name_for_fn(node: tree_sitter.Node) -> str | None:
    parent = node.parent
    if parent is not None and parent.type == "variable_declarator":
        name_node = parent.child_by_field_name("name")
        if name_node is not None:
            return name_node.text.decode("utf-8", errors="replace")
    if parent is not None and parent.type == "pair":
        key_node = parent.child_by_field_name("key")
        if key_node is not None:
            return key_node.text.decode("utf-8", errors="replace").strip("'\"")
    return None


def _collect_ts_symbols_and_edits(
    node: tree_sitter.Node,
    class_stack: list[str],
    symbols: list[str],
    edits: list[tuple[int, int, bytes]],
    inside_masked_fn: bool = False,
) -> None:
    if node.type in {"class_declaration", "abstract_class_declaration"}:
        name_node = node.child_by_field_name("name")
        cls_name = name_node.text.decode("utf-8", errors="replace") if name_node else "Class"
        qual = ".".join([*class_stack, cls_name])
        if qual not in symbols:
            symbols.append(qual)
        body = node.child_by_field_name("body")
        if body is not None:
            for child in body.children:
                _collect_ts_symbols_and_edits(
                    child, [*class_stack, cls_name], symbols, edits, inside_masked_fn
                )
        return

    if node.type in TS_FUNCTION_NODE_TYPES:
        name_node = node.child_by_field_name("name")
        fn_name = (
            name_node.text.decode("utf-8", errors="replace")
            if name_node is not None
            else _ts_var_name_for_fn(node)
        )
        if fn_name:
            qual = ".".join([*class_stack, fn_name])
            if qual not in symbols:
                symbols.append(qual)
        body = node.child_by_field_name("body")
        if body is not None and not inside_masked_fn:
            edits.append((body.start_byte, body.end_byte, b"{ /* HIDDEN */ }"))
        return

    for child in node.children:
        _collect_ts_symbols_and_edits(child, class_stack, symbols, edits, inside_masked_fn)


def _ts_has_unanchored_body(root: tree_sitter.Node) -> bool:
    for child in root.children:
        if child.type not in TS_ALLOWED_TOP_LEVEL:
            return True
        if child.type in {"lexical_declaration", "variable_declaration"}:
            # Ensure declarators do not leak raw non-function initializer expressions.
            text = child.text.decode("utf-8", errors="replace")
            if "=>" not in text and "function" not in text and len(text.strip()) > 60:
                return True
    return False


def mask_typescript_hunk(hunk: DiffHunk, is_tsx: bool) -> tuple[str, list[str], str]:
    """Return (masked_snippet, symbols, mask_mode) for one TypeScript/TSX hunk (buggy side)."""
    raw_snippet = _dedent_lines(hunk.buggy_lines)
    ctx_sym = _extract_hunk_symbol(hunk.context, "typescript")
    if not raw_snippet.strip():
        sig = (
            f"function {ctx_sym}(/* ... */) {{ /* HIDDEN */ }}"
            if ctx_sym
            else "{ /* HIDDEN */ }"
        )
        return sig, ([ctx_sym] if ctx_sym else []), "hunk_body_stub"

    lang = TSX_LANGUAGE if is_tsx else TS_LANGUAGE
    parser = tree_sitter.Parser(lang)
    src_bytes = raw_snippet.encode("utf-8")
    tree = parser.parse(src_bytes)
    root = tree.root_node

    symbols: list[str] = []
    edits: list[tuple[int, int, bytes]] = []
    _collect_ts_symbols_and_edits(root, [], symbols, edits)

    if root.has_error or _ts_has_unanchored_body(root) or not edits:
        if ctx_sym and ctx_sym not in symbols:
            symbols.insert(0, ctx_sym)
        if ctx_sym:
            if hunk.context.strip().startswith("class "):
                return f"class {ctx_sym} {{ /* HIDDEN */ }}", symbols, "hunk_body_stub"
            return (
                f"function {ctx_sym}(/* ... */) {{ /* HIDDEN */ }}",
                symbols,
                "hunk_body_stub",
            )
        return "{ /* HIDDEN */ }", symbols, "hunk_body_stub"

    fake_path = "hunk.tsx" if is_tsx else "hunk.ts"
    masked = bs_masker.mask_source(raw_snippet, "typescript", fake_path)
    real_syms = bs_masker.extract_changed_symbols(
        raw_snippet, set(range(1, len(raw_snippet.splitlines()) + 1)), "typescript", fake_path
    )
    merged_syms = list(dict.fromkeys([*real_syms, *symbols]))
    if ctx_sym and ctx_sym not in merged_syms:
        merged_syms.insert(0, ctx_sym)
    return masked, merged_syms, "ast_body_mask"


def build_masked_contracts(
    task: dict[str, Any],
    schema: dict[str, Any],
    full_sources: dict[str, str] | None = None,
) -> list[MaskResult]:
    """Build schema-validated MaskedContract objects for all changed source files in task.

    When `full_sources` maps repo-relative POSIX file paths to the full checked-out
    file contents at `base_commit`, feeds those full files directly into
    `src.masker.mask_from_diff` to achieve real `ast_body_mask`.
    """
    language = task["language"]
    spec_text = str(task.get("problem_statement") or "").strip()
    source_files = set(task.get("source_files") or [])
    raw_patch = str(task.get("patch") or "")
    file_diffs = parse_unified_diff(raw_patch)
    norm_full_sources = (
        {k.replace("\\", "/").lstrip("/"): v for k, v in full_sources.items()}
        if full_sources
        else {}
    )
    reversed_patch = reverse_unified_diff(raw_patch) if norm_full_sources else ""

    results: list[MaskResult] = []
    for fdiff in file_diffs:
        if source_files and fdiff.file_path not in source_files:
            continue
        if language == "python" and not fdiff.file_path.endswith(".py"):
            continue
        if language == "typescript" and not fdiff.file_path.endswith((".ts", ".tsx")):
            continue

        norm_path = fdiff.file_path.replace("\\", "/").lstrip("/")
        if norm_path in norm_full_sources:
            full_contracts = bs_masker.mask_from_diff(
                reversed_patch, spec_text, {norm_path: norm_full_sources[norm_path]}
            )
            if full_contracts:
                candidate = full_contracts[0]
                if not candidate["changed_symbols"]:
                    hunk_syms = [
                        s
                        for h in fdiff.hunks
                        for s in ([_extract_hunk_symbol(h.context, language)] if _extract_hunk_symbol(h.context, language) else [])
                    ]
                    candidate["changed_symbols"] = list(dict.fromkeys(hunk_syms)) or [Path(norm_path).stem]
                if not validate_masked_contract(candidate, schema):
                    results.append(
                        MaskResult(
                            contract=candidate,
                            mask_mode="ast_body_mask",
                            hunk_count=len(fdiff.hunks),
                        )
                    )
                    continue

        masked_parts: list[str] = []
        all_symbols: list[str] = []
        modes: list[str] = []
        for idx, hunk in enumerate(fdiff.hunks, start=1):
            if language == "python":
                masked, syms, mode = mask_python_hunk(hunk)
            else:
                masked, syms, mode = mask_typescript_hunk(
                    hunk, is_tsx=fdiff.file_path.endswith(".tsx")
                )
            header = (
                f"# --- hunk {idx} (lines ~{hunk.old_start}) ---"
                if language == "python"
                else f"// --- hunk {idx} (lines ~{hunk.old_start}) ---"
            )
            masked_parts.append(f"{header}\n{masked}")
            for s in syms:
                if s not in all_symbols:
                    all_symbols.append(s)
            modes.append(mode)

        if not all_symbols:
            stem = Path(fdiff.file_path).stem
            all_symbols.append(stem)

        contract = {
            "file_path": norm_path,
            "language": language,
            "spec_text": spec_text,
            "masked_source": "\n\n".join(masked_parts),
            "changed_symbols": all_symbols,
        }
        errors = validate_masked_contract(contract, schema)
        if errors:
            raise ValueError(
                f"Invalid MaskedContract for {task['instance_id']}:{fdiff.file_path}: {errors}"
            )
        overall_mode = (
            "ast_body_mask"
            if modes and all(m == "ast_body_mask" for m in modes)
            else "hunk_body_stub"
        )
        results.append(
            MaskResult(contract=contract, mask_mode=overall_mode, hunk_count=len(fdiff.hunks))
        )

    if not results:
        # Fallback if source_files list was empty or non-matching.
        fallback_path = (task.get("source_files") or task.get("changed_files") or ["module"])[0]
        placeholder = "..." if language == "python" else "{ /* HIDDEN */ }"
        contract = {
            "file_path": str(fallback_path).replace("\\", "/"),
            "language": language,
            "spec_text": spec_text,
            "masked_source": placeholder,
            "changed_symbols": [Path(str(fallback_path)).stem],
        }
        errors = validate_masked_contract(contract, schema)
        if errors:
            raise ValueError(f"Invalid fallback MaskedContract for {task['instance_id']}: {errors}")
        results.append(MaskResult(contract=contract, mask_mode="hunk_body_stub", hunk_count=0))
    return results


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def verify_spec_quote(
    spec_quote: str,
    spec_text: str,
    masked_source: str = "",
    language: str = "python",
) -> bool:
    """Delegate strict verbatim sentence quote verification to src.filter."""
    return bs_filter.is_exact_spec_quote(
        spec_quote,
        spec_text,
        masked_source,
        language=language,
    )


def extract_first_spec_quote(
    spec_text: str,
    masked_source: str = "",
    language: str = "python",
) -> str:
    """Extract the first complete verbatim sentence from spec_text/docstrings."""
    for source in bs_filter.extract_allowed_spec_texts(spec_text, masked_source, language=language):
        for paragraph in re.split(r"\r?\n\s*\r?\n", source):
            lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
            if not lines:
                continue
            joined = " ".join(lines)
            first = re.split(r"(?<=[.!?])\s+", joined)[0].strip()
            if first and verify_spec_quote(first, spec_text, masked_source, language=language):
                return first
    return ""


_BOILERPLATE_IMPORT_PATTERNS = (
    re.compile(
        r"""^import\s+(?:type\s+)?(?:\*\s+as\s+[A-Za-z_$][\w$]*|[A-Za-z_$][\w$]*(?:\s*,\s*\{[^}]*\})?|\{[^}]*\})\s+from\s+['"](?:react|react-dom(?:/[A-Za-z0-9_./-]+)?|vitest|fast-check|@testing-library/[A-Za-z0-9_.-]+)['"]\s*;?$"""
    ),
    re.compile(
        r"""^import\s+['"](?:react|vitest|fast-check|@testing-library/[A-Za-z0-9_.-]+)['"]\s*;?$"""
    ),
    re.compile(
        r"""^(?:const|let|var)\s+(?:[A-Za-z_$][\w$]*|\{[^}]*\})\s*=\s*require\(\s*['"](?:react|react-dom|vitest|fast-check|@testing-library/[A-Za-z0-9_.-]+)['"]\s*\)\s*;?$"""
    ),
    re.compile(
        r"""^import\s+(?:pytest|hypothesis|unittest|math|re|os|sys|json|datetime|typing|collections|functools|itertools|pathlib|dataclasses|decimal|__future__)(?:\s+as\s+[A-Za-z_][A-Za-z0-9_]*)?$"""
    ),
    re.compile(
        r"""^from\s+(?:pytest|hypothesis(?:\.[A-Za-z0-9_]+)*|unittest(?:\.[A-Za-z0-9_]+)*|__future__|typing|collections\.abc|datetime|pathlib|decimal)\s+import\s+[A-Za-z0-9_,\s*().]+$"""
    ),
)


def _is_boilerplate_import(line: str) -> bool:
    """Return True for generic React/test-runner/stdlib imports excluded from leak checks."""
    stripped = line.strip()
    return any(pat.match(stripped) for pat in _BOILERPLATE_IMPORT_PATTERNS)


def audit_prompt_leakage(
    prompt: str,
    task: dict[str, Any],
    contracts: list[dict[str, Any]],
    is_blind: bool,
    *,
    exclude_substrings: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Audit that prompts do not leak test patches, test IDs, or (if blind) hidden patch bodies.

    `exclude_substrings` lets callers omit the model's own blind-generated test
    code when auditing C4's judge prompt so shared idioms like
    `with pytest.raises(ValueError):` are not misclassified as `test_patch` leaks.
    """
    audit_text = prompt
    for sub in exclude_substrings or []:
        if sub:
            audit_text = audit_text.replace(sub, "")
    findings: list[str] = []
    spec_text = str(task.get("problem_statement") or "")
    masked_joined = "\n".join(c.get("masked_source", "") for c in contracts)

    # Never leak test_patch or fail_to_pass identifiers into any condition.
    for test_id in task.get("fail_to_pass") or []:
        tid = str(test_id).strip()
        if len(tid) >= 16 and tid in audit_text and tid not in spec_text:
            findings.append(f"f2p_id_leak:{tid[:60]}")

    patch_lines = {
        raw[1:].strip()
        for raw in str(task.get("patch") or "").splitlines()
        if raw.startswith(("+", "-", " ")) and not raw.startswith(("+++ ", "--- "))
    }

    for raw in str(task.get("test_patch") or "").splitlines():
        if raw.startswith(("+", "-")) and not raw.startswith(("+++ ", "--- ")):
            content = raw[1:].strip()
            if len(content) < 28 or content in spec_text or _is_boilerplate_import(content):
                continue
            # In C1 (code-aware), shared import/value lines present in the source patch
            # itself are not leaks of the test patch.
            if not is_blind and content in patch_lines:
                continue
            if content in audit_text:
                findings.append(f"test_patch_line_leak:{content[:60]}")
                break

    # In blind conditions (C2, C3, C4), ensure non-trivial patch body lines did not leak.
    if is_blind:
        for raw in str(task.get("patch") or "").splitlines():
            if raw.startswith(("+", "-")) and not raw.startswith(("+++ ", "--- ")):
                content = raw[1:].strip()
                if (
                    len(content) >= 24
                    and not _is_boilerplate_import(content)
                    and content in audit_text
                    and content not in spec_text
                    and content not in masked_joined
                ):
                    findings.append(f"hidden_patch_line_leak:{content[:60]}")
                    break

    return (len(findings) == 0), findings


def check_generated_syntax(code: str, language: str, is_tsx: bool = False) -> bool:
    """Syntax-check Python or TypeScript/TSX test code with tree-sitter."""
    if not code.strip():
        return False
    lang = PY_LANGUAGE if language == "python" else (TSX_LANGUAGE if is_tsx else TS_LANGUAGE)
    parser = tree_sitter.Parser(lang)
    tree = parser.parse(code.encode("utf-8"))
    return not tree.root_node.has_error
