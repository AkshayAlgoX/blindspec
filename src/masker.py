"""Tree-sitter based contract masker for Python and TypeScript/TSX.

Extracts MaskedContract objects from a git diff (base..head) plus spec text,
replacing every function/method/lambda/arrow body with `...` (Python) or
`{ /* HIDDEN */ }` (TypeScript/TSX) while preserving imports, classes,
interfaces, types, signatures, and plain docstrings.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

PY_LANGUAGE = Language(tree_sitter_python.language())
TS_LANGUAGE = Language(tree_sitter_typescript.language_typescript())
TSX_LANGUAGE = Language(tree_sitter_typescript.language_tsx())

PY_EXTENSIONS = {".py", ".pyi"}
TS_EXTENSIONS = {".ts", ".mts", ".cts"}
TSX_EXTENSIONS = {".tsx"}

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)

TS_MASK_PLACEHOLDER = b"{ /* HIDDEN */ }"
PY_MASK_PLACEHOLDER = b"..."

# TypeScript AST node types whose `body` field must be masked.
_TS_BODY_NODE_TYPES = {
    "function_declaration",
    "generator_function_declaration",
    "function_expression",
    "generator_function",
    "method_definition",
    "arrow_function",
    "class_static_block",
}

_TS_CLASS_LIKE_TYPES = {
    "class_declaration",
    "abstract_class_declaration",
    "class",
}

_TS_TOP_DECL_TYPES = {
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
}

_TS_FUNC_EXPR_TYPES = {
    "arrow_function",
    "function_expression",
    "generator_function",
}


def detect_language(file_path: str) -> tuple[str, bool] | None:
    """Return (contract_language, is_tsx) for a supported path, or None."""
    suffix = Path(file_path).suffix.lower()
    if suffix in PY_EXTENSIONS:
        return ("python", False)
    if suffix in TS_EXTENSIONS:
        return ("typescript", False)
    if suffix in TSX_EXTENSIONS:
        return ("typescript", True)
    return None


def _normalize_language(language: str, file_path: str = "") -> tuple[str, bool]:
    lang = language.strip().lower()
    if lang in {"python", "py"}:
        return ("python", False)
    if lang in {"tsx"}:
        return ("typescript", True)
    if lang in {"typescript", "ts"}:
        is_tsx = bool(file_path) and Path(file_path).suffix.lower() in TSX_EXTENSIONS
        return ("typescript", is_tsx)
    raise ValueError(f"Unsupported language: {language!r}")


def _make_parser(contract_lang: str, is_tsx: bool) -> Parser:
    if contract_lang == "python":
        return Parser(PY_LANGUAGE)
    if is_tsx:
        return Parser(TSX_LANGUAGE)
    return Parser(TS_LANGUAGE)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _apply_edits(source_bytes: bytes, edits: list[tuple[int, int, bytes]]) -> bytes:
    """Apply non-overlapping byte-range edits, dropping any nested edits."""
    if not edits:
        return source_bytes

    # Sort by start ascending, then longer span first so outer spans win.
    sorted_edits = sorted(edits, key=lambda e: (e[0], -e[1]))
    accepted: list[tuple[int, int, bytes]] = []
    last_end = -1
    for start, end, replacement in sorted_edits:
        if start < last_end:
            continue
        accepted.append((start, end, replacement))
        last_end = end

    chunks: list[bytes] = []
    cursor = 0
    for start, end, replacement in accepted:
        chunks.append(source_bytes[cursor:start])
        chunks.append(replacement)
        cursor = end
    chunks.append(source_bytes[cursor:])
    return b"".join(chunks)


def _walk_nodes(root: Node):
    """Iterative pre-order traversal of a tree-sitter AST."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        for child in reversed(node.children):
            stack.append(child)


def _is_plain_python_string(node: Node) -> bool:
    """Return True if node is a plain str docstring literal (no f-strings or bytes)."""
    if node.type == "string":
        for child in node.children:
            if child.type == "interpolation":
                return False
            if child.type == "string_start":
                prefix = child.text.decode("utf-8", errors="ignore").lower() if child.text else ""
                if "f" in prefix or "b" in prefix:
                    return False
        return True
    if node.type == "concatenated_string":
        return all(_is_plain_python_string(child) for child in node.named_children)
    return False


def _python_docstring_node(body: Node) -> Node | None:
    """Return the first statement of a Python block if it is a plain docstring."""
    for child in body.named_children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement" and len(child.named_children) == 1:
            expr = child.named_children[0]
            if _is_plain_python_string(expr):
                return expr
        return None
    return None


def _python_line_indent(source_bytes: bytes, byte_offset: int) -> bytes:
    """Return the horizontal whitespace preceding a byte offset on its line."""
    line_start = source_bytes.rfind(b"\n", 0, byte_offset) + 1
    segment = source_bytes[line_start:byte_offset]
    indent_end = 0
    while indent_end < len(segment) and segment[indent_end : indent_end + 1] in (b" ", b"\t"):
        indent_end += 1
    return segment[:indent_end]


def _python_indent_width(indent: bytes) -> int:
    return len(indent.expandtabs(4))


def _python_body_end_with_comments(source_bytes: bytes, func_node: Node, body: Node) -> int:
    """Extend a function block end over trailing comment lines indented inside the function."""
    func_indent_width = _python_indent_width(
        _python_line_indent(source_bytes, func_node.start_byte)
    )
    end = body.end_byte
    text_len = len(source_bytes)

    # Absorb any trailing inline comment on the last line of the body.
    nl = source_bytes.find(b"\n", end)
    if nl == -1:
        line_tail = source_bytes[end:]
        if b"#" in line_tail:
            return text_len
        return end

    tail = source_bytes[end:nl]
    if tail.strip().startswith(b"#"):
        end = nl

    # Absorb subsequent blank/comment-only lines belonging to this function's indent level.
    # Only commit them if a comment line at > func_indent_width is actually absorbed.
    probe = nl + 1
    last_comment_end = end
    while probe < text_len:
        next_nl = source_bytes.find(b"\n", probe)
        line_end = text_len if next_nl == -1 else next_nl
        line = source_bytes[probe:line_end]
        stripped = line.lstrip(b" \t")
        if not stripped:
            if next_nl == -1:
                break
            probe = next_nl + 1
            continue
        if stripped.startswith(b"#"):
            indent_len = len(line) - len(stripped)
            if _python_indent_width(line[:indent_len]) > func_indent_width:
                last_comment_end = line_end
                if next_nl == -1:
                    break
                probe = next_nl + 1
                continue
        break

    return last_comment_end


def _python_function_edit(source_bytes: bytes, func_node: Node) -> tuple[int, int, bytes] | None:
    """Create a byte-range replacement masking a Python function_definition body."""
    body = func_node.child_by_field_name("body")
    if body is None:
        return None

    colon_node: Node | None = None
    for child in func_node.children:
        if child.type == ":" and child.end_byte <= body.start_byte:
            colon_node = child
    if colon_node is None:
        return None

    replace_start = colon_node.end_byte
    replace_end = _python_body_end_with_comments(source_bytes, func_node, body)

    # Check whether body starts on the same line as `:` (single-line def) vs next line.
    colon_line = colon_node.end_point[0]
    def_indent = _python_line_indent(source_bytes, func_node.start_byte)
    body_indent = _python_line_indent(source_bytes, body.start_byte)
    if body.start_point[0] == colon_line or len(body_indent) <= len(def_indent):
        block_indent = def_indent + b"    "
    else:
        block_indent = body_indent

    doc_node = _python_docstring_node(body)
    if doc_node is not None:
        doc_bytes = source_bytes[doc_node.start_byte : doc_node.end_byte]
        if doc_node.start_point[0] == colon_line:
            # Inline docstring on same line as `def f(): """doc"""; ...`
            replacement = b"\n" + block_indent + doc_bytes + b"\n" + block_indent + PY_MASK_PLACEHOLDER
        else:
            doc_indent = _python_line_indent(source_bytes, doc_node.start_byte)
            if len(doc_indent) <= len(def_indent):
                doc_indent = block_indent
            replacement = b"\n" + doc_indent + doc_bytes + b"\n" + doc_indent + PY_MASK_PLACEHOLDER
        return (replace_start, replace_end, replacement)

    if body.start_point[0] == colon_line:
        return (replace_start, replace_end, b" " + PY_MASK_PLACEHOLDER)
    return (replace_start, replace_end, b"\n" + block_indent + PY_MASK_PLACEHOLDER)


def _mask_python(source_bytes: bytes) -> bytes:
    parser = _make_parser("python", False)
    tree = parser.parse(source_bytes)
    edits: list[tuple[int, int, bytes]] = []

    for node in _walk_nodes(tree.root_node):
        if node.type == "function_definition":
            edit = _python_function_edit(source_bytes, node)
            if edit is not None:
                edits.append(edit)
        elif node.type == "lambda":
            body = node.child_by_field_name("body")
            if body is not None:
                colon_node = None
                for child in node.children:
                    if child.type == ":" and child.end_byte <= body.start_byte:
                        colon_node = child
                if colon_node is not None:
                    edits.append((colon_node.end_byte, body.end_byte, b" " + PY_MASK_PLACEHOLDER))
                else:
                    edits.append((body.start_byte, body.end_byte, PY_MASK_PLACEHOLDER))

    return _apply_edits(source_bytes, edits)


def _mask_typescript(source_bytes: bytes, is_tsx: bool) -> bytes:
    parser = _make_parser("typescript", is_tsx)
    tree = parser.parse(source_bytes)
    edits: list[tuple[int, int, bytes]] = []

    for node in _walk_nodes(tree.root_node):
        if node.type not in _TS_BODY_NODE_TYPES:
            continue
        body = node.child_by_field_name("body")
        if body is None:
            continue
        start = body.start_byte
        # Strip any non-JSDoc comments sitting between `)` / return type / `=>` and body.
        prev = body.prev_sibling
        while prev is not None and prev.type == "comment":
            start = prev.start_byte
            prev = prev.prev_sibling
        if start < body.start_byte:
            edits.append((start, body.end_byte, b" " + TS_MASK_PLACEHOLDER))
        else:
            edits.append((body.start_byte, body.end_byte, TS_MASK_PLACEHOLDER))

    return _apply_edits(source_bytes, edits)


def mask_source(source: str, language: str, file_path: str = "") -> str:
    """Mask all function, method, lambda, arrow, and static-block bodies in source."""
    normalized = _normalize_newlines(source)
    contract_lang, is_tsx = _normalize_language(language, file_path)
    source_bytes = normalized.encode("utf-8")
    if contract_lang == "python":
        masked_bytes = _mask_python(source_bytes)
    else:
        masked_bytes = _mask_typescript(source_bytes, is_tsx)
    return masked_bytes.decode("utf-8")


def _unquote_diff_path(raw: str) -> str:
    path = raw.strip()
    if path.startswith('"') and path.endswith('"'):
        # Strip outer quotes and unescape standard git C-style escapes.
        path = bytes(path[1:-1], "utf-8").decode("unicode_escape")
    if path.startswith("b/"):
        path = path[2:]
    return path.replace("\\", "/")


def parse_git_diff(diff_text: str) -> dict[str, set[int]]:
    """Parse unified git diff text into {posix_file_path: set_of_changed_1based_new_lines}."""
    changed: dict[str, set[int]] = {}
    current_path: str | None = None
    new_line = 0
    in_hunk = False

    for raw_line in _normalize_newlines(diff_text).split("\n"):
        if raw_line.startswith("diff --git "):
            current_path = None
            in_hunk = False
            continue
        if raw_line.startswith("+++ "):
            target = raw_line[4:].strip()
            if target == "/dev/null":
                current_path = None
            else:
                current_path = _unquote_diff_path(target)
                changed.setdefault(current_path, set())
            in_hunk = False
            continue
        if current_path is None:
            continue
        if raw_line.startswith("@@ "):
            match = _HUNK_HEADER_RE.match(raw_line)
            if match:
                new_start = int(match.group("new_start"))
                new_count = int(match.group("new_count")) if match.group("new_count") is not None else 1
                new_line = new_start
                in_hunk = True
                if new_count == 0:
                    # Pure deletion hunk: anchor to the surrounding line.
                    changed[current_path].add(max(1, new_start))
            continue
        if not in_hunk:
            continue
        if raw_line.startswith("+"):
            changed[current_path].add(max(1, new_line))
            new_line += 1
        elif raw_line.startswith("-"):
            # Record deletion location so deleting inside a function marks that symbol.
            changed[current_path].add(max(1, new_line))
        elif raw_line.startswith(" "):
            new_line += 1
        # Ignore "\ No newline at end of file" and other metadata.

    return changed


def _node_line_range(node: Node) -> tuple[int, int]:
    """Return 1-based inclusive (start_line, end_line) for a tree-sitter node."""
    return (node.start_point[0] + 1, node.end_point[0] + 1)


def _node_overlaps_lines(node: Node, changed_lines: set[int]) -> bool:
    start, end = _node_line_range(node)
    return any(start <= line <= end for line in changed_lines)


def _extract_python_changed_symbols(source_bytes: bytes, changed_lines: set[int]) -> list[str]:
    if not changed_lines:
        return []
    parser = _make_parser("python", False)
    tree = parser.parse(source_bytes)
    symbols: list[str] = []
    seen: set[str] = set()

    def add_symbol(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            symbols.append(name)

    def unwrap_decorated(node: Node) -> Node:
        if node.type == "decorated_definition":
            defn = node.child_by_field_name("definition")
            if defn is not None:
                return defn
        return node

    def visit_block(block_node: Node, class_prefix: str = "") -> None:
        for child in block_node.named_children:
            target = unwrap_decorated(child)
            if not _node_overlaps_lines(child, changed_lines):
                continue
            if target.type == "function_definition":
                name_node = target.child_by_field_name("name")
                if name_node is not None:
                    name = source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8")
                    qualified = f"{class_prefix}.{name}" if class_prefix else name
                    # Do not descend into nested functions inside a function body:
                    # their names are hidden by masking and should not leak.
                    add_symbol(qualified)
            elif target.type == "class_definition":
                name_node = target.child_by_field_name("name")
                body_node = target.child_by_field_name("body")
                if name_node is None:
                    continue
                cls_name = source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8")
                qualified_cls = f"{class_prefix}.{cls_name}" if class_prefix else cls_name
                before_count = len(symbols)
                if body_node is not None:
                    visit_block(body_node, qualified_cls)
                if len(symbols) == before_count:
                    add_symbol(qualified_cls)

    visit_block(tree.root_node)
    return symbols


def _extract_ts_changed_symbols(
    source_bytes: bytes, changed_lines: set[int], is_tsx: bool
) -> list[str]:
    if not changed_lines:
        return []
    parser = _make_parser("typescript", is_tsx)
    tree = parser.parse(source_bytes)
    symbols: list[str] = []
    seen: set[str] = set()

    def text_of(node: Node | None) -> str:
        if node is None:
            return ""
        return source_bytes[node.start_byte : node.end_byte].decode("utf-8")

    def add_symbol(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            symbols.append(name)

    def contains_func_expr(node: Node) -> bool:
        for desc in _walk_nodes(node):
            if desc.type in _TS_FUNC_EXPR_TYPES:
                return True
            if desc.type in _TS_CLASS_LIKE_TYPES:
                return False
        return False

    def visit_container(container: Node, class_prefix: str = "") -> None:
        for child in container.named_children:
            if not _node_overlaps_lines(child, changed_lines):
                continue

            node = child
            is_default_export = False
            if node.type == "export_statement":
                is_default_export = any(c.type == "default" for c in node.children)
                decl = node.child_by_field_name("declaration")
                if decl is None:
                    value = node.child_by_field_name("value")
                    if is_default_export and value is not None and contains_func_expr(value):
                        add_symbol("default")
                    continue
                node = decl

            if node.type in {"function_declaration", "generator_function_declaration"}:
                name = text_of(node.child_by_field_name("name"))
                if not name and is_default_export:
                    name = "default"
                add_symbol(f"{class_prefix}.{name}" if class_prefix and name else name)
            elif node.type == "method_definition":
                name = text_of(node.child_by_field_name("name"))
                add_symbol(f"{class_prefix}.{name}" if class_prefix else name)
            elif node.type == "public_field_definition":
                value = node.child_by_field_name("value")
                if value is not None and value.type in _TS_FUNC_EXPR_TYPES:
                    name = text_of(node.child_by_field_name("name"))
                    add_symbol(f"{class_prefix}.{name}" if class_prefix else name)
            elif node.type in {"lexical_declaration", "variable_declaration"}:
                for decl in node.named_children:
                    if decl.type != "variable_declarator":
                        continue
                    if not _node_overlaps_lines(decl, changed_lines):
                        continue
                    value = decl.child_by_field_name("value")
                    if value is not None and (
                        value.type in _TS_FUNC_EXPR_TYPES
                        or (value.type == "call_expression" and contains_func_expr(value))
                    ):
                        name = text_of(decl.child_by_field_name("name"))
                        add_symbol(f"{class_prefix}.{name}" if class_prefix else name)
            elif node.type in _TS_CLASS_LIKE_TYPES:
                cls_name = text_of(node.child_by_field_name("name"))
                body = node.child_by_field_name("body")
                qualified_cls = f"{class_prefix}.{cls_name}" if class_prefix and cls_name else cls_name
                before_count = len(symbols)
                if body is not None:
                    visit_container(body, qualified_cls)
                if len(symbols) == before_count:
                    if qualified_cls:
                        add_symbol(qualified_cls)
                    elif is_default_export:
                        add_symbol("default")
            elif node.type == "internal_module":
                ns_name = text_of(node.child_by_field_name("name"))
                body = node.child_by_field_name("body")
                prefix = f"{class_prefix}.{ns_name}" if class_prefix and ns_name else ns_name
                if body is not None:
                    visit_container(body, prefix)
            elif node.type in _TS_TOP_DECL_TYPES:
                name = text_of(node.child_by_field_name("name"))
                add_symbol(f"{class_prefix}.{name}" if class_prefix else name)

    visit_container(tree.root_node)
    return symbols


def extract_changed_symbols(
    source: str,
    changed_lines: set[int],
    language: str,
    file_path: str = "",
) -> list[str]:
    """Return ordered, deduplicated public symbols touched by changed_lines."""
    normalized = _normalize_newlines(source)
    contract_lang, is_tsx = _normalize_language(language, file_path)
    source_bytes = normalized.encode("utf-8")
    if contract_lang == "python":
        return _extract_python_changed_symbols(source_bytes, changed_lines)
    return _extract_ts_changed_symbols(source_bytes, changed_lines, is_tsx)


def mask_from_diff(
    diff_text: str,
    spec_text: str,
    file_sources: dict[str, str],
) -> list[dict[str, Any]]:
    """Build MaskedContract dicts from unified diff text, spec text, and head file contents."""
    changed_by_file = parse_git_diff(diff_text)
    normalized_sources = {
        path.replace("\\", "/"): content for path, content in file_sources.items()
    }
    contracts: list[dict[str, Any]] = []

    for file_path, changed_lines in changed_by_file.items():
        lang_info = detect_language(file_path)
        if lang_info is None:
            continue
        if file_path not in normalized_sources:
            continue
        contract_lang, _ = lang_info
        source = normalized_sources[file_path]
        contracts.append(
            {
                "file_path": file_path,
                "language": contract_lang,
                "spec_text": spec_text,
                "masked_source": mask_source(source, contract_lang, file_path),
                "changed_symbols": extract_changed_symbols(
                    source, changed_lines, contract_lang, file_path
                ),
            }
        )

    return contracts


def _run_git(args: list[str], repo_path: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return result.stdout


def mask_repo_diff(
    base_ref: str,
    head_ref: str,
    spec_text: str,
    repo_path: str | Path = ".",
) -> list[dict[str, Any]]:
    """Run `git diff base_ref..head_ref` in repo_path and return MaskedContract dicts."""
    repo = Path(repo_path)
    diff_text = _run_git(
        ["diff", "-U0", "--no-color", "--no-ext-diff", "--diff-filter=ACMR", f"{base_ref}..{head_ref}"],
        repo,
    )
    changed_by_file = parse_git_diff(diff_text)
    file_sources: dict[str, str] = {}
    for file_path in changed_by_file:
        if detect_language(file_path) is None:
            continue
        file_sources[file_path] = _run_git(["show", f"{head_ref}:{file_path}"], repo)

    return mask_from_diff(diff_text, spec_text, file_sources)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mask Python/TS source contracts from a git diff.")
    parser.add_argument("--base", required=True, help="Base git ref.")
    parser.add_argument("--head", required=True, help="Head git ref.")
    parser.add_argument("--spec", required=True, help="Spec text or path to a spec file.")
    parser.add_argument("--repo", default=".", help="Path to git repository.")
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    spec_text = spec_path.read_text(encoding="utf-8") if spec_path.is_file() else args.spec
    contracts = mask_repo_diff(args.base, args.head, spec_text, args.repo)
    json.dump(contracts, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
