"""The node runs CPython 3.11.17 and this box 3.12: keep bella/ free of 3.12-only syntax and stdlib APIs."""

import ast
import io
import sys
import tokenize
from pathlib import Path

import pytest

BELLA = Path(__file__).resolve().parents[1]
MODULES = sorted(p for p in BELLA.rglob("*.py") if not {".venv", "__pycache__"} & set(p.parts))
# 3.12 additions this code could plausibly reach for: itertools.batched, typing.override, math.sumprod,
# os.path.splitroot, PurePath.with_segments, sys.monitoring; keywords Path.relative_to(walk_up=),
# shutil.rmtree(onexc=), NamedTemporaryFile(delete_on_close=). Path.walk is handled separately: os.walk, ast.walk
# and manifest.walk (our own module function) are fine.
NEW_NAMES = {"batched", "override", "sumprod", "splitroot", "with_segments", "monitoring"}
NEW_KWARGS = {"walk_up", "onexc", "delete_on_close"}


def fstring_problems(src: str) -> list[str]:
    """PEP 701 forms that 3.12 accepts and 3.11 rejects; ast's feature_version does not police these."""
    out, quotes = [], []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        line = tok.start[0]
        if tok.type == tokenize.FSTRING_START:
            if quotes and quotes[-1] in tok.string:
                out.append(f"{line}: nested f-string reuses the outer quote")
            quotes.append(tok.string.lstrip("fFrR"))
        elif tok.type == tokenize.FSTRING_END:
            quotes.pop()
        elif quotes and tok.type != tokenize.FSTRING_MIDDLE:
            if tok.type == tokenize.STRING and quotes[-1] in tok.string:
                out.append(f"{line}: string inside an f-string reuses the outer quote")
            if "\\" in tok.string:
                out.append(f"{line}: backslash in an f-string expression")
            if tok.type == tokenize.COMMENT:
                out.append(f"{line}: comment in an f-string expression")
            if tok.type == tokenize.NL and len(quotes[-1]) == 1:
                out.append(f"{line}: newline in a single-quoted f-string expression")
    return out


def api_problems(tree: ast.AST) -> list[str]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (
                node.attr in NEW_NAMES
                or (node.attr == "walk" and not (isinstance(node.value, ast.Name) and node.value.id in {"os", "ast", "manifest"}))):
            out.append(f"{node.lineno}: .{node.attr}")
        elif isinstance(node, ast.ImportFrom):
            out += [f"{node.lineno}: import {a.name}" for a in node.names if a.name in NEW_NAMES]
        elif isinstance(node, ast.keyword) and node.arg in NEW_KWARGS:
            out.append(f"{node.lineno}: {node.arg}=")
    return out


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(BELLA)))
def test_module_is_python_311(path):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path), feature_version=(3, 11))
    assert api_problems(tree) == []
    if sys.version_info >= (3, 12):  # 3.11's tokenizer has no f-string tokens; there ast.parse already decides
        assert fstring_problems(src) == []


@pytest.mark.skipif(sys.version_info < (3, 12), reason="checks the 3.12 tokenizer path")
def test_checks_catch_planted_312_code():
    with pytest.raises(SyntaxError):
        ast.parse("type Vec = list[float]\n", feature_version=(3, 11))
    planted = ['f"{"a"}"\n', "f'{x!r:{\"\\n\"}}'\n", 'f"{x # note\n}"\n', 'f"{f"{x}"}"\n']
    assert all(fstring_problems(s) for s in planted)
    assert fstring_problems("f\"{'a'} {x:>4} \\n\"\n") == []
    tree = ast.parse("from itertools import batched\nimport os\nos.walk('.')\nPath('.').walk()\n"
                     "shutil.rmtree(p, onexc=None)\n")
    assert api_problems(tree) == ["1: import batched", "4: .walk", "5: onexc="]
