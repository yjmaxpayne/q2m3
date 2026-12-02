# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""The TIP3P numbers must be defined only in ``q2m3.constants``.

The scan reads every module of ``src/q2m3`` and classifies each TIP3P literal by
file, token kind, enclosing scope and value. A local copy of a TIP3P number in any
other module fails the test, even when its value is correct.
"""

import ast
import io
import re
import tokenize
from collections import Counter
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "q2m3"

TIP3P_VALUES = (0.834, 0.417, 0.9572, 104.52, 3.15061, 0.152)
# Same pattern as the codebase gate command of the requirement.
TIP3P_PATTERN = re.compile(r"-?0\.834\b|\b0\.417\b|\b0\.9572\b|\b104\.52\b|\b3\.15061\b|\b0\.152\b")
TEXT_TOKENS = {tokenize.STRING, tokenize.COMMENT, getattr(tokenize, "FSTRING_MIDDLE", -1)}

EXPECTED_HITS = Counter(
    {
        # The single definition site.
        ("constants.py", "number", "TIP3P_OH_BOND_LENGTH", 0.9572): 1,
        ("constants.py", "number", "TIP3P_HOH_ANGLE", 104.52): 1,
        ("constants.py", "number", "TIP3P_OXYGEN_CHARGE", 0.834): 1,
        ("constants.py", "number", "TIP3P_HYDROGEN_CHARGE", 0.417): 1,
        ("constants.py", "number", "TIP3P_SIGMA_OO", 3.15061): 1,
        ("constants.py", "number", "TIP3P_EPSILON_OO", 0.152): 1,
        # H3O+ preset coordinate that has the same digits; not a TIP3P definition.
        ("profiling/orchestrator.py", "number", "MOLECULES", 0.9572): 1,
        # Docstring usage example; not a definition.
        (
            "interfaces/pyscf_pennylane.py",
            "text",
            "PySCFPennyLaneConverter.estimate_qpe_resources",
            0.834,
        ): 1,
        (
            "interfaces/pyscf_pennylane.py",
            "text",
            "PySCFPennyLaneConverter.estimate_qpe_resources",
            0.417,
        ): 2,
    }
)


def _scope_spans(tree: ast.Module) -> list[tuple[int, int, str]]:
    """Return (first line, last line, name) for each def, class and module assignment."""
    spans: list[tuple[int, int, str]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{prefix}{child.name}"
                spans.append((child.lineno, child.end_lineno, name))
                visit(child, f"{name}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
        else:
            continue
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if names:
            spans.append((stmt.lineno, stmt.end_lineno, names[0]))
    return spans


def _scope_at(spans: list[tuple[int, int, str]], line: int) -> str:
    """Return the innermost named scope that contains the line."""
    inside = [span for span in spans if span[0] <= line <= span[1]]
    if not inside:
        return "<module>"
    return min(inside, key=lambda span: span[1] - span[0])[2]


def _number_value(text: str) -> float | None:
    """Return the TIP3P value that a number token spells, or None."""
    match = TIP3P_PATTERN.search(text)
    if match:
        return abs(float(match.group()))
    try:
        value = abs(float(text))
    except ValueError:
        return None
    return value if value in TIP3P_VALUES else None


def _tip3p_hits() -> Counter:
    """Return the TIP3P literal hits in src/q2m3 as (file, kind, scope, value)."""
    hits: Counter = Counter()
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        spans = _scope_spans(ast.parse(source))
        relative = path.relative_to(PACKAGE_ROOT).as_posix()
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            scope = _scope_at(spans, token.start[0])
            if token.type == tokenize.NUMBER:
                value = _number_value(token.string)
                if value is not None:
                    hits[(relative, "number", scope, value)] += 1
            elif token.type in TEXT_TOKENS:
                for match in TIP3P_PATTERN.finditer(token.string):
                    hits[(relative, "text", scope, abs(float(match.group())))] += 1
    return hits


def test_tip3p_literals_only_in_constants_and_exceptions():
    hits = _tip3p_hits()
    unexpected = sorted((hits - EXPECTED_HITS).elements())
    missing = sorted((EXPECTED_HITS - hits).elements())
    assert not unexpected and not missing, (
        f"TIP3P literals outside q2m3.constants: {unexpected}; "
        f"expected definitions or exceptions not found: {missing}"
    )
