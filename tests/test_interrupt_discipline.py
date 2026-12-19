from __future__ import annotations

import ast
import pathlib

import pytest

PACKAGE = pathlib.Path(__file__).resolve().parent.parent / "triggers" / "interactive_discovery"


def _own_interrupt_calls(func: ast.AST) -> list[ast.Call]:
    found: list[ast.Call] = []

    def walk(node: ast.AST, *, top: bool) -> None:
        if not top and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "interrupt":
            found.append(node)
        for child in ast.iter_child_nodes(node):
            walk(child, top=False)

    walk(func, top=True)
    return found


def _first_real_statement(func: ast.AST) -> ast.stmt | None:
    body = func.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1] if len(body) > 1 else None
    return body[0] if body else None


def _functions_with_interrupt() -> list[tuple[str, str, ast.AST, list[ast.Call]]]:
    out = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                calls = _own_interrupt_calls(node)
                if calls:
                    out.append((path.name, node.name, node, calls))
    return out


def test_the_check_actually_finds_something():
    assert _functions_with_interrupt(), (
        f"no interrupt found anywhere in {PACKAGE}. Either they are really gone or the import style changed; "
        "someone has to look either way, the tests in this file must not pass by checking nothing"
    )


@pytest.mark.parametrize("case", _functions_with_interrupt(), ids=lambda c: f"{c[0]}::{c[1]}")
def test_interrupt_is_the_first_statement(case):
    filename, funcname, func, calls = case
    first = _first_real_statement(func)
    assert first is not None, f"{funcname} in {filename} has an empty body"
    in_first = [c for c in ast.walk(first) if c in calls]
    assert in_first, (
        f"{funcname} in {filename}: interrupt is not the first statement (the first statement is on line "
        f"{first.lineno}, "
        f"interrupt on line {calls[0].lineno}). "
        "Everything before it runs again each time the user replies: no error, correct result, extra cost"
    )


@pytest.mark.parametrize("case", _functions_with_interrupt(), ids=lambda c: f"{c[0]}::{c[1]}")
def test_a_node_has_at_most_one_interrupt(case):
    filename, funcname, _func, calls = case
    assert len(calls) == 1, (
        f"{funcname} in {filename} has {len(calls)} interrupts "
        f"(lines {[c.lineno for c in calls]}). "
        "When the second one suspends, the first and the code between them run again; and the two "
        "cannot be told apart by id, so a bare Command(resume=value) fails on resume"
    )
