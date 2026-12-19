from __future__ import annotations

import ast
import inspect
import pathlib

import pytest

from models import QuerySpec
from persistence.query_db import upsert_query
from triggers.contacts import find_contacts_for_run
from triggers.harvest import harvest_once
from triggers.interactive_discovery.query.intent import read_intent
from triggers.interactive_discovery.query.planner import draft_queries
from triggers.interactive_discovery.query.reply import read_decision

NODES_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / "triggers"
    / "interactive_discovery"
    / "query"
    / "nodes.py"
)

TARGETS = (
    ("upsert_query", upsert_query),
    ("QuerySpec", QuerySpec),
    ("harvest_once", harvest_once),
    ("draft_queries", draft_queries),
    ("read_decision", read_decision),
    ("read_intent", read_intent),
    ("find_contacts_for_run", find_contacts_for_run),
)

STUBBED_FUNCTIONS = ("run_harvest", "understand_intent", "plan_queries", "classify_reply", "find_contacts")


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _required_parameters(callee: object) -> tuple[list[str], int]:
    signature = inspect.signature(callee)

    named: list[str] = []
    positional_only = 0
    for parameter in signature.parameters.values():
        if parameter.default is not inspect.Parameter.empty:
            continue
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.kind is parameter.POSITIONAL_ONLY:
            positional_only += 1
        elif parameter.kind is parameter.KEYWORD_ONLY:
            named.append(parameter.name)
        else:
            named.append(parameter.name)

    return named, positional_only


def _cases() -> list[tuple[str, str, ast.Call, object]]:
    tree = ast.parse(NODES_PATH.read_text(encoding="utf-8"))
    found: list[tuple[str, str, ast.Call, object]] = []

    for funcname in STUBBED_FUNCTIONS:
        func = _find_function(tree, funcname)
        if func is None:
            continue
        for node in ast.walk(func):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            for target, callee in TARGETS:
                if name == target:
                    found.append((funcname, target, node, callee))

    return found


def test_every_target_call_was_found():
    names = {target for _f, target, _n, _c in _cases()}
    missing = {target for target, _callee in TARGETS} - names
    assert not missing, (
        f"none of these calls were found in {STUBBED_FUNCTIONS} of {NODES_PATH.name}: {sorted(missing)}. "
        "Either the code moved or this table is stale; the tests in this file must not pass by checking "
        "nothing"
    )


@pytest.mark.parametrize("case", _cases(), ids=lambda c: f"{c[0]}::{c[1]}@{c[2].lineno}")
def test_required_arguments_are_all_supplied(case):
    funcname, target, node, callee = case

    if any(keyword.arg is None for keyword in node.keywords):
        pytest.skip(f"{funcname} calls {target} with **kwargs, so the arguments cannot be read statically")

    named, positional_only = _required_parameters(callee)
    supplied = {keyword.arg for keyword in node.keywords}

    positional_count = len(node.args)
    consumed = positional_only + positional_count
    still_needed = named[max(0, consumed - positional_only) :] if consumed else named

    missing = [name for name in still_needed if name not in supplied]

    assert not missing, (
        f"{NODES_PATH.name} line {node.lineno}: {funcname} calls {target} without {missing}. "
        f"These have no default in the callee, so it is a TypeError at run time, "
        f"and {funcname} is stubbed out in the tests, so no other test would turn red"
    )
