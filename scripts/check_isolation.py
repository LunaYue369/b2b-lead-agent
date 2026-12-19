#!/usr/bin/env python
"""Checks the import rules between layers. Run by hand: python scripts/check_isolation.py"""

from __future__ import annotations

import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

IMPORT_BANS = [
    (["discovery", "query_intelligence"], ["slack"], "the core layers must not import slack"),
    (
        ["discovery"],
        ["harvestapi", "apify"],
        "discovery/ must hold no vendor knowledge (that lives in adapters/)",
    ),
    (
        ["discovery", "query_intelligence"],
        ["psycopg"],
        "this layer must not touch the database (gates and grouping are pure functions; queries live in "
        "persistence/)",
    ),
]

STDLIB_ONLY_DIRS = ["models"]


def imported_modules(path: pathlib.Path) -> list[tuple[int, str]]:
    """Return (line, top-level module) for every import statement of a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.append((node.lineno, a.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.append((node.lineno, node.module.split(".")[0]))
    return out


def main() -> int:
    """Check every file and return the process exit code."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    failures: list[str] = []

    for dirs, banned, why in IMPORT_BANS:
        for d in dirs:
            for py in sorted((ROOT / d).rglob("*.py")):
                for lineno, mod in imported_modules(py):
                    if any(b in mod.lower() for b in banned):
                        rel = py.relative_to(ROOT).as_posix()
                        failures.append(f"{rel}:{lineno} import {mod} —— {why}")

    local = {p.stem for p in ROOT.glob("*.py")} | {
        d.name for d in ROOT.iterdir() if d.is_dir() and (d / "__init__.py").exists()
    }
    for d in STDLIB_ONLY_DIRS:
        for py in sorted((ROOT / d).rglob("*.py")):
            rel = py.relative_to(ROOT).as_posix()
            for lineno, mod in imported_modules(py):
                if mod in sys.stdlib_module_names or mod in local or mod == "__future__":
                    continue
                failures.append(f"{rel}:{lineno} import {mod}: {d}/ may only depend on the standard library")

    if failures:
        print("[FAIL] isolation check failed:")
        for f in failures:
            print("   ", f)
        return 1
    print("[OK] isolation check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
