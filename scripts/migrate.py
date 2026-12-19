"""Applies the SQL files in persistence/migrations/ that have not been applied yet, in order."""

from __future__ import annotations

import pathlib
import sys

from persistence.db import connect

MIGRATIONS_DIR = pathlib.Path(__file__).resolve().parent.parent / "persistence" / "migrations"

BOOTSTRAP = """
create table if not exists schema_migrations (
    version    text primary key,
    applied_at timestamptz not null default now()
)
"""


def pending(applied: set[str]) -> list[pathlib.Path]:
    """The migrations not applied yet, sorted by file name."""
    return sorted(p for p in MIGRATIONS_DIR.glob("*.sql") if p.stem not in applied)


def main() -> int:
    """List the pending migrations, or apply them with --apply."""
    apply = "--apply" in sys.argv

    with connect(direct=True) as conn:
        with conn.cursor() as cur:
            if apply:
                cur.execute(BOOTSTRAP)
            cur.execute("select to_regclass('public.schema_migrations')")
            (exists,) = cur.fetchone()
            applied: set[str] = set()
            if exists is not None:
                cur.execute("select version from schema_migrations")
                applied = {row[0] for row in cur.fetchall()}
        conn.commit()

        todo = pending(applied)
        if not todo:
            print(f"No pending migration ({len(applied)} applied)")
            return 0

        print(f"{len(applied)} applied, {len(todo)} pending:")
        for path in todo:
            print(f"    {path.name}")

        if not apply:
            print("\nDry run. Add --apply to execute")
            return 0

        for path in todo:
            print(f"\nRunning {path.name} ...")
            with conn.cursor() as cur:
                cur.execute(path.read_text(encoding="utf-8"))
                cur.execute("insert into schema_migrations (version) values (%s)", (path.stem,))
            conn.commit()
            print(f"    OK, recorded version={path.stem}")

    print("\nAll done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
