from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
from dataclasses import dataclass

import yaml

from models import (
    QueryPool,
    QuerySource,
    QuerySpec,
    SourceType,
    normalize_query_text,
    validate_filters,
)
from persistence import db, query_db

SEEDS_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "queries.yaml"

ALLOWED_KEYS = {"text", "source_type", "cadence_days", "pool", "note", "filters"}


def identity_of(text_normalized: str, filters: dict[str, str]) -> tuple[str, str]:
    """The identity of a query, matching the unique index in the database."""
    return text_normalized, json.dumps(filters, sort_keys=True)


DEFAULT_POOL = QueryPool.CANDIDATE


@dataclass(frozen=True)
class Seed:
    """One seed from the file, with its normalised text."""

    text: str
    text_normalized: str
    source_type: SourceType
    pool: QueryPool
    cadence_days: int
    filters: dict[str, str]


@dataclass(frozen=True)
class DbQuery:
    """One manual query in the database, limited to the columns compared."""

    query_id: int
    text: str
    text_normalized: str
    pool: QueryPool
    cadence_days: int
    is_active: bool
    filters: dict[str, str]


@dataclass(frozen=True)
class SeedPlan:
    """The comparison result, in four disjoint groups."""

    to_create: list[Seed]
    unchanged: list[tuple[Seed, DbQuery]]
    differing: list[tuple[Seed, DbQuery, list[str]]]
    orphans: list[DbQuery]


def load_seeds(path: pathlib.Path = SEEDS_PATH) -> list[Seed]:
    """Read queries.yaml, validate each entry and normalise its text."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    entries = raw["queries"]

    seeds: list[Seed] = []
    seen: dict[tuple[str, str], str] = {}
    for index, entry in enumerate(entries):
        unknown = set(entry) - ALLOWED_KEYS
        if unknown:
            raise ValueError(f"entry {index + 1} has unknown keys {sorted(unknown)}; a typo?")

        text = entry["text"]
        source_type = SourceType(entry["source_type"])
        cadence_days = entry["cadence_days"]
        pool = QueryPool(entry.get("pool", DEFAULT_POOL))
        raw_filters = entry.get("filters", {})
        validate_filters(raw_filters)
        filters = dict(raw_filters)

        text_normalized = normalize_query_text(text)
        if not text_normalized:
            raise ValueError(f"entry {index + 1} has an empty text")
        identity = identity_of(text_normalized, filters)
        if identity in seen:
            raise ValueError(
                f"entry {index + 1} has the same identity as an earlier one (same text and same filters) "
                "and would be stored as one query:\n"
                f"    {seen[identity]!r}\n    {text!r}"
            )
        seen[identity] = text

        seeds.append(
            Seed(
                text=text,
                text_normalized=text_normalized,
                source_type=source_type,
                pool=pool,
                cadence_days=cadence_days,
                filters=filters,
            )
        )
    return seeds


def plan_seed(seeds: list[Seed], db_rows: list[DbQuery]) -> SeedPlan:
    """Compare file and database into four groups. Pure."""
    by_identity = {identity_of(row.text_normalized, row.filters): row for row in db_rows}
    claimed: set[tuple[str, str]] = set()

    to_create: list[Seed] = []
    unchanged: list[tuple[Seed, DbQuery]] = []
    differing: list[tuple[Seed, DbQuery, list[str]]] = []

    for seed in seeds:
        row = by_identity.get(identity_of(seed.text_normalized, seed.filters))
        if row is None:
            to_create.append(seed)
            continue

        claimed.add(identity_of(seed.text_normalized, seed.filters))
        diffs: list[str] = []
        if seed.pool is not row.pool:
            diffs.append(f"pool: file {seed.pool}, database {row.pool}")
        if seed.cadence_days != row.cadence_days:
            diffs.append(f"cadence_days: file {seed.cadence_days}, database {row.cadence_days}")
        if seed.text != row.text:
            diffs.append(f"different spelling, the database has {row.text!r}")

        if diffs:
            differing.append((seed, row, diffs))
        else:
            unchanged.append((seed, row))

    orphans = [row for key, row in by_identity.items() if key not in claimed]
    return SeedPlan(to_create=to_create, unchanged=unchanged, differing=differing, orphans=orphans)


def fetch_manual_queries(cur) -> list[DbQuery]:
    """Fetch every query with source manual."""
    cur.execute(
        "select id, text, text_normalized, pool, cadence_days, is_active, filters "
        "from queries where source = 'manual' order by id"
    )
    return [
        DbQuery(
            query_id=row[0],
            text=row[1],
            text_normalized=row[2],
            pool=QueryPool(row[3]),
            cadence_days=row[4],
            is_active=row[5],
            filters=dict(row[6]),
        )
        for row in cur.fetchall()
    ]


def print_plan(plan: SeedPlan, *, seed_count: int, db_count: int) -> None:
    """Print the comparison, one section per non-empty group."""
    print(f"{seed_count} in the file · {db_count} with source=manual in the database\n")
    print(f"  new        {len(plan.to_create)}")
    for seed in plan.to_create:
        print(f"      {seed.pool} / {seed.cadence_days} d  {seed.text}")

    print(f"  existing   {len(plan.unchanged)}")
    for seed, row in plan.unchanged:
        print(f"      id={row.query_id}  {seed.text}")

    print(f"  differing  {len(plan.differing)} (left alone, the database is the authority)")
    for seed, row, diffs in plan.differing:
        print(f"      id={row.query_id}  {seed.text}")
        for diff in diffs:
            print(f"          {diff}")

    print(f"  orphans    {len(plan.orphans)}")
    for row in plan.orphans:
        state = "active" if row.is_active else "inactive"
        print(f"      [warn] id={row.query_id}  {state}  {row.text}")
    if plan.orphans:
        print(
            "      Manual in the database but missing from the file. Most likely someone edited the text of "
            "an entry:"
        )
        print(
            "      the normalized text is the identity, so an edited text is a new query and the old one "
            "stays."
        )
        print(
            "      Stopping it is a separate step: switching a query off is a decision, not a side effect "
            "of seeding."
        )


def main() -> int:
    """Show the plan, or write it with --apply."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="write to the database; the default is a dry run"
    )
    args = parser.parse_args()

    seeds = load_seeds()

    with db.connect() as conn, conn.cursor() as cur:
        db_rows = fetch_manual_queries(cur)
        plan = plan_seed(seeds, db_rows)
        print_plan(plan, seed_count=len(seeds), db_count=len(db_rows))

        if not args.apply:
            print("\nDry run. Add --apply to write")
            return 0

        print()
        for seed in plan.to_create:
            query_id, created = query_db.upsert_query(
                cur,
                text=seed.text,
                source=QuerySource.MANUAL,
                source_type=seed.source_type,
                pool=seed.pool,
                cadence_days=seed.cadence_days,
                topics=[],
                filters=seed.filters,
            )
            if not created:
                raise RuntimeError(
                    "absent when compared but present when written; was the database changed concurrently? "
                    f"{seed.text!r}"
                )
            print(f"  created id={query_id}  {seed.text}")

        print(f"\nWrote {len(plan.to_create)}.")
        pickable: list[QuerySpec] = query_db.pickable_queries(cur, now=dt.datetime.now(dt.UTC))
        print(f"{len(pickable)} due now:")
        for spec in pickable:
            print(f"  {spec.pool} / {spec.cadence_days} d  {spec.text}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
