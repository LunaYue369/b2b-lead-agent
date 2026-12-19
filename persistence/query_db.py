"""Reads and writes of the queries table, the single authority on what to search."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence

import psycopg

from models import (
    KnownQuery,
    QueryPool,
    QuerySource,
    QuerySpec,
    SourceType,
    normalize_query_text,
    validate_filters,
)


def upsert_query(
    cur: psycopg.Cursor,
    *,
    text: str,
    source: QuerySource,
    source_type: SourceType,
    pool: QueryPool,
    cadence_days: int,
    topics: Sequence[str],
    filters: dict[str, str],
    generated_by_memory_key: str | None = None,
) -> tuple[int, bool]:
    """Make sure the query has exactly one row; an existing row is left untouched."""
    source = QuerySource(source)
    source_type = SourceType(source_type)
    pool = QueryPool(pool)

    if not text.strip():
        raise ValueError("query text is empty or all whitespace, not creating a row")

    text_normalized = normalize_query_text(text)
    if not text_normalized:
        raise ValueError(f"query text is empty after normalization, not creating a row: {text!r}")

    if cadence_days < 1:
        raise ValueError(f"cadence_days must be at least 1, got {cadence_days}: {text!r}")

    if source is QuerySource.MEMORY_GENERATED and not generated_by_memory_key:
        raise ValueError(f"a memory_generated query must name the memory it came from: {text!r}")
    if source is not QuerySource.MEMORY_GENERATED and generated_by_memory_key:
        raise ValueError(
            f"only memory_generated queries carry generated_by_memory_key, this one is {source}: {text!r}"
        )

    validate_filters(filters)

    cur.execute(
        """
        insert into queries (
            text, text_normalized, source_type, source,
            generated_by_memory_key, pool, cadence_days, topics, filters
        ) values (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        on conflict (text_normalized, filters) do nothing
        returning id
        """,
        (
            text,
            text_normalized,
            source_type,
            source,
            generated_by_memory_key,
            pool,
            cadence_days,
            list(topics),
            json.dumps(filters),
        ),
    )

    inserted = cur.fetchone()
    if inserted is not None:
        return inserted[0], True

    cur.execute(
        "select id from queries where text_normalized = %s and filters = %s::jsonb",
        (text_normalized, json.dumps(filters)),
    )
    existing = cur.fetchone()
    if existing is None:
        raise RuntimeError(
            "hit the unique key but cannot find the row; was the table changed concurrently? "
            f"{text_normalized!r} {filters!r}"
        )
    return existing[0], False


def pickable_queries(cur: psycopg.Cursor, *, now: dt.datetime) -> list[QuerySpec]:
    """The queries that may run today: active and due."""
    cur.execute(
        """
        select id, text, source_type, pool, cadence_days, filters
        from queries
        where is_active
          and (
              last_run_at is null
              or last_run_at + make_interval(days => cadence_days) <= %s
          )
        order by last_run_at asc nulls first, id
        """,
        (now,),
    )
    return [
        QuerySpec(
            query_id=row[0],
            text=row[1],
            source_type=SourceType(row[2]),
            pool=QueryPool(row[3]),
            cadence_days=row[4],
            filters=dict(row[5]),
        )
        for row in cur.fetchall()
    ]


def mark_ran(cur: psycopg.Cursor, query_id: int, *, ran_at: dt.datetime) -> None:
    """Record when the query last ran successfully."""
    cur.execute(
        "update queries set "
        "last_run_at = greatest(coalesce(last_run_at, %s), %s), updated_at = now() "
        "where id = %s",
        (ran_at, ran_at, query_id),
    )
    if cur.rowcount != 1:
        raise RuntimeError(f"the query to mark is not in the database: query_id={query_id}")


def set_active(cur, query_id: int, *, active: bool) -> None:
    """Turn a query on or off for the daily run."""
    cur.execute(
        "update queries set is_active = %s, updated_at = now() where id = %s",
        (active, query_id),
    )
    if cur.rowcount != 1:
        raise RuntimeError(f"the query to update is not in the database: query_id={query_id}")


def all_queries(cur: psycopg.Cursor) -> list[KnownQuery]:
    """Every query in the database, inactive ones included."""
    cur.execute(
        """
        select id, text, pool, cadence_days, is_active, last_run_at, topics
        from queries
        order by id
        """
    )
    return [
        KnownQuery(
            query_id=row[0],
            text=row[1],
            pool=QueryPool(row[2]),
            cadence_days=row[3],
            is_active=row[4],
            last_run_at=row[5],
            topics=tuple(row[6]),
        )
        for row in cur.fetchall()
    ]
