"""runs, query_executions and signals: the books of one discovery run."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime

import psycopg

from models import DiscoveryHit, ExecutionCounters, ExecutionStatus, QueryTotals, RunStatus, Signal

_DISCOVERY_LOCK_KEY = 20260902


def try_lock_discovery(cur: psycopg.Cursor) -> bool:
    """Ask whether discovery may run now. False when another run holds the lock."""
    cur.execute("select pg_try_advisory_xact_lock(%s)", (_DISCOVERY_LOCK_KEY,))
    return bool(cur.fetchone()[0])


def allow_long_idle(cur: psycopg.Cursor, minutes: int) -> None:
    """Raise the idle timeout of the current transaction only."""
    cur.execute(f"set local idle_in_transaction_session_timeout = '{int(minutes)}min'")


def insert_run(cur: psycopg.Cursor, *, run_type: str, run_date: str, thread_id: str | None) -> int:
    """Open a run in status running."""
    cur.execute(
        "insert into runs (run_type, status, run_date, thread_id)"
        " values (%s, 'running', %s, %s) returning id",
        (run_type, run_date, thread_id),
    )
    return cur.fetchone()[0]


def finish_run(cur: psycopg.Cursor, run_id: int, *, status: str, error: str | None = None) -> None:
    """Close a run."""
    cur.execute(
        "update runs set status = %s, finished_at = now(), error = %s where id = %s",
        (status, error, run_id),
    )


def run_status(cur: psycopg.Cursor, run_id: int) -> RunStatus:
    """The current status of a run."""
    cur.execute("select status from runs where id = %s", (run_id,))
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"no run {run_id} in runs")
    return RunStatus(row[0])


def interactive_billed_items(cur: psycopg.Cursor, *, since: datetime) -> int:
    """Items billed to interactive runs since a moment; feeds the monthly cap."""
    cur.execute(
        """
        select coalesce(sum(e.billed_item_count), 0)
          from query_executions e
          join runs r on r.id = e.run_id
         where r.run_type = 'interactive'
           and e.started_at >= %s
        """,
        (since,),
    )
    return int(cur.fetchone()[0])


def run_raw_result_count(cur: psycopg.Cursor, run_id: int) -> int:
    """How many raw items this run harvested, over all its queries."""
    cur.execute(
        "select coalesce(sum(raw_result_count), 0) from query_executions where run_id = %s",
        (run_id,),
    )
    return int(cur.fetchone()[0])


def start_execution(cur: psycopg.Cursor, *, run_id: int, query_id: int) -> int:
    """Open the execution record of one query in status running."""
    cur.execute(
        "insert into query_executions (run_id, query_id, status) values (%s, %s, 'running') returning id",
        (run_id, query_id),
    )
    return cur.fetchone()[0]


def finish_execution(
    cur: psycopg.Cursor,
    execution_id: int,
    *,
    status: ExecutionStatus,
    counters: ExecutionCounters,
    error: str | None = None,
) -> None:
    """Close one query execution with its final status and counters."""
    status = ExecutionStatus(status)
    if status is ExecutionStatus.RUNNING:
        raise ValueError(
            f"finish_execution closes an execution and must not be given running: execution_id={execution_id}"
        )

    if status is ExecutionStatus.COMPLETED:
        counters.check()
    else:
        counters.check_always()

    cur.execute(
        """
        update query_executions set
            status = %s,
            finished_at = now(),
            error = %s,
            raw_result_count = %s,
            billed_item_count = %s,
            signal_dropped_count = %s,
            candidate_dropped_count = %s,
            drop_reasons = %s,
            unique_company_count = %s,
            researchable_lead_count = %s,
            cooldown_skipped_count = %s,
            excluded_skipped_count = %s,
            novel_lead_count = %s,
            qualified_lead_count = %s
        where id = %s
        """,
        (
            status,
            error,
            counters.raw_result_count,
            counters.billed_item_count,
            counters.signal_dropped_count,
            counters.candidate_dropped_count,
            json.dumps(counters.drop_reasons),
            counters.unique_company_count,
            counters.researchable_lead_count,
            counters.cooldown_skipped_count,
            counters.excluded_skipped_count,
            counters.novel_lead_count,
            counters.qualified_lead_count,
            execution_id,
        ),
    )
    if cur.rowcount != 1:
        raise RuntimeError(f"the execution to close is not in the database: execution_id={execution_id}")


def _repost_columns(signal: Signal) -> tuple[str | None, ...]:
    if signal.reposted_from is None:
        return (None, None, None, None, None)

    original = signal.reposted_from
    return (
        original.external_id,
        original.text,
        original.actor_name,
        original.actor_headline,
        original.actor_url,
    )


def insert_signals(cur: psycopg.Cursor, signals: Sequence[Signal], *, run_id: int) -> dict[str, int]:
    """Persist the signals this run kept."""
    if not signals:
        return {}

    rows = [
        (
            run_id,
            s.source,
            s.source_type,
            s.external_id,
            s.url,
            s.text,
            s.content_hash,
            s.fact_hash,
            s.query_search,
            list(s.matched_terms),
            s.actor_name,
            s.actor_headline,
            s.actor_url,
            s.actor_type,
            s.event_at,
            s.observed_at,
            *_repost_columns(s),
        )
        for s in signals
    ]
    cur.executemany(
        """
        insert into signals (
            run_id, source, source_type, external_id, url, text,
            content_hash, fact_hash, query_search, matched_terms,
            actor_name, actor_headline, actor_url, actor_type,
            event_at, observed_at,
            reposted_external_id, reposted_text, reposted_actor_name,
            reposted_actor_headline, reposted_actor_url
        ) values (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s
        )
        on conflict (external_id) do nothing
        """,
        rows,
    )

    cur.execute(
        "select external_id, id from signals where external_id = any(%s)",
        ([s.external_id for s in signals],),
    )
    return dict(cur.fetchall())


def seen_content_hashes(cur: psycopg.Cursor, *, days: int) -> frozenset[str]:
    """Content digests seen in recent days, for cross-day deduplication in the prefilter."""
    cur.execute(
        "select distinct content_hash from signals where created_at > now() - (%s * interval '1 day')",
        (days,),
    )
    return frozenset(row[0] for row in cur.fetchall())


def record_discovery_hits(cur: psycopg.Cursor, hits: Sequence[DiscoveryHit], *, run_id: int) -> None:
    """Record which query hit which company in this run."""
    if not hits:
        return

    cur.executemany(
        """
        insert into lead_discovery_hits (query_id, lead_id, run_id, novel)
        values (%s, %s, %s, %s)
        """,
        [(hit.query_id, hit.lead_id, run_id, hit.novel) for hit in hits],
    )


def execution_totals(cur: psycopg.Cursor) -> dict[int, QueryTotals]:
    """Sum finished executions per query, for ranking."""
    cur.execute(
        """
        select query_id,
               count(*),
               coalesce(sum(unique_company_count), 0),
               coalesce(sum(researchable_lead_count), 0),
               coalesce(sum(qualified_lead_count), 0),
               coalesce(sum(novel_lead_count), 0)
          from query_executions
         where status = 'completed'
         group by query_id
        """
    )
    return {
        row[0]: QueryTotals(
            executions=row[1],
            unique_companies=row[2],
            researchable_leads=row[3],
            qualified_leads=row[4],
            novel_leads=row[5],
        )
        for row in cur.fetchall()
    }
