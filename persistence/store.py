"""The real DiscoveryStore: forwards each action to the persistence modules. Holds no SQL itself."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import psycopg

from models import (
    Assessment,
    CompanyCluster,
    DiscoveryHit,
    ExecutionCounters,
    ExecutionStatus,
    LeadState,
    LeadStatus,
    SavedLead,
    Signal,
)
from persistence import discovery_db, lead_db, query_db


class PostgresDiscoveryStore:
    """The Postgres implementation of DiscoveryStore."""

    def __init__(self, conn: psycopg.Connection, *, run_id: int) -> None:
        if conn.autocommit:
            raise ValueError(
                "the store needs one transaction per run, so the connection must not be autocommit: "
                "with autocommit every statement commits on its own and a crash leaves half a run behind"
            )
        self._conn = conn
        self._cur = conn.cursor()
        self._finished = False
        self.run_id = run_id

    def seen_content_hashes(self, *, days: int) -> frozenset[str]:
        return discovery_db.seen_content_hashes(self._cur, days=days)

    def start_execution(self, *, query_id: int) -> int:
        self._guard()
        return discovery_db.start_execution(self._cur, run_id=self.run_id, query_id=query_id)

    def finish_execution(
        self,
        execution_id: int,
        *,
        status: ExecutionStatus,
        counters: ExecutionCounters,
        error: str | None = None,
    ) -> None:
        self._guard()
        discovery_db.finish_execution(self._cur, execution_id, status=status, counters=counters, error=error)

    def insert_signals(self, signals: Sequence[Signal]) -> dict[str, int]:
        self._guard()
        return discovery_db.insert_signals(self._cur, signals, run_id=self.run_id)

    def save_clusters(
        self, clusters: Sequence[CompanyCluster], *, signal_ids: dict[str, int]
    ) -> tuple[SavedLead, ...]:
        self._guard()
        return lead_db.save_clusters(self._cur, clusters, run_id=self.run_id, signal_ids=signal_ids)

    def lead_states(self, lead_ids: Sequence[int]) -> dict[int, LeadState]:
        return lead_db.lead_states(self._cur, lead_ids)

    def save_assessment(
        self,
        lead_id: int,
        *,
        assessment: Assessment,
        status: LeadStatus,
        cooldown_until: datetime | None,
        strikes: int,
        analyzed_at: datetime,
    ) -> None:
        self._guard()
        lead_db.save_assessment(
            self._cur,
            lead_id,
            assessment=assessment,
            status=status,
            cooldown_until=cooldown_until,
            strikes=strikes,
            analyzed_at=analyzed_at,
            run_id=self.run_id,
        )

    def record_discovery_hits(self, hits: Sequence[DiscoveryHit]) -> None:
        self._guard()
        discovery_db.record_discovery_hits(self._cur, hits, run_id=self.run_id)

    def mark_ran(self, query_id: int, *, ran_at: datetime) -> None:
        self._guard()
        query_db.mark_ran(self._cur, query_id, ran_at=ran_at)

    def finish(self, *, commit: bool) -> None:
        self._guard()
        self._finished = True
        try:
            if commit:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self._cur.close()

    def _guard(self) -> None:
        if self._finished:
            raise RuntimeError("this store is already finished; one instance serves one run")
