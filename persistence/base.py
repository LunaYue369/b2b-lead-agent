"""The persistence interface the pipeline depends on, instead of depending on psycopg."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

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


@runtime_checkable
class DiscoveryStore(Protocol):
    """Every persistence action one discovery run needs."""

    run_id: int

    def seen_content_hashes(self, *, days: int) -> frozenset[str]: ...

    def start_execution(self, *, query_id: int) -> int: ...

    def finish_execution(
        self,
        execution_id: int,
        *,
        status: ExecutionStatus,
        counters: ExecutionCounters,
        error: str | None = None,
    ) -> None: ...

    def insert_signals(self, signals: Sequence[Signal]) -> dict[str, int]: ...

    def save_clusters(
        self, clusters: Sequence[CompanyCluster], *, signal_ids: dict[str, int]
    ) -> tuple[SavedLead, ...]: ...

    def lead_states(self, lead_ids: Sequence[int]) -> dict[int, LeadState]: ...

    def save_assessment(
        self,
        lead_id: int,
        *,
        assessment: Assessment,
        status: LeadStatus,
        cooldown_until: datetime | None,
        strikes: int,
        analyzed_at: datetime,
    ) -> None: ...

    def record_discovery_hits(self, hits: Sequence[DiscoveryHit]) -> None: ...

    def mark_ran(self, query_id: int, *, ran_at: datetime) -> None: ...

    def finish(self, *, commit: bool) -> None: ...
