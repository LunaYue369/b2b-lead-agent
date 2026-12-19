"""A discovery run, a query execution and every counter collected along the way."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from models.filtering import CandidateDropReason, SignalDropReason
from models.scoring import Assessment


class RunType(StrEnum):
    """Which entry point started a run."""

    SCHEDULED = "scheduled"
    INTERACTIVE = "interactive"


class RunStatus(StrEnum):
    """How a run ended, or that it is still running."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"


class ExecutionStatus(StrEnum):
    """How one query execution ended."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ExecutionCounters:
    """Every counter of one query execution; fields mirror the query_executions table."""

    raw_result_count: int = 0

    billed_item_count: int = 0

    signal_dropped_count: int = 0
    candidate_dropped_count: int = 0

    drop_reasons: dict[str, int] = field(default_factory=dict)

    unique_company_count: int = 0
    researchable_lead_count: int = 0
    cooldown_skipped_count: int = 0
    excluded_skipped_count: int = 0

    novel_lead_count: int = 0

    qualified_lead_count: int = 0

    def bump_drop(self, reason: SignalDropReason | CandidateDropReason) -> None:
        self.drop_reasons[str(reason)] = self.drop_reasons.get(str(reason), 0) + 1

    def check_always(self) -> None:
        if self.qualified_lead_count > self.researchable_lead_count:
            raise ValueError(
                f"qualified({self.qualified_lead_count}) cannot exceed "
                f"researchable({self.researchable_lead_count})"
            )
        if self.novel_lead_count > self.unique_company_count:
            raise ValueError(
                f"novel({self.novel_lead_count}) cannot exceed "
                f"unique_company_count({self.unique_company_count})"
            )

    def check(self) -> None:
        self.check_always()
        triage = self.researchable_lead_count + self.cooldown_skipped_count + self.excluded_skipped_count
        if triage != self.unique_company_count:
            raise ValueError(
                f"triage counts do not add up: researchable({self.researchable_lead_count}) + "
                f"cooldown({self.cooldown_skipped_count}) + "
                f"excluded({self.excluded_skipped_count}) = {triage} "
                f"is not unique_company_count({self.unique_company_count})"
            )
        total_drops = sum(self.drop_reasons.values())
        counted = self.signal_dropped_count + self.candidate_dropped_count
        if total_drops != counted:
            raise ValueError(
                f"drop_reasons total({total_drops}) is not signal_dropped + candidate_dropped({counted})"
            )


@dataclass(frozen=True)
class DiscoveryHit:
    """An append-only record that a query hit a company in a run."""

    query_id: int
    lead_id: int
    novel: bool


@dataclass(frozen=True)
class QueryOutcome:
    """What one query produced in this run."""

    query_id: int
    execution_id: int
    status: ExecutionStatus
    counters: ExecutionCounters
    error: str | None = None


@dataclass(frozen=True)
class DiscoveryResult:
    """The return value of run_discovery. Plain data, unaware of Slack."""

    run_id: int
    status: RunStatus
    per_query: tuple[QueryOutcome, ...]
    scored: dict[str, Assessment]
    lead_ids: dict[str, int]
    discarded: dict[str, list[str]]
    warnings: tuple[str, ...]

    @property
    def company_count(self) -> int:
        return len(set(self.lead_ids.values()))
