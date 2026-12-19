"""Search queries: where one came from, which pool it is in, how often it runs."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from enum import StrEnum

from models.signal import SourceType

_WHITESPACE = re.compile(r"\s+")


def normalize_query_text(text: str) -> str:
    """Normalise query text; the unique constraint on queries compares this form."""
    return _WHITESPACE.sub(" ", text).strip().lower()


_ALLOWED_FILTER_KEYS = ("authorKeywords",)

_BAD_KEYWORD_SEPARATORS = (",", ";", "|")


def validate_filters(filters: object) -> None:
    """Check that a query's filters are usable; raises if not."""
    if not isinstance(filters, dict):
        raise ValueError(
            f"filters must be a dict of filter name to string, got {type(filters).__name__}: {filters!r}"
        )

    for key, value in filters.items():
        if key not in _ALLOWED_FILTER_KEYS:
            raise ValueError(
                f"unknown filter {key!r} in filters, only {_ALLOWED_FILTER_KEYS} are supported. "
                f"The vendor ignores a misspelled key, yet it already counts towards this query's identity"
            )
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"filters[{key!r}] must be a non-empty string, got {value!r}")

    keywords = filters.get("authorKeywords")
    if keywords:
        for separator in _BAD_KEYWORD_SEPARATORS:
            if separator in keywords:
                raise ValueError(
                    f"authorKeywords contains {separator!r}: written this way the search returns nothing "
                    "and reports no error. "
                    f"Join several keywords with ' OR ' only, for example 'Founder OR CTO'"
                )


POSTED_WITHIN_VALUES = (
    "",
    "1h",
    "24h",
    "week",
    "month",
    "3months",
    "6months",
    "year",
    "any",
)

POSTED_WITHIN_TEXT = {
    "1h": "the last hour",
    "24h": "the last 24 hours",
    "week": "the last week",
    "month": "the last month",
    "3months": "the last three months",
    "6months": "the last six months",
    "year": "the last year",
    "any": "any time",
}
assert set(POSTED_WITHIN_TEXT) == set(POSTED_WITHIN_VALUES) - {""}


class QuerySource(StrEnum):
    """How a query came to exist."""

    MANUAL = "manual"
    INTERACTIVE = "interactive"
    MEMORY_GENERATED = "memory_generated"


class QueryPool(StrEnum):
    """Which pool a query belongs to when the daily run picks its queries."""

    PINNED = "pinned"
    PROVEN = "proven"
    CANDIDATE = "candidate"


@dataclass(frozen=True)
class QuerySpec:
    """One query to run."""

    query_id: int
    text: str
    source_type: SourceType
    pool: QueryPool

    cadence_days: int

    filters: dict[str, str]


@dataclass(frozen=True)
class QueryStats:
    """A query's track record, derived from its past executions."""

    query_id: int
    executions: int
    rank_score: float

    unique_companies: int
    researchable_leads: int
    qualified_leads: int
    novel_leads: int


@dataclass(frozen=True)
class QueryTotals:
    """Raw execution totals of one query, as counted in the database."""

    executions: int
    unique_companies: int
    researchable_leads: int
    qualified_leads: int
    novel_leads: int


@dataclass(frozen=True)
class KnownQuery:
    """One row of the queries table, as shown to the planner."""

    query_id: int
    text: str
    pool: QueryPool
    cadence_days: int
    is_active: bool
    last_run_at: dt.datetime | None
    topics: tuple[str, ...]
