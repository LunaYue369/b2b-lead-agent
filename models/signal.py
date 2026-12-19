"""Signals and candidates: raw item to Signal (1:1), to Candidates (1:0..N), to CompanyCluster (N:1)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import datetime
from enum import StrEnum
from typing import Any

from models.company import CompanyRef


class SourceType(StrEnum):
    """What kind of source a signal was harvested from."""

    LINKEDIN_POST = "linkedin_post"
    LINKEDIN_COMPANY = "linkedin_company"


class ActorType(StrEnum):
    """Whether the poster is a person or a company page."""

    PROFILE = "profile"
    COMPANY = "company"


class LeadType(StrEnum):
    """Which channel a candidate was found through."""

    AUTHOR = "author"
    HEADLINE = "headline"
    MENTIONED = "mentioned"
    REPOST_AUTHOR = "repost_author"
    REPOST_HEADLINE = "repost_headline"
    REPOST_MENTIONED = "repost_mentioned"

    @property
    def is_first_person(self) -> bool:
        return self in {
            LeadType.AUTHOR,
            LeadType.HEADLINE,
            LeadType.REPOST_AUTHOR,
            LeadType.REPOST_HEADLINE,
        }

    @property
    def is_from_original_post(self) -> bool:
        return self in {
            LeadType.REPOST_AUTHOR,
            LeadType.REPOST_HEADLINE,
            LeadType.REPOST_MENTIONED,
        }


RawItem = dict[str, Any]


@dataclass(frozen=True)
class RepostedFrom:
    """The original post behind a repost."""

    external_id: str
    url: str
    text: str

    actor_name: str
    actor_headline: str
    actor_url: str
    actor_type: ActorType
    actor_company: CompanyRef | None

    mentioned_companies: tuple[CompanyRef, ...]

    observed_at: datetime


@dataclass(frozen=True)
class RawSignal:
    """Adapter output: vendor fields translated into our vocabulary, nothing derived."""

    source: str
    source_type: SourceType
    external_id: str
    url: str
    text: str
    query_search: str
    actor_name: str
    actor_headline: str
    actor_url: str
    actor_type: ActorType

    actor_company: CompanyRef | None

    mentioned_companies: tuple[CompanyRef, ...]

    reposted_from: RepostedFrom | None

    observed_at: datetime
    raw: RawItem

    @property
    def quotable_texts(self) -> tuple[str, ...]:
        if self.reposted_from is None:
            return (self.text,)
        return (self.text, self.reposted_from.text)

    @property
    def quotable_headlines(self) -> tuple[str, ...]:
        headlines = [self.actor_headline]
        if self.reposted_from is not None:
            headlines.append(self.reposted_from.actor_headline)
        return tuple(headline for headline in headlines if headline)

    @property
    def event_at(self) -> datetime:
        if self.reposted_from is None:
            return self.observed_at
        return self.reposted_from.observed_at


@dataclass(frozen=True)
class Signal(RawSignal):
    """Normalise output: a RawSignal plus derived fields."""

    content_hash: str

    matched_terms: tuple[str, ...]

    fact_hash: str

    @classmethod
    def from_raw(
        cls,
        raw: RawSignal,
        *,
        content_hash: str,
        matched_terms: tuple[str, ...],
        fact_hash: str,
    ) -> Signal:
        base = {f.name: getattr(raw, f.name) for f in fields(RawSignal)}
        return cls(
            **base,
            content_hash=content_hash,
            matched_terms=matched_terms,
            fact_hash=fact_hash,
        )

    @property
    def row_key(self) -> tuple[str, str]:
        return (self.external_id, self.query_search)


@dataclass(frozen=True)
class Candidate:
    """One company a signal points to."""

    company: CompanyRef
    lead_type: LeadType
    signal: Signal


@dataclass
class CompanyCluster:
    """One company after merging by identity, with all the evidence that supports it."""

    ref: CompanyRef
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def lead_types(self) -> set[LeadType]:
        return {candidate.lead_type for candidate in self.candidates}

    @property
    def signals(self) -> list[Signal]:
        out: list[Signal] = []
        seen: set[tuple[str, str]] = set()
        for candidate in self.candidates:
            if candidate.signal.row_key in seen:
                continue
            seen.add(candidate.signal.row_key)
            out.append(candidate.signal)
        return out

    @property
    def corroboration(self) -> int:
        return len({signal.fact_hash for signal in self.signals})
