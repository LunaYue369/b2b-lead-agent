"""Lead status, reviewer feedback and the data a lead card is built from."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from models.contact import CardContacts
from models.signal import LeadType


class LeadStatus(StrEnum):
    """A company's status in the leads table."""

    NEW = "new"
    PUSHED = "pushed"
    IN_DRAFT = "in_draft"
    EXCLUDED = "excluded"


class FeedbackType(StrEnum):
    """The reviewer's verdict on a lead."""

    APPROVE = "approve"
    SKIP = "skip"
    REJECT = "reject"
    IGNORED = "ignored"


class TriageVerdict(StrEnum):
    """Whether this run should pay to analyse the company."""

    RESEARCHABLE = "researchable"
    COOLING = "cooling"
    EXCLUDED = "excluded"


@dataclass(frozen=True)
class SavedLead:
    """What comes back after a cluster is persisted."""

    lead_id: int
    novel: bool
    evidence_rows: int


@dataclass(frozen=True)
class LeadState:
    """A company's current state in the database: analyse it now or not, and its previous verdict."""

    verdict: TriageVerdict
    previous_score: int | None
    cooldown_strikes: int


@dataclass(frozen=True)
class CardQuote:
    """One verbatim quote and the model's one-line reading of it."""

    text: str
    meaning: str | None


@dataclass(frozen=True)
class CardEvidence:
    """One post on a card with the quotes taken from it."""

    author: str
    role: str
    when: str
    url: str
    quotes: tuple[CardQuote, ...]


@dataclass(frozen=True)
class CardSource:
    """All database material one lead card is built from."""

    display_name: str

    status: str

    score: int

    icp_fit: int
    signal_strength: int
    seniority: int
    moq_fit: int

    recency: int
    reachability: int
    corroboration: int

    analysis: str

    quotes_mean: str

    quotes: tuple[str, ...]

    evidence: tuple[CardEvidence, ...]

    evidence_texts: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class DraftEvidence:
    """One piece of evidence for drafting: the full post and whether its author speaks for the company."""

    signal_id: int
    lead_type: LeadType
    author: str
    role: str
    when: str
    url: str
    text: str
    reposted_author: str | None
    reposted_text: str | None


@dataclass(frozen=True)
class DraftSource:
    """Drafting material for one company: the latest assessment and its newest evidence."""

    score: int | None
    analysis: str | None
    quotes_mean: str | None
    quotes: tuple[str, ...]
    evidence: tuple[DraftEvidence, ...]


@dataclass(frozen=True)
class LeadCard:
    """Everything a lead card shows. Plain data, unaware of Slack."""

    lead_id: int
    display_name: str
    score: int

    icp_fit: int
    signal_strength: int
    seniority: int
    moq_fit: int

    recency: int
    reachability: int
    corroboration: int

    analysis: str

    evidence: tuple[CardEvidence, ...]

    unplaced_quotes: tuple[CardQuote, ...]

    unpaired_means: str

    contacts: CardContacts


@dataclass(frozen=True)
class LeadHit:
    """One row of lead_discovery_hits with the company's current state."""

    query_id: int
    lead_id: int
    display_name: str
    status: LeadStatus
    score: int | None
    in_cooldown: bool
