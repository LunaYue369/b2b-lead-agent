"""Prefilter drop reasons and drop records, split on purpose into signal-level and candidate-level."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from models.signal import LeadType


class SignalDropReason(StrEnum):
    """Reasons that drop a whole post. Only reasons unrelated to who posted it belong here."""

    NO_RELEVANCE_SIGNAL = "no_relevance_signal"
    SEEN_HASH_IN_RUN = "seen_hash_in_run"
    SEEN_HASH_PRIOR_RUN = "seen_hash_prior_run"
    HARDWARE_STORE = "hardware_store"
    SUPPLIER_CONTENT = "supplier_content"
    OFF_TOPIC = "off_topic"
    MULTIPLE_RULE_HITS = "multiple_signal_rule_hits"


class CandidateDropReason(StrEnum):
    """Reasons that drop one candidate while the other candidates of the post stay."""

    COMPANY_PAGE_AUTHOR = "company_page_author"
    SUPPLIER_HEADLINE = "supplier_headline"
    MULTIPLE_RULE_HITS = "multiple_candidate_rule_hits"
    NO_IDENTITY = "no_identity"

    NOT_A_BUYER = "not_a_buyer"

    MENTION_FANOUT = "mention_fanout"


@dataclass(frozen=True)
class SignalDrop:
    """One dropped post and why."""

    external_id: str
    reason: SignalDropReason
    detail: str


@dataclass(frozen=True)
class CandidateDrop:
    """One dropped candidate and why."""

    external_id: str
    company_name: str
    lead_type: LeadType
    reason: CandidateDropReason
    detail: str
