"""Rule-based gates in plain code, placed before the LLM. Free."""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

import yaml

from models import (
    Candidate,
    CandidateDrop,
    CandidateDropReason,
    IdentityUnresolvable,
    LeadType,
    Signal,
    SignalDrop,
    SignalDropReason,
)

DEFAULT_RULES_PATH = pathlib.Path(__file__).resolve().parent.parent / "config" / "filters.yaml"

_RELEVANCE_CHANNELS: dict[str, Callable[[Signal], bool]] = {
    "matched_terms": lambda signal: bool(signal.matched_terms),
    "mentioned_companies": lambda signal: bool(signal.mentioned_companies),
}

_COMPANY_PAGE_SIDE = frozenset({LeadType.AUTHOR, LeadType.REPOST_AUTHOR})


@dataclass(frozen=True)
class FilterRules:
    """The full rule set read from config/filters.yaml."""

    require_relevance_signal: bool
    relevance_channels: tuple[str, ...]
    drop_seen_content_hash: bool
    hardware_store: tuple[str, ...]
    supplier_content: tuple[str, ...]
    off_topic: tuple[str, ...]
    drop_company_page_author: bool
    candidate_terms: tuple[tuple[str, tuple[str, ...]], ...]

    not_a_buyer: tuple[tuple[str, str], ...]

    max_mentions_per_post: int


def load_rules(path: pathlib.Path | str = DEFAULT_RULES_PATH) -> FilterRules:
    """Read config/filters.yaml into FilterRules."""
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    signal_level = raw["signal_level"]
    candidate_level = raw["candidate_level"]

    return FilterRules(
        require_relevance_signal=signal_level["require_relevance_signal"],
        relevance_channels=_checked_channels(signal_level["relevance_channels"]),
        drop_seen_content_hash=signal_level["drop_seen_content_hash"],
        hardware_store=tuple(signal_level["hardware_store"]),
        supplier_content=tuple(signal_level["supplier_content"]),
        off_topic=tuple(signal_level["off_topic"]),
        drop_company_page_author=candidate_level["drop_company_page_author"],
        candidate_terms=_checked_candidate_terms(candidate_level),
        not_a_buyer=tuple(
            (str(company_id), str(name)) for company_id, name in candidate_level["not_a_buyer"].items()
        ),
        max_mentions_per_post=candidate_level["max_mentions_per_post"],
    )


def _checked_candidate_terms(candidate_level: dict) -> tuple[tuple[str, tuple[str, ...]], ...]:
    known = set(_CANDIDATE_TEXT_RULES) | _CANDIDATE_FLAG_KEYS
    unknown = sorted(set(candidate_level) - known)
    if unknown:
        raise ValueError(
            f"candidate_level in the config has keys with no implementation: {unknown}. "
            f"Available term lists: {sorted(_CANDIDATE_TEXT_RULES)}"
        )
    return tuple((name, tuple(candidate_level[name])) for name in _CANDIDATE_TEXT_RULES)


def _checked_channels(names: Iterable[str]) -> tuple[str, ...]:
    checked = tuple(names)
    unknown = [name for name in checked if name not in _RELEVANCE_CHANNELS]
    if unknown:
        raise ValueError(
            f"relevance channels in the config have no implementation: {unknown}. "
            f"Available: {sorted(_RELEVANCE_CHANNELS)}"
        )
    return checked


def _has_relevance(signal: Signal, channels: Iterable[str]) -> bool:
    return any(_RELEVANCE_CHANNELS[name](signal) for name in channels)


def _mention_fanout(candidate: Candidate) -> int | None:
    if candidate.lead_type is LeadType.MENTIONED:
        return len(candidate.signal.mentioned_companies)
    if candidate.lead_type is LeadType.REPOST_MENTIONED:
        original = candidate.signal.reposted_from
        return len(original.mentioned_companies) if original is not None else None
    return None


def _not_a_buyer_name(candidate: Candidate, rules: FilterRules) -> str | None:
    company_id = candidate.company.linkedin_company_id
    if not company_id:
        return None

    for blocked_id, name in rules.not_a_buyer:
        if blocked_id == company_id:
            return name
    return None


def _terms_in(text: str, terms: Iterable[str]) -> tuple[str, ...]:
    lowered = text.lower()
    return tuple(term for term in terms if term.lower() in lowered)


def _all_hits_in(text: str, rules: FilterRules) -> dict[SignalDropReason, tuple[str, ...]]:
    hits: dict[SignalDropReason, tuple[str, ...]] = {}
    lowered = text.lower()
    for reason, terms in (
        (SignalDropReason.HARDWARE_STORE, rules.hardware_store),
        (SignalDropReason.SUPPLIER_CONTENT, rules.supplier_content),
        (SignalDropReason.OFF_TOPIC, rules.off_topic),
    ):
        matched = tuple(term for term in terms if term.lower() in lowered)
        if matched:
            hits[reason] = matched
    return hits


def _format_hits(hits: Mapping[StrEnum, tuple[str, ...]]) -> str:
    return ", ".join(f"{reason.value} x{len(terms)} ({', '.join(terms)})" for reason, terms in hits.items())


def drop_signals(
    signals: Iterable[Signal],
    *,
    rules: FilterRules,
    seen_content_hashes: frozenset[str] = frozenset(),
    run_seen: frozenset[str] = frozenset(),
) -> tuple[tuple[Signal, ...], tuple[SignalDrop, ...]]:
    """Signal-level gate: drops a whole post, only for reasons unrelated to who posted it."""
    kept: list[Signal] = []
    drops: list[SignalDrop] = []

    seen = set(seen_content_hashes) | set(run_seen)

    for signal in signals:
        if rules.require_relevance_signal and not _has_relevance(signal, rules.relevance_channels):
            drops.append(
                SignalDrop(
                    external_id=signal.external_id,
                    reason=SignalDropReason.NO_RELEVANCE_SIGNAL,
                    detail=f"query={signal.query_search}",
                )
            )
            continue

        if rules.drop_seen_content_hash and signal.content_hash in seen:
            if signal.content_hash in seen_content_hashes:
                seen_reason = SignalDropReason.SEEN_HASH_PRIOR_RUN
            else:
                seen_reason = SignalDropReason.SEEN_HASH_IN_RUN
            drops.append(
                SignalDrop(
                    external_id=signal.external_id,
                    reason=seen_reason,
                    detail=f"hash={signal.content_hash}",
                )
            )
            continue

        hits = _all_hits_in(signal.text, rules)
        if len(hits) == 1:
            reason, terms = next(iter(hits.items()))
            drops.append(
                SignalDrop(
                    external_id=signal.external_id,
                    reason=reason,
                    detail=", ".join(terms),
                )
            )
            continue
        if len(hits) > 1:
            drops.append(
                SignalDrop(
                    external_id=signal.external_id,
                    reason=SignalDropReason.MULTIPLE_RULE_HITS,
                    detail=_format_hits(hits),
                )
            )
            continue

        kept.append(signal)
        seen.add(signal.content_hash)

    return tuple(kept), tuple(drops)


def _source_headline(candidate: Candidate) -> str | None:
    if candidate.lead_type in {LeadType.AUTHOR, LeadType.HEADLINE}:
        return candidate.signal.actor_headline
    if candidate.lead_type in {LeadType.REPOST_AUTHOR, LeadType.REPOST_HEADLINE}:
        original = candidate.signal.reposted_from
        return original.actor_headline if original is not None else None
    return None


_CANDIDATE_TEXT_RULES: dict[str, tuple[CandidateDropReason, Callable[[Candidate], str | None]]] = {
    "supplier_headline": (CandidateDropReason.SUPPLIER_HEADLINE, _source_headline),
}

_CANDIDATE_FLAG_KEYS = frozenset({"drop_company_page_author", "not_a_buyer", "max_mentions_per_post"})


def _candidate_hits(candidate: Candidate, rules: FilterRules) -> dict[CandidateDropReason, tuple[str, ...]]:
    hits: dict[CandidateDropReason, tuple[str, ...]] = {}
    for name, terms in rules.candidate_terms:
        reason, get_text = _CANDIDATE_TEXT_RULES[name]
        text = get_text(candidate)
        if text is None:
            continue
        matched = _terms_in(text, terms)
        if matched:
            hits[reason] = matched
    return hits


def drop_candidates(
    candidates: Iterable[Candidate],
    *,
    rules: FilterRules,
) -> tuple[tuple[Candidate, ...], tuple[CandidateDrop, ...]]:
    """Candidate-level gate: drops one candidate and keeps the other candidates of the same post."""
    kept: list[Candidate] = []
    drops: list[CandidateDrop] = []

    for candidate in candidates:
        if rules.drop_company_page_author and candidate.lead_type in _COMPANY_PAGE_SIDE:
            drops.append(
                CandidateDrop(
                    external_id=candidate.signal.external_id,
                    company_name=candidate.company.name,
                    lead_type=candidate.lead_type,
                    reason=CandidateDropReason.COMPANY_PAGE_AUTHOR,
                    detail=candidate.lead_type.value,
                )
            )
            continue

        fanout = _mention_fanout(candidate)
        if fanout is not None and fanout > rules.max_mentions_per_post:
            drops.append(
                CandidateDrop(
                    external_id=candidate.signal.external_id,
                    company_name=candidate.company.name,
                    lead_type=candidate.lead_type,
                    reason=CandidateDropReason.MENTION_FANOUT,
                    detail=f"{fanout} mentions",
                )
            )
            continue

        blocked = _not_a_buyer_name(candidate, rules)
        if blocked is not None:
            drops.append(
                CandidateDrop(
                    external_id=candidate.signal.external_id,
                    company_name=candidate.company.name,
                    lead_type=candidate.lead_type,
                    reason=CandidateDropReason.NOT_A_BUYER,
                    detail=blocked,
                )
            )
            continue

        hits = _candidate_hits(candidate, rules)
        if len(hits) == 1:
            reason, terms = next(iter(hits.items()))
            drops.append(
                CandidateDrop(
                    external_id=candidate.signal.external_id,
                    company_name=candidate.company.name,
                    lead_type=candidate.lead_type,
                    reason=reason,
                    detail=", ".join(terms),
                )
            )
            continue
        if len(hits) > 1:
            drops.append(
                CandidateDrop(
                    external_id=candidate.signal.external_id,
                    company_name=candidate.company.name,
                    lead_type=candidate.lead_type,
                    reason=CandidateDropReason.MULTIPLE_RULE_HITS,
                    detail=_format_hits(hits),
                )
            )
            continue

        try:
            _ = candidate.company.identity_key
        except IdentityUnresolvable as exc:
            drops.append(
                CandidateDrop(
                    external_id=candidate.signal.external_id,
                    company_name=candidate.company.name,
                    lead_type=candidate.lead_type,
                    reason=CandidateDropReason.NO_IDENTITY,
                    detail=str(exc),
                )
            )
            continue

        kept.append(candidate)

    return tuple(kept), tuple(drops)
